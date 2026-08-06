#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# Vast.ai onstart script for SANA-WM (world model) inference.
#
# Uploaded by `provision.sh` via `vastai create instance --onstart <this file>`.
# Vast runs it as root on first boot; stdout/stderr land in /var/log/onstart.log
# on the instance. It is idempotent — re-running it reconciles rather than
# reinstalls.
#
# What it does:
#   1. installs OS deps (git, ffmpeg, build tools, libGL for opencv)
#   2. installs Miniconda if the image has no conda
#   3. clones the SANA repo onto the big disk and runs environment_setup.sh
#   4. points HF_HOME at the big disk and pre-fetches the SANA-WM weights
#   5. drops a `sana-wm` convenience launcher on PATH
#
# Tunables (pass with `vastai create instance --env '-e NAME=value ...'`):
#   SANA_REPO_URL   git remote to clone         (default: NVlabs/Sana)
#   SANA_REPO_REF   branch/tag/sha to check out (default: main)
#   SANA_WORKDIR    install root                (default: /workspace)
#   SANA_PIPELINE   streaming | bidirectional | both | none  (default: streaming)
#   SANA_SKIP_TE    1 = skip Transformer Engine (no fp8/fp4)  (default: unset)
#   HF_TOKEN        optional Hugging Face token
#   MAX_JOBS        parallel build jobs for flash-attn / TE   (default: nproc/2)
# -----------------------------------------------------------------------------
set -euo pipefail

SANA_REPO_URL="${SANA_REPO_URL:-https://github.com/NVlabs/Sana.git}"
SANA_REPO_REF="${SANA_REPO_REF:-main}"
SANA_WORKDIR="${SANA_WORKDIR:-/workspace}"
SANA_PIPELINE="${SANA_PIPELINE:-streaming}"
SANA_ENV_NAME="${SANA_ENV_NAME:-sana}"
CONDA_ROOT="${CONDA_ROOT:-/opt/conda}"
MARKER_DIR="${SANA_WORKDIR}/.sana-bootstrap"

log() { echo "[sana-bootstrap $(date -u +%H:%M:%S)] $*"; }
done_marker() { [ -f "${MARKER_DIR}/$1" ]; }
mark_done() { mkdir -p "$MARKER_DIR" && touch "${MARKER_DIR}/$1"; }

mkdir -p "$SANA_WORKDIR" "$MARKER_DIR"

# Vast quirk: onstart env vars are not inherited by later `ssh` sessions unless
# they are written to /etc/environment.
if [ -w /etc/environment ] || [ "$(id -u)" = "0" ]; then
    env | grep -E '^(SANA_|HF_|MAX_JOBS|NVCC_THREADS)' >> /etc/environment 2>/dev/null || true
fi

# --- 1. OS packages ----------------------------------------------------------
if ! done_marker apt; then
    log "installing OS packages"
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends \
        git git-lfs curl wget ca-certificates build-essential ninja-build \
        ffmpeg libgl1 libglib2.0-0 tmux htop rsync jq
    git lfs install --system || true
    mark_done apt
fi

# --- 2. conda ----------------------------------------------------------------
if [ ! -x "${CONDA_ROOT}/bin/conda" ]; then
    log "installing Miniconda into ${CONDA_ROOT}"
    curl -fsSL https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o /tmp/miniconda.sh
    bash /tmp/miniconda.sh -b -p "$CONDA_ROOT"
    rm -f /tmp/miniconda.sh
fi
export PATH="${CONDA_ROOT}/bin:${PATH}"
eval "$(${CONDA_ROOT}/bin/conda shell.bash hook)"
grep -q 'conda shell.bash hook' /root/.bashrc 2>/dev/null || \
    echo "eval \"\$(${CONDA_ROOT}/bin/conda shell.bash hook)\"" >> /root/.bashrc

# --- 3. repo + python env ----------------------------------------------------
SANA_SRC="${SANA_WORKDIR}/Sana"
if [ ! -d "${SANA_SRC}/.git" ]; then
    log "cloning ${SANA_REPO_URL} (${SANA_REPO_REF}) into ${SANA_SRC}"
    git clone --filter=blob:none "$SANA_REPO_URL" "$SANA_SRC"
fi
cd "$SANA_SRC"
git fetch --all --tags --quiet || true
git checkout --quiet "$SANA_REPO_REF" || log "WARNING: could not check out ${SANA_REPO_REF}, staying on $(git rev-parse --abbrev-ref HEAD)"

if ! done_marker env; then
    # flash-attn and Transformer Engine are compiled from source; cap the job
    # count so the box does not OOM on machines with many cores but little RAM.
    CORES="$(nproc)"
    RAM_GB="$(awk '/MemTotal/ {printf "%d", $2/1024/1024}' /proc/meminfo)"
    DEFAULT_JOBS=$(( CORES / 2 )); [ "$DEFAULT_JOBS" -lt 1 ] && DEFAULT_JOBS=1
    RAM_JOBS=$(( RAM_GB / 4 )); [ "$RAM_JOBS" -lt 1 ] && RAM_JOBS=1
    [ "$DEFAULT_JOBS" -gt "$RAM_JOBS" ] && DEFAULT_JOBS="$RAM_JOBS"
    export MAX_JOBS="${MAX_JOBS:-$DEFAULT_JOBS}"
    export NVCC_THREADS="${NVCC_THREADS:-2}"
    log "building python env '${SANA_ENV_NAME}' (MAX_JOBS=${MAX_JOBS}); this takes 30-60 min"
    bash ./environment_setup.sh "$SANA_ENV_NAME"
    mark_done env
fi
conda activate "$SANA_ENV_NAME"

# --- 4. weights --------------------------------------------------------------
# Keep the HF cache on the rented disk, not the (small) container overlay.
export HF_HOME="${HF_HOME:-${SANA_WORKDIR}/hf-cache}"
mkdir -p "$HF_HOME"
grep -q "HF_HOME" /root/.bashrc 2>/dev/null || cat >> /root/.bashrc <<EOF
export HF_HOME=${HF_HOME}
export SANA_SRC=${SANA_SRC}
conda activate ${SANA_ENV_NAME}
cd ${SANA_SRC}
EOF

if [ "$SANA_PIPELINE" != "none" ] && ! done_marker "weights-${SANA_PIPELINE}"; then
    log "pre-fetching ${SANA_PIPELINE} weights into ${HF_HOME} (tens of GB)"
    pip install -q "hf_transfer" || true
    export HF_HUB_ENABLE_HF_TRANSFER=1
    python "${SANA_SRC}/deploy/vastai/prefetch_weights.py" --pipeline "$SANA_PIPELINE" \
        && mark_done "weights-${SANA_PIPELINE}" \
        || log "WARNING: weight prefetch failed; inference will download on first use"
fi

# --- 5. launcher -------------------------------------------------------------
cat > /usr/local/bin/sana-wm <<EOF
#!/usr/bin/env bash
# Thin wrapper: activates the sana env and runs a SANA-WM inference script.
#   sana-wm streaming [args...]      -> inference_sana_wm_streaming.py
#   sana-wm bidirectional [args...]  -> inference_sana_wm.py
set -euo pipefail
eval "\$(${CONDA_ROOT}/bin/conda shell.bash hook)"
conda activate ${SANA_ENV_NAME}
export HF_HOME=${HF_HOME}
export HF_HUB_ENABLE_HF_TRANSFER=1
cd ${SANA_SRC}
mode="\${1:-streaming}"; shift || true
case "\$mode" in
  streaming)      exec python inference_video_scripts/wm/inference_sana_wm_streaming.py "\$@" ;;
  bidirectional)  exec python inference_video_scripts/wm/inference_sana_wm.py "\$@" ;;
  *) echo "usage: sana-wm {streaming|bidirectional} [args...]" >&2; exit 2 ;;
esac
EOF
chmod +x /usr/local/bin/sana-wm

log "bootstrap complete."
log "  repo:    ${SANA_SRC}"
log "  env:     conda activate ${SANA_ENV_NAME}"
log "  cache:   ${HF_HOME}"
log "  try:     sana-wm streaming --image asset/sana_wm/demo_0.png --prompt asset/sana_wm/demo_0.txt \\"
log "             --action 'w-80,dw-40,w-80,aw-40' --num_frames 241 --output_dir results/demo"
touch "${MARKER_DIR}/ready"
