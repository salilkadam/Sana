#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# Rent a Vast.ai GPU and bootstrap SANA-WM on it.
#
#   ./deploy/vastai/provision.sh search                 # list matching offers
#   ./deploy/vastai/provision.sh create <OFFER_ID>      # rent + bootstrap
#   ./deploy/vastai/provision.sh create --auto          # rent the cheapest match
#   ./deploy/vastai/provision.sh create --auto --open-port 8080   # + interactive preview
#   ./deploy/vastai/provision.sh status <INSTANCE_ID>   # state + ssh command
#   ./deploy/vastai/provision.sh logs <INSTANCE_ID>     # bootstrap log
#   ./deploy/vastai/provision.sh destroy <INSTANCE_ID>  # stop billing
#
# The API key is resolved by vast_api_key.sh — set VAST_API_KEY, or point
# --key-file at your vault location (file, vault://, op://). See README.md.
#
# Nothing here is destructive except `destroy`, which asks for confirmation
# unless --yes is passed.
# -----------------------------------------------------------------------------
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=deploy/vastai/vast_api_key.sh
source "${SCRIPT_DIR}/vast_api_key.sh"

# --- defaults ----------------------------------------------------------------
PROFILE="${SANA_VAST_PROFILE:-h100}"
DISK_GB="${SANA_VAST_DISK_GB:-350}"
IMAGE="${SANA_VAST_IMAGE:-nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04}"
SANA_REPO_URL="${SANA_REPO_URL:-https://github.com/NVlabs/Sana.git}"
SANA_REPO_REF="${SANA_REPO_REF:-main}"
SANA_PIPELINE="${SANA_PIPELINE:-streaming}"
KEY_LOCATION=""
LABEL="${SANA_VAST_LABEL:-sana-wm}"
ASSUME_YES=0
AUTO=0
EXTRA_QUERY=""
LIMIT=15
OPEN_PORT="${SANA_VAST_OPEN_PORT:-}"

usage() { sed -n '3,17p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

# --- GPU profiles ------------------------------------------------------------
# Peak VRAM for the streaming pipeline is 47.3 GB at bf16 and 29.4 GB at fp4
# (docs/sana_wm.md). fp8 needs Hopper or newer; fp4 needs Blackwell (sm_100 /
# sm_120). cuda_vers>=12.8 matches the torch cu128 wheels environment_setup.sh
# installs.
profile_query() {
    local base="rentable=true verified=true num_gpus=1 cuda_vers>=12.8 reliability>0.98 direct_port_count>=2 inet_down>=300"
    case "$1" in
        h100)  echo "${base} gpu_name in [H100_SXM,H100_PCIE,H100_NVL] disk_space>=${DISK_GB}" ;;
        h200)  echo "${base} gpu_name in [H200,H200_NVL] disk_space>=${DISK_GB}" ;;
        b200)  echo "${base} gpu_name in [B200,RTX_PRO_6000] disk_space>=${DISK_GB}" ;;
        5090)  echo "${base} gpu_name=RTX_5090 disk_space>=${DISK_GB}" ;;
        a100)  echo "${base} gpu_name in [A100_SXM4,A100_PCIE,A100X] gpu_ram>=79 disk_space>=${DISK_GB}" ;;
        any80) echo "${base} gpu_ram>=79 disk_space>=${DISK_GB}" ;;
        *)     echo "unknown profile: $1 (want: h100 h200 b200 5090 a100 any80)" >&2; exit 2 ;;
    esac
}

# --- arg parsing -------------------------------------------------------------
CMD="${1:-}"; shift || true
POSITIONAL=()
while [ $# -gt 0 ]; do
    case "$1" in
        --key-file|--vault) KEY_LOCATION="$2"; shift 2 ;;
        --profile)          PROFILE="$2"; shift 2 ;;
        --disk)             DISK_GB="$2"; shift 2 ;;
        --image)            IMAGE="$2"; shift 2 ;;
        --repo)             SANA_REPO_URL="$2"; shift 2 ;;
        --ref)              SANA_REPO_REF="$2"; shift 2 ;;
        --pipeline)         SANA_PIPELINE="$2"; shift 2 ;;
        --label)            LABEL="$2"; shift 2 ;;
        --query)            EXTRA_QUERY="$2"; shift 2 ;;
        --limit)            LIMIT="$2"; shift 2 ;;
        --open-port)        OPEN_PORT="$2"; shift 2 ;;
        --auto)             AUTO=1; shift ;;
        --yes|-y)           ASSUME_YES=1; shift ;;
        -h|--help)          usage; exit 0 ;;
        *)                  POSITIONAL+=("$1"); shift ;;
    esac
done
set -- "${POSITIONAL[@]+"${POSITIONAL[@]}"}"

# `--help` and a bare invocation must work without credentials.
case "$CMD" in
    ""|-h|--help|help) usage; exit 0 ;;
esac

resolve_vast_api_key "$KEY_LOCATION"

# --- vastai CLI --------------------------------------------------------------
if ! command -v vastai >/dev/null 2>&1; then
    echo "[vast] installing the vastai CLI (pip install vastai)"
    pip install --quiet --upgrade vastai
fi
vast() { vastai --api-key "$VAST_API_KEY" "$@"; }

QUERY="$(profile_query "$PROFILE") ${EXTRA_QUERY}"

case "$CMD" in
    search)
        echo "[vast] profile=${PROFILE} disk>=${DISK_GB}GB"
        echo "[vast] query: ${QUERY}"
        vast search offers "$QUERY" -o 'dph+' --limit "$LIMIT"
        ;;

    create)
        OFFER_ID="${1:-}"
        if [ "$AUTO" = "1" ]; then
            echo "[vast] picking the cheapest offer matching: ${QUERY}"
            OFFER_ID="$(vast search offers "$QUERY" -o 'dph+' --limit 1 --raw \
                        | python3 -c 'import json,sys; o=json.load(sys.stdin); print(o[0]["id"] if o else "")')"
            [ -n "$OFFER_ID" ] || { echo "[vast] no offers matched; relax --profile/--disk" >&2; exit 1; }
            echo "[vast] selected offer ${OFFER_ID}"
        fi
        [ -n "$OFFER_ID" ] || { echo "usage: provision.sh create <OFFER_ID> | --auto" >&2; exit 2; }

        ENV_ARGS="-e SANA_REPO_URL=${SANA_REPO_URL} -e SANA_REPO_REF=${SANA_REPO_REF} -e SANA_PIPELINE=${SANA_PIPELINE} -e SANA_WORKDIR=/workspace"
        [ -n "${HF_TOKEN:-}" ] && ENV_ARGS="${ENV_ARGS} -e HF_TOKEN=${HF_TOKEN}"
        # Interactive mode serves its preview over HTTP, which needs a published
        # port. Vast only maps ports requested at creation time, so this cannot
        # be added later without re-renting.
        if [ -n "$OPEN_PORT" ]; then
            ENV_ARGS="${ENV_ARGS} -p ${OPEN_PORT}:${OPEN_PORT}"
        fi

        echo "[vast] renting offer ${OFFER_ID}: image=${IMAGE} disk=${DISK_GB}GB pipeline=${SANA_PIPELINE}"
        RESULT="$(vast create instance "$OFFER_ID" \
            --image "$IMAGE" \
            --disk "$DISK_GB" \
            --ssh --direct \
            --label "$LABEL" \
            --env "$ENV_ARGS" \
            --onstart "${SCRIPT_DIR}/onstart.sh" \
            --raw)"
        echo "$RESULT"
        INSTANCE_ID="$(printf '%s' "$RESULT" | python3 -c 'import json,sys
try: print(json.load(sys.stdin).get("new_contract",""))
except Exception: print("")')"
        if [ -n "$INSTANCE_ID" ]; then
            cat <<EOF

[vast] instance ${INSTANCE_ID} created. Bootstrap runs automatically and takes
       roughly 45-90 min (conda + flash-attn/TE build, then the weight download).

  watch it:   ./deploy/vastai/provision.sh logs ${INSTANCE_ID}
  ssh in:     ./deploy/vastai/provision.sh status ${INSTANCE_ID}
  stop it:    ./deploy/vastai/provision.sh destroy ${INSTANCE_ID}
EOF
        fi
        ;;

    status)
        INSTANCE_ID="${1:-}"
        if [ -z "$INSTANCE_ID" ]; then
            vast show instances
        else
            vast show instance "$INSTANCE_ID"
            echo
            echo "[vast] ssh command:"
            vast ssh-url "$INSTANCE_ID" 2>/dev/null || true
        fi
        ;;

    logs)
        INSTANCE_ID="${1:-}"
        [ -n "$INSTANCE_ID" ] || { echo "usage: provision.sh logs <INSTANCE_ID>" >&2; exit 2; }
        vast logs "$INSTANCE_ID"
        echo
        echo "[vast] full bootstrap log lives at /var/log/onstart.log on the instance:"
        echo "       ssh <instance> 'tail -f /var/log/onstart.log'"
        ;;

    destroy)
        INSTANCE_ID="${1:-}"
        [ -n "$INSTANCE_ID" ] || { echo "usage: provision.sh destroy <INSTANCE_ID>" >&2; exit 2; }
        if [ "$ASSUME_YES" != "1" ]; then
            vast show instance "$INSTANCE_ID" || true
            read -r -p "Destroy instance ${INSTANCE_ID}? Local disk contents are lost. [y/N] " reply
            case "$reply" in [yY]*) ;; *) echo "aborted"; exit 1 ;; esac
        fi
        vast destroy instance "$INSTANCE_ID"
        ;;

    *) echo "unknown command: ${CMD}" >&2; usage; exit 2 ;;
esac
