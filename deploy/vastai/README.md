# Running SANA-WM on Vast.ai

SANA-WM is the 2.6B world model in this repo: 720p, minute-scale video with
6-DoF camera control. It ships two inference pipelines and they have very
different hardware needs, so pick one before you rent anything.

| | **Streaming** (`inference_sana_wm_streaming.py`) | **Bidirectional** (`inference_sana_wm.py`) |
|---|---|---|
| How it works | chunk-causal 4-step distilled stage-1 + chunk-causal refiner (sliding KV window) + causal VAE, written progressively to MP4 | full-sequence stage-1 (60 steps, cfg 5.0) + sink-bidirectional LTX-2 refiner |
| Peak VRAM | **47.3 GB** bf16 · 35.4 GB fp8 · **29.4 GB fp4** | higher; needs `--offload_vae --offload_refiner` on 80 GB |
| Quantization | fp8 (Hopper+) / fp4 (Blackwell) supported | **none** — `--stage1_precision` / `--refiner_precision` are streaming-only |
| Weights on disk | ~112 GB | ~113 GB |
| Speed | ~0.93–1.09× realtime on one H100 | slower, two full passes |
| Output | progressive MP4 you can watch mid-generation | written once, at the end |
| Best for | lowest GPU cost per hour, live preview | maximum quality, the 80-scene benchmark |

> **Disk is not the axis that separates these.** Both pipelines land within a
> gigabyte of each other (measured from the HF repos, not estimated — the
> streaming `sana_dit/model.pt` is a 32 GB full checkpoint, which cancels out
> the smaller VAE and text encoder). **What you save money on is VRAM**, because
> VRAM picks the GPU and the GPU picks the hourly rate.

Per-pipeline breakdown, decimal GB, as published:

| Streaming | GB | | Bidirectional | GB |
|---|---:|---|---|---:|
| `sana_dit/model.pt` | 31.9 | | `dit/…safetensors` | 10.7 |
| `refiner_diffusers/transformer` | 37.8 | | `refiner/transformer` | 37.8 |
| `refiner_diffusers/connectors` | 2.9 | | `refiner/connectors` | 2.9 |
| `gemma3_12b` (refiner text enc.) | 24.4 | | `refiner/text_encoder` | 48.7 |
| `ltx2_causal_vae` | 4.9 | | `vae` | 2.4 |
| `gemma-2-2b-it` (stage-1 text enc.) | 10.5 | | `gemma-2-2b-it` | 10.5 |
| **total** | **112.3** | | **total** | **113.0** |

**Recommendation: start with streaming.** On an H100 80 GB at bf16 it is the
path the repo tunes hardest (torch.compile defaults are baked in). If hourly
cost matters more than fidelity, the same pipeline at fp4 fits a 32 GB RTX 5090.

### The genuinely small variant: `--no_refiner`

If you only need to see stage-1 output — iterating on prompts, camera paths, or
action strings — skip stage 2 entirely:

```bash
sana-wm bidirectional --no_refiner ...    # decodes stage-1 latents with the Sana VAE
```

That drops the 37.8 GB refiner *and* the 48.7 GB refiner text encoder, leaving
**~23.6 GB** of weights and a much smaller VRAM footprint. The docs describe the
result as "fast, lower-quality debugging" and warn it can show severe artifacts —
it is an iteration tool, not a way to produce final renders cheaply. Set
`SANA_PIPELINE=none` on the instance and fetch only what you need if you want to
avoid downloading the refiner at all.

---

## Interactive use (world model, not offline video)

If the goal is a *steerable* world model — feed actions in a loop, get frames
back — read this before choosing a GPU. The conclusions differ from the
offline-video case.

**What the repo supports today.** Both CLIs take the entire trajectory up
front: `--action` is rolled out to an `(F+1, 4, 4)` array, or `--camera` loads
one from `.npy`, and generation starts only once the whole path is known. There
is no live-input loop in this repo.

**What the architecture supports.** The model never looks ahead. In
`diffusion/scheduler/self_forcing_flow_euler_sampler.py`, `_inject_sliced_extras`
slices `camera_conditions` and `chunk_plucker` to `[end_f - num_chunk_frames,
end_f)` on every model call, so chunk *N* only ever reads its own poses. The
full array is precomputed for convenience, not necessity — writing chunk *N*'s
poses just before chunk *N* is sampled requires no model change.
`camera_control.py` already provides the live half: `CameraPoseIntegrator.step()`
is a stateful per-frame integrator and `controls_to_target_velocity()` maps a set
of currently-held keys to a velocity. That is a game loop with the input end
missing.

**The latency floor, which is the real constraint.** It is set by chunking, not
by GPU speed:

| Quantity | Value | Source |
|---|---|---|
| Stage-1 chunk | 3 latent frames | `--num_frame_per_block`, must match checkpoint `chunk_size` |
| VAE temporal stride | 8 | `vae_stride: [8, 32, 32]` |
| Pixel frames per chunk | 24 | 3 × 8 |
| **Video per chunk @ 16 fps** | **1.5 s** | |
| Pipeline stages | 3 (stage-1 → refiner → causal VAE) | overlapped on 3 CUDA streams |
| **Action → visible frame** | **~4.5 s** | a chunk must clear all three stages |

So you commit **1.5 s of motion at a time** and see the result **~4.5 s later**.
That is steerable generation, not a playable world. Neither number is tunable
away: `chunk_size` is baked into the checkpoint. Budget the trial around
"does it *follow* control" rather than "does it *feel* responsive".

**Throughput ≥ 1× realtime becomes mandatory.** For offline rendering,
sub-realtime just means waiting longer. In a loop it is fatal — generation falls
behind wall-clock permanently and latency grows without bound. This inverts the
cheap-GPU advice:

> ⚠️ **Do not use the `5090` / fp4 path for an interactive trial.** Quantization
> here is a *memory* optimization, not a speed one — on GB200 fp4 measures
> **1.16×** against bf16's **1.27×**, i.e. slower. It exists to fit 47 GB of
> model onto a 32 GB card. A 5090 has far less compute than the GB200/B200 those
> figures were measured on, so expect to land below 1× realtime.

Pick from the bf16 column instead, and note that a tighter KV window is *more*
attractive here than offline — it buys realtime margin, and its cost (temporal
flicker) matters less when you are testing control response than when rendering:

| Config | Peak VRAM | H100 | GB200 |
|---|---:|---:|---:|
| bf16, `--refiner_kv_max_frames 11` (default) | 47.3 GB | 1.09× | 1.27× |
| bf16, `--refiner_kv_max_frames 2` | 37.4 GB | **1.26×** | **1.57×** |

**The fidelity risk over a long session is drift, not precision.** The docs are
explicit that very long autoregressive rollouts slowly lose scene consistency,
and that this is a property of the stage-1 backbone which quantization does not
change. An interactive session that runs for minutes is exactly the worst case.

### Running the interactive harness

`inference_video_scripts/wm/interactive_sana_wm.py` implements the loop. It is
the streaming pipeline with the trajectory unbound: each chunk's poses are
integrated from the keys held at the moment that chunk starts sampling, and
decoded chunks are pushed to a browser as MJPEG.

**Rent with a published port** — Vast only maps ports requested at creation
time, so this cannot be added to a running instance:

```bash
./deploy/vastai/provision.sh create --auto --profile h100 --open-port 8080
```

Then on the instance:

```bash
cd /workspace/Sana && conda activate sana
python inference_video_scripts/wm/interactive_sana_wm.py \
  --image      asset/sana_wm/demo_0.png \
  --prompt     asset/sana_wm/demo_0.txt \
  --num_frames 961 \
  --port       8080 \
  --refiner_kv_max_frames 2 \
  --output_dir results/interactive \
  --save_poses results/interactive/session.npy
```

Open `http://<instance-host>:8080/` and hold W/A/S/D, I/K, J/L. The page shows
which controls are held plus a live frame/chunk counter. The session also writes
a normal MP4, and `--save_poses` records the trajectory you drove so the exact
session can be replayed deterministically through the offline CLI with
`--camera`.

Session length is fixed at start (`--num_frames`) because the latent buffer is
preallocated — an interactive session is bounded, not open-ended. 961 frames is
about 60 s.

**How it works.** `generate_streaming` gained one optional argument,
`chunk_camera_hook`, called immediately before each stage-1 chunk with that
chunk's latent bounds and the resident `camera_conditions` / `chunk_plucker`
tensors. `interactive/live_camera.py` integrates held keys through
`CameraPoseIntegrator` and writes the window in place. Two subtleties it handles:
poses are relativised to *session* frame 0 (re-relativising per window would
reset the world origin every chunk), and a latent frame's plucker covers the
eight *preceding* pixel frames, so producing latent frames through `end_f`
requires poses integrated through `(end_f - 1) * 8`. With the hook unset the
offline path is byte-for-byte unchanged.

---

## Machine sizing on Vast.ai

| Profile | GPU | Precision that fits | Notes |
|---|---|---|---|
| `h100` *(default)* | H100 SXM/PCIe/NVL 80 GB | bf16, fp8 | best price/perf; the reference config |
| `h200` | H200 141 GB | bf16, fp8 | headroom for bidirectional without offload |
| `b200` | B200 / RTX PRO 6000 | bf16, fp8, **fp4** | fastest; fp4 needs Blackwell |
| `5090` | RTX 5090 32 GB | **fp4 only** (29.4 GB) | cheapest box for *offline* renders; **too slow for interactive** — see above |
| `a100` | A100 80 GB | bf16 only | Ampere has no fp8/fp4; works but slower |

Non-negotiables the provisioning query enforces:

- **`cuda_vers >= 12.8`** — `environment_setup.sh` installs the torch cu128
  wheels (`torch==2.9.1`) and a matching CUDA 12.8 toolkit for building
  flash-attn and Transformer Engine.
- **`disk_space >= 350 GB`** — weights are ~112 GB for either pipeline, and the
  conda env with the CUDA toolkit and build artefacts is another ~30 GB. Vast
  disk is billed by the GB-hour and is cheap; running out mid-download is not.
- **`inet_down >= 300 Mb/s`** — at 100 Mb/s the weight download alone is over
  two hours of paid GPU time.
- **`direct_port_count >= 2`** — required for `--direct` (fast SSH).
- **RTX 4090 / L40S (24–48 GB) do not fit.** No Blackwell means no fp4, and
  bf16 needs 47 GB.

Rough cost: an H100 runs ~$2–3/hr on Vast; budget ~1.5 hr of setup (env build +
download) before the first frame, so a first session lands around $5–10.

---

## Step 0 — your API key

Get it from <https://cloud.vast.ai/manage-keys/>. The scripts here resolve it
through `vast_api_key.sh`, which accepts any of these:

```bash
export VAST_API_KEY=...                                   # env var
export VAST_API_KEY_FILE=/path/to/secret                  # file path
./provision.sh search --key-file /run/secrets/vastai.json  # explicit location
./provision.sh search --key-file vault://secret/vastai#api_key   # HashiCorp Vault CLI
./provision.sh search --key-file op://Private/vast.ai/api_key    # 1Password CLI
```

Files may be plain text, dotenv (`VAST_API_KEY=...`), or JSON
(`{"vast_api_key": "..."}`, also nested one level). The key is never printed —
only a masked prefix. It is passed to the `vastai` CLI per-invocation and is
**not** written into the instance or the onstart script.

## Step 1 — install the CLI and register an SSH key

```bash
pip install vastai            # provision.sh installs it for you if missing
```

**Register your public key before renting anything.** Vast injects account SSH
keys at container start; a key added afterwards does not reach an already-running
instance without an explicit `vastai attach ssh`, and without a key you cannot
get into the box at all:

```bash
vastai create ssh-key "$(cat ~/.ssh/id_ed25519.pub)"
vastai show ssh-keys
```

If you forget, recover with `vastai attach ssh <INSTANCE_ID> "$(cat ~/.ssh/id_ed25519.pub)"`
rather than destroying and re-renting.

> **Run this from a machine with direct internet access.** Some sandboxed or
> proxied environments block `console.vast.ai`, and every command here talks to
> it. If `search` fails with a proxy/CONNECT error rather than an auth error,
> that is the network policy, not your key.

## Step 2 — find an offer

```bash
./deploy/vastai/provision.sh search --profile h100
```

This prints the cheapest matching machines. Add `--disk 500` or
`--query 'geolocation in [US,CA]'` to narrow further. Note the offer `ID` in
the first column.

## Step 3 — rent and bootstrap

```bash
# explicit offer
./deploy/vastai/provision.sh create 12345678 --pipeline streaming

# or let it take the cheapest match
./deploy/vastai/provision.sh create --auto --profile h100 --pipeline streaming
```

That creates the instance with `nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04`,
350 GB of disk, direct SSH, and uploads `onstart.sh` as the startup script.
On first boot the instance:

1. installs OS deps (`ffmpeg`, `libgl1`, build tools — opencv and the MP4
   writer both need them),
2. installs Miniconda,
3. clones this repo to `/workspace/Sana` and runs
   `bash environment_setup.sh sana` (conda py3.11 + cuda-toolkit 12.8 + cu128
   torch + mmcv + Pi3X + flash-attn + Transformer Engine),
4. points `HF_HOME` at `/workspace/hf-cache` and pre-fetches the weights with
   `prefetch_weights.py`,
5. installs a `sana-wm` launcher on `PATH`.

Budget **45–90 minutes**. flash-attn and Transformer Engine are compiled from
source; `MAX_JOBS` is auto-capped against available RAM so the build does not
get OOM-killed on a many-core, low-RAM host.

To run against your own fork/branch instead of `NVlabs/Sana@main`:

```bash
./deploy/vastai/provision.sh create --auto \
  --repo https://github.com/<you>/Sana.git --ref <branch>
```

## Step 4 — watch the bootstrap

```bash
./deploy/vastai/provision.sh status            # all instances
./deploy/vastai/provision.sh status 987654     # one instance + ssh url
./deploy/vastai/provision.sh logs 987654
```

Once SSH is up, the authoritative log is on the box:

```bash
ssh -p <port> root@<host> 'tail -f /var/log/onstart.log'
```

Bootstrap is done when `/workspace/.sana-bootstrap/ready` exists. It is
idempotent — if the instance reboots, `onstart.sh` re-runs and skips completed
stages via markers in that directory.

## Step 5 — generate

SSH in (`.bashrc` already activates the env and cds into the repo):

```bash
# streaming, ~15s clip, watch results/demo/demo_streaming.mp4 grow in place
sana-wm streaming \
  --image      asset/sana_wm/demo_0.png \
  --prompt     asset/sana_wm/demo_0.txt \
  --action     "w-80,dw-40,w-80,aw-40" \
  --num_frames 241 \
  --output_dir results/demo

# ~60s clip
sana-wm streaming ... --num_frames 961

# on a 32 GB RTX 5090 — fp4 is mandatory there
sana-wm streaming ... --stage1_precision fp4 --refiner_precision fp4

# bidirectional (higher quality, needs offload on 80 GB)
sana-wm bidirectional \
  --image asset/sana_wm/demo_0.png --prompt asset/sana_wm/demo_0.txt \
  --action "w-100,dw-60,w-100,aw-60" --num_frames 321 \
  --offload_vae --offload_refiner --output_dir results/demo_bidi
```

The action DSL is `<keys>-<frames>` joined by commas: `w`/`s` forward/back,
`a`/`d` yaw, `i`/`k` pitch, `j`/`l` strafe, `none-N` holds. Full argument
reference is in [`docs/sana_wm.md`](../../docs/sana_wm.md).

**First run is slow.** `torch.compile` in `max-autotune-no-cudagraphs` mode
takes ~3 min cold and ~30 s with a warm cache; the cache amortises across runs
that reuse the same shapes, so don't judge throughput on run one.

## Step 6 — get the videos off the box, then kill it

Vast instances are ephemeral — **destroying an instance deletes its disk.**

```bash
# from your laptop
scp -P <port> root@<host>:/workspace/Sana/results/demo/*.mp4 .
# or use vast's helper
vastai copy 987654:/workspace/Sana/results ./results

./deploy/vastai/provision.sh destroy 987654
```

You are billed for the GPU while the instance is *running* and for disk while it
merely *exists*, so stopping is not the same as destroying. Destroy when done.

### Keeping the 75–96 GB of weights between sessions

Re-downloading every session is the main recurring cost. Two options:

- **Vast volumes** — rent a volume once and mount it, then set
  `HF_HOME` to the mount:
  ```bash
  vastai create instance <OFFER> --image ... --create-volume <VOLUME_ASK_ID> \
      --volume-size 200 --mount-path /volume --env '-e HF_HOME=/volume/hf-cache'
  ```
- **Stop instead of destroy** — you keep paying for storage but skip both the
  download and the env rebuild.

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `no offers matched` | Your `--profile`/`--disk` combination is too strict. Try `--profile any80`, or lower `--disk`. |
| `nvcc` version mismatch when building flash-attn | The host driver is older than CUDA 12.8. The `cuda_vers>=12.8` filter should prevent this; if you overrode the query, don't. |
| Build killed with no message | OOM during flash-attn/TE compile. Re-run `bash environment_setup.sh sana` with `MAX_JOBS=2`, or `SANA_SKIP_TE=1` to skip Transformer Engine (you lose fp8/fp4, bf16 still works). |
| `fp4 requires Transformer Engine` | TE build failed or was skipped. `pip install --no-build-isolation 'transformer_engine[pytorch]>=2.0'`, or fall back to `--stage1_precision bf16`. |
| CUDA OOM at 47 GB on an 80 GB card | Something else is resident. Add `--offload_vae --offload_refiner --offload_text_encoder`, or drop to `--refiner_kv_max_frames 2` (costs temporal consistency — not for final renders). |
| `ffmpeg was not found on PATH` | The OS-deps step didn't run. `apt-get install -y ffmpeg`. |
| `no space left on device` mid-download | Disk is sized at rent time and cannot grow. Destroy and re-rent with a larger `--disk`. |
| Env vars missing over SSH | Vast doesn't inherit onstart env into SSH sessions; `onstart.sh` appends them to `/etc/environment` — reconnect after bootstrap finishes. |
| `Permission denied (publickey)` on SSH | No account SSH key at container start. `vastai attach ssh <INSTANCE_ID> "$(cat ~/.ssh/id_ed25519.pub)"` — no need to re-rent. |
| Proxy / `CONNECT ... 403` from any `provision.sh` command | The machine you're running from cannot reach `console.vast.ai`. This is a local network policy, not an auth failure. |

## Files here

| File | Purpose |
|---|---|
| `provision.sh` | search / create / status / logs / destroy against the Vast API |
| `onstart.sh` | runs on the instance: OS deps, conda, repo, env, weights, launcher |
| `prefetch_weights.py` | resumable `snapshot_download` of the SANA-WM repos |
| `vast_api_key.sh` | resolves the API key from env, file, HashiCorp Vault, or 1Password |
