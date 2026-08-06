#!/usr/bin/env python
"""Interactive SANA-WM: steer the world model live from a browser.

This is the streaming pipeline with the camera trajectory unbound. Instead of
rolling the full path out up front, each stage-1 chunk's poses are integrated
from whatever keys are held at the moment that chunk starts sampling, via
``SanaWMPipeline.generate_streaming(chunk_camera_hook=...)``.

    python inference_video_scripts/wm/interactive_sana_wm.py \\
      --image      asset/sana_wm/demo_0.png \\
      --prompt     asset/sana_wm/demo_0.txt \\
      --num_frames 961 \\
      --port       8080 \\
      --output_dir results/interactive

Then open http://<host>:8080/ and hold W/A/S/D, I/K, J/L.

**Know what this is before you judge it.** The chunking sets a hard floor on
responsiveness that no GPU removes: stage-1 generates 3 latent frames at a time
and the VAE's temporal stride is 8, so every chunk is 24 pixel frames = 1.5 s of
video at 16 fps, and a chunk must clear three pipeline stages before you see it.
Expect to commit ~1.5 s of motion at a time and to see it ~4.5 s later. This is
steerable generation, not a playable game. Judge it on whether motion *follows*
control, not on whether it *feels* responsive.

Throughput below 1x realtime compounds here in a way it never does offline: the
session falls progressively further behind and latency grows without bound. Use
bf16 on an H100 or better, and consider ``--refiner_kv_max_frames 2`` for margin.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Reuse the streaming CLI's resolution/precision helpers verbatim so the two
# entrypoints cannot drift on weight paths, fast defaults, or quantization.
from inference_video_scripts.wm.inference_sana_wm import (  # noqa: E402
    TARGET_HEIGHT,
    TARGET_WIDTH,
    GenerationParams,
    RefinerSettings,
    SanaWMPipeline,
    estimate_intrinsics_with_pi3x,
    resize_and_center_crop,
    transform_intrinsics_for_crop,
)
from inference_video_scripts.wm.inference_sana_wm_streaming import (  # noqa: E402
    _apply_fast_defaults,
    _apply_precision_args,
    _build_parser,
    _resolve_streaming_paths,
    _snap_num_frames,
)
from inference_video_scripts.wm.interactive.live_camera import (  # noqa: E402
    ControlState,
    LiveCameraBinding,
)
from inference_video_scripts.wm.interactive.server import (  # noqa: E402
    FrameBroadcaster,
    serve_in_background,
)

try:
    from diffusion.utils.logger import get_root_logger
except ImportError:  # pragma: no cover
    get_root_logger = lambda: logging.getLogger("sana-wm")  # noqa: E731


def build_parser():
    p = _build_parser()
    p.description = "Interactive SANA-WM with live camera control."
    p.add_argument("--host", default="0.0.0.0", help="Preview server bind address.")
    p.add_argument("--port", type=int, default=8080, help="Preview server port.")
    p.add_argument("--jpeg_quality", type=int, default=85, help="Preview JPEG quality (1-100).")
    p.add_argument(
        "--save_poses",
        type=Path,
        default=None,
        help="Optional .npy to write the poses actually driven, so a session can be replayed "
        "deterministically through the offline CLI with --camera.",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.camera is not None or args.action is not None:
        raise SystemExit(
            "--camera / --action are for the offline CLI. Interactive mode derives poses from live input; "
            "use inference_sana_wm_streaming.py to replay a fixed trajectory."
        )

    logger = get_root_logger()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _apply_fast_defaults()
    _apply_precision_args(args, logger)

    image = Image.open(args.image).convert("RGB")
    prompt = args.prompt.read_text(encoding="utf-8", errors="replace").strip()
    if not prompt:
        raise SystemExit(f"Prompt file is empty: {args.prompt}")

    # Session length is fixed at start: the latent buffer is preallocated, so an
    # interactive session is bounded, not open-ended. 961 frames is ~60 s.
    snap_stride = 8 * args.refiner_block_size
    num_frames = _snap_num_frames(args.num_frames, stride=snap_stride, upper_bound=None)
    if num_frames != args.num_frames:
        logger.warning(f"--num_frames={args.num_frames} snapped to {num_frames} ({snap_stride}k+1).")
    logger.info(f"[interactive] session length {num_frames} frames (~{num_frames / args.fps:.0f}s at {args.fps}fps)")

    cropped, src_size, resized_size, crop_offset = resize_and_center_crop(image)
    intr_one = estimate_intrinsics_with_pi3x(image, device, logger)
    intr_src = np.broadcast_to(intr_one, (num_frames, 4)).copy()
    intrinsics_vec4 = transform_intrinsics_for_crop(intr_src, src_size, resized_size, crop_offset)

    config_path, model_path, causal_vae_path, refiner_root, gemma_root = _resolve_streaming_paths(args)
    import pyrallis

    from diffusion.utils.config import InferenceConfig

    config: InferenceConfig = pyrallis.parse(config_class=InferenceConfig, config_path=str(config_path), args=[])
    config.vae.vae_type = "LTX2VAE_diffusers_causal"
    config.vae.vae_pretrained = str(causal_vae_path)

    pipeline = SanaWMPipeline(
        config=config,
        model_path=str(model_path),
        device=device,
        refiner=RefinerSettings(
            root=str(refiner_root),
            gemma_root=str(gemma_root),
            sink_size=args.sink_size,
            seed=args.refiner_seed,
            block_size=args.refiner_block_size,
            kv_max_frames=args.refiner_kv_max_frames,
        ),
        offload_vae=args.offload_vae,
        offload_refiner=args.offload_refiner,
        offload_text_encoder=args.offload_text_encoder,
        logger=logger,
    )
    if not args.no_compile:
        pipeline.refiner.transformer = torch.compile(
            pipeline.refiner.transformer, mode="max-autotune-no-cudagraphs", dynamic=True
        )

    denoising_step_list = [int(t.strip()) for t in args.denoising_step_list.split(",") if t.strip()]
    if not denoising_step_list or denoising_step_list[-1] != 0:
        raise SystemExit("--denoising_step_list must be a comma-separated list ending with 0.")

    params = GenerationParams(
        num_frames=num_frames,
        fps=args.fps,
        cfg_scale=args.cfg_scale,
        flow_shift=args.flow_shift,
        seed=args.seed,
        negative_prompt=args.negative_prompt,
        sampling_algo="self_forcing",
        num_cached_blocks=args.num_cached_blocks,
        sink_token=not args.no_sink_token,
        num_frame_per_block=args.num_frame_per_block,
        denoising_step_list=denoising_step_list,
    )

    controls = ControlState()
    binding = LiveCameraBinding(
        num_frames=num_frames,
        intrinsics_vec4=intrinsics_vec4,
        target_size=(TARGET_HEIGHT, TARGET_WIDTH),
        vae_stride=config.vae.vae_stride,
        controls=controls,
        translation_speed=args.translation_speed,
        rotation_speed_deg=args.rotation_speed_deg,
    )
    broadcaster = FrameBroadcaster(fps=args.fps, jpeg_quality=args.jpeg_quality)
    httpd = serve_in_background(broadcaster, controls, args.host, args.port)
    logger.info(f"[interactive] preview at http://{args.host}:{args.port}/ (hold W/A/S/D, I/K, J/L)")

    # Publishing paces itself to real time, so it must not block the generation
    # thread — otherwise the pipeline would run at exactly 1x and never build the
    # buffer that absorbs a slow chunk.
    publish_lock = threading.Lock()

    def on_chunk(pixel_np: np.ndarray, frame_base: int, chunk_idx: int) -> None:
        def _work():
            with publish_lock:
                broadcaster.publish_chunk(pixel_np, frame_base, chunk_idx)

        threading.Thread(target=_work, daemon=True).start()

    def on_camera(chunk_idx: int, start_f: int, end_f: int, tensors) -> None:
        binding.bind_chunk(chunk_idx, start_f, end_f, tensors)
        broadcaster.state = f"generating chunk {chunk_idx}"

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.name}_interactive.mp4"

    logger.info("[interactive] warming up (first chunk includes torch.compile, ~3 min cold)")
    started = time.perf_counter()
    # generate_streaming still builds its resident camera tensors from a full
    # trajectory at startup. Identity everywhere is the right placeholder: the
    # hook overwrites each window before the chunk that reads it is sampled, so
    # no placeholder value ever reaches the model.
    placeholder_c2w = np.tile(np.eye(4, dtype=np.float64), (num_frames, 1, 1))
    try:
        result = pipeline.generate_streaming(
            cropped,
            prompt,
            placeholder_c2w,
            intrinsics_vec4,
            params,
            output_path=out_path,
            streaming_crf=args.streaming_crf,
            streaming_preset=args.streaming_preset,
            streaming_encoder=args.streaming_encoder,
            output_mode="mp4",
            decoded_chunk_callback=on_chunk,
            chunk_camera_hook=on_camera,
        )
    finally:
        broadcaster.close()
        httpd.shutdown()

    elapsed = time.perf_counter() - started
    realtime = result["n_pixel_frames"] / args.fps / elapsed if elapsed else 0.0
    logger.info(
        f"[interactive] done: {result['n_pixel_frames']} frames in {elapsed:.1f}s "
        f"({realtime:.2f}x realtime) -> {result['output_path']}"
    )
    if realtime < 1.0:
        logger.warning(
            f"[interactive] ran at {realtime:.2f}x realtime (<1x). In a live loop this means the session "
            "falls progressively behind and control latency grows. Use bf16 on H100+, or "
            "--refiner_kv_max_frames 2 for margin."
        )
    if args.save_poses is not None:
        np.save(args.save_poses, binding.poses_so_far())
        logger.info(f"[interactive] poses written to {args.save_poses} (replay with --camera)")


if __name__ == "__main__":
    main()
