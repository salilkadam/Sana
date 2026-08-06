"""Late-bound camera conditioning: turn held keys into per-chunk poses.

The offline CLIs roll the entire trajectory out before generation starts. That
is a convenience, not a requirement — the stage-1 sampler slices
``camera_conditions`` and ``chunk_plucker`` to ``[end_f - num_chunk_frames,
end_f)`` on every forward pass (see ``_inject_sliced_extras`` in
``diffusion/scheduler/self_forcing_flow_euler_sampler.py``), so a chunk only
ever reads its own window. This module fills that window in just before the
chunk is sampled, from whatever controls are held at that moment.

Two invariants matter and are easy to get wrong:

1. **Poses are relativised to session frame 0, not to the window.**
   ``prepare_camera`` computes ``inv(poses[0]) @ poses[i]``. Re-relativising per
   window would silently reset the world origin every chunk, so we always hand
   it a prefix starting at the session's first frame.
2. **A latent frame's plucker covers the eight *preceding* pixel frames.**
   ``_pack_camera_conditions`` builds latent frame ``t`` from pixel frames
   ``[t*8 - 7, t*8 + 1)``, so producing latent frames up to ``end_f`` requires
   pixel poses integrated through ``(end_f - 1) * 8``.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np
import torch

from inference_video_scripts.wm.camera_control import (
    CameraPoseIntegrator,
    VelocityState,
    controls_to_target_velocity,
)
from inference_video_scripts.wm.inference_sana_wm import prepare_camera

# Canonical control tokens accepted over the wire, and the key that produces
# each one. Mirrors the --action DSL: w/s move, a/d yaw, i/k pitch, j/l strafe.
KEY_TO_CONTROL = {
    "w": "forward",
    "s": "back",
    "a": "yaw_left",
    "d": "yaw_right",
    "i": "pitch_up",
    "k": "pitch_down",
    "j": "strafe_left",
    "l": "strafe_right",
}


@dataclass
class ControlState:
    """Thread-safe set of currently-held controls.

    Written by the HTTP thread on every input event, read by the generation
    thread once per chunk. Contention is trivial (a set copy), so a plain lock
    is the right tool.
    """

    _held: set[str] = field(default_factory=set)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def set_keys(self, keys) -> set[str]:
        """Replace the held set from raw key names; returns the canonical set."""
        controls = {KEY_TO_CONTROL[k] for k in (str(x).lower() for x in keys) if k in KEY_TO_CONTROL}
        with self._lock:
            self._held = controls
            return set(controls)

    def snapshot(self) -> set[str]:
        with self._lock:
            return set(self._held)


class LiveCameraBinding:
    """Integrate held controls into poses and write them into live tensors.

    Args:
        num_frames: Total pixel frames the session was allocated. Poses beyond
            this are never requested because the latent buffer is preallocated.
        intrinsics_vec4: ``(F, 4)`` intrinsics, constant for the session.
        target_size: ``(H, W)`` of the generated frames.
        vae_stride: The VAE's ``[t, h, w]`` stride triple.
        translation_speed / rotation_speed_deg: Per-frame motion magnitudes,
            matching the offline CLI defaults.
        dt: Integrator timestep for the ease-in/out inertia, in frames.
    """

    def __init__(
        self,
        *,
        num_frames: int,
        intrinsics_vec4: np.ndarray,
        target_size: tuple[int, int],
        vae_stride,
        controls: ControlState,
        translation_speed: float,
        rotation_speed_deg: float,
        dt: float = 1.0,
    ) -> None:
        self.num_frames = int(num_frames)
        self.intrinsics = np.asarray(intrinsics_vec4, dtype=np.float64)
        self.target_size = target_size
        self.vae_stride = vae_stride
        self.controls = controls
        self.translation_speed = float(translation_speed)
        self.rotation_speed_rad = float(np.radians(rotation_speed_deg))
        self.dt = float(dt)

        self._integrator = CameraPoseIntegrator()
        self._velocity = VelocityState()
        # Frame 0 is the conditioning image and is pinned to identity, matching
        # prepare_camera's own convention.
        self._poses = np.zeros((self.num_frames, 4, 4), dtype=np.float64)
        self._poses[0] = np.eye(4)
        self._filled = 1
        self.control_log: list[tuple[int, tuple[str, ...]]] = []

    # -- integration ------------------------------------------------------
    def _advance_to(self, pixel_end: int) -> None:
        """Integrate poses up to and including pixel frame ``pixel_end``."""
        target = min(pixel_end + 1, self.num_frames)
        if target <= self._filled:
            return
        held = self.controls.snapshot()
        self.control_log.append((self._filled, tuple(sorted(held))))
        target_v = controls_to_target_velocity(
            held,
            translation_speed=self.translation_speed,
            rotation_speed_rad=self.rotation_speed_rad,
        )
        for i in range(self._filled, target):
            self._velocity.step_toward(target_v, self.dt)
            self._poses[i] = self._integrator.step(self._velocity)
        self._filled = target

    # -- binding ----------------------------------------------------------
    def latent_window_to_pixel_end(self, end_f: int) -> int:
        """Last pixel frame needed to build latent frames up to ``end_f``."""
        return (int(end_f) - 1) * int(self.vae_stride[0])

    def bind_chunk(self, chunk_idx: int, start_f: int, end_f: int, tensors: dict[str, torch.Tensor]) -> None:
        """Hook body: fill this chunk's window from the current controls.

        Matches the signature ``SanaWMPipeline.generate_streaming`` expects for
        ``chunk_camera_hook``.
        """
        pixel_end = self.latent_window_to_pixel_end(end_f)
        self._advance_to(pixel_end)

        # A prefix ending exactly at pixel_end yields latent_frames == end_f, so
        # the slice below lines up without further bookkeeping. Passing a prefix
        # (not a window) keeps the relativisation anchored to session frame 0.
        prefix_len = min(pixel_end + 1, self._filled)
        camera = prepare_camera(
            self._poses[:prefix_len],
            self.intrinsics[:prefix_len],
            target_size=self.target_size,
            vae_stride=self.vae_stride,
        )

        raymap = camera["raymap"]
        plucker = camera["chunk_plucker"]
        available = raymap.shape[0]
        stop = min(int(end_f), available)
        if stop <= int(start_f):
            return  # nothing new to write; leave the preallocated values alone

        ray_dst = tensors["camera_conditions"]
        plk_dst = tensors["chunk_plucker"]
        # Broadcasts across the batch dim, which is 2 when CFG is active.
        ray_dst[:, start_f:stop] = raymap[start_f:stop].to(device=ray_dst.device, dtype=ray_dst.dtype)
        plk_dst[:, :, start_f:stop] = plucker[:, start_f:stop].to(device=plk_dst.device, dtype=plk_dst.dtype)

    # -- introspection ----------------------------------------------------
    def poses_so_far(self) -> np.ndarray:
        return self._poses[: self._filled].copy()
