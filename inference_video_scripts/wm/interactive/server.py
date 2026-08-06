"""Dependency-free control + preview server for interactive SANA-WM.

Deliberately built on ``http.server`` and ``cv2`` (both already available in the
SANA env) rather than a websocket stack: an MJPEG ``multipart/x-mixed-replace``
response renders in any browser's ``<img>`` with no client library, and it
survives Vast.ai's port mapping without extra plumbing. Controls arrive as small
JSON POSTs.

Frames are broadcast at whatever rate the pipeline decodes them — roughly one
24-frame chunk every 1.5 s of generated video. The player paces playback so the
preview does not sprint through each chunk and then freeze.
"""

from __future__ import annotations

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

try:
    import cv2
except ImportError as exc:  # pragma: no cover - opencv is a hard dep of sana
    raise SystemExit("interactive preview needs opencv-python (already a SANA dependency)") from exc

logger = logging.getLogger(__name__)

PAGE = """<!doctype html>
<title>SANA-WM interactive</title>
<style>
 body{background:#111;color:#ddd;font:14px/1.5 system-ui,sans-serif;margin:0;
      display:flex;flex-direction:column;align-items:center;gap:12px;padding:16px}
 img{max-width:100%;border-radius:8px;background:#000}
 kbd{background:#333;border-radius:4px;padding:2px 6px;font-family:ui-monospace,monospace}
 .row{display:flex;gap:16px;flex-wrap:wrap;justify-content:center}
 .on{color:#6f6}
 #status{font-family:ui-monospace,monospace;font-size:12px;color:#888}
</style>
<h3>SANA-WM &mdash; hold keys to steer</h3>
<img id="v" src="/stream">
<div class="row">
  <span><kbd>W</kbd><kbd>S</kbd> move</span>
  <span><kbd>A</kbd><kbd>D</kbd> yaw</span>
  <span><kbd>I</kbd><kbd>K</kbd> pitch</span>
  <span><kbd>J</kbd><kbd>L</kbd> strafe</span>
</div>
<div id="held" class="row"></div>
<div id="status">connecting&hellip;</div>
<script>
const KEYS = ["w","s","a","d","i","k","j","l"];
const held = new Set();
let dirty = false;
function render(){
  document.getElementById("held").innerHTML =
    KEYS.map(k => `<span class="${held.has(k)?"on":""}">${k.toUpperCase()}</span>`).join(" ");
}
addEventListener("keydown", e => {
  const k = e.key.toLowerCase();
  if (KEYS.includes(k) && !held.has(k)) { held.add(k); dirty = true; render(); }
});
addEventListener("keyup", e => {
  const k = e.key.toLowerCase();
  if (held.delete(k)) { dirty = true; render(); }
});
addEventListener("blur", () => { if (held.size) { held.clear(); dirty = true; render(); } });
// Push on change, plus a slow heartbeat so a dropped POST cannot leave the
// server holding keys the user has already released.
async function push(){
  try {
    const r = await fetch("/control", {method:"POST",
      headers:{"content-type":"application/json"},
      body: JSON.stringify({keys:[...held]})});
    const j = await r.json();
    document.getElementById("status").textContent =
      `frames ${j.frames} | chunks ${j.chunks} | ${j.state}`;
  } catch(e) { document.getElementById("status").textContent = "disconnected"; }
}
setInterval(() => { if (dirty) { dirty = false; push(); } }, 50);
setInterval(push, 1000);
render();
</script>
"""


class FrameBroadcaster:
    """Latest-frame-wins fan-out to any number of MJPEG clients."""

    def __init__(self, fps: int = 16, jpeg_quality: int = 85) -> None:
        self.fps = int(fps)
        self.jpeg_quality = int(jpeg_quality)
        self._cv = threading.Condition()
        self._frame: bytes | None = None
        self._seq = 0
        self._closed = False
        self.frames_published = 0
        self.chunks_published = 0
        self.state = "starting"

    def publish_chunk(self, pixel_np: np.ndarray, frame_base: int, chunk_idx: int) -> None:
        """Encode and release a decoded chunk, paced to real time.

        Pacing happens here rather than in the browser so that a client that
        connects mid-session still sees a smooth stream rather than a burst.
        Because generation runs at roughly 1x realtime, sleeping between frames
        costs nothing that was not already going to be spent waiting.
        """
        self.chunks_published = int(chunk_idx) + 1
        interval = 1.0 / max(self.fps, 1)
        for i in range(pixel_np.shape[0]):
            if self._closed:
                return
            ok, buf = cv2.imencode(
                ".jpg",
                cv2.cvtColor(pixel_np[i], cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
            )
            if not ok:
                continue
            with self._cv:
                self._frame = buf.tobytes()
                self._seq += 1
                self.frames_published = int(frame_base) + i + 1
                self._cv.notify_all()
            # Sleep on the condition so close() interrupts pacing promptly.
            with self._cv:
                self._cv.wait(timeout=interval)

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self.state = "finished"
            self._cv.notify_all()

    def wait_for(self, last_seq: int, timeout: float = 5.0):
        with self._cv:
            if self._seq == last_seq and not self._closed:
                self._cv.wait(timeout=timeout)
            return self._frame, self._seq, self._closed


def make_handler(broadcaster: FrameBroadcaster, controls):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # quieten per-request logging
            logger.debug("[preview] " + fmt, *args)

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802 - stdlib naming
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/stream":
                self._stream()
            else:
                self._send(404, b"not found", "text/plain")

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seq = -1
            try:
                while True:
                    frame, seq, closed = broadcaster.wait_for(seq)
                    if frame is None:
                        if closed:
                            return
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode())
                    self.wfile.write(frame)
                    self.wfile.write(b"\r\n")
                    if closed:
                        return
            except (BrokenPipeError, ConnectionResetError):
                return  # client navigated away

        def do_POST(self):  # noqa: N802 - stdlib naming
            if self.path != "/control":
                self._send(404, b"not found", "text/plain")
                return
            length = int(self.headers.get("Content-Length") or 0)
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
                held = controls.set_keys(payload.get("keys", []))
            except (ValueError, TypeError):
                self._send(400, b'{"error":"bad json"}', "application/json")
                return
            body = json.dumps(
                {
                    "held": sorted(held),
                    "frames": broadcaster.frames_published,
                    "chunks": broadcaster.chunks_published,
                    "state": broadcaster.state,
                }
            ).encode()
            self._send(200, body, "application/json")

    return Handler


def serve_in_background(broadcaster: FrameBroadcaster, controls, host: str, port: int):
    """Start the preview server on a daemon thread; returns the server."""
    httpd = ThreadingHTTPServer((host, port), make_handler(broadcaster, controls))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, name="sana-wm-preview", daemon=True).start()
    return httpd
