"""
카메라 실시간 영상 + C 키 캡처 웹서버

실행:
    pip install -r requirements.txt
    python camera_capture.py            # 기본 카메라(0번)
    python camera_capture.py --camera 1 # 다른 카메라

브라우저에서 http://localhost:8000 접속 후 C 키를 누르면 captures/ 폴더에 저장됩니다.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
from flask import Flask, Response, jsonify

BASE_DIR = Path(__file__).resolve().parent
CAPTURE_DIR = BASE_DIR / "captures"


class Camera:
    """백그라운드 스레드에서 계속 프레임을 읽어 최신 프레임을 보관한다."""

    def __init__(self, index: int, width: int, height: int):
        # Windows에서는 CAP_DSHOW가 열리는 속도가 빠르다
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            raise RuntimeError(f"카메라 {index}번을 열 수 없습니다. --camera 번호를 바꿔보세요.")
        # MJPG로 받아야 C270 같은 USB 웹캠이 720p에서 30fps가 나온다 (기본 YUY2는 10fps 이하)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        print(f"카메라 {index}번 열림: {w}x{h} @ {fps:.0f}fps")

        self.frame = None
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = frame
            else:
                time.sleep(0.01)

    def get_frame(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def release(self):
        self.running = False
        self.cap.release()


app = Flask(__name__)
camera: Camera | None = None

INDEX_HTML = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>로보톤 카메라</title>
<style>
  body { font-family: sans-serif; background: #111; color: #eee; text-align: center; margin: 0; padding: 20px; }
  img { max-width: 95vw; border: 2px solid #444; border-radius: 6px; }
  #status { margin-top: 12px; min-height: 1.5em; }
  .flash { animation: flash 0.3s; }
  @keyframes flash { from { filter: brightness(3); } to { filter: brightness(1); } }
  kbd { background: #333; padding: 2px 8px; border-radius: 4px; border: 1px solid #555; }
</style>
</head>
<body>
  <h2>로보톤 카메라</h2>
  <img id="video" src="/video" alt="camera stream">
  <p><kbd>C</kbd> 캡처</p>
  <div id="status"></div>
<script>
const statusEl = document.getElementById("status");
const video = document.getElementById("video");
let busy = false;

async function capture() {
  if (busy) return;
  busy = true;
  try {
    const res = await fetch("/capture", { method: "POST" });
    const data = await res.json();
    if (data.ok) {
      statusEl.textContent = "저장됨: " + data.file;
      video.classList.remove("flash"); void video.offsetWidth; video.classList.add("flash");
    } else {
      statusEl.textContent = "실패: " + data.error;
    }
  } catch (e) {
    statusEl.textContent = "서버 연결 실패";
  } finally {
    busy = false;
  }
}

document.addEventListener("keydown", (e) => {
  if (e.repeat) return;               // 꾹 누르고 있을 때 연속 저장 방지
  // e.code는 물리 키 기준이라 한/영 상태와 관계없이 동작 (한글 모드에선 e.key가 "ㅊ"이 됨)
  if (e.code === "KeyC") capture();
});
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return INDEX_HTML


def mjpeg_stream():
    while True:
        frame = camera.get_frame()
        if frame is None:
            time.sleep(0.05)
            continue
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
        time.sleep(1 / 30)


@app.route("/video")
def video():
    return Response(mjpeg_stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/capture", methods=["POST"])
def capture():
    frame = camera.get_frame()
    if frame is None:
        return jsonify(ok=False, error="아직 프레임이 없습니다")
    CAPTURE_DIR.mkdir(exist_ok=True)
    name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")[:-3] + ".png"
    path = CAPTURE_DIR / name
    # 한글 경로에서도 저장되도록 imencode 후 직접 기록 (cv2.imwrite는 한글 경로 실패)
    ok, buf = cv2.imencode(".png", frame)
    if not ok:
        return jsonify(ok=False, error="인코딩 실패")
    path.write_bytes(buf.tobytes())
    print(f"[캡처] {path}")
    return jsonify(ok=True, file=name)


def main():
    global camera
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0, help="카메라 번호 (기본 0)")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    camera = Camera(args.camera, args.width, args.height)
    print(f"브라우저에서 http://localhost:{args.port} 접속 → C 키로 캡처")
    try:
        app.run(host="127.0.0.1", port=args.port, threaded=True)
    finally:
        camera.release()


if __name__ == "__main__":
    main()
