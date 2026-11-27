"""미션 실행 중 실시간 카메라 창 (표시만 함. 로봇 동작에는 영향 없음).

    view = LiveView(cam, "mission 1")
    view.start()
    view.update(scene, marks={id(cube): "탑 구역"}, target=cube, status="2층: green 찾는 중")
    view.stop()

- 카메라 화면은 따로 도는 스레드가 계속 갱신한다 (로봇이 움직이는 동안에도).
- 블록 표시는 미션이 마지막으로 본 장면(update)이다.
- 이 창의 키 입력은 무시한다. 정지는 터미널의 q.
"""

from __future__ import annotations

import threading
import time

import cv2

_COLOR_BGR = {"red": (0, 0, 255), "green": (0, 200, 0), "blue": (255, 80, 0), "wood": (0, 160, 220),
              "unknown": (200, 200, 200)}


class LiveView:
    def __init__(self, cam, title: str = "mission"):
        self.cam, self.title = cam, title
        self._lock = threading.Lock()
        self._scene, self._marks, self._target, self._status = None, {}, None, ""
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)

    def update(self, scene=None, marks: dict | None = None, target=None, status: str | None = None):
        """scene: 위치(pose)가 채워진 Scene. marks: {id(cube): 집지 않는 이유}. target: 집으러 가는 cube."""
        with self._lock:
            if scene is not None:
                self._scene, self._marks, self._target = scene, dict(marks or {}), target
            if status is not None:
                self._status = status

    def _loop(self):
        cv2.namedWindow(self.title, cv2.WINDOW_AUTOSIZE)
        while self._running:
            frame = self.cam.get_frame()
            if frame is None:
                cv2.waitKey(30)
                continue
            with self._lock:
                scene, marks, target, status = self._scene, self._marks, self._target, self._status
            view = frame
            if scene is not None:
                for c in scene.cubes:
                    self._draw_cube(view, c, marks.get(id(c)), c is target)
            if status:
                (w, h), base = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
                cv2.rectangle(view, (8, 30 - h - 8), (22 + w, 30 + base + 4), (40, 40, 40), -1)
                cv2.putText(view, status, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow(self.title, view)
            cv2.waitKey(30)
            time.sleep(0.01)
        cv2.destroyWindow(self.title)

    @staticmethod
    def _draw_cube(view, c, reason, is_target):
        col = _COLOR_BGR.get(c.color.value, (255, 255, 255))
        u, v = int(c.center_px[0]), int(c.center_px[1])
        if c.corners_px:
            pts = [(int(a), int(b)) for a, b in c.corners_px]
            for j in range(4):
                cv2.line(view, pts[j], pts[(j + 1) % 4], col, 5 if is_target else 2)
        cv2.drawMarker(view, (u, v), col, cv2.MARKER_CROSS, 14, 2)
        lines = [c.color.value]
        if c.pose is not None:
            p = c.pose
            lines.append(f"({p.x_mm:.0f},{p.y_mm:.0f}) {p.bearing_deg:.0f}deg r{p.r_mm:.0f}")
        if is_target:
            lines.append("TARGET")
        elif reason:
            lines.append(f"skip: {reason}")
        for i, text in enumerate(lines):
            org = (u + 12, v - 30 + 18 * i)
            (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(view, (org[0] - 2, org[1] - h - 3), (org[0] + w + 2, org[1] + base), (40, 40, 40), -1)
            cv2.putText(view, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        col if i == 0 else (255, 255, 255), 1, cv2.LINE_AA)
