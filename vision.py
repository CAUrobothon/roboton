"""
카메라 사진에서 블록을 자동으로 찾아 규정 좌표(mm)로 바꾼다.

    픽셀 (u, v)  ──H──▶  규정 좌표 (x, y) mm   (+x 오른쪽, +y 기둥 쪽, 원점 = 회전축 중심)

단독 실행 (인식 결과 미리보기):
    python vision.py                       # 카메라 1번, 임시 H
    python vision.py --camera 0
    python vision.py --write blocks.json   # 인식 결과를 blocks.json 으로 계속 저장 (mission_b.py가 읽음)
    창에서 q = 종료, s = 현재 화면 저장

다른 코드에서:
    from vision import detect_blocks, load_h
    blocks = detect_blocks(frame, H)       # [{"color": "B", "x": .., "y": .., "yaw": .., "u": .., "v": ..}, ...]

⚠️ 색 기준값(COLOR_RULES)은 조명에 따라 달라진다. 대회 당일 실제 블록으로 다시 맞출 것.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np

H_FILE = Path(__file__).resolve().parent / "calibration" / "homography_temp_2026-11-25.json"

# ── 색 기준 (HSV, OpenCV: H 0~179, S/V 0~255) ── 조명에 맞게 조정 ───────────────────────
MIN_AREA_PX = 900        # 이보다 작은 덩어리는 무시 (블록 윗면 ≈ 95×95px = 9000px)
MAX_AREA_PX = 30000      # 이보다 크면 블록이 아님
BLOB_SAT_MIN = 45        # 흰 판/종이(채도 낮음)와 구분하는 최소 채도
COLOR_RULES = [          # (이름, 색상 범위들, 최소 평균 채도)
    ("R", [(0, 10), (165, 180)], 110),
    ("G", [(35, 90)], 80),
    ("B", [(95, 135)], 80),
    ("wood", [(8, 35)], 0),   # 나무: 주황~노란 색상인데 채도가 낮음
]


def load_h(path: Path = H_FILE):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return np.array(data["H"], dtype=float), tuple(data["image_size"])


def px_to_mm(H, pts):
    pts = np.asarray(pts, dtype=float).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def classify(hsv_pixels: np.ndarray) -> str | None:
    """덩어리 안 픽셀들의 색상(H) 중앙값과 평균 채도(S)로 색을 정한다."""
    hue = float(np.median(hsv_pixels[:, 0]))
    sat = float(np.mean(hsv_pixels[:, 1]))
    for name, ranges, sat_min in COLOR_RULES:
        if name == "wood":
            if any(lo <= hue <= hi for lo, hi in ranges) and sat < 110:
                return name
            continue
        if sat >= sat_min and any(lo <= hue <= hi for lo, hi in ranges):
            return name
    return None


def detect_blocks(frame: np.ndarray, H: np.ndarray) -> list[dict]:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, BLOB_SAT_MIN, 40), (179, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    blocks = []
    for c in contours:
        area = cv2.contourArea(c)
        if not MIN_AREA_PX <= area <= MAX_AREA_PX:
            continue
        rect = cv2.minAreaRect(c)
        (w, h) = rect[1]
        if min(w, h) <= 0 or max(w, h) / min(w, h) > 1.6:  # 정사각형에 가까운 것만
            continue
        inside = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(inside, [c], 0, 255, -1)
        color = classify(hsv[inside > 0])
        if color is None:
            continue
        box = cv2.boxPoints(rect)
        p = px_to_mm(H, box)
        cx, cy = p.mean(axis=0)
        yaw = math.degrees(math.atan2(p[1][1] - p[0][1], p[1][0] - p[0][0]))
        yaw = (yaw + 45.0) % 90.0 - 45.0
        blocks.append({"color": color, "x": round(float(cx), 1), "y": round(float(cy), 1),
                       "yaw": round(yaw, 1), "u": round(float(rect[0][0]), 1), "v": round(float(rect[0][1]), 1),
                       "box": box.astype(int).tolist()})
    return blocks


DRAW = {"R": (0, 0, 255), "G": (0, 200, 0), "B": (255, 80, 0), "wood": (0, 160, 220)}


def draw(view: np.ndarray, blocks: list[dict]):
    for b in blocks:
        col = DRAW.get(b["color"], (255, 255, 255))
        cv2.drawContours(view, [np.array(b["box"])], 0, col, 2)
        u, v = int(b["u"]), int(b["v"])
        cv2.drawMarker(view, (u, v), col, cv2.MARKER_CROSS, 14, 2)
        cv2.putText(view, f"{b['color']} ({b['x']:.0f},{b['y']:.0f}) {b['yaw']:.0f}deg",
                    (u - 70, v - 55), 0, 0.55, col, 2)


def write_json_atomic(path: Path, blocks: list[dict]):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps([{k: b[k] for k in ("color", "x", "y", "yaw")} for b in blocks],
                              ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=1)
    parser.add_argument("--homography", type=Path, default=H_FILE)
    parser.add_argument("--write", type=Path, help="인식 결과를 이 JSON 파일로 계속 저장")
    args = parser.parse_args()

    from camera_capture import Camera
    H, (W, Hh) = load_h(args.homography)
    cam = Camera(args.camera, W, Hh)
    try:
        while True:
            frame = cam.get_frame()
            if frame is None:
                cv2.waitKey(30)
                continue
            if frame.shape[1::-1] != (W, Hh):
                raise SystemExit(f"카메라 해상도 {frame.shape[1::-1]} ≠ H 해상도 {(W, Hh)}")
            blocks = detect_blocks(frame, H)
            view = frame.copy()
            draw(view, blocks)
            cv2.putText(view, f"{len(blocks)} blocks | q quit | s save", (15, 30), 0, 0.7, (255, 255, 0), 2)
            cv2.imshow("vision", view)
            if args.write:
                write_json_atomic(args.write, blocks)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                out = Path("captures") / "vision_snapshot.png"
                out.parent.mkdir(exist_ok=True)
                cv2.imencode(".png", view)[1].tofile(str(out))
                print("저장:", out, blocks)
    finally:
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
