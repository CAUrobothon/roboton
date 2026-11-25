"""
카메라 화면 클릭으로 블록 잡기 테스트 (비전 코드 없이 H 변환 + IK + 잡기 동작을 한 번에 확인).

실행 (집에서, 판 없이 책상 위):
    python click_grab.py --base-z 0
    python click_grab.py --base-z 0 --speed 15 --camera 1

화면 조작 (카메라 창을 클릭해서 활성화한 뒤):
    마우스 올리기  : 그 지점의 규정 좌표(mm) 표시 → H가 맞는지 확인
    왼쪽 클릭      : 블록 선택 (클릭한 곳 주변에서 블록 윤곽을 찾아 중심·회전각 계산)
    g             : 선택한 블록 잡기 (위로 가며 그리퍼 열기 → 수직 하강 → 닫기 → 들어 올리기)
    p             : (블록을 든 채) 클릭한 곳에 놓기
    o             : 그리퍼 열기
    h             : 시작 자세로
    q             : 시작 자세로 돌아가고 종료 (토크는 켜진 채 유지)

⚠️ H는 카메라를 찍었을 때 위치에서만 맞다. 카메라를 움직이면 좌표쌍을 다시 구해야 한다.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

import ik
import mission_b as mb
from camera_capture import Camera
from go_zero import CAL_FILE, Arm, StuckError, to_deg
from read_calibration import find_port

H_FILE = Path(__file__).resolve().parent / "calibration" / "homography_temp_2026-11-25.json"
WINDOW = "click_grab"
SAT_MIN = 70        # 색 블록 찾기: 채도가 이보다 높은 곳 (흰 종이·책상과 구분)
ROI = 70            # 클릭 지점 주변 ±ROI 픽셀에서 찾기


def load_h(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    return np.array(data["H"], dtype=float), tuple(data["image_size"])


def px_to_mm(H, pts):
    pts = np.asarray(pts, dtype=float).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def find_block(frame, H, u, v):
    """클릭 주변에서 색 블록 윤곽을 찾아 (중심 mm, yaw, 꼭짓점 px)를 돌려준다. 못 찾으면 클릭 점, yaw 0."""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = max(0, u - ROI), max(0, v - ROI), min(w, u + ROI), min(h, v + ROI)
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, SAT_MIN, 40), (180, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in contours:
        c = c + np.array([x0, y0])
        if cv2.contourArea(c) > 800 and cv2.pointPolygonTest(c, (float(u), float(v)), False) >= 0:
            best = c
            break
    if best is None:
        center = px_to_mm(H, [(u, v)])[0]
        return center, 0.0, None, "윤곽 못 찾음 → 클릭 지점, yaw 0 사용"
    box = cv2.boxPoints(cv2.minAreaRect(best))
    p = px_to_mm(H, box)
    center = p.mean(axis=0)
    yaw = math.degrees(math.atan2(p[1][1] - p[0][1], p[1][0] - p[0][0]))
    yaw = (yaw + 45.0) % 90.0 - 45.0
    return center, yaw, box.astype(int), "블록 윤곽으로 계산"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=1)
    parser.add_argument("--homography", type=Path, default=H_FILE)
    parser.add_argument("--base-z", type=float, default=0.0, help="책상 위 연습 0, 대회장 -17.5")
    parser.add_argument("--speed", type=float, default=10.0, help="관절 최대 속도 (도/초, 기본 10)")
    parser.add_argument("--port")
    args = parser.parse_args()
    if not 0 < args.speed <= 40:
        raise SystemExit("--speed 는 0보다 크고 40 이하로 지정하세요.")

    ik.BASE_BOTTOM_Z = args.base_z
    H, (W, Hh) = load_h(args.homography)
    cam = Camera(args.camera, W, Hh)
    limits = ik.Limits.from_calibration()
    cal = json.loads(CAL_FILE.read_text(encoding="utf-8"))
    arm = Arm(args.port or find_port(), cal, args.speed)

    state = {"mouse": None, "sel": None, "target": None}

    def on_mouse(event, x, y, flags, param):
        state["mouse"] = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            state["sel"] = (x, y)
            state["target"] = None

    try:
        arm.check_status()
        start = {n: arm.present(n) for n in ik.JOINTS}
        arm.hold_all()
        m = mb.Mover(arm, limits, args.speed, check=None)
        m.q = {n: to_deg(arm.present(n), cal[n]) for n in ik.JOINTS}
        holding = False
        print(f"준비 완료. 베이스 바닥 z={args.base_z}, 속도 {args.speed}°/s. 카메라 창을 클릭해서 조작하세요.")

        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, on_mouse)
        while True:
            frame = cam.get_frame()
            if frame is None:
                cv2.waitKey(30)
                continue
            if frame.shape[1::-1] != (W, Hh):
                raise SystemExit(f"카메라 해상도 {frame.shape[1::-1]} ≠ H 해상도 {(W, Hh)}")
            view = frame.copy()

            if state["sel"] is not None and state["target"] is None:
                c, yaw, box, how = find_block(frame, H, *state["sel"])
                state["target"] = (float(c[0]), float(c[1]), yaw, box, how)
                print(f"선택: 블록 중심 x={c[0]:.1f}, y={c[1]:.1f}, yaw={yaw:.1f}  ({how})")
            if state["target"] is not None:
                tx, ty, tyaw, box, _ = state["target"]
                if box is not None:
                    cv2.drawContours(view, [box], 0, (0, 255, 255), 2)
                su, sv = state["sel"]
                cv2.drawMarker(view, (su, sv), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
                cv2.putText(view, f"target x={tx:.1f} y={ty:.1f} yaw={tyaw:.0f}", (15, 60), 0, 0.7, (0, 255, 255), 2)
            if state["mouse"] is not None:
                mx, my = px_to_mm(H, [state["mouse"]])[0]
                cv2.putText(view, f"mouse x={mx:.1f} y={my:.1f} mm", (15, 30), 0, 0.7, (0, 255, 0), 2)
            cv2.putText(view, f"g grab | p place | o open | h home | q quit   {'HOLDING' if holding else ''}",
                        (15, Hh - 15), 0, 0.6, (255, 255, 0), 2)
            cv2.imshow(WINDOW, view)

            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                break
            try:
                if key == ord("g") and state["target"] and not holding:
                    tx, ty, tyaw = state["target"][:3]
                    tz = m.travel_z(tx, ty, tyaw)
                    print(f"잡기: ({tx:.1f}, {ty:.1f}) yaw {tyaw:.0f} — 위 {tz:.0f}mm → z={mb.GRASP_Z}")
                    m.pose(tx, ty, tz, tyaw, gripper=mb.GRIPPER_OPEN)
                    m.vertical(tx, ty, tz, mb.GRASP_Z, tyaw)
                    m.gripper(mb.GRIPPER_CLOSE)
                    ok = m.holding()
                    print(f"  그리퍼 {arm.gripper_value():.1f} → {'✅ 잡음' if ok else '❌ 놓침'}")
                    m.vertical(tx, ty, mb.GRASP_Z, tz, tyaw)
                    holding = ok
                    if not ok:
                        m.gripper(mb.GRIPPER_OPEN)
                elif key == ord("p") and state["target"] and holding:
                    tx, ty, tyaw = state["target"][:3]
                    tz = m.travel_z(tx, ty, tyaw)
                    print(f"놓기: ({tx:.1f}, {ty:.1f})")
                    m.pose(tx, ty, tz, tyaw)
                    m.vertical(tx, ty, tz, mb.GRASP_Z + 3, tyaw)
                    m.gripper(mb.GRIPPER_OPEN)
                    m.vertical(tx, ty, mb.GRASP_Z + 3, tz, tyaw)
                    holding = False
                elif key == ord("o"):
                    m.gripper(mb.GRIPPER_OPEN)
                    holding = False
                elif key == ord("h"):
                    arm.move_together(start)
                    m.q = {n: to_deg(arm.present(n), cal[n]) for n in ik.JOINTS}
            except ik.Unreachable as e:
                print(f"  ✗ {e}")

        print("시작 자세로 돌아가는 중...")
        arm.move_together(start)
        print("끝. 토크는 켜져 있습니다. 끄려면 팔을 받치고: python go_zero.py --release")

    except (KeyboardInterrupt, StuckError, IOError) as e:
        arm.hold_here()
        print(f"\n정지 ({'Ctrl+C' if isinstance(e, KeyboardInterrupt) else e}). "
              "⚠️ 팔을 받친 상태에서 토크 끄기: python go_zero.py --release")
    finally:
        arm.close()
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
