"""
캘리브레이션용 좌표쌍 만들기: 로봇이 블록을 정해진 자리에 놓고 → 팔을 접고 → 카메라가 블록 픽셀을 찾는다.
픽셀은 비전 팀원 검출기(Vision-Kinematics-Bridge 의 CubevisionSource, 배치 16)의 center_px 를 쓴다.

    로봇에 넣은 좌표 (x, y)  ↔  카메라가 본 블록 윗면 중심 (u, v)

놓을 때도 집을 때와 같은 계산(ik_grasp, 잡기 보정 포함)을 쓰므로, 이 좌표쌍으로 만든 H는
"카메라가 본 블록 → 로봇이 이 좌표로 가면 잡힌다"를 그대로 알려 준다.

실행 (roboton 폴더에서):
    python -m mission.make_pairs --base-z 0      # 집 책상 (책상 = z 0)
    python -m mission.make_pairs                 # 대회장 (판 윗면 = z 0, 베이스 바닥 -17.5)
    python -m mission.make_pairs --base-z 0 --camera 0 --speed 10

준비:
    - 카메라를 실제로 쓸 자리에 고정 (끝날 때까지 움직이지 않기)
    - 시작할 때 팔은 접은 자세로 → 사진 찍을 때 이 자세로 돌아와 블록을 가리지 않는다
    - 색 블록(빨강·초록·파랑) 하나만 준비. 블록 구역의 다른 블록은 치우기
    - 진행 중 q = 정지 (그때까지 찍은 점은 저장)

결과: mission/calibration_for_mission/pairs_YYYYMMDD_HHMM.json → calibration.py 가 자동으로 사용
      captures/pairs_YYYYMMDD_HHMM.png (찍힌 점 확인용 사진)
"""

from __future__ import annotations

import argparse
import datetime
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mission  # noqa: E402,F401
import ik  # noqa: E402
import mission_b as mb  # noqa: E402  (검증된 집기·놓기 동작 Mover)
from mission.calibration import PAIRS_DIR, report  # noqa: E402

# 블록을 놓을 자리 (규정 좌표, 블록 중심). 블록 구역(x<0, 반경 90~250)을 고르게 덮도록.
# 바깥 자리는 반경 ≈215mm까지만: 대회장(베이스가 판보다 17.5 낮음)에서 그보다 멀면 블록을 들고 지나갈
# 높이가 15mm 아래로 떨어진다. check=True 인 점은 H 계산에 안 쓰고 오차 확인에만 쓴다
POINTS = [
    (-40, 120, False), (-40, 170, False), (-40, 210, False),
    (-100, 100, False), (-95, 195, False),
    (-160, 60, False), (-155, 115, False), (-145, 155, False),
    (-210, 40, False), (-195, 90, False),
    (-100, 150, True),
]
YAW = 0.0
IMAGE_SIZE = (1280, 720)
FRAMES = 6           # 픽셀 = 사진 여러 장의 중앙값


class Stop(Exception):
    pass


def make_detector(cam):
    """비전 팀원 검출기(Bridge의 CubevisionSource, 배치 16)를 우리 카메라에 연결.
    좌표쌍은 대회 때 블록 위치를 알려 줄 검출기와 같은 것으로 찍어야 그 검출기의 버릇까지 H에 맞춰진다.
    프레임은 camera_capture.Camera(항상 최신 프레임 보관)에서 0.1초 기다린 뒤 가져온다."""
    from vision_interface import CubevisionSource
    last = {}

    def grab():
        time.sleep(0.1)  # 호출 뒤에 들어온 새 프레임
        frame = None
        for _ in range(50):
            frame = cam.get_frame()
            if frame is not None:
                break
            time.sleep(0.05)
        if frame is None:
            raise RuntimeError("카메라 프레임을 받지 못했습니다")
        last["frame"] = frame
        return frame
    return CubevisionSource(grab), last


def find_block_px(detector, tries=3):
    """색 블록(빨강·초록·파랑)이 딱 하나 보일 때 그 윗면 중심 픽셀(center_px)의 중앙값. 못 찾으면 (None, 이유)."""
    source, last = detector
    us, vs, shot, why = [], [], None, "블록이 안 보임"
    for _ in range(tries * FRAMES):
        scene = source.get_scene()
        found = [c for c in scene.cubes if c.color.value in ("red", "green", "blue")]
        if len(found) > 1:
            why = f"색 블록이 {len(found)}개 보임 (하나만 두세요)"
            continue
        if len(found) == 1:
            if "partial" in found[0].flags:
                why = "블록이 일부 가려짐 (팔이 가리는지 확인)"
                continue
            us.append(found[0].center_px[0])
            vs.append(found[0].center_px[1])
            shot = last["frame"]
            if len(us) >= FRAMES:
                break
    if len(us) < 3:
        return None, why
    return (statistics.median(us), statistics.median(vs), shot), ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-z", type=float, default=-17.5, help="판 윗면(z=0) 기준 베이스 바닥 높이. 집 책상 0")
    ap.add_argument("--camera", type=int, default=1)
    ap.add_argument("--speed", type=float, default=15.0, help="관절 최대 속도 (도/초, 기본 15)")
    ap.add_argument("--port")
    args = ap.parse_args()
    if not 0 < args.speed <= 30:
        sys.exit("--speed 는 0보다 크고 30 이하로 지정하세요.")

    ik.BASE_BOTTOM_Z = args.base_z
    limits = ik.Limits.from_calibration()

    # 출발 전에 모든 자리가 계산되는지 확인
    m0 = mb.Mover(None, limits, args.speed, None)
    points = []
    for x, y, check in POINTS:
        try:
            m0.check_reachable(x, y, YAW, (m0.travel_z(x, y, YAW), mb.GRASP_Z))
            points.append((float(x), float(y), check))
        except ik.Unreachable as e:
            print(f"  ({x}, {y}) 건너뜀: {e}")
    if sum(not c for _, _, c in points) < 4:
        sys.exit("H 계산용 자리가 4곳보다 적습니다.")

    import cv2
    from camera_capture import Camera
    from go_zero import CAL_FILE, Arm, StuckError, to_deg
    from read_calibration import find_port

    cam = Camera(args.camera, *IMAGE_SIZE)
    detector = make_detector(cam)
    cal = json.loads(CAL_FILE.read_text(encoding="utf-8"))
    arm = Arm(args.port or find_port(), cal, args.speed)
    _, pressed_q = mb.make_keys()

    def check():
        if pressed_q():
            raise Stop("q 키")

    m = mb.Mover(arm, limits, args.speed, check)
    pairs: list[dict] = []
    shot = None
    try:
        arm.check_status()
        park = {n: arm.present(n) for n in ik.JOINTS}   # 시작 자세 = 사진 찍을 때 접어 둘 자세
        arm.hold_all()
        m.q = {n: to_deg(arm.present(n), cal[n]) for n in ik.JOINTS}
        print(f"\n자리 {len(points)}곳, 베이스 바닥 z={args.base_z}, 속도 {args.speed}°/s, 관절 보정 {ik.JOINT_OFFSET_DEG}")
        print("진행 중 q = 정지\n")

        def fold():
            arm.move_together(park, check)
            m.q = {n: to_deg(arm.present(n), cal[n]) for n in ik.JOINTS}

        def grab(x, y, ask):
            """(x, y)의 블록 잡기. ask 이거나 놓치면 사람이 블록을 집게 아래에 놓아 준다."""
            tz = m.travel_z(x, y, YAW)
            for attempt in range(4):
                m.pose(x, y, tz, YAW, gripper=mb.GRIPPER_OPEN)
                if ask or attempt > 0:
                    input(f"  → 벌어진 집게 바로 아래 바닥에 블록을 놓아 주세요. 손을 뺀 뒤 Enter...")
                m.vertical(x, y, tz, mb.GRASP_Z, YAW)
                m.gripper(mb.GRIPPER_CLOSE)
                ok = m.holding()
                if not ok:
                    m.gripper(mb.GRIPPER_OPEN)
                m.vertical(x, y, mb.GRASP_Z, tz, YAW)
                if ok:
                    return
                print("  ❌ 놓침")
            raise Stop("블록을 계속 놓침")

        def place(x, y):
            tz = m.travel_z(x, y, YAW)
            m.pose(x, y, tz, YAW)
            m.vertical(x, y, tz, mb.GRASP_Z, YAW)   # 블록 바닥이 판에 닿는 높이에서
            m.gripper(mb.GRIPPER_OPEN)
            m.vertical(x, y, mb.GRASP_Z, tz, YAW)

        grab(points[0][0], points[0][1], ask=True)
        for i, (x, y, is_check) in enumerate(points):
            tag = f"P{i + 1}" + (" (확인용)" if is_check else "")
            print(f"[{i + 1}/{len(points)}] {tag} ({x:.0f}, {y:.0f})에 놓기")
            place(x, y)
            fold()
            while True:
                got, why = find_block_px(detector)
                if got:
                    break
                if input(f"  ⚠️ {why}. Enter = 다시 보기 / s = 이 점 건너뛰기: ").strip().lower() == "s":
                    break
            if got:
                u, v, shot = got
                pairs.append({"id": f"P{i + 1}", "pixel": [round(u, 2), round(v, 2)],
                              "robot_mm": [x, y], **({"check": True} if is_check else {})})
                print(f"  픽셀 ({u:.1f}, {v:.1f})")
            if i + 1 < len(points):
                grab(x, y, ask=False)   # 같은 자리에서 다시 잡아 다음 자리로
        print("\n끝. 블록은 마지막 자리에 두고 팔을 접습니다.")
    except (Stop, KeyboardInterrupt, StuckError, IOError) as e:
        print(f"\n정지 ({'Ctrl+C' if isinstance(e, KeyboardInterrupt) else e}). 지금까지 찍은 점을 저장합니다.")
        arm.hold_here()
    finally:
        arm.close()
        cam.release()
    print("⚠️ 토크는 켜진 채입니다. 끄려면 팔을 받치고: python go_zero.py --release\n")

    if not pairs:
        sys.exit("찍은 점이 없어 저장하지 않았습니다.")
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    PAIRS_DIR.mkdir(parents=True, exist_ok=True)
    out = PAIRS_DIR / f"pairs_{stamp}.json"
    out.write_text(json.dumps({
        "image_size": list(IMAGE_SIZE),
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "how": "로봇이 robot_mm 에 블록을 놓고(ik_grasp) 비전 검출기가 윗면 중심(center_px)을 찾음",
        "detector": "cubevision:cv.hsv_ranges:batch16 (Vision-Kinematics-Bridge)",
        "base_z": args.base_z,
        "joint_offset_deg": ik.JOINT_OFFSET_DEG,
        "pairs": pairs,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장: {out}")

    if shot is not None:
        view = shot.copy()
        for p in pairs:
            u, v = int(p["pixel"][0]), int(p["pixel"][1])
            cv2.drawMarker(view, (u, v), (0, 255, 255), cv2.MARKER_CROSS, 20, 2)
            cv2.putText(view, f"{p['id']} ({p['robot_mm'][0]:.0f},{p['robot_mm'][1]:.0f})", (u + 8, v - 8),
                        0, 0.5, (0, 255, 255), 2)
        img = Path(__file__).resolve().parents[1] / "captures" / f"pairs_{stamp}.png"
        img.parent.mkdir(exist_ok=True)
        cv2.imencode(".png", view)[1].tofile(str(img))
        print(f"확인용 사진: {img}")

    print()
    try:
        report(out)
    except ValueError as e:
        print(f"⚠️ {e}")


if __name__ == "__main__":
    main()
