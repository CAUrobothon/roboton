"""
캘리브레이션용 좌표쌍 만들기 (A안: 목표 자리 위 공중에서 블록을 건네받아 내려놓기).

    로봇에 넣은 좌표 (x, y)  ↔  카메라가 본 블록 윗면 중심 (u, v)

한 점마다:
    1. 좌표 입력 (Enter = 다음 추천 자리)
    2. 로봇이 그 자리 위 공중으로 가서 그리퍼를 벌림
    3. 사람이 블록을 끼우고 Enter → 그리퍼 닫기 (물렸는지 확인)
    4. 수직으로 내려가 판 바로 위(블록 바닥 2mm)에서 놓고 위로 빠짐
    5. 사진 자세(접은 자세에서 1번만 +110° → 경기장 밖)로 가서 멈춘 뒤 0.5초 기다림
       (1번을 먼저 돌리고 팔을 접음 → 방금 놓은 블록을 스치지 않게)
    6. 비전 팀원 검출기(Bridge, 배치 16)가 블록 윗면 중심을 찾음: 6장이 모두 1픽셀 안에서 같아야 통과
    7. 카메라 창에서 확인: Enter = 저장 / r = 다시 보기 / s = 이 점 버리기
    8. 블록을 집어 와서 다음 점
q = 끝 → 저장하고 오차 표 출력

놓을 때도 집을 때와 같은 계산(ik_grasp, 잡기 보정 포함)을 쓰므로, 이 좌표쌍으로 만든 H는
"카메라가 본 블록 → 로봇이 이 좌표로 가면 잡힌다"를 그대로 알려 준다.

실행 (roboton 폴더에서):
    python -m mission.make_pairs --base-z 0      # 집 책상 (책상 = z 0)
    python -m mission.make_pairs                 # 대회장 (판 윗면 = z 0, 베이스 바닥 -17.5)

준비:
    - 바구니 없는 빈 판. 카메라는 실제로 쓸 자리에 고정 (끝날 때까지 움직이지 않기)
    - 색 블록(빨강·초록·파랑) 하나. 판 위에는 그 블록만
    - 블록은 집게 가운데, 같은 깊이로 끼우기 (매번 같게)

결과: mission/calibration_for_mission/pairs_YYYYMMDD_HHMM.json → calibration.py 가 자동으로 사용
      captures/pairs_YYYYMMDD_HHMM.png (찍힌 점 확인용 사진)
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mission  # noqa: E402,F401
import ik  # noqa: E402
import mission_b as mb  # noqa: E402  (검증된 동작 Mover)
from mission.calibration import PAIRS_DIR, fit_h, make_p2w, report  # noqa: E402

# 추천 자리 15곳 (규정 좌표, 블록 중심): 반경 110 · 210 × 각도 10, 45, 80, 100, 135, 170° = H 계산용 12곳,
# 반경 160 × 45, 100, 170° = 확인용 3곳. 블록이 올 수 있는 곳(0~180°)의 안쪽 끝·바깥 끝·양옆 끝을 덮는다
PRESETS = [
    ("P1", 108.3, 19.1, False), ("P2", 77.8, 77.8, False), ("P3", 19.1, 108.3, False),
    ("P4", -19.1, 108.3, False), ("P5", -77.8, 77.8, False), ("P6", -108.3, 19.1, False),
    ("P7", 206.8, 36.5, False), ("P8", 148.5, 148.5, False), ("P9", 36.5, 206.8, False),
    ("P10", -36.5, 206.8, False), ("P11", -148.5, 148.5, False), ("P12", -206.8, 36.5, False),
    ("P13", 113.1, 113.1, True), ("P14", -27.8, 157.6, True), ("P15", -157.6, 27.8, True),
]
# 사진 자세: 접은 자세에서 1번만 +110° → 집게 끝 ≈ (120, -43), 경기장(y > 0) 밖이라 블록을 가리지 않음.
# 오갈 때는 "1번만 먼저 돌리고 → 팔 접기/펴기"로 나눠서, 집게가 낮을 때 방금 놓은 블록에서 56mm 이상 떨어지게 함
# (한 번에 보간하면 P1 (108, 19) 옆을 대회장 판 위 7mm로 지나감)
PHOTO_DEG = {"shoulder_pan": 110.0, "shoulder_lift": -108.70, "elbow_flex": 87.56,
             "wrist_flex": 86.81, "wrist_roll": -21.49}
YAW = 0.0
RELEASE_GAP = 2.0       # 블록 바닥이 판 위 이만큼일 때 놓기 (손으로 깊게 끼워도 판을 누르지 않게)
IMAGE_SIZE = (1280, 720)
FRAMES = 6              # 픽셀 = 사진 6장의 중앙값
STABLE_PX = 1.0         # 6장이 모두 중앙값에서 이 안이어야 통과 (움직이는 중이면 걸러짐)
SETTLE_S = 0.5          # 사진 자세에 도착한 뒤 기다리는 시간
EXPECT_WARN_MM = 20.0   # 지금까지의 H로 본 위치가 명령 좌표와 이보다 멀면 경고
WINDOW = "make_pairs"


class Stop(Exception):
    pass


def make_detector(cam):
    """비전 팀원 검출기(Bridge의 CubevisionSource, 배치 16)를 우리 카메라에 연결.
    좌표쌍은 대회 때 블록 위치를 알려 줄 검출기와 같은 것으로 찍어야 그 검출기의 버릇까지 H에 맞춰진다.
    프레임은 camera_capture.Camera(항상 최신 프레임 보관)에서 0.1초 기다린 뒤 가져온다 → 호출 뒤의 새 프레임."""
    from vision_interface import CubevisionSource
    last = {}

    def grab():
        time.sleep(0.1)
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


def find_block_px(detector):
    """색 블록 하나의 윗면 중심 픽셀. 6장 모두 보이고, 가려지지 않고, 서로 1픽셀 안이어야 통과.
    반환 ((u, v, frame), "") 또는 (None, 이유)."""
    source, last = detector
    us, vs, frame = [], [], None
    for _ in range(FRAMES):
        found = [c for c in source.get_scene().cubes if c.color.value in ("red", "green", "blue")]
        if not found:
            return None, "블록이 안 보임"
        if len(found) > 1:
            return None, f"색 블록이 {len(found)}개 보임 (판 위에 하나만 두세요)"
        if "partial" in found[0].flags:
            return None, "블록이 일부 가려짐 (팔이 가리는지 확인)"
        us.append(found[0].center_px[0])
        vs.append(found[0].center_px[1])
        frame = last["frame"]
    u, v = statistics.median(us), statistics.median(vs)
    spread = max(math.hypot(a - u, b - v) for a, b in zip(us, vs))
    if spread > STABLE_PX:
        return None, f"사진마다 위치가 다름 (최대 {spread:.1f}px) → 아직 움직이는 중"
    return (u, v, frame), ""


def confirm(frame, u, v, label, warn) -> str:
    """카메라 창에 검출 중심을 표시하고 키를 기다린다. 'save' / 'retry' / 'skip'."""
    import cv2
    view = frame.copy()
    cv2.drawMarker(view, (int(round(u)), int(round(v))), (0, 255, 255), cv2.MARKER_CROSS, 30, 2)
    cv2.putText(view, f"{label}  pixel ({u:.1f}, {v:.1f})", (15, 30), 0, 0.7, (0, 255, 255), 2)
    if warn:
        cv2.putText(view, warn, (15, 60), 0, 0.6, (0, 0, 255), 2)
    cv2.putText(view, "Enter = save | r = retry | s = skip", (15, IMAGE_SIZE[1] - 15), 0, 0.7, (255, 255, 0), 2)
    cv2.imshow(WINDOW, view)
    print("  → 카메라 창을 클릭하고: Enter = 저장 / r = 다시 보기 / s = 이 점 버리기")
    while True:
        k = cv2.waitKey(50) & 0xFF
        if k in (13, 10):
            return "save"
        if k == ord("r"):
            return "retry"
        if k == ord("s"):
            return "skip"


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
    planner = mb.Mover(None, limits, args.speed, None)   # 닿는지 · 이동 높이 계산용
    release_z = mb.GRASP_Z + RELEASE_GAP

    def check_target(x, y):
        """닿으면 이동 높이, 아니면 Unreachable."""
        tz = planner.travel_z(x, y, YAW)
        planner.check_reachable(x, y, YAW, (tz, release_z))
        if tz < release_z + 15:
            raise ik.Unreachable(f"위에서 내려올 여유 높이가 없음 ({tz:.0f}mm)")
        return tz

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
    photo_raw = {n: arm.deg_to_raw(n, PHOTO_DEG[n]) for n in ik.JOINTS}
    pairs: list[dict] = []
    last_frame = None
    next_preset = 0
    typed = 0

    pan_raw = photo_raw["shoulder_pan"]

    def go_photo():
        """지금 높이 그대로 1번만 사진 자세 쪽으로 돌린 뒤 → 팔 접기."""
        arm.move_together({"shoulder_pan": pan_raw}, check, settle=0.0, correct=False)
        arm.move_together({**photo_raw, "gripper": arm.gripper_to_raw(mb.GRIPPER_OPEN)}, check)
        m.q = {n: to_deg(arm.present(n), cal[n]) for n in ik.JOINTS}

    def go_above(x, y, tz):
        """사진 자세에서: 1번은 그대로 둔 채 팔을 목표 자세로 편 뒤 → 1번을 돌려 목표 위로. 그리퍼는 벌림."""
        q = ik.ik_grasp(x, y, tz, YAW, limits)
        unfold = {n: arm.deg_to_raw(n, q[n]) for n in ik.JOINTS if n != "shoulder_pan"}
        arm.move_together({**unfold, "gripper": arm.gripper_to_raw(mb.GRIPPER_OPEN)}, check, settle=0.0,
                          correct=False)
        m.pose(x, y, tz, YAW)

    try:
        arm.check_status()
        arm.hold_all()
        m.q = {n: to_deg(arm.present(n), cal[n]) for n in ik.JOINTS}
        print(f"\n베이스 바닥 z={args.base_z}, 속도 {args.speed}°/s, 관절 보정 {ik.JOINT_OFFSET_DEG}")
        input("⚠️ 팔 주변을 비우세요. Enter → 사진 자세로 이동 (집게가 경기장 오른쪽 밖으로)...")
        go_photo()

        while True:
            # 1. 좌표 정하기
            if next_preset < len(PRESETS):
                pid, px, py, pcheck = PRESETS[next_preset]
                hint = f"Enter = 추천 {pid} ({px}, {py}){' [확인용]' if pcheck else ''}"
            else:
                hint = "추천 자리 끝" if PRESETS else ""
            prompt = f"{hint} / 'x y' 직접 입력" if hint else "좌표 'x y' 입력 (예: -50 120)"
            text = input(f"\n[{len(pairs)}개 저장됨] 다음 자리: {prompt} / q = 끝: ").strip().lower()
            if text == "q":
                break
            if text == "":
                if next_preset >= len(PRESETS):
                    continue
                label, x, y, is_check, from_preset = pid, px, py, pcheck, True
            else:
                try:
                    x, y = (float(v) for v in text.replace(",", " ").split())
                except ValueError:
                    print("  ✗ 예: -50 120")
                    continue
                typed += 1
                label, is_check, from_preset = f"U{typed}", False, False
            try:
                tz = check_target(x, y)
            except ik.Unreachable as e:
                print(f"  ✗ ({x}, {y}): {e}")
                continue

            # 2. 그 자리 위 공중으로 가서 그리퍼 벌리기 → 3. 블록 건네받기
            print(f"  {label} ({x}, {y}) 위 {tz:.0f}mm로 이동")
            go_above(x, y, tz)
            got_block = False
            while True:
                ans = input("  → 블록을 집게 가운데에 끼우고 Enter (s = 이 자리 취소): ").strip().lower()
                if ans == "s":
                    break
                m.gripper(mb.GRIPPER_CLOSE)
                if m.holding():
                    got_block = True
                    break
                print(f"  ❌ 안 물림 (그리퍼 {arm.gripper_value():.1f}) → 다시 끼워 주세요")
                m.gripper(mb.GRIPPER_OPEN)
            if not got_block:
                go_photo()
                continue

            # 4. 내려가서 놓기
            m.vertical(x, y, tz, release_z, YAW)
            m.gripper(mb.GRIPPER_OPEN)
            m.vertical(x, y, release_z, tz, YAW)

            # 5. 사진 자세로 비키고 멈출 때까지 기다리기
            go_photo()
            time.sleep(SETTLE_S)

            # 6~7. 검출 → 확인
            saved = False
            while True:
                got, why = find_block_px(detector)
                if not got:
                    ans = input(f"  ⚠️ {why}. Enter = 다시 보기 / s = 이 점 버리기: ").strip().lower()
                    if ans == "s":
                        break
                    continue
                u, v, frame = got
                warn = ""
                fit = [p for p in pairs if not p.get("check")]
                if len(fit) >= 4:   # 지금까지의 H로 보면 이 블록은 어디인가
                    ex, ey, _ = make_p2w(fit_h(fit), "so far").pixel_to_world(u, v, 25.0)
                    d = math.hypot(ex - x, ey - y)
                    if d > EXPECT_WARN_MM:
                        warn = f"WARNING: expected near ({x:.0f},{y:.0f}) but looks {d:.0f}mm away"
                        print(f"  ⚠️ 지금까지의 H로 보면 ({ex:.0f}, {ey:.0f}) — 명령 좌표와 {d:.0f}mm 차이. 다른 블록이나 밀린 블록인지 확인")
                key = confirm(frame, u, v, label, warn)
                if key == "retry":
                    continue
                if key == "save":
                    pairs.append({"id": label, "pixel": [round(u, 2), round(v, 2)], "robot_mm": [x, y],
                                  **({"check": True} if is_check else {})})
                    last_frame = frame
                    saved = True
                    print(f"  ✅ 저장: {label} 픽셀 ({u:.1f}, {v:.1f}) ↔ 로봇 ({x}, {y})")
                break
            if not saved:
                print("  이 점은 버렸습니다.")
            if from_preset:
                next_preset += 1
            print("  → 블록을 집어 오세요 (판 위에는 블록이 없어야 다음 사진이 정확)")

        print("\n끝. 사진 자세에서 멈춥니다.")
    except (Stop, KeyboardInterrupt, StuckError, IOError) as e:
        print(f"\n정지 ({'Ctrl+C' if isinstance(e, KeyboardInterrupt) else e}). 지금까지 찍은 점을 저장합니다.")
        arm.hold_here()
    finally:
        arm.close()
        cam.release()
        cv2.destroyAllWindows()
    print("⚠️ 토크는 켜진 채입니다. 끄려면 팔을 받치고: python go_zero.py --release\n")

    if not pairs:
        sys.exit("저장한 점이 없어 파일을 만들지 않았습니다.")
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    PAIRS_DIR.mkdir(parents=True, exist_ok=True)
    out = PAIRS_DIR / f"pairs_{stamp}.json"
    out.write_text(json.dumps({
        "image_size": list(IMAGE_SIZE),
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "how": "A안: 목표 자리 위에서 손으로 블록을 건네고 로봇이 내려놓음(ik_grasp). 비전 검출기가 윗면 중심을 찾음",
        "detector": "cubevision:cv.hsv_ranges:batch16 (Vision-Kinematics-Bridge)",
        "base_z": args.base_z,
        "joint_offset_deg": ik.JOINT_OFFSET_DEG,
        "pairs": pairs,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장: {out}")

    if last_frame is not None:
        view = last_frame.copy()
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
