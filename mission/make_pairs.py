"""
캘리브레이션용 좌표쌍 만들기 (A안: 목표 자리 위 공중에서 블록을 건네받아 내려놓기).

    로봇에 넣은 좌표 (x, y)  ↔  카메라가 본 블록 윗면 중심 (u, v)

한 점마다:
    1. 좌표 입력 (Enter = 다음 추천 자리)
    2. 로봇이 그 자리 위 공중으로 가서 그리퍼를 벌림
    3. 사람이 블록을 끼우고 Enter → 그리퍼 닫기 (물렸는지 확인)
    4. 수직으로 내려가 집게 끝 15mm부터는 10°/s로 천천히 → 7mm에서 놓기 (그 전에 뒤처짐 1.5°가 걸리면 거기서)
       → 그리퍼가 열리는 반대 방향으로 6mm 비키고 → 수직으로 올라감 (블록 옆면을 긁지 않게)
    5. 기본 자세(사용자가 정한 각도, PHOTO_DEG)로 돌아가 멈춘 뒤 0.5초 기다림
       (집게 끝 ≈ (-8, 161) 높이 약 93~110mm → 그 바로 아래 블록은 카메라에서 가려질 수 있음)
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
    ("P7", 206.8, 36.5, False), ("P8", 148.5, 148.5, False), ("P9", 34.7, 197.0, False),
    ("P10", -34.7, 197.0, False), ("P11", -148.5, 148.5, False), ("P12", -206.8, 36.5, False),
    ("P13", 113.1, 113.1, True), ("P14", -27.8, 157.6, True), ("P15", -157.6, 27.8, True),
]
# 기둥(벽): 대회장에서 x -60~60 구간은 y 200 이후로 팔이 벽에 닿음 (사용자 2026-11-29)
# → P9 · P10 은 원래 반경 210 × 80 · 100° (±36.5, 206.8) 였는데 반경 200 (±34.7, 197.0) 으로 당김
# make_pairs · make_pairs_home 의 기본 자세 (사진 찍을 때 돌아오는 자세) = 사용자가 정한 각도 그대로 (2026-11-28).
# 미션 2(집·대회장)와 미션 1 --home 도 이 자세를 기본 자세로 씀. 미션 1(대회장)만 moves.MISSION_HOME_DEG.
# ⚠️ 다른 자세로 바꾸지 말 것: 로봇 옆에 팔 고정 막대가 있어서, 1번을 크게 돌리면 막대에 부딪힌다.
PHOTO_DEG = {"shoulder_pan": -0.97, "shoulder_lift": -108.44, "elbow_flex": 21.45,
             "wrist_flex": 102.90, "wrist_roll": -9.36}
PHOTO_GRIPPER = 34.9
YAW = 0.0
# 놓기: 보통 속도(--speed)로 10mm씩 내려가다 집게 끝 SLOW_FROM_Z(15mm)부터는 SLOW_SPEED_DEG(10°/s)로 1mm씩,
# 집게 끝이 RELEASE_TIP_Z(판 위 7mm)에 오면 그 자리에서 놓음.
# 그 전에 뒤처짐 1.5°(moves.LAG_DEG)가 걸리면(블록이 일찍 닿음) 거기서 놓음. 부하 기준은 쓰지 않음.
# (2026-11-28 실측: 판에 닿아도 뒤처짐이 0.7° 이하라 뒤처짐만으로는 닿음을 못 잡음 → 높이로 정함)
SLOW_FROM_Z = 15.0
SLOW_SPEED_DEG = 10.0
RELEASE_TIP_Z = 7.0
IMAGE_SIZE = (1280, 720)
FRAMES = 6              # 픽셀 = 사진 6장의 중앙값
STABLE_PX = 1.0         # 6장이 모두 중앙값에서 이 안이어야 통과 (움직이는 중이면 걸러짐)
SETTLE_S = 0.5          # 사진 자세에 도착한 뒤 기다리는 시간
EXPECT_WARN_MM = 20.0   # 지금까지의 H로 본 위치가 명령 좌표와 이보다 멀면 경고
WINDOW = "make_pairs"


class Stop(Exception):
    pass


DETECTOR_OVERRIDES: dict | None = None   # None = Bridge 배치 16 설정 그대로. make_pairs_home 이 집 값으로 바꿈


def make_detector(cam, overrides: dict | None = None):
    """비전 팀원 검출기(Bridge의 CubevisionSource, 배치 16)를 우리 카메라에 연결.
    좌표쌍은 대회 때 블록 위치를 알려 줄 검출기와 같은 것으로 찍어야 그 검출기의 버릇까지 H에 맞춰진다.
    프레임은 camera_capture.Camera(항상 최신 프레임 보관)에서 0.1초 기다린 뒤 가져온다 → 호출 뒤의 새 프레임.
    overrides: 배치 16 설정 중 바꿀 값만 (예: 집 카메라 높이). None 이면 Bridge 설정 그대로."""
    from functools import partial
    from importlib.resources import files
    from cubevision.registry import get_pipeline
    from vision_interface import CubevisionSource
    last = {}
    # 설정 파일은 두 모양 다 읽음: 값들만 있는 예전 모양, {"model": ..., "params": {값들}} 새 모양 (2026-11-29 바뀜)
    raw = json.loads(files("vision_interface").joinpath("hsv_batch16.json").read_text(encoding="utf-8"))
    params = raw["params"] if isinstance(raw.get("params"), dict) else raw
    pipeline = get_pipeline(raw.get("model", "cv.hsv_ranges") if "params" in raw else "cv.hsv_ranges")
    if overrides:
        unknown = [k for k in overrides if k not in params]
        if unknown:
            raise ValueError(f"배치 16 설정에 없는 값: {unknown}")
        params = {**params, **overrides}
    if pipeline.resolve(params) != params:
        raise ValueError(f"검출기가 설정 값을 그대로 쓸 수 없음 (범위 밖?): {overrides or '설정 파일 그대로'}")
    detect = partial(pipeline, params=params)
    source_name = "cubevision:cv.hsv_ranges:batch16" + (
        "+" + ",".join(f"{k}={v}" for k, v in overrides.items()) if overrides else "")
    if overrides:
        print(f"검출기: 배치 16 + 덮어쓴 값 {overrides}")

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
    return CubevisionSource(grab, detect, source=source_name), last


FOLLOW_PX = 15.0        # 고른 블록을 다음 사진에서 찾을 때 이 픽셀 안의 것만 같은 블록으로 봄


def _colored(scene):
    return [c for c in scene.cubes if c.color.value in ("red", "green", "blue")]


def pick_among(frame, cubes) -> int | None:
    """색 블록이 여러 개일 때: 번호와 테두리를 그린 화면에서 사람이 고른다.
    번호 키(1~9) 또는 마우스 클릭 → 인덱스, s → None."""
    import cv2
    view = frame.copy()
    print(f"  ⚠️ 색 블록이 {len(cubes)}개 보입니다:")
    for i, c in enumerate(cubes, start=1):
        u, v = c.center_px
        if c.corners_px:
            pts = [(int(round(a)), int(round(b))) for a, b in c.corners_px]
            for j in range(4):
                cv2.line(view, pts[j], pts[(j + 1) % 4], (0, 255, 255), 2)
        cv2.drawMarker(view, (int(round(u)), int(round(v))), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)
        cv2.putText(view, str(i), (int(u) + 10, int(v) - 10), 0, 1.0, (0, 0, 255), 3)
        print(f"     {i}: {c.color.value:5} 픽셀 ({u:.0f}, {v:.0f}) 넓이 {c.area_px2:.0f}px²"
              + (f"  표시 {list(c.flags)}" if c.flags else ""))
    cv2.putText(view, f"{len(cubes)} blocks: press number / click the placed block | s = skip",
                (15, 30), 0, 0.7, (255, 255, 0), 2)
    cv2.imshow(WINDOW, view)
    print("  → 카메라 창에서 방금 놓은 블록의 번호를 누르거나 클릭하세요 (s = 이 점 건너뛰기)")
    clicked = {}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked["xy"] = (x, y)
    cv2.setMouseCallback(WINDOW, on_mouse)
    try:
        while True:
            k = cv2.waitKey(50) & 0xFF
            if k == ord("s"):
                return None
            if ord("1") <= k <= ord("9") and k - ord("1") < len(cubes):
                return k - ord("1")
            if "xy" in clicked:
                x, y = clicked.pop("xy")
                i = min(range(len(cubes)), key=lambda j: math.hypot(cubes[j].center_px[0] - x,
                                                                   cubes[j].center_px[1] - y))
                if math.hypot(cubes[i].center_px[0] - x, cubes[i].center_px[1] - y) < 80:
                    return i
    finally:
        cv2.setMouseCallback(WINDOW, lambda *a: None)


def find_block_px(detector):
    """방금 놓은 색 블록의 윗면 중심 픽셀. 6장 모두 보이고, 가려지지 않고, 서로 1픽셀 안이어야 통과.
    색 블록이 여러 개 보이면 화면에서 사람이 고르고, 그 블록만 따라간다.
    반환 ((u, v, frame), "") 또는 (None, 이유)."""
    source, last = detector
    first = _colored(source.get_scene())
    if not first:
        return None, "블록이 안 보임"
    if len(first) == 1:
        target = first[0].center_px
    else:
        i = pick_among(last["frame"], first)
        if i is None:
            return None, "고르지 않고 건너뜀"
        target = first[i].center_px
    us, vs, frame = [], [], None
    for _ in range(FRAMES):
        near = [c for c in _colored(source.get_scene())
                if math.hypot(c.center_px[0] - target[0], c.center_px[1] - target[1]) < FOLLOW_PX]
        if not near:
            return None, "고른 블록을 다음 사진에서 못 찾음 (움직였거나 가려짐)"
        c = min(near, key=lambda c: math.hypot(c.center_px[0] - target[0], c.center_px[1] - target[1]))
        if "partial" in c.flags:
            return None, "블록이 일부 가려짐 (팔이 가리는지 확인)"
        us.append(c.center_px[0])
        vs.append(c.center_px[1])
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
    ap.add_argument("--speed", type=float, default=40.0, help="관절 최대 속도 (도/초, 기본 40)")
    ap.add_argument("--port")
    args = ap.parse_args()
    if not 0 < args.speed <= 40:
        sys.exit("--speed 는 0보다 크고 40 이하로 지정하세요.")

    ik.BASE_BOTTOM_Z = args.base_z
    limits = ik.Limits.from_calibration()
    planner = mb.Mover(None, limits, args.speed, None)   # 닿는지 · 이동 높이 계산용
    touch = mb.GRASP_Z   # 계산상 블록 바닥이 판에 닿는 집게 끝 높이

    def check_target(x, y):
        """닿으면 이동 높이, 아니면 Unreachable."""
        tz = planner.travel_z(x, y, YAW)
        planner.check_reachable(x, y, YAW, (tz, 0.0))
        if tz < touch + 15:
            raise ik.Unreachable(f"위에서 내려올 여유 높이가 없음 ({tz:.0f}mm)")
        return tz

    import cv2
    from camera_capture import Camera
    from go_zero import CAL_FILE, Arm, StuckError, to_deg
    from read_calibration import find_port

    cam = Camera(args.camera, *IMAGE_SIZE)
    detector = make_detector(cam, DETECTOR_OVERRIDES)
    cal = json.loads(CAL_FILE.read_text(encoding="utf-8"))
    arm = Arm(args.port or find_port(), cal, args.speed)
    _, pressed_q = mb.make_keys()

    def check():
        if pressed_q():
            raise Stop("q 키")

    m = mb.Mover(arm, limits, args.speed, check)
    from mission.moves import Moves
    mv = Moves(m, arm, cal, limits, check)
    photo_raw = {n: arm.deg_to_raw(n, PHOTO_DEG[n]) for n in ik.JOINTS}
    pairs: list[dict] = []
    last_frame = None
    next_preset = 0
    typed = 0

    def go_photo():
        """기본 자세(PHOTO_DEG)로 바로 돌아가기. 그리퍼는 벌림."""
        arm.move_together({**photo_raw, "gripper": arm.gripper_to_raw(PHOTO_GRIPPER)}, check)
        m.q = {n: to_deg(arm.present(n), cal[n]) for n in ik.JOINTS}

    def go_above(x, y, tz):
        """기본 자세에서 목표 자리 위로 바로 가기. 그리퍼는 벌림."""
        m.pose(x, y, tz, YAW, gripper=mb.GRIPPER_OPEN)

    try:
        arm.check_status()
        arm.hold_all()
        m.q = {n: to_deg(arm.present(n), cal[n]) for n in ik.JOINTS}
        print(f"\n베이스 바닥 z={args.base_z}, 속도 {args.speed}°/s, 관절 보정 {ik.JOINT_OFFSET_DEG}")
        input("⚠️ 팔 주변을 비우세요. Enter → 기본 자세(접은 자세)로 이동...")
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

            # 4. 집게 끝 7mm까지 내려가 놓기 (그 전에 뒤처짐이 걸리면 거기서)
            #    → 그리퍼가 열리는 반대 방향으로 6mm 비키고 수직으로 올라오기
            _, how = mv.descend_until_contact(x, y, YAW, tz, RELEASE_TIP_Z, touch, z_slow=SLOW_FROM_Z,
                                              use_load=False, slow_speed=SLOW_SPEED_DEG)
            if not how.startswith("닿음"):
                how = f"집게 끝 {RELEASE_TIP_Z:.0f}mm에서 놓음"
            print(f"  놓기: {how}")
            m.gripper(mb.GRIPPER_OPEN)
            mv.retreat_up(tz, YAW)   # 고정 집게 반대쪽으로 6mm → 수직으로 올라옴 (5번은 돌리지 않음)

            # 5. 사진 자세로 비키고 멈출 때까지 기다리기
            go_photo()
            time.sleep(SETTLE_S)

            # 6~7. 검출 → 확인
            saved = False
            while True:
                got, why = find_block_px(detector)
                if not got and why == "고르지 않고 건너뜀":
                    break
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
        "detector": "cubevision:cv.hsv_ranges:batch16 (Vision-Kinematics-Bridge)"
                    + (f" + {DETECTOR_OVERRIDES}" if DETECTOR_OVERRIDES else ""),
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
