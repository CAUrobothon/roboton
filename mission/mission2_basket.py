"""
미션 2 (규정 미션 B): 색 블록을 같은 색 바구니에 담기.

순서: 점수 높은 색부터 (B 20 → G 15 → R 10, 규정 rules.BASKET_POINTS). 같은 색이 여러 개면 무작위로 하나.
      나무 · 색 모름은 건드리지 않음 (바구니에 들어가면 감점).
한 블록을 정하면 바구니에 담을 때까지 그 블록만: 다시 보거나 다른 블록으로 바꾸지 않고,
      시간 제한 없음: q 키 또는 Ctrl+C 로만 끝남 (둘 다 언제든 즉시 정지)

블록마다:
    1. 기본 자세(make_pairs 기본 자세)에서 카메라로 보기 → 블록 고르기 (배치 구역 90~180° 안, 가려지지 않은 것)
    2. 블록 위로 → 그리퍼 벌리기 → 수직 하강 → 닫기 → 물렸는지 확인 → 들어 올리기
    3. 그 색 바구니 (BASKETS 좌표) 위로 → 그리퍼 열어 떨어뜨리기 (블록 바닥이 벽 위보다 12mm 높은 곳)
    4. 사진 자세로

실행 (roboton 폴더에서):
    python -m mission.mission2_basket --dry-run --seed 1     # 로봇·카메라 없이 가짜 배치로 계획과 예상 시간
    python -m mission.mission2_basket --home                 # 집 책상 (높이 0 + 검출기 집 카메라 값)
    python -m mission.mission2_basket                        # 대회장 (판 윗면 = z 0)
    Space = 시작, q = 정지

필요: mission/calibration_for_mission/ 의 좌표쌍 (make_pairs.py)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mission  # noqa: E402,F401
import ik  # noqa: E402
import mission_b as mb  # noqa: E402  (검증된 동작 Mover, 그리퍼 값, 키 입력)
from mission.make_pairs import PHOTO_DEG, make_detector  # noqa: E402
from mission.moves import PICK_DX_MM, Moves  # noqa: E402
from vision_interface import Color, localize  # noqa: E402
from vision_interface.rules import BASKET_POINTS, BASKET_RIM_HEIGHT_MM, CUBE_SIZE_MM, MISSION_B_PLACEMENT  # noqa: E402

# ── 바구니 위치: 대회날 실제 바구니 중심 (x, y) [mm]을 재서 넣기 ─────────────────────────
# 기본값 = 규정 도면 기준 각 바구니 가운데 (반경 약 180mm). B 0~20°, G 20~50°, R 50~90°
BASKETS = {
    Color.BLUE: (180.0, 32.0),     # 10°
    Color.GREEN: (148.0, 104.0),   # 35°
    Color.RED: (61.0, 168.0),      # 70°
}
DROP_BOTTOM_Z = BASKET_RIM_HEIGHT_MM + 12.0  # 블록 바닥이 바구니 벽 위(판 위 32mm)보다 12mm 높을 때 놓기 (6mm는 들어가는 길에 벽과 여유 2.7mm뿐)
CARRY_MIN_Z = CUBE_SIZE_MM + 5.0 + mb.GRASP_Z  # 블록을 들고 다른 블록 위로 지날 때 집게 끝 최소 (경고용)
# 블록 구역(90~180°) 옆 벽: 잡을 때 집게가 닿지 않게 손목 0, ±90° 중 고름 (moves.Moves.walls)
#   (이름, 중심 x, 중심 y, 방향°, 반 길이 u, 반 길이 v) 사각형, 방향 = u 축이 +x 에서 반시계로 몇 도
WALLS = [
    ("빨강 바구니 90° 벽", 3.5, 170.0, 90.0, 80.0, 3.5),   # x 0~7, 반경 90~250 (규정: 바구니 구역이 벽 7mm 포함)
    ("기둥", 0.0, 230.0, 0.0, 60.0, 30.0),                # x -60~60, y 200 이후 (사용자 실측 2026-11-29)
]
PRIORITY = sorted(BASKET_POINTS, key=BASKET_POINTS.get, reverse=True)   # 점수 높은 색부터: B, G, R
MIN_SCORE = 0.5


def drop_pose(mv: Moves, bx, by, yaw, want_tip):
    """바구니 위 놓는 자세: 블록 방향은 상관없으니 손목 0, +90°, -90° 중 want_tip 높이에 닿는 것 (0 우선).
    셋 다 안 되면 가장 높이 닿는 것. 반환 (집게 끝 높이, 손목 값 k)."""
    best = None
    for k in (0, 1, -1):
        tz = mv._travel_z_k(bx, by, yaw, k)
        if tz is None:
            continue
        z = min(want_tip, tz)
        if z >= want_tip - 1e-6:
            return want_tip, k
        if best is None or z > best[0]:
            best = (z, k)
    if best is None:
        raise ik.Unreachable(f"바구니 ({bx:.0f}, {by:.0f}) 위에 닿지 않음")
    return best


def choose(scene, skipped, rng: random.Random):
    """점수 높은 색부터, 같은 색이면 무작위. 배치 구역 밖(바구니 안 포함) · 가려짐 · 실패한 자리는 제외."""
    def ok(c):
        p = c.pose
        return (MISSION_B_PLACEMENT.contains(p.x_mm, p.y_mm) and "partial" not in c.flags
                and c.score >= MIN_SCORE
                and not any(math.hypot(p.x_mm - sx, p.y_mm - sy) < CUBE_SIZE_MM for sx, sy in skipped))
    for color in PRIORITY:
        cands = [c for c in scene.cubes if c.color == color and ok(c)]
        if cands:
            return rng.choice(cands)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="로봇·카메라 없이 가짜 배치로 계산만")
    ap.add_argument("--seed", type=int, default=None, help="--dry-run 배치 번호 (같은 색 중 무작위 선택에도 사용)")
    ap.add_argument("--speed", type=float, default=40.0, help="관절 최대 속도 (도/초, 기본 40). 15면 3분을 넘을 수 있음")
    ap.add_argument("--base-z", type=float, default=-17.5, help="판 윗면(z=0) 기준 베이스 바닥 높이. 집 책상 0")
    ap.add_argument("--home", action="store_true",
                    help="집 책상: --base-z 0 + 검출기 집 카메라 값(make_pairs_home.HOME_OVERRIDES)")
    ap.add_argument("--camera", type=int, default=1)
    ap.add_argument("--port")
    args = ap.parse_args()
    if not 0 < args.speed <= 40:
        sys.exit("--speed 는 0보다 크고 40 이하로 지정하세요.")

    if args.home:
        args.base_z = 0.0   # 집: 판이 없어 블록과 로봇 바닥이 같은 높이
    ik.BASE_BOTTOM_Z = args.base_z
    print(f"베이스 바닥 z = {args.base_z} ({'집 책상' if args.base_z == 0 else '대회장: 판 윗면 = z 0'})")
    limits = ik.Limits.from_calibration()
    rng = random.Random(args.seed)
    drop_tip = DROP_BOTTOM_Z + mb.GRASP_Z

    # 바구니마다 놓을 높이에 닿는지 미리 확인
    planner = mb.Mover(None, limits, args.speed, None)
    for color, (bx, by) in BASKETS.items():
        try:
            planner.check_reachable(bx, by, 0.0, (drop_tip,))
        except ik.Unreachable as e:
            sys.exit(f"{color.value} 바구니 ({bx}, {by}) 위 {drop_tip:.0f}mm에 닿지 않음: {e}")
        print(f"{color.value:5} 바구니 ({bx:.0f}, {by:.0f}) — {BASKET_POINTS[color]}점, 놓는 집게 끝 높이 {drop_tip:.0f}mm")

    cam = None
    if args.dry_run:
        from vision_interface import FakeVisionSource, SyntheticPixelToWorld
        source, p2w = FakeVisionSource.random("B", seed=args.seed), SyntheticPixelToWorld()
    else:
        from camera_capture import Camera
        from mission.calibration import load_p2w
        try:
            p2w = load_p2w()
        except (FileNotFoundError, ValueError) as e:
            sys.exit(str(e))
        cam = Camera(args.camera, *p2w.image_size)
        # --home: 검출기도 집 카메라 값 (make_pairs_home.HOME_OVERRIDES — 좌표쌍을 찍을 때와 같은 설정)
        from mission.make_pairs_home import HOME_OVERRIDES
        source = make_detector(cam, HOME_OVERRIDES if args.home else None)[0]
        print(f"좌표쌍: {p2w.name}")

    arm = cal = None
    if not args.dry_run:
        from go_zero import CAL_FILE, Arm
        from read_calibration import find_port
        cal = json.loads(CAL_FILE.read_text(encoding="utf-8"))
        arm = Arm(args.port or find_port(), cal, args.speed)

    wait_space, pressed_q = mb.make_keys()
    t0 = [None]

    def check():
        """동작 중 매 스텝: q 키만 본다 (안전). 시간 제한은 블록을 담은 뒤에 time_up()으로."""
        if pressed_q():
            raise mb.StopRequested("q 키")

    def time_up() -> bool:
        return bool(t0[0]) and time.monotonic() - t0[0] > mb.TIME_LIMIT_S

    m = mb.Mover(arm, limits, args.speed, check)
    mv = Moves(m, arm, cal, limits, check)
    mv.home_deg = PHOTO_DEG   # 기본 자세(사진 자세) = make_pairs 기본 자세
    mv.walls = WALLS          # 벽 근처 블록: 집게가 벽에 안 닿는 손목 방향으로 잡기
    done: list[Color] = []
    skipped: list[tuple[float, float]] = []
    at_photo = True   # 처음은 사진 자세에서 시작
    try:
        if arm:
            from go_zero import to_deg
            arm.check_status()
            arm.hold_all()
            m.q = {n: to_deg(arm.present(n), cal[n]) for n in ik.JOINTS}
            mv.go_photo()
            print("\n준비 완료 (사진 자세). Space = 시작, q = 정지")
            wait_space()
            t0[0] = time.monotonic()
            print("시작!")
        else:
            m.q = dict(mv.home_deg)
            print("\n[dry-run] 로봇·카메라 없이 계산만 합니다.\n")

        looks = 0   # 담을 블록이 없어서 다시 본 횟수
        while True:
            scene = localize(source.get_scene(), p2w)
            cube = choose(scene, skipped, rng)
            if cube is None:
                if args.dry_run:   # 가짜 배치는 바뀌지 않으니 다시 봐도 같음
                    print("담을 블록이 없습니다 → 종료")
                    break
                # 실제: 끝내지 않고 기본 자세(팔이 안 가리는 곳)에서 1초마다 다시 봄. q 키로만 끝냄
                if looks == 0:
                    print("담을 블록이 안 보임 → 기본 자세에서 1초마다 다시 봄 (q = 종료)")
                if not at_photo:
                    mv.go_photo()
                    at_photo = True
                looks += 1
                if looks % 10 == 0:
                    print(f"  … 아직 담을 블록 없음 ({looks}번째)")
                for _ in range(10):
                    check()          # q 키면 여기서 멈춤
                    time.sleep(0.1)
                continue
            looks = 0
            # ── 여기부터 바구니에 담을 때까지 이 블록만 (다시 보기 · 다른 블록 · 시간 제한 없음) ──
            p, color = cube.pose, cube.color
            # 다른 블록 피하기: 집을 때 집게가 옆 블록(특히 나무)에 안 닿게, 옮길 때 블록 위를 충분히 높이
            # 옆 블록도 카메라 위치에서 같은 x 보정 (집는 블록과 같은 좌표쌍 오차라서 같이 어긋나 있음)
            mv.obstacles = [(c.pose.x_mm + PICK_DX_MM, c.pose.y_mm, c.pose.yaw_deg or 0.0,
                             c.color in (Color.WOOD, Color.UNKNOWN))
                            for c in scene.cubes if c is not cube and c.pose is not None]
            yaw = p.yaw_deg or 0.0
            bx, by = BASKETS[color]
            label = f"{color.value} (x={p.x_mm:.0f}, y={p.y_mm:.0f}, yaw={yaw:.0f}) → 바구니 ({bx:.0f}, {by:.0f})"
            try:
                if not mv.pick(p.x_mm, p.y_mm, yaw, from_photo=at_photo):
                    result = "놓침"
                else:
                    tip, kd = drop_pose(mv, bx, by, yaw, drop_tip)
                    if tip < drop_tip - 1e-6:
                        print(f"    ⚠️ 바구니 위 {drop_tip:.0f}mm에 안 닿아 {tip:.0f}mm에서 놓음")
                    mv.carry(bx, by, tip, yaw, label=f"{color.value} 바구니로", roll_quarter=kd)
                    if m.holding():
                        m.gripper(mb.GRIPPER_OPEN)       # 바구니 위에서 놓기
                        result = "성공"
                    else:
                        m.gripper(mb.GRIPPER_OPEN)
                        result = "옮기다 떨어뜨림"
            except ik.Unreachable as e:
                result = f"건너뜀 — {e}"
            # 바구니 위(오른쪽)에 있으면 블록 구역(왼쪽)을 가리지 않으므로 그 자리에서 다음 사진.
            # 놓쳤거나 건너뛰었으면 팔이 블록 구역 위에 있을 수 있으니 사진 자세로
            if result in ("성공", "옮기다 떨어뜨림"):
                at_photo = False
            else:
                mv.go_photo()
                at_photo = True
            # ── 담기 끝 ──
            if result == "성공":
                done.append(color)
            if result != "성공" or args.dry_run:
                skipped.append((p.x_mm, p.y_mm))
            if args.dry_run:
                source.remove(cube)
            elapsed = (time.monotonic() - t0[0]) if t0[0] else m.est_s
            print(f"[{elapsed:6.1f}s] {label}: {result}")

    except KeyboardInterrupt:
        print("\n정지: Ctrl+C")
    except mb.StopRequested as e:
        print(f"\n정지: {e}")
    except Exception as e:  # 막힘 · 통신 오류 등
        print(f"\n오류로 정지: {e}")
    finally:
        if arm:
            arm.hold_here()
            arm.close()
            print("현재 자세에서 멈춤 (토크 유지). ⚠️ 끄려면 팔을 받치고: python go_zero.py --release")
        if cam is not None:
            cam.release()

    score = 225 + sum(BASKET_POINTS[c] for c in done)
    print(f"\n결과: {len(done)}개 담음 ({' '.join(c.value[0].upper() for c in done) or '-'}) → 예상 원점수 {score} (+ 시간 점수)")
    if args.dry_run:
        print(f"예상 소요 시간: {m.est_s:.0f}초 (속도 {args.speed}°/s, 제한 {mb.TIME_LIMIT_S:.0f}초)")
    if m.warnings:
        print("\n⚠️ 경로 경고:", *m.warnings, sep="\n  ")


if __name__ == "__main__":
    main()
