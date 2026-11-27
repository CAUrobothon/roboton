"""
미션 1 (규정 미션 A): 입력한 색 순서대로 탑 쌓기.
첫 버전: 집게를 수직으로 세운 자세로 놓을 수 있는 층까지만 쌓는다 (대회장 기준 2층). 3층부터는 다음 단계.

층마다:
    1. 사진 자세(경기장 밖)에서 카메라로 보기 → 그 층 색 블록 중 구역 1(0~60°, 120~180°)에 있는 것, 가까운 것부터
    2. 블록 위로 가서 그리퍼 벌리기 → 수직 하강 → 닫기 → 물렸는지 확인 → 들어 올리기
    3. 탑 위로 → 놓을 높이 12mm 위까지 내려간 뒤 1mm씩 천천히 내려가기
       → 모터 부하(2·3·4번)가 튀거나 관절이 못 따라오면 = 아래 블록(또는 판)에 닿음 → 그 자리에서 놓기
       → 계산상 닿는 높이보다 3mm 더 내려가도 변화가 없으면 그냥 놓음
    4. 위로 빠지고 → 사진 자세로

실행 (roboton 폴더에서):
    python -m mission.mission1_tower --dry-run --order RGB      # 로봇·카메라 없이 가짜 배치로 계획
    python -m mission.mission1_tower --base-z 0 --order RGB     # 집 책상
    python -m mission.mission1_tower --order RGB                # 대회장 (판 윗면 = z 0)
    --order 를 빼면 실행 뒤에 입력. Space = 시작, q = 정지

필요: mission/calibration_for_mission/ 의 좌표쌍 (make_pairs.py) — 카메라 픽셀 → 로봇 좌표
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mission  # noqa: E402,F401
import ik  # noqa: E402
import mission_b as mb  # noqa: E402  (검증된 동작 Mover, 그리퍼 값, 키 입력)
from mission.make_pairs import PHOTO_DEG, make_detector  # noqa: E402  (사진 자세, 비전 검출기 연결)
from vision_interface import Color, localize  # noqa: E402
from vision_interface.rules import CUBE_SIZE_MM, MISSION_A_ZONE1  # noqa: E402

# ── 탑 위치 ──────────────────────────────────────────────────────────────────────
TOWER_R = 220.0        # 회전축에서 탑 중심까지 [mm]. 수직(1~2층)과 나중의 수평(3층~)이 둘 다 닿는 거리
TOWER_ANGLE = 70.0     # +x(오른쪽)에서 반시계 [deg]. 탑 구역 60~120°. 기둥(정면)을 피해 70° (반대쪽은 110°)
TOWER_YAW = 0.0        # 탑 블록 방향 [deg]
TOWER_X = TOWER_R * math.cos(math.radians(TOWER_ANGLE))
TOWER_Y = TOWER_R * math.sin(math.radians(TOWER_ANGLE))

# ── 놓기 ─────────────────────────────────────────────────────────────────────────
APPROACH_CLEAR = 5.0   # 탑 위로 들어갈 때 든 블록 바닥이 탑 꼭대기보다 이만큼 위
SLOW_FROM = 12.0       # 계산상 닿는 높이보다 이만큼 위부터 천천히
SLOW_STEP = 1.0        # 천천히 내려갈 때 한 번에 [mm]
PRESS_LIMIT = 3.0      # 계산상 닿는 높이보다 최대 이만큼 더 내려감 (그때까지 변화가 없으면 그냥 놓음)
LOAD_JOINTS = ("shoulder_lift", "elbow_flex", "wrist_flex")
LOAD_JUMP_PCT = 8.0    # 세 관절 부하 변화의 합이 이만큼(%) 넘으면 닿은 것  ※ 실측으로 조정
LAG_DEG = 1.5          # 관절이 목표보다 이만큼 못 따라오면 닿은 것
CARRY_MIN_Z = CUBE_SIZE_MM + 5.0 + mb.GRASP_Z   # 블록을 들고 다른 블록 위로 지나갈 때 집게 끝 최소 (경고용)
MIN_SCORE = 0.5
PICK_TRIES = 3

ADDR_PRESENT_LOAD = (60, 2)   # STS3215: 0~1000 = 0~100%, 10번 비트 = 방향
LETTERS = {"R": Color.RED, "G": Color.GREEN, "B": Color.BLUE}


def parse_order(text: str) -> list[Color]:
    letters = [ch for ch in text.upper() if not ch.isspace() and ch not in ",-"]
    bad = [ch for ch in letters if ch not in LETTERS]
    if bad or not letters:
        raise ValueError(f"R, G, B 로만 입력하세요 (예: RGBRGB). 잘못된 글자: {''.join(bad) or '없음'}")
    return [LETTERS[ch] for ch in letters]


def read_load(arm, name: str) -> float:
    from go_zero import read_any
    v = read_any(arm.packet, arm.port, arm.ids[name], ADDR_PRESENT_LOAD)
    return (-1 if v & 0x400 else 1) * (v & 0x3FF) / 10.0


class Tower:
    def __init__(self, m: mb.Mover, arm, cal, limits, check):
        self.m, self.arm, self.cal, self.limits, self.check = m, arm, cal, limits, check

    # ── 자세 이동 ────────────────────────────────────────────────────────────────
    def _sync_q(self):
        from go_zero import to_deg
        self.m.q = {n: to_deg(self.arm.present(n), self.cal[n]) for n in ik.JOINTS}

    def go_photo(self):
        """지금 높이 그대로 1번만 돌린 뒤 → 팔 접기 (집게가 낮을 때 블록·탑을 스치지 않게)."""
        if self.arm is None:
            self.m._send(dict(PHOTO_DEG))
            return
        raw = {n: self.arm.deg_to_raw(n, PHOTO_DEG[n]) for n in ik.JOINTS}
        self.arm.move_together({"shoulder_pan": raw["shoulder_pan"]}, self.check, settle=0.0, correct=False)
        self.arm.move_together({**raw, "gripper": self.arm.gripper_to_raw(mb.GRIPPER_OPEN)}, self.check)
        self._sync_q()

    def go_above(self, x, y, z, yaw):
        """사진 자세에서: 1번은 그대로 둔 채 팔을 편 뒤 → 1번을 돌려 (x, y) 위로. 그리퍼는 벌림."""
        if self.arm is not None:
            q = ik.ik_grasp(x, y, z, yaw, self.limits)
            unfold = {n: self.arm.deg_to_raw(n, q[n]) for n in ik.JOINTS if n != "shoulder_pan"}
            self.arm.move_together({**unfold, "gripper": self.arm.gripper_to_raw(mb.GRIPPER_OPEN)}, self.check,
                                   settle=0.0, correct=False)
        self.m.pose(x, y, z, yaw, gripper=mb.GRIPPER_OPEN)

    # ── 집기 ──────────────────────────────────────────────────────────────────
    def pick(self, x, y, yaw) -> bool:
        m = self.m
        tz = m.travel_z(x, y, yaw)
        m.check_reachable(x, y, yaw, (tz, mb.GRASP_Z))
        if tz < mb.GRASP_Z + 10:
            raise ik.Unreachable(f"({x:.0f}, {y:.0f}) 위로 내려갈 여유 높이가 없음")
        self.go_above(x, y, tz, yaw)
        m.vertical(x, y, tz, mb.GRASP_Z, yaw)
        m.gripper(mb.GRIPPER_CLOSE)
        if not m.holding():
            m.gripper(mb.GRIPPER_OPEN)
            m.vertical(x, y, mb.GRASP_Z, tz, yaw)
            return False
        m.vertical(x, y, mb.GRASP_Z, tz, yaw)
        return m.holding()

    # ── 탑에 놓기 ─────────────────────────────────────────────────────────────
    def level_heights(self, level: int):
        """(탑 위 이동 높이, 계산상 닿는 집게 끝 높이). 수직 자세로 안 되면 Unreachable."""
        surface = CUBE_SIZE_MM * (level - 1)          # 아래 블록 윗면 (1층이면 판)
        touch = surface + mb.GRASP_Z                  # 든 블록 바닥이 surface에 닿는 집게 끝 높이
        top = self.m.travel_z(TOWER_X, TOWER_Y, TOWER_YAW)
        need = touch + APPROACH_CLEAR
        if top < need:
            raise ik.Unreachable(f"{level}층: 수직 자세로는 탑 위 {need:.0f}mm까지 못 올라감 (최대 {top:.0f}mm)")
        self.m.check_reachable(TOWER_X, TOWER_Y, TOWER_YAW, (top, touch - PRESS_LIMIT))
        return top, touch

    def place(self, level: int) -> str:
        m = self.m
        top, touch = self.level_heights(level)
        m.pose(TOWER_X, TOWER_Y, top, TOWER_YAW, min_path_z=CARRY_MIN_Z, label=f"{level}층 탑 위로")
        if not m.holding():
            m.gripper(mb.GRIPPER_OPEN)
            return "옮기다 떨어뜨림"
        slow_start = min(top, touch + SLOW_FROM)
        m.vertical(TOWER_X, TOWER_Y, top, slow_start, TOWER_YAW)
        z, how = self.descend_until_contact(slow_start, touch)
        m.gripper(mb.GRIPPER_OPEN)
        m.vertical(TOWER_X, TOWER_Y, z, top, TOWER_YAW)
        return f"성공 ({how})"

    def descend_until_contact(self, z_from: float, touch: float):
        """1mm씩 내려가며 부하·뒤처짐을 본다. 반환 (멈춘 집게 끝 z, 설명)."""
        floor = touch - PRESS_LIMIT
        if self.arm is None:
            self.m.vertical(TOWER_X, TOWER_Y, z_from, touch, TOWER_YAW)
            return touch, "dry-run: 계산 높이에서 놓음"
        arm = self.arm
        time.sleep(0.15)
        base = {n: read_load(arm, n) for n in LOAD_JOINTS}
        z, log = z_from, []
        while z > floor:
            self.check()
            z = max(floor, z - SLOW_STEP)
            q = ik.ik_grasp(TOWER_X, TOWER_Y, z, TOWER_YAW, self.limits)
            goal = {n: arm.deg_to_raw(n, q[n]) for n in ik.JOINTS}
            arm.move_together(goal, self.check, settle=0.05, correct=False)  # 처짐 보정 끔 (닿았을 때 더 밀지 않게)
            self.m.q = q
            jump = sum(abs(read_load(arm, n) - base[n]) for n in LOAD_JOINTS)
            lag = max(abs(arm.present(n) - goal[n]) * 360 / 4095 for n in LOAD_JOINTS)
            log.append(f"{z:.0f}:{jump:.0f}%/{lag:.1f}°")
            if jump > LOAD_JUMP_PCT or lag > LAG_DEG:
                print(f"    부하 기록 (높이:부하변화/뒤처짐) {' '.join(log)}")
                return z, f"닿음 감지 z={z:.1f} (계산 {touch:.1f}), 부하 +{jump:.0f}%, 뒤처짐 {lag:.1f}°"
        print(f"    부하 기록 (높이:부하변화/뒤처짐) {' '.join(log)}")
        return z, f"⚠️ 변화 없이 z={z:.1f}까지 내려와 놓음 (계산 {touch:.1f})"


def choose(scene, color: Color, skipped):
    def ok(c):
        p = c.pose
        return (c.color == color and any(s.contains(p.x_mm, p.y_mm) for s in MISSION_A_ZONE1)
                and "partial" not in c.flags and c.score >= MIN_SCORE
                and not any(math.hypot(p.x_mm - sx, p.y_mm - sy) < CUBE_SIZE_MM for sx, sy in skipped))
    cands = [c for c in scene.cubes if ok(c)]
    return min(cands, key=lambda c: c.pose.r_mm) if cands else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--order", help="쌓을 색 순서, 예: RGB, RGBRGG")
    ap.add_argument("--dry-run", action="store_true", help="로봇·카메라 없이 가짜 배치로 계산만")
    ap.add_argument("--seed", type=int, default=None, help="--dry-run 배치 번호")
    ap.add_argument("--speed", type=float, default=15.0, help="관절 최대 속도 (도/초, 기본 15)")
    ap.add_argument("--base-z", type=float, default=-17.5, help="판 윗면(z=0) 기준 베이스 바닥 높이. 집 책상 0")
    ap.add_argument("--camera", type=int, default=1)
    ap.add_argument("--port")
    args = ap.parse_args()
    if not 0 < args.speed <= 40:
        sys.exit("--speed 는 0보다 크고 40 이하로 지정하세요.")
    try:
        order = parse_order(args.order or input("쌓을 색 순서 (예: RGBRGG): "))
    except ValueError as e:
        sys.exit(str(e))

    ik.BASE_BOTTOM_Z = args.base_z
    limits = ik.Limits.from_calibration()

    # 수직 자세로 몇 층까지 되는지 미리 계산
    probe = Tower(mb.Mover(None, limits, args.speed, None), None, None, limits, lambda: None)
    reachable = 0
    for level in range(1, len(order) + 1):
        try:
            probe.level_heights(level)
            reachable = level
        except ik.Unreachable as e:
            print(f"※ {e}")
            break
    print(f"탑: 반경 {TOWER_R:.0f}mm, {TOWER_ANGLE:.0f}° → ({TOWER_X:.1f}, {TOWER_Y:.1f}), 블록 방향 {TOWER_YAW:.0f}°")
    print(f"순서 {''.join(c.value[0].upper() for c in order)} ({len(order)}층) → 수직 자세로 {reachable}층까지 쌓습니다")
    if reachable == 0:
        sys.exit("1층도 놓을 수 없습니다. 탑 위치를 확인하세요.")
    order = order[:reachable]

    # 비전 + 캘리브레이션
    cam = None
    if args.dry_run:
        from vision_interface import FakeVisionSource, SyntheticPixelToWorld
        source, p2w = FakeVisionSource.random("A", seed=args.seed), SyntheticPixelToWorld()
    else:
        from camera_capture import Camera
        from mission.calibration import load_p2w
        try:
            p2w = load_p2w()
        except (FileNotFoundError, ValueError) as e:
            sys.exit(str(e))
        cam = Camera(args.camera, *p2w.image_size)
        source = make_detector(cam)[0]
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
        if pressed_q():
            raise mb.StopRequested("q 키")
        if t0[0] and time.monotonic() - t0[0] > mb.TIME_LIMIT_S:
            raise mb.StopRequested("시간 초과")

    m = mb.Mover(arm, limits, args.speed, check)
    tower = Tower(m, arm, cal, limits, check)
    built: list[Color] = []
    try:
        if arm:
            from go_zero import to_deg
            arm.check_status()
            arm.hold_all()
            m.q = {n: to_deg(arm.present(n), cal[n]) for n in ik.JOINTS}
            tower.go_photo()
            print("준비 완료 (사진 자세). Space = 시작, q = 정지")
            wait_space()
            t0[0] = time.monotonic()
            print("시작!")
        else:
            m.q = dict(PHOTO_DEG)
            print("[dry-run] 로봇·카메라 없이 계산만 합니다.\n")

        for level, color in enumerate(order, start=1):
            skipped: list[tuple[float, float]] = []
            placed = False
            for attempt in range(PICK_TRIES):
                check()
                scene = localize(source.get_scene(), p2w)
                cube = choose(scene, color, skipped)
                if cube is None:
                    print(f"[{level}층] {color.value} 블록을 구역 1에서 찾지 못함 → 중단")
                    break
                p = cube.pose
                yaw = p.yaw_deg or 0.0
                label = f"[{level}층] {color.value} (x={p.x_mm:.0f}, y={p.y_mm:.0f}, yaw={yaw:.0f})"
                try:
                    if not tower.pick(p.x_mm, p.y_mm, yaw):
                        print(f"{label}: 놓침 → 다른 블록/다시")
                        skipped.append((p.x_mm, p.y_mm))
                        tower.go_photo()
                        continue
                    result = tower.place(level)
                except ik.Unreachable as e:
                    print(f"{label}: 건너뜀 — {e}")
                    skipped.append((p.x_mm, p.y_mm))
                    tower.go_photo()
                    continue
                elapsed = (time.monotonic() - t0[0]) if t0[0] else m.est_s
                print(f"[{elapsed:6.1f}s] {label}: {result}")
                if args.dry_run:
                    source.remove(cube)
                tower.go_photo()
                placed = result.startswith("성공")
                break
            if not placed:
                break
            built.append(color)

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

    print(f"\n결과: {len(built)}층 쌓음 {''.join(c.value[0].upper() for c in built)}")
    if args.dry_run:
        print(f"예상 소요 시간: {m.est_s:.0f}초 (속도 {args.speed}°/s)")
    if m.warnings:
        print("\n⚠️ 경로 경고:", *m.warnings, sep="\n  ")


if __name__ == "__main__":
    main()
