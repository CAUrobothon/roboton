"""
미션 1 (규정 미션 A): 입력한 색 순서대로 탑 쌓기.
대회에서는 낮은 층은 수직으로, 높은 층은 가능한 집게 기울기를 골라 접촉 높이까지 내려놓는다.
--home에서는 기존 수직 놓기를 사용한다.

실행 (roboton 폴더에서):
    python -m mission.mission1_tower --dry-run --order RGB      # 로봇·카메라 없이 가짜 배치로 계획
    python -m mission.mission1_tower --home --order RGB         # 집 책상 (높이 0 + 검출기 집 카메라 값)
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
from mission.make_pairs import PHOTO_DEG, PHOTO_GRIPPER, make_detector  # noqa: E402
from mission.moves import Moves, PICK_DX_MM  # noqa: E402
from vision_interface import Color, localize  # noqa: E402
from vision_interface.rules import CUBE_SIZE_MM, MISSION_A_ZONE1  # noqa: E402

# ── 탑 위치 ──────────────────────────────────────────────────────────────────────
TOWER_X, TOWER_Y = 0.0, 145.0
CENTER_RADIUS_MM = 5.0
UPPER_BACK_MM = 4.0  # 대회 3층부터 -y 방향
TOWER_CLEARANCE_MARGIN_MM = 5.0
TOWER_YAW = 0.0
# --home (집 연습): 구역 상관없이 보이는 블록 전부 집되 탑 중심 20mm 안은 제외,
# 기본 자세는 make_pairs 의 새 기본 자세, 탑에 놓은 뒤 기본 자세로 돌아가지 않고 탑 위에서 바로 다음 블록으로.
# x=0에서 기둥 쪽 경계는 y=200mm. 탑 중심을 30mm 안쪽에 둔다.
HOME_TOWER_XY = (0.0, 170.0)
HOME_TOWER_EXCLUDE_MM = 20.0

# ── 놓기 ─────────────────────────────────────────────────────────────────────────
APPROACH_CLEAR = 5.0   # 탑 위로 들어갈 때 든 블록 바닥이 탑 꼭대기보다 이만큼 위
APPROACH_CLEAR_L2 = 3.0  # 2층만: 반경 223 에서 수직 자세로 올라갈 수 있는 높이가 빠듯해서 틈을 3mm 로
# 놓기: 계산상 닿는 높이 + SLOW_FROM 까지 보통 속도 → 그 아래는 SLOW_SPEED_DEG 로 1mm씩
# → 블록 바닥이 아래 면 + RELEASE_GAP (집게 끝 = 닿는 높이 + RELEASE_GAP) 에서 놓기.
# 부하로 닿음을 판단하지 않음 (2026-11-28 실측: (0,235)에서 첫 1mm에 부하가 20% 튀어 11mm 위에서 놓음).
# 뒤처짐(moves.LAG_DEG 1.5°)만 안전장치: 블록이 일찍 닿으면 그 전에 놓음
SLOW_FROM = 10.0
SLOW_SPEED_DEG = 10.0
RELEASE_GAP = 2.0
RETREAT_CLEAR_MM = 12.0  # 옆 이동 전 완성된 층 윗면과 집게 끝 사이의 최소 높이
CARRY_MIN_Z = CUBE_SIZE_MM + 5.0 + mb.GRASP_Z   # 블록을 들고 다른 블록 위로 지나갈 때 집게 끝 최소 (경고용)
MIN_SCORE = 0.5

LETTERS = {"R": Color.RED, "G": Color.GREEN, "B": Color.BLUE}


def parse_order(text: str) -> list[Color]:
    letters = [ch for ch in text.upper() if not ch.isspace() and ch not in ",-"]
    bad = [ch for ch in letters if ch not in LETTERS]
    if bad or not letters:
        raise ValueError(f"R, G, B 로만 입력하세요 (예: RGBRGB). 잘못된 글자: {''.join(bad) or '없음'}")
    return [LETTERS[ch] for ch in letters]


class Tower(Moves):
    """사진 자세 · 블록 위로 가기 · 집기는 Moves(mission/moves.py), 여기는 탑에 놓기."""
    home_deg = PHOTO_DEG
    home_gripper = PHOTO_GRIPPER
    tx, ty = TOWER_X, TOWER_Y   # 탑 위치 (--home 이면 HOME_TOWER_XY 로 바꿈)
    # 탑에 놓을 때 쓸 손목(5번) 후보: 90° × 값. 앞에 있을수록 우선 (높이가 같으면).
    # 손목을 +90° 더 돌리면 집게 끝이 블록 중심보다 15mm 안쪽(로봇 쪽)에 와서 팔을 덜 뻗음 → 더 높이 올라감
    # (처짐 보정 후 (0,240): 0 → 최대 29mm, +90° → 36.5mm. 2층에 33mm 필요). 정육면체라 90° 돌려 놓아도 같음.
    # 지금은 --home 에서만 (0, 1, -1). 대회장은 시험 후에.
    place_rolls = (0,)

    # ── 탑에 놓기 ─────────────────────────────────────────────────────────────
    def level_heights(self, level: int):
        """(탑 위 이동 높이, 계산상 닿는 집게 끝 높이, 손목 값 k). 수직 자세로 안 되면 Unreachable.
        손목 후보(place_rolls) 중 가장 높이 올라가는 것을 고른다."""
        surface = CUBE_SIZE_MM * (level - 1)          # 아래 블록 윗면 (1층이면 판)
        touch = surface + mb.GRASP_Z                  # 든 블록 바닥이 surface에 닿는 집게 끝 높이
        need = touch + (APPROACH_CLEAR_L2 if level == 2 else APPROACH_CLEAR)
        best = None   # (이동 높이, k)
        for k in self.place_rolls:
            tz = self._travel_z_k(self.tx, self.ty, TOWER_YAW, k)
            if tz is None:
                continue
            try:
                self._grasp_q(self.tx, self.ty, touch + RELEASE_GAP, TOWER_YAW, k)
            except ik.Unreachable:
                continue
            if best is None or tz > best[0] + 0.25:
                best = (tz, k)
        if best is None or best[0] < need:
            got = f"최대 {best[0]:.0f}mm" if best else "닿지 않음"
            raise ik.Unreachable(f"{level}층: 수직 자세로는 탑 위 {need:.0f}mm까지 못 올라감 ({got})")
        return best[0], touch, best[1]

    tilted_placement = True
    PLACE_LEVELS = 2

    @staticmethod
    def block_bottom(q):
        # 면을 따라 집은 정육면체의 세 축을 바닥 법선에 투영한다.
        f = ik.fk(q)
        a, b = f["pointing"], f["open_dir"]
        center = f["tcp"] + ik.GRASP_OFFSET_MM * b - ik.SIDE_CENTER_BACK_MM * a
        extent = CUBE_SIZE_MM / 2 * (abs(a[2]) + abs(b[2]) + abs(a[0]*b[1] - a[1]*b[0]))
        return center[2] - extent

    def placement_paths(self, level):
        surface = (level - 1) * CUBE_SIZE_MM
        # 면이 수평에 가까운 자세부터 시도한다. 경로 전체를 계산한 뒤 움직인다.
        pitches = range(0, 91, 2) if level == 3 else (90, 0, 80, 10, 70, 20, 60, 30, 50, 40)
        for pitch in pitches:
            def pose(z):
                return ik.ik_side_grasp(self.tx, self.ty, z, 0.0,
                                        self.limits, alpha_deg=pitch)

            try:
                z = surface + 30.0
                entry = pose(z)
                lift = []
                lift_z = z
                while ik.fk(lift[-1] if lift else entry)["tcp"][2] < surface + CUBE_SIZE_MM + RETREAT_CLEAR_MM + 1:
                    lift_z += 3.0
                    lift.append(pose(lift_z))
                landing = []
                bottom = self.block_bottom(entry)
                while bottom > surface + 0.1:
                    z -= min(1.0, bottom - surface)
                    q = pose(z)
                    next_bottom = self.block_bottom(q)
                    if next_bottom >= bottom or next_bottom < surface - 0.1:
                        raise ik.Unreachable("기울어진 블록의 접촉 높이 계산 실패")
                    bottom = next_bottom
                    landing.append(q)
            except ik.Unreachable:
                continue
            if landing:
                yield pitch, entry, landing, lift, lift_z

    def placement_path_clear(self, start, end, surface):
        # 블록의 외접구로 관절 보간 중 판 및 기존 탑과의 간격을 확인한다.
        radius = math.sqrt(3) * CUBE_SIZE_MM / 2
        for i in range(41):
            q = {n: start[n] + (end[n] - start[n]) * i / 40 for n in ik.JOINTS}
            f = ik.fk(q)
            c = f["tcp"] + ik.GRASP_OFFSET_MM * f["open_dir"] - ik.SIDE_CENTER_BACK_MM * f["pointing"]
            # 현재 목표와 기준점 주변에 이미 쌓인 층을 모두 포함한다.
            dx = max(abs(c[0] - TOWER_X) - CUBE_SIZE_MM / 2 - TOWER_CLEARANCE_MARGIN_MM, 0)
            dy = max(TOWER_Y - UPPER_BACK_MM - c[1], c[1] - TOWER_Y) - CUBE_SIZE_MM / 2
            dy = max(dy - TOWER_CLEARANCE_MARGIN_MM, 0)
            if c[2] < radius or (math.hypot(dx, dy) < radius and c[2] < surface + radius):
                return False
        return True

    def place_tilted(self, level):
        if self.arm:
            self._sync_q()
        surface = (level - 1) * CUBE_SIZE_MM
        side = 1 if ik.fk(self.m.q)["tcp"][0] >= self.tx else -1
        for pitch, entry, landing, lift, lift_z in self.placement_paths(level):
            for sign in (side, -side):
                try:
                    approach = ik.ik_side_grasp(self.tx + sign * 55, self.ty, surface + 30.0,
                                                0.0, self.limits, alpha_deg=pitch)
                    exit_pose = ik.ik_side_grasp(self.tx - 15, self.ty,
                                                 lift_z, 0.0, self.limits, alpha_deg=pitch)
                    raised = lift[-1] if lift else entry
                    if any(ik.fk({n: raised[n] + (exit_pose[n] - raised[n]) * i / 40 for n in ik.JOINTS})
                           ["tcp"][2] < surface + CUBE_SIZE_MM + RETREAT_CLEAR_MM for i in range(41)):
                        continue
                except ik.Unreachable:
                    continue
                if not (self.placement_path_clear(self.m.q, approach, surface)
                        and self.placement_path_clear(approach, entry, surface)):
                    continue
                self.m._send(approach)
                self.m._send(entry)
                if not self.m.holding():
                    raise mb.StopRequested("하강 전 블록 놓침")
                speed = self.arm.speed if self.arm else self.m.speed
                try:
                    if self.arm:
                        self.arm.speed = min(speed, SLOW_SPEED_DEG)
                    self.m.speed = min(speed, SLOW_SPEED_DEG)
                    for q in landing:
                        self.check()
                        self._waypoint(q, "탑 위로 천천히 하강")
                    if self.arm:
                        self._sync_q()
                        gap = self.block_bottom(self.m.q) - surface
                        if abs(gap) > 1.5:
                            raise mb.StopRequested(f"놓기 높이 오차 {gap:+.1f}mm: 블록을 잡은 채 정지")
                    if not self.m.holding():
                        raise mb.StopRequested("하강 중 블록 놓침")
                    self.m.gripper(mb.GRIPPER_OPEN)
                    for q in [*reversed([entry] + landing[:-1]), *lift]:
                        self._waypoint(q, "놓은 뒤 위로 빠지기")
                finally:
                    if self.arm:
                        self.arm.speed = speed
                    self.m.speed = speed
                self.m._send(exit_pose)
                return f"성공 (계산 접촉 높이에서 놓음, 집게 {pitch}°)"
        raise mb.StopRequested(f"{level}층: 접촉 높이까지 내려놓을 경로가 없음")

    def place(self, level: int) -> str:
        if self.tilted_placement and level > self.PLACE_LEVELS:
            return self.place_tilted(level)
        m = self.m
        top, touch, k = self.level_heights(level)
        if self.tilted_placement and top < level * CUBE_SIZE_MM + RETREAT_CLEAR_MM:
            return self.place_tilted(level)
        if k:
            print(f"    ({level}층: 손목을 {90 * k:+d}° 더 돌려 놓음 → 탑 위 {top:.0f}mm까지 올라감)")
        q_top = self._grasp_q(self.tx, self.ty, top, TOWER_YAW, k)
        if self.avoid is not None:   # --home: 탑을 피해서 탑 위로 (블록을 든 채)
            # 탑 근처 여유 = 탑 위로 들어갈 때의 틈과 같게 (든 블록 바닥 ≥ 탑 꼭대기 + 틈 → 집게 끝 ≥ + GRASP_Z + 틈).
            # 기본(집게 끝 +10 = 블록 바닥 +5)은 2층(틈 3mm)에서 목표 자세부터 걸림
            gap = APPROACH_CLEAR_L2 if level == 2 else APPROACH_CLEAR
            self.safe_send(q_top, holding=True, yaw=TOWER_YAW, label=f"{level}층 탑 위로", clear=mb.GRASP_Z + gap)
        else:
            m._send(q_top, min_path_z=CARRY_MIN_Z, label=f"{level}층 탑 위로")
        if not m.holding():
            m.gripper(mb.GRIPPER_OPEN)
            return "옮기다 떨어뜨림"
        release = touch + RELEASE_GAP
        z, how = self.descend_until_contact(self.tx, self.ty, TOWER_YAW, top, release, touch,
                                            z_slow=min(top, touch + SLOW_FROM), use_load=False,
                                            slow_speed=SLOW_SPEED_DEG, roll_quarter=k)
        if not how.startswith("닿음"):
            how = f"블록 바닥 {RELEASE_GAP:.0f}mm 위에서 놓음 (집게 끝 {release:.0f}mm)"
        m.gripper(mb.GRIPPER_OPEN)
        self.retreat_up(top, TOWER_YAW, side_mm=0.0, roll_quarter=k)
        return f"성공 ({how}{f', 손목 {90 * k:+d}°' if k else ''})"


def skip_reason(c, color: Color, skipped, home_tower=None) -> str | None:
    """이 블록을 이번 층에 쓰지 않는 이유 (영어: 카메라 창에 한글이 안 나와서). 쓸 수 있으면 None.
    home_tower=(x, y) 이면 (--home) 구역 검사 대신 탑 중심 HOME_TOWER_EXCLUDE_MM 안의 블록만 뺀다."""
    p = c.pose
    if c.color != color:
        return "other colour"
    if home_tower is not None:
        if math.hypot(p.x_mm - home_tower[0], p.y_mm - home_tower[1]) < HOME_TOWER_EXCLUDE_MM:
            return f"tower (<{HOME_TOWER_EXCLUDE_MM:.0f}mm)"
    elif not any(s.contains(p.x_mm, p.y_mm) for s in MISSION_A_ZONE1):
        return "tower zone 60-120deg" if 60 <= p.bearing_deg <= 120 else "out of zone 1"
    if "partial" in c.flags:
        return "hidden (partial)"
    if c.score < MIN_SCORE:
        return f"low score {c.score:.2f}"
    if any(math.hypot(p.x_mm - sx, p.y_mm - sy) < CUBE_SIZE_MM for sx, sy in skipped):
        return "failed here before"
    return None


def placement_center(scene, p2w, built_levels):
    # 카메라가 보는 맨 위 블록이 3층 이상이면 이미 뒤로 옮겨져 있다.
    previous_y = TOWER_Y - (UPPER_BACK_MM if built_levels >= 3 else 0.0)
    center = (TOWER_X, previous_y)
    if built_levels == 0:
        return center
    nearest = math.inf
    for cube in scene.cubes:
        if cube.color not in LETTERS.values() or cube.score < MIN_SCORE or "partial" in cube.flags:
            continue
        x, y, _ = p2w.pixel_to_world(*cube.center_px, built_levels * CUBE_SIZE_MM)
        distance = math.hypot(x - TOWER_X, y - previous_y)
        if distance <= CENTER_RADIUS_MM and distance < nearest:
            center, nearest = (x, y), distance
    if built_levels == 2:
        return center[0], center[1] - UPPER_BACK_MM
    return center


def choose(scene, color: Color, skipped, home_tower=None):
    """현재 층에 쓸 수 있는 블록 중 경기장 오른쪽(+x)부터 집는다."""
    cands = [c for c in scene.cubes if skip_reason(c, color, skipped, home_tower) is None]
    return max(cands, key=lambda c: c.pose.x_mm, default=None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--order", help="쌓을 색 순서, 예: RGB, RGBRGG")
    ap.add_argument("--dry-run", action="store_true", help="로봇·카메라 없이 가짜 배치로 계산만")
    ap.add_argument("--seed", type=int, default=None, help="--dry-run 배치 번호")
    ap.add_argument("--speed", type=float, default=15.0, help="관절 최대 속도 (도/초, 기본 15)")
    ap.add_argument("--base-z", type=float, default=-17.5, help="판 윗면(z=0) 기준 베이스 바닥 높이. 집 책상 0")
    ap.add_argument("--home", action="store_true",
                    help="집 책상: --base-z 0 + 검출기 집 카메라 값(make_pairs_home.HOME_OVERRIDES)")
    ap.add_argument("--camera", type=int, default=1)
    ap.add_argument("--port")
    args = ap.parse_args()
    if not 0 < args.speed <= 40:
        sys.exit("--speed 는 0보다 크고 40 이하로 지정하세요.")
    try:
        order = parse_order(args.order or input("쌓을 색 순서 (예: RGBRGG): "))
    except ValueError as e:
        sys.exit(str(e))

    if args.home:
        args.base_z = 0.0   # 집: 판이 없어 블록과 로봇 바닥이 같은 높이
    ik.BASE_BOTTOM_Z = args.base_z
    print(f"베이스 바닥 z = {args.base_z} ({'집 책상' if args.base_z == 0 else '대회장: 판 윗면 = z 0'})")
    limits = ik.Limits.from_calibration()

    home_tower = HOME_TOWER_XY if args.home else None
    Tower.tilted_placement = not args.home
    Tower.tx, Tower.ty = HOME_TOWER_XY if args.home else (TOWER_X, TOWER_Y)
    Tower.place_rolls = (0,)
    if args.home:
        Tower.place_rolls = (0, 1, -1)   # 탑에 놓을 때 손목 0, ±90° 중 가장 높이 올라가는 것

    # 수직 자세로 몇 층까지 되는지 미리 계산
    probe = Tower(mb.Mover(None, limits, args.speed, None), None, None, limits, lambda: None)
    reachable = 0
    for level in range(1, len(order) + 1):
        if not args.home:
            probe.ty = TOWER_Y - (UPPER_BACK_MM if level >= 3 else 0.0)
        try:
            if probe.tilted_placement and level > probe.PLACE_LEVELS:
                if next(probe.placement_paths(level), None) is None:
                    raise ik.Unreachable("접촉 높이까지 하강할 자세가 없음")
            else:
                top, _, _ = probe.level_heights(level)
                if (probe.tilted_placement and top < level * CUBE_SIZE_MM + RETREAT_CLEAR_MM
                        and next(probe.placement_paths(level), None) is None):
                    raise ik.Unreachable("놓은 뒤 탑 위로 빠질 높이 부족")
            reachable = level
        except ik.Unreachable as e:
            print(f"※ {level}층 놓기 불가: {e}")
            break
    if args.home:
        print(f"탑 (집): ({Tower.tx:.1f}, {Tower.ty:.1f}), 블록 방향 {TOWER_YAW:.0f}° | 구역 상관없이 집기 "
              f"(탑 중심 {HOME_TOWER_EXCLUDE_MM:.0f}mm 안 제외) | 탑에 놓은 뒤 기본 자세로 안 돌아감")
    else:
        print(f"대회 탑 ({TOWER_X}, {TOWER_Y}) mm: 놓은 뒤 탑 위 {RETREAT_CLEAR_MM:.0f}mm 이상 상승 후 이탈")
    print(f"요청 {len(order)}층 중 놓기 자세 검사 통과: {reachable}층")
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
        if not args.home:
            p2w.camera_xyz_mm = (-13.1, 131.4, 601.0)  # 대회장 렌즈 중심, 판 윗면 기준
        cam = Camera(args.camera, *p2w.image_size)
        # --home: 검출기도 집 카메라 값 (make_pairs_home.HOME_OVERRIDES — 좌표쌍을 찍을 때와 같은 설정)
        from mission.make_pairs_home import HOME_OVERRIDES
        source = make_detector(cam, HOME_OVERRIDES if args.home else None)[0]
        print(f"좌표쌍: {p2w.name}")

    view = None
    if cam is not None:   # 실시간 카메라 창 (표시만 함)
        from mission.live_view import LiveView
        view = LiveView(cam, "mission 1")
        view.start()

    def show(scene=None, marks=None, target=None, status=None):
        if view is not None:
            view.update(scene, marks, target, status)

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

    m = mb.Mover(arm, limits, args.speed, check)
    tower = Tower(m, arm, cal, limits, check)
    if args.home:   # --home: 이동할 때 탑을 피함 (탑 높이는 쌓을 때마다 갱신)
        tower.avoid = (tower.tx, tower.ty, 0.0)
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
            m.q = dict(tower.home_deg)
            print("[dry-run] 로봇·카메라 없이 계산만 합니다.\n")

        at_home = True   # 지금 기본 자세인가 (아니면 탑 위에서 바로 다음 블록으로: --home)
        for level, color in enumerate(order, start=1):
            skipped: list[tuple[float, float]] = []
            placed = False
            while not placed:
                # 블록을 못 찾으면 기본 자세로 비켜서 1초마다 다시 본다.
                looks = 0
                while True:
                    check()
                    show(status=f"level {level}: looking for {color.value}"
                         + (f" (retry {looks})" if looks else ""))
                    scene = localize(source.get_scene(), p2w)
                    cube = choose(scene, color, skipped, home_tower)
                    marks = {id(c): skip_reason(c, color, skipped, home_tower) for c in scene.cubes}
                    show(scene, marks, cube, f"level {level}: " + (f"picking {color.value}" if cube else
                                                                   f"no usable {color.value} block"))
                    if cube is not None:
                        break
                    looks += 1
                    if looks == 1:   # 처음 못 찾았을 때만 목록 출력
                        where = "보이는 곳" if args.home else "구역 1"
                        print(f"[{level}층] {color.value} 블록을 {where}에서 찾지 못함. 카메라가 본 블록:")
                        for c in scene.cubes:
                            p = c.pose
                            print(f"     {c.color.value:7} ({p.x_mm:6.0f}, {p.y_mm:6.0f})  {p.bearing_deg:4.0f}°  "
                                  f"r{p.r_mm:4.0f}  → {marks[id(c)]}")
                        if not scene.cubes:
                            print("     (없음)")
                    if args.dry_run:     # 가짜 배치는 바뀌지 않으니 다시 봐도 같음
                        break
                    if not at_home:
                        print("  → 팔이 가릴 수 있으니 기본 자세로 비켜서 다시 찾기")
                        tower.go_photo()
                        at_home = True
                    else:
                        if looks % 5 == 0:
                            print(f"  … 아직 못 찾음 ({looks}번째). 블록 위치·색을 확인하세요 (q = 정지)")
                        time.sleep(1.0)
                if cube is None:
                    print(f"[{level}층] {color.value} 블록 없음 → 중단")
                    break
                p = cube.pose
                if not args.home:
                    tower.tx, tower.ty = placement_center(scene, p2w, len(built))
                    print(f"[{level}층] 놓을 중심 ({tower.tx:.1f}, {tower.ty:.1f}) mm")
                tower.obstacles = [
                    (c.pose.x_mm + PICK_DX_MM, c.pose.y_mm, c.pose.yaw_deg or 0.0,
                     c.color in (Color.WOOD, Color.UNKNOWN))
                    for c in scene.cubes if c is not cube and c.pose is not None
                ]
                yaw = p.yaw_deg or 0.0
                label = f"[{level}층] {color.value} (x={p.x_mm:.0f}, y={p.y_mm:.0f}, yaw={yaw:.0f})"
                try:
                    if not tower.pick(p.x_mm, p.y_mm, yaw, from_photo=at_home):
                        print(f"{label}: 놓침 → 같은 층의 {color.value} 블록을 다시 인식해 집기")
                        tower.go_photo()      # 팔이 블록 위에 떠서 카메라를 가리므로 기본 자세로
                        at_home = True
                        continue
                    result = tower.place(level)
                except ik.Unreachable as e:
                    print(f"{label}: 건너뜀 — {e}")
                    skipped.append((p.x_mm, p.y_mm))
                    tower.go_photo()
                    at_home = True
                    continue
                elapsed = (time.monotonic() - t0[0]) if t0[0] else m.est_s
                print(f"[{elapsed:6.1f}s] {label}: {result}")
                placed = result.startswith("성공")
                if args.dry_run and placed:
                    source.remove(cube)
                if args.home and placed:
                    at_home = False           # 탑 위에 떠 있는 채로 다음 블록을 봄
                else:
                    tower.go_photo()
                    at_home = True
            if not placed:
                break
            built.append(color)
            if tower.avoid is not None:
                tower.avoid = (tower.tx, tower.ty, CUBE_SIZE_MM * len(built))   # 탑 꼭대기 높이 갱신

    except mb.StopRequested as e:
        print(f"\n정지: {e}")
    except Exception as e:  # 막힘 · 통신 오류 등
        print(f"\n오류로 정지: {e}")
    finally:
        if arm:
            arm.hold_here()
            arm.close()
            print("현재 자세에서 멈춤 (토크 유지). ⚠️ 끄려면 팔을 받치고: python go_zero.py --release")
        if view is not None:
            view.stop()
        if cam is not None:
            cam.release()

    print(f"\n결과: {len(built)}층 처리 {''.join(c.value[0].upper() for c in built)}")
    if args.dry_run:
        print(f"예상 소요 시간: {m.est_s:.0f}초 (속도 {args.speed}°/s)")
    if m.warnings:
        print("\n⚠️ 경로 경고:", *m.warnings, sep="\n  ")


if __name__ == "__main__":
    main()
