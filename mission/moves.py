"""미션 1 · 2 공통 동작: 기본 자세, 블록 위로 가기, 블록 집기.

기본 자세 = 사용자가 정한 접은 자세 그대로 (MISSION_HOME_DEG). 그 자세로 바로 돌아가고, 바로 나간다.
⚠️ 1번을 크게 돌리는 자세·경로를 넣지 말 것: 로봇 옆에 팔 고정 막대가 있다.
arm=None 이면 dry-run (모터 없이 계산만).
"""

from __future__ import annotations

import mission  # noqa: F401
import ik
import mission_b as mb

# 미션 1·2의 기본 자세 (사진 찍을 때 돌아오는 자세) = 사용자가 처음 정한 접은 자세 (2026-11-28).
# make_pairs 는 따로 자기 기본 자세(make_pairs.PHOTO_DEG)를 씀.
# ⚠️ 1번을 크게 돌리는 자세로 바꾸지 말 것: 로봇 옆에 팔 고정 막대가 있다.
MISSION_HOME_DEG = {"shoulder_pan": -7.47, "shoulder_lift": -108.70, "elbow_flex": 87.56,
                    "wrist_flex": 86.81, "wrist_roll": -21.49}

SAFE_R = 160.0                       # 블록을 들고 멀리 옮길 때 지나가는 반경 (수직 자세 최대 높이가 가장 높은 곳)
CARRY_MIN_Z = 25.0 + 5.0 + mb.GRASP_Z  # 든 블록 바닥이 다른 블록(25mm)보다 5mm 위 = 집게 끝 35mm (경고 기준)

# ── 놓기: 닿을 때까지 천천히 내려가기 ─────────────────────────────────────────────
SLOW_STEP = 1.0        # 천천히 내려갈 때 한 번에 [mm]
LOAD_JOINTS = ("shoulder_lift", "elbow_flex", "wrist_flex")
LOAD_JUMP_PCT = 8.0    # 세 관절 부하 변화의 합이 이만큼(%) 넘으면 닿은 것  ※ 실측으로 조정
LAG_DEG = 1.5          # 관절이 명령 각도를 이만큼 못 따라오면 닿은 것 (뒤처짐)
SLOW_SPEED = 3.0       # 느린 구간(z_slow 아래) 관절 속도 [도/초]
ADDR_PRESENT_LOAD = (60, 2)   # STS3215: 0~1000 = 0~100%, 10번 비트 = 방향
# ── 놓은 뒤: 옆으로 비켜 올라오기 ───────────────────────────────────────────────
# ── 집기: 손목(5번) 각도 후보 ─────────────────────────────────────────────────────
# 0 = 지금까지와 같음. 못 집을 때만 ±90° 더 돌려 고정 집게를 블록의 다른 면에 댐 (경기장 끝 블록).
# 180°는 쓰지 않음 (옆면이면 반경 ~247까지 닿아서 충분, 5번 실제 각도 ±135° 이내)
ROLL_CHOICES = (0, 1, -1)
# 집으러 갈 때만: 카메라가 준 블록 위치에서 x를 이만큼 더 가서 잡음 (2026-11-29 실측: 왼쪽으로 조금 더 가야 잡힘)
# 옮기기 · 놓기에는 안 들어감
PICK_DX_MM = -5.0
# ── 탑 피하기 (Moves.avoid 가 있을 때만 = 미션 1 --home) ────────────────────────────
AVOID_R_HOLD = 50.0    # 블록을 들고 있을 때 집게 끝이 탑 중심에서 이만큼 안이면 위험 (든 블록 33 + 탑 18)
AVOID_R_EMPTY = 40.0   # 빈 손일 때
AVOID_CLEAR = 10.0     # 탑 꼭대기보다 이만큼 위로 지나가면 괜찮음
AVOID_INNER = 70.0     # 돌아갈 때 탑보다 이만큼 안쪽(로봇 쪽) 반경으로
RETREAT_SIDE_MM = 6.0  # 그리퍼가 열리는 반대 방향으로 이만큼 옮긴 뒤 올라감 (고정 집게가 블록 옆면을 긁지 않게)
# ── 다른 블록 피하기 (Moves.obstacles 가 있을 때만 = 미션 2) ─────────────────────────
# obstacles = [(x, y, yaw, 나무?), ...] 판 위 다른 블록 중심·방향. 나무(·색 모름)는 절대 건드리면 안 되는 블록.
OBST_TOP = 25.0        # 다른 블록 윗면 높이 (판 위)
OBST_R = 17.7          # 블록 중심에서 모서리까지 (돌아가 있어도 이 원 안) — 옮길 때 검사용
OBST_HALF = 12.5      # 블록 반 변 — 집을 때 집게 검사는 실제 사각형(방향 포함)으로
# 집기: 내려갈 때 집게가 옆 블록에 닿지 않게 손목 0, ±90° 중 고름. 집게 크기는 추정값 → 실측하면 고칠 것
JAW_T = 8.0            # 집게 두께 (블록 면에서 바깥쪽으로)
JAW_W = 24.0           # 집게 폭 (닫히는 방향에 수직)
JAW_GAP = 15.0         # 벌렸을 때(GRIPPER_OPEN) 움직이는 집게와 블록 면 사이
JAW_MARGIN = 3.0       # 집게와 옆 블록 모서리 사이 최소 여유
# 벽 근처 블록: 블록 중심이 벽에서 이만큼 안이면, 집게가 벽과 나란한 방향으로 닫히는 손목만 씀
# (집게 크기 계산 대신 규칙으로: 2026-11-29 실측 — 벽 옆 블록을 벽 쪽으로 닫게 잡으면 집게가 벽에 막힘)
WALL_NEAR_MM = 60.0
# 옮기기: 다른 블록 근처를 지날 때 든 블록 바닥(빈손이면 집게 끝)이 블록 윗면 + PASS_CLEAR 보다 높게
PASS_CLEAR = 10.0
PASS_R_HOLD = 45.0     # 든 블록 중심이 다른 블록 중심에서 이만큼 안이면 '위를 지나감' (17.7 + 17.7 + 여유)
PASS_R_EMPTY = 40.0    # 빈손: 집게 끝 기준
PASS_IGNORE_R = 25.0   # 출발점 · 도착점 근처는 검사 안 함 (거기서는 수직으로 오르내림)
PASS_STEP = 20.0       # 높은 길: 이 간격(mm)마다 그 자리에서 갈 수 있는 가장 높은 곳으로


def read_load(arm, name: str) -> float:
    """현재 부하 [%] (부호 = 방향)."""
    from go_zero import read_any
    v = read_any(arm.packet, arm.port, arm.ids[name], ADDR_PRESENT_LOAD)
    return (-1 if v & 0x400 else 1) * (v & 0x3FF) / 10.0


class Moves:
    home_deg = MISSION_HOME_DEG
    home_gripper = mb.GRIPPER_OPEN
    # 탑 피하기 (미션 1 --home 만): (탑 x, 탑 y, 탑 꼭대기 z). None 이면 피하지 않음 (지금까지와 같음)
    avoid: tuple[float, float, float] | None = None
    # 다른 블록 피하기 (미션 2): [(x, y, yaw, 나무?), ...]. 비어 있으면 피하지 않음 (지금까지와 같음)
    obstacles: list = []
    # 벽 피하기 (미션 2): [(이름, 중심 x, 중심 y, 방향°, 반 길이 u, 반 길이 v), ...] 사각형. 잡을 때 집게가 닿지 않게
    walls: list = []

    def __init__(self, m: mb.Mover, arm, cal, limits, check):
        self.m, self.arm, self.cal, self.limits, self.check = m, arm, cal, limits, check

    def _sync_q(self):
        from go_zero import to_deg
        self.m.q = {n: to_deg(self.arm.present(n), self.cal[n]) for n in ik.JOINTS}

    # ── 탑 피하기 ─────────────────────────────────────────────────────────────────
    def _path_hits(self, q_a, q_b, radius, clear=AVOID_CLEAR) -> bool:
        """관절 보간 경로(40등분)에서 집게 끝이 탑 중심 radius 안을 탑 꼭대기 + clear 보다 낮게 지나가나."""
        import math
        if self.avoid is None:
            return False
        tx, ty, top = self.avoid
        for s in range(1, 41):
            p = ik.tcp_est({n: q_a[n] + (q_b[n] - q_a[n]) * s / 40 for n in ik.JOINTS})
            if math.hypot(p[0] - tx, p[1] - ty) < radius and p[2] < top + clear:
                return True
        return False

    def _detour_qs(self, q_goal, yaw) -> list:
        """탑을 안쪽(로봇 쪽)으로 돌아가는 중간 자세들: 지금 자리에서 위로 → 탑보다 AVOID_INNER 안쪽 반경으로 →
        그 반경을 따라 목표 방향까지. 각 점은 그 자리에서 갈 수 있는 가장 높은 곳(65mm 이하)."""
        import math
        tx, ty, _ = self.avoid
        t0, t1 = ik.fk(self.m.q)["tcp"], ik.fk(q_goal)["tcp"]
        r_in = math.hypot(tx, ty) - AVOID_INNER
        if r_in < 95.0:                       # 너무 가까우면 바깥으로
            r_in = math.hypot(tx, ty) + AVOID_INNER
        a0, a1 = math.atan2(t0[1], t0[0]), math.atan2(t1[1], t1[0])
        da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
        n = max(1, math.ceil(abs(math.degrees(da)) / 15.0))
        pts = [(float(t0[0]), float(t0[1]))] + [(r_in * math.cos(a0 + da * i / n), r_in * math.sin(a0 + da * i / n))
                                                for i in range(0, n + 1)]
        qs = []
        for x, y in pts:
            top = self._travel_z_tcp(x, y, yaw)
            if top is None:
                raise ik.Unreachable(f"탑을 피해 돌아갈 경로 ({x:.0f}, {y:.0f})에 닿지 않음")
            qs.append(ik.ik_topdown(x, y, top, yaw, self.limits))
        return qs

    def _travel_z_tcp(self, x, y, yaw) -> float | None:
        """집게 끝 (x, y) 위에서 갈 수 있는 가장 높은 곳 - 2 (65mm 이하)."""
        def ok(z):
            try:
                ik.ik_topdown(x, y, z, yaw, self.limits)
                return True
            except ik.Unreachable:
                return False
        if ok(mb.TRAVEL_Z_MAX):
            return mb.TRAVEL_Z_MAX
        if not ok(mb.GRASP_Z):
            return None
        lo, hi = mb.GRASP_Z, mb.TRAVEL_Z_MAX
        for _ in range(12):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if ok(mid) else (lo, mid)
        return max(mb.GRASP_Z, lo - 2.0)

    def safe_send(self, q_goal, *, holding: bool, yaw: float = 0.0, label="", gripper=None, settle=0.15,
                  clear: float = AVOID_CLEAR):
        """q_goal 로 이동. 탑(avoid)에 걸리면 탑을 안쪽으로 돌아서 간다. avoid 가 없으면 바로 간다.
        clear: 탑 근처에서 집게 끝이 탑 꼭대기보다 이만큼 위여야 함 (기본 AVOID_CLEAR. 미션 1 2층은 더 작게)"""
        radius = AVOID_R_HOLD if holding else AVOID_R_EMPTY
        if self._path_hits(self.m.q, q_goal, radius, clear):
            print(f"    ({label}: 탑을 피해 안쪽으로 돌아감)")
            for q in self._detour_qs(q_goal, yaw):
                if self._path_hits(self.m.q, q, radius, clear):
                    raise ik.Unreachable(f"{label}: 탑을 피해 갈 경로를 못 찾음")
                self._waypoint(q, label, gripper)
                gripper = None
            if self._path_hits(self.m.q, q_goal, radius, clear):
                raise ik.Unreachable(f"{label}: 탑을 피해 갈 경로를 못 찾음")
        self.m._send(q_goal, settle=settle, label=label, gripper=gripper)

    def go_photo(self):
        """기본 자세(self.home_deg, 보통 MISSION_HOME_DEG)로 바로 돌아가기. 그리퍼는 벌림.
        탑 피하기(avoid)가 켜져 있으면 탑에 걸리는 경로는 돌아서 간다."""
        if self.avoid is not None and self._path_hits(self.m.q, self.home_deg, AVOID_R_EMPTY):
            print("    (기본 자세로: 탑을 피해 안쪽으로 돌아감)")
            for q in self._detour_qs(self.home_deg, 0.0):
                self._waypoint(q, "기본 자세로")
        if self.arm is None:
            self.m._send(dict(self.home_deg))
            return
        raw = {n: self.arm.deg_to_raw(n, self.home_deg[n]) for n in ik.JOINTS}
        self.arm.move_together({**raw, "gripper": self.arm.gripper_to_raw(self.home_gripper)}, self.check)
        self._sync_q()

    def go_above(self, x, y, z, yaw):
        """기본 자세에서 (x, y) 위로 바로 가기. 그리퍼는 벌림."""
        self.m.pose(x, y, z, yaw, gripper=mb.GRIPPER_OPEN)

    def descend_until_contact(self, x, y, yaw, z_from, z_bottom, touch, *, z_slow=None, use_load=True,
                              slow_speed=SLOW_SPEED, roll_quarter=0):
        """(x, y) = 블록 중심. 집게 끝 z_from에서 z_bottom까지 수직으로 내려가며 닿음을 본다.
        - z_slow 없음: 처음부터 1mm씩, 지금 속도로 (미션 1)
        - z_slow 있음: z_slow 위는 10mm씩 지금 속도, z_slow 아래는 1mm씩 slow_speed [도/초] 로 (make_pairs)
        닿음 = 뒤처짐(LAG_DEG) 초과, use_load면 부하(LOAD_JUMP_PCT) 초과도. 전 구간 처짐 보정 끔 (닿았을 때 더 밀지 않게).
        touch = 계산상 닿는 집게 끝 높이 (출력용). roll_quarter = 손목 90° × 값 (ik_grasp 와 같음).
        반환 (멈춘 집게 끝 z, 설명)."""
        import time
        if self.arm is None:
            self._vertical_k(x, y, z_from, touch, yaw, roll_quarter)
            return touch, "dry-run: 계산 높이에서 놓음"
        arm = self.arm
        normal_speed = arm.speed
        time.sleep(0.15)
        base = {n: read_load(arm, n) for n in LOAD_JOINTS} if use_load else {}
        z, log = z_from, []
        try:
            while z > z_bottom:
                self.check()
                slow = z_slow is None or z <= z_slow + 1e-6
                step = SLOW_STEP if slow else min(mb.DESCENT_STEP, z - z_slow)
                arm.speed = slow_speed if (slow and z_slow is not None) else normal_speed
                z_next = max(z_bottom, z - step)
                try:
                    q = ik.ik_grasp(x, y, z_next, yaw, self.limits, roll_quarter=roll_quarter)
                except ik.Unreachable:
                    break
                z = z_next
                goal = {n: arm.deg_to_raw(n, q[n]) for n in ik.JOINTS}
                arm.move_together(goal, self.check, settle=0.05, correct=False)
                self.m.q = q
                jump = sum(abs(read_load(arm, n) - base[n]) for n in LOAD_JOINTS) if use_load else 0.0
                lag = max(abs(arm.present(n) - goal[n]) * 360 / 4095 for n in LOAD_JOINTS)
                if slow:
                    log.append(f"{z:.0f}:{jump:.0f}%/{lag:.1f}°" if use_load else f"{z:.0f}:{lag:.1f}°")
                if (use_load and jump > LOAD_JUMP_PCT) or lag > LAG_DEG:
                    if log:
                        print(f"    기록 (집게 끝 높이:{'부하변화/' if use_load else ''}뒤처짐) {' '.join(log)}")
                    return z, (f"닿음 감지 z={z:.1f} (계산 {touch:.1f})"
                               + (f", 부하 +{jump:.0f}%" if use_load else "") + f", 뒤처짐 {lag:.1f}°")
        finally:
            arm.speed = normal_speed
        if log:
            print(f"    기록 (집게 끝 높이:{'부하변화/' if use_load else ''}뒤처짐) {' '.join(log)}")
        return z, f"⚠️ 감지 없이 z={z:.1f}까지 내려와 놓음 (계산 {touch:.1f}) → 기준값 확인 필요"

    def retreat_up(self, top_z, yaw, side_mm: float = RETREAT_SIDE_MM, roll_quarter=0):
        """그리퍼를 연 뒤: 지금 높이에서 집게 끝을 '그리퍼가 열리는 반대 방향'으로 side_mm 옮기고
        (고정 집게가 블록 옆면에서 떨어짐) → 그 자리에서 수직으로 top_z까지 올라간다.
        roll_quarter: 쓰지 않음 (예전 호출과 맞추려고 남겨 둠).
        5번(손목 회전)은 빠지고 올라가는 동안 지금 각도 그대로 둔다: 자리마다 손목 각도를 새로 고르면
        블록이 팔 방향과 45°일 때 바닥에서 손목이 90° 가까이 돌아 방금 놓은 블록을 긁음 (make_pairs P8, 2026-11-29).
        손목은 그 뒤 기본 자세 등으로 갈 때(위에서) 돈다."""
        import math
        m = self.m
        f = ik.fk(m.q)
        tcp, od = ik.tcp_est(m.q), f["open_dir"][:2]   # 지금 실제 높이 (fk 그대로면 처짐 보정이 두 번 들어감)
        n = math.hypot(od[0], od[1])
        x, y, z = tcp[0] - side_mm * od[0] / n, tcp[1] - side_mm * od[1] / n, tcp[2]
        roll = m.q["wrist_roll"]
        m._send(ik.ik_topdown_roll(x, y, z, roll, self.limits), settle=0.1)

        def ok(zz):
            try:
                ik.ik_topdown_roll(x, y, zz, roll, self.limits)
                return True
            except ik.Unreachable:
                return False
        while top_z > z + 1 and not ok(top_z):   # 비킨 자리에서는 조금 덜 올라갈 수 있음
            top_z -= 1.0
        steps = max(1, math.ceil((top_z - z) / mb.DESCENT_STEP))
        for i in range(1, steps + 1):
            zi = z + (top_z - z) * i / steps
            m._send(ik.ik_topdown_roll(x, y, zi, roll, self.limits), settle=0.0 if i < steps else 0.15)

    # ── 손목(5번) 90° 선택: 경기장 끝 블록 ─────────────────────────────────────────
    def _grasp_q(self, x, y, z, yaw, k=0):
        return ik.ik_grasp(x, y, z, yaw, self.limits, roll_quarter=k)

    def _travel_z_k(self, x, y, yaw, k) -> float | None:
        """roll_quarter=k 일 때 (x, y) 위 이동 높이 = min(상한, 갈 수 있는 최대 높이 - 2). 바닥에서도 안 되면 None.
        같은 자리(0.5mm · 0.5° 단위)는 한 번만 계산해서 기억 (계산 시간 줄이기)."""
        key = (round(x * 2), round(y * 2), round(yaw * 2), k, ik.BASE_BOTTOM_Z)
        cache = self.__dict__.setdefault("_tz_cache", {})
        if key not in cache:
            cache[key] = self._travel_z_k_calc(x, y, yaw, k)
        return cache[key]

    def _travel_z_k_calc(self, x, y, yaw, k) -> float | None:
        def ok(z):
            try:
                self._grasp_q(x, y, z, yaw, k)
                return True
            except ik.Unreachable:
                return False
        if ok(mb.TRAVEL_Z_MAX):
            return mb.TRAVEL_Z_MAX
        if not ok(mb.GRASP_Z):
            return None
        lo, hi = mb.GRASP_Z, mb.TRAVEL_Z_MAX
        for _ in range(12):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if ok(mid) else (lo, mid)
        return max(mb.GRASP_Z, lo - 2.0)

    def choose_roll(self, x, y, yaw):
        """손목 후보 0, +90°, -90° 중 집을 수 있는 첫 번째 (0이 되면 지금과 똑같음). 반환 (k, 이동 높이).
        obstacles 가 있으면(미션 2): 내려갈 때 집게가 옆 블록에 닿지 않는 손목을 고른다.
        나무 블록에 닿지 않는 손목이 없으면 Unreachable (그 블록은 건너뜀)."""
        ok = []
        for k in ROLL_CHOICES:
            tz = self._travel_z_k(x, y, yaw, k)
            if tz is not None and tz >= mb.GRASP_Z + 10:
                ok.append((k, tz))
        if not ok:
            raise ik.Unreachable(f"({x:.0f}, {y:.0f}) 위로 내려갈 여유 높이가 없음 (손목 0, ±90° 모두)")
        near = [w for w in self.walls if self._rect_dist(x, y, *w[1:]) < WALL_NEAR_MM]
        if near:   # 벽 근처: 집게가 모든 근처 벽과 나란히 닫히는 손목만 (없으면 아래 여유 계산으로)
            par = [(k, tz) for k, tz in ok if all(self._parallel_to(x, y, yaw, k, w) for w in near)]
            if not par and len(near) > 1:   # 두 벽 모퉁이: 더 가까운 벽 규칙만 따름
                near = [min(near, key=lambda w: self._rect_dist(x, y, *w[1:]))]
                par = [(k, tz) for k, tz in ok if self._parallel_to(x, y, yaw, k, near[0])]
            if par:
                if par[0][0] != ok[0][0]:
                    names = ", ".join(w[0] for w in near)
                    print(f"    ({names} 옆 블록: 집게가 벽과 나란히 닫히게 손목을 {90 * par[0][0]:+d}° 더 돌려 잡음)")
                ok = par
            else:
                print(f"    ⚠️ 벽 모퉁이 블록: 모든 벽과 나란히 닫히는 손목이 없음 → 가장 여유 있는 쪽으로")
        if not self.obstacles and not self.walls:
            return ok[0]
        scored = [(k, tz, self._jaw_clearance(x, y, yaw, k, wood_only=True), self._jaw_clearance(x, y, yaw, k))
                  for k, tz in ok]
        good = [sc for sc in scored if sc[2] >= JAW_MARGIN]
        if not good:
            raise ik.Unreachable(f"({x:.0f}, {y:.0f}): 어느 손목으로 잡아도 집게가 나무 블록에 닿음 "
                                 f"(여유 최대 {max(sc[2] for sc in scored):.0f}mm)")
        best = next((sc for sc in good if sc[3] >= JAW_MARGIN), max(good, key=lambda sc: sc[3]))
        if best[0] != ok[0][0]:
            print(f"    (옆 블록·벽을 피해 손목을 {90 * best[0]:+d}° 더 돌려 잡음, 집게 여유 {best[3]:.0f}mm)")
        elif best[0]:
            print(f"    (경기장 끝 블록: 손목을 {90 * best[0]:+d}° 더 돌려 잡음)")
        elif best[3] < JAW_MARGIN:
            print(f"    ⚠️ 집게가 옆 색 블록이나 벽과 가까움 (여유 {best[3]:.0f}mm)")
        return best[0], best[1]

    @staticmethod
    def _rect_dist(px, py, cx, cy, ang, hu, hv) -> float:
        """점 (px, py)와 사각형(중심, 방향°, 반 길이 u·v) 사이 거리 (안쪽이면 음수)."""
        import math
        c, s_ = math.cos(math.radians(-ang)), math.sin(math.radians(-ang))
        u = (px - cx) * c - (py - cy) * s_
        v = (px - cx) * s_ + (py - cy) * c
        du, dv = abs(u) - hu, abs(v) - hv
        return math.hypot(max(du, 0.0), max(dv, 0.0)) if (du > 0 or dv > 0) else max(du, dv)

    def _parallel_to(self, x, y, yaw, k, wall) -> bool:
        """손목 k로 잡을 때 집게 닫히는 방향(open_dir)이 벽의 긴 방향과 나란한가 (45° 안)."""
        import math
        _, cx, cy, ang, hu, hv = wall
        long_ang = math.radians(ang if hu >= hv else ang + 90.0)
        o = ik.fk(self._grasp_q(x, y, mb.GRASP_Z, yaw, k))["open_dir"]
        n = math.hypot(o[0], o[1])
        return abs(o[0] / n * math.cos(long_ang) + o[1] / n * math.sin(long_ang)) >= math.cos(math.radians(45))

    def _jaw_clearance(self, x, y, yaw, k, wood_only=False) -> float:
        """(x, y) 블록을 손목 k로 집으러 내려갈 때, 벌린 집게 두 개와 옆 블록(사각형) 사이 가장 가까운 거리.
        고정 집게 = 블록 중심에서 -open_dir 쪽, 움직이는 집게 = +open_dir 쪽으로 JAW_GAP 더 벌어짐."""
        import math
        f = ik.fk(self._grasp_q(x, y, mb.GRASP_Z, yaw, k))
        ox, oy = f["open_dir"][0], f["open_dir"][1]
        n = math.hypot(ox, oy)
        ox, oy = ox / n, oy / n
        px, py = -oy, ox
        pts = []
        for a in (-JAW_W / 2, -JAW_W / 4, 0.0, JAW_W / 4, JAW_W / 2):
            for d in (12.5, 12.5 + JAW_T / 2, 12.5 + JAW_T):                                 # 고정 집게
                pts.append((x - d * ox + a * px, y - d * oy + a * py))
            for d in (12.5 + JAW_GAP, 12.5 + JAW_GAP + JAW_T / 2, 12.5 + JAW_GAP + JAW_T):  # 움직이는 집게
                pts.append((x + d * ox + a * px, y + d * oy + a * py))
        rects = [(bx, by, byaw, OBST_HALF, OBST_HALF) for bx, by, byaw, wood in self.obstacles
                 if wood or not wood_only]
        if not wood_only:   # 벽은 '색 블록'처럼: 피할 수 있으면 피하고, 안 되면 가장 여유 있는 쪽 (건너뛰지 않음)
            rects += [(cx, cy, ang, hu, hv) for _, cx, cy, ang, hu, hv in self.walls]
        best = math.inf
        for bx, by, byaw, hu, hv in rects:
            c, s_ = math.cos(math.radians(-byaw)), math.sin(math.radians(-byaw))
            for qx, qy in pts:
                u = (qx - bx) * c - (qy - by) * s_          # 사각형 기준 좌표
                v = (qx - bx) * s_ + (qy - by) * c
                du, dv = abs(u) - hu, abs(v) - hv
                d = math.hypot(max(du, 0.0), max(dv, 0.0)) if (du > 0 or dv > 0) else max(du, dv)
                best = min(best, d)
        return best

    # ── 다른 블록 위를 지날 때 충분히 높이 ─────────────────────────────────────────
    def _centre_now(self, q):
        """각도 q일 때 ik_grasp 기준 블록 중심 (집게 끝 + GRASP_OFFSET × 벌어지는 방향) xy."""
        t, f = ik.tcp_est(q), ik.fk(q)
        return t[0] + ik.GRASP_OFFSET_MM * f["open_dir"][0], t[1] + ik.GRASP_OFFSET_MM * f["open_dir"][1]

    def _pass_hits(self, q_a, q_b, holding: bool):
        """관절 보간 경로(20등분)에서 다른 블록 위를 낮게 지나가면 그 설명, 아니면 None.
        든 블록: 블록 바닥(집게 끝 - GRASP_Z)이 OBST_TOP + PASS_CLEAR 보다 높아야. 빈손: 집게 끝."""
        import math
        if not self.obstacles:
            return None
        a, b = self._centre_now(q_a), self._centre_now(q_b)
        for s in range(1, 21):
            q = {n: q_a[n] + (q_b[n] - q_a[n]) * s / 20 for n in ik.JOINTS}
            t = ik.tcp_est(q)
            if holding:
                cx, cy = self._centre_now(q)
                low, radius = t[2] - mb.GRASP_Z, PASS_R_HOLD
            else:
                cx, cy, low, radius = t[0], t[1], t[2], PASS_R_EMPTY
            if min(math.hypot(cx - a[0], cy - a[1]), math.hypot(cx - b[0], cy - b[1])) < PASS_IGNORE_R:
                continue
            for bx, by, _, wood in self.obstacles:
                if math.hypot(cx - bx, cy - by) < radius and low < OBST_TOP + PASS_CLEAR:
                    kind = "나무" if wood else "색"
                    return f"{kind} 블록 ({bx:.0f}, {by:.0f}) 위를 {low:.0f}mm로 지나감"
        return None

    def _high_route(self, x, y, z, yaw, k, holding, label, gripper=None):
        """다른 블록 위를 낮게 지나가지 않는 길: 안전 반경 SAFE_R 까지 들어와 → 그 반경을 돌고 → 목표로 나감.
        PASS_STEP 마다 그 자리에서 갈 수 있는 가장 높은 곳(65mm 이하)을 지나고, 목표 위에서 수직으로 z까지."""
        import math
        m = self.m
        x0, y0 = self._centre_now(m.q)
        r0, a0 = math.hypot(x0, y0), math.atan2(y0, x0)
        r1, a1 = math.hypot(x, y), math.atan2(y, x)
        da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
        pts = []
        n_in = max(1, math.ceil(abs(r0 - SAFE_R) / PASS_STEP))
        pts += [(r0 + (SAFE_R - r0) * i / n_in, a0) for i in range(1, n_in + 1)]
        n_arc = max(1, math.ceil(abs(SAFE_R * da) / PASS_STEP))
        pts += [(SAFE_R, a0 + da * i / n_arc) for i in range(1, n_arc + 1)]
        n_out = max(1, math.ceil(abs(r1 - SAFE_R) / PASS_STEP))
        pts += [(SAFE_R + (r1 - SAFE_R) * i / n_out, a1) for i in range(1, n_out + 1)]
        warned = False
        for i, (r, a) in enumerate(pts):
            wx, wy = r * math.cos(a), r * math.sin(a)
            wz = self._travel_z_k(wx, wy, yaw, k) or mb.GRASP_Z
            q = self._grasp_q(wx, wy, wz, yaw, k)
            hit = self._pass_hits(m.q, q, holding)
            if hit and not warned:
                print(f"    ⚠️ {label}: 높이가 모자라 {hit}")
                warned = True
            self._waypoint(q, label, gripper if i == 0 else None)
        top = self._travel_z_k(x, y, yaw, k) or z
        if z < top - 1e-6:
            self._vertical_k(x, y, top, z, yaw, k)

    def _go(self, x, y, z, yaw, k, holding: bool, label="", gripper=None) -> bool:
        """obstacles 가 있을 때: 바로 가는 길이 다른 블록 위를 낮게 지나가면 높은 길로. 높은 길로 갔으면 True."""
        if not self.obstacles:
            return False
        q_goal = self._grasp_q(x, y, z, yaw, k)
        hit = self._pass_hits(self.m.q, q_goal, holding)
        if hit is None:
            return False
        print(f"    ({label}: 바로 가면 {hit} → 높이 돌아감)")
        self._high_route(x, y, z, yaw, k, holding, label, gripper)
        return True

    def _pose_k(self, x, y, z, yaw, k, gripper=None, min_path_z=None, label="", settle=0.15):
        self.m._send(self._grasp_q(x, y, z, yaw, k), settle=settle, min_path_z=min_path_z, label=label,
                     gripper=gripper)

    def _vertical_k(self, x, y, z_from, z_to, yaw, k):
        import math
        n = max(1, math.ceil(abs(z_to - z_from) / mb.DESCENT_STEP))
        for i in range(1, n + 1):
            z = z_from + (z_to - z_from) * i / n
            self.m._send(self._grasp_q(x, y, z, yaw, k), settle=0.0 if i < n else 0.2)

    def carry(self, x, y, z, yaw, label="", gripper=None, roll_quarter=0):
        """지금 자리(블록을 든 채) → (x, y, z). 바로 가면 관절 보간 중 팔이 처지므로,
        안전 반경 SAFE_R(수직 자세로 가장 높이 올라가는 곳)까지 들어와 → 그 반경에서 돌고 → 목표로 나간다.
        중간점은 그 자리에서 갈 수 있는 가장 높은 곳(65mm 이하)으로, 처짐 보정 없이 지나간다."""
        import math
        m = self.m
        k = roll_quarter
        # 미션 2: 바로 가면 다른 블록 위를 낮게 지나가는 경우 높은 길로 (블록 위로 = 빈손, 그 외 = 든 채)
        if self._go(x, y, z, yaw, k, holding=(label != "블록 위로"), label=label, gripper=gripper):
            return
        # 바로 가도 경로가 처지지 않으면(FK로 20등분 검사) 우회하지 않는다 → 시간 절약
        q_goal = self._grasp_q(x, y, z, yaw, k)
        lowest = min(ik.tcp_est({n: m.q[n] + (q_goal[n] - m.q[n]) * s / 20 for n in ik.JOINTS})[2]
                     for s in range(1, 20))
        if lowest >= CARRY_MIN_Z:
            self._pose_k(x, y, z, yaw, k, gripper=gripper, label=label)
            return
        x0, y0 = self._xy_now()
        a0, a1 = math.atan2(y0, x0), math.atan2(y, x)
        da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
        steps = max(1, math.ceil(abs(math.degrees(da)) / 20.0))
        path = [(SAFE_R, a0)] + [(SAFE_R, a0 + da * i / steps) for i in range(1, steps + 1)]
        for i, (r, a) in enumerate(path):
            wx, wy = r * math.cos(a), r * math.sin(a)
            wz = self._travel_z_k(wx, wy, yaw, k) or mb.GRASP_Z
            self._waypoint(self._grasp_q(wx, wy, wz, yaw, k), label, gripper if i == 0 else None)
        self._pose_k(x, y, z, yaw, k, min_path_z=CARRY_MIN_Z, label=label)

    def _waypoint(self, q, label, gripper=None):
        """중간점: 멈추지 않고(settle 0) 처짐 보정 없이 지나감. 시간 추정 · 경로 높이 검사는 Mover에 맡김."""
        m = self.m
        arm, m.arm = m.arm, None          # Mover는 계산(시간 · 경로 경고)만
        try:
            m._send(q, settle=0.0, min_path_z=CARRY_MIN_Z, label=label)
        finally:
            m.arm = arm
        if arm is not None:
            targets = {n: arm.deg_to_raw(n, q[n]) for n in ik.JOINTS}
            if gripper is not None:
                targets["gripper"] = arm.gripper_to_raw(gripper)
            arm.move_together(targets, self.check, settle=0.0, correct=False)

    def _xy_now(self):
        t = ik.fk(self.m.q)["tcp"]
        return float(t[0]), float(t[1])

    def pick(self, x, y, yaw, from_photo: bool = True) -> bool:
        """판 위 블록 집기: 위로 가서 벌리기 → 수직 하강 → 닫기 → 물렸는지 → 들어 올리기.
        from_photo: 지금 사진 자세면 True (팔 펴기 → 돌리기), 다른 곳(바구니 위 등)이면 False (안전 반경 경유)."""
        m = self.m
        x = x + PICK_DX_MM                    # 집으러 갈 때만 x 보정 (PICK_DX_MM)
        k, tz = self.choose_roll(x, y, yaw)   # 보통 k=0 (지금과 같음). 경기장 끝이면 손목 ±90°
        if k and not self.obstacles:   # obstacles 가 있으면 choose_roll 이 이유를 출력함
            print(f"    (경기장 끝 블록: 손목을 {90 * k:+d}° 더 돌려 고정 집게를 다른 면에 대고 잡음)")
        if self.avoid is not None:   # 미션 1 --home: 탑을 피해서 블록 위로
            self.safe_send(self._grasp_q(x, y, tz, yaw, k), holding=False, yaw=yaw, label="블록 위로",
                           gripper=mb.GRIPPER_OPEN)
        elif from_photo:
            if not self._go(x, y, tz, yaw, k, holding=False, label="블록 위로", gripper=mb.GRIPPER_OPEN):
                self._pose_k(x, y, tz, yaw, k, gripper=mb.GRIPPER_OPEN)
        else:
            self.carry(x, y, tz, yaw, label="블록 위로", gripper=mb.GRIPPER_OPEN, roll_quarter=k)  # 첫 중간점에서 벌림
        self._vertical_k(x, y, tz, mb.GRASP_Z, yaw, k)
        m.gripper(mb.GRIPPER_CLOSE)
        if not m.holding():
            m.gripper(mb.GRIPPER_OPEN)
            self._vertical_k(x, y, mb.GRASP_Z, tz, yaw, k)
            return False
        self._vertical_k(x, y, mb.GRASP_Z, tz, yaw, k)
        return m.holding()
