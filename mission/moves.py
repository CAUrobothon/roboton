"""미션 1 · 2 공통 동작: 기본 자세, 블록 위로 가기, 블록 집기.

기본 자세 = 사용자가 정한 접은 자세 그대로 (make_pairs.PHOTO_DEG). 그 자세로 바로 돌아가고, 바로 나간다.
⚠️ 1번을 크게 돌리는 자세·경로를 넣지 말 것: 로봇 옆에 팔 고정 막대가 있다.
arm=None 이면 dry-run (모터 없이 계산만).
"""

from __future__ import annotations

import mission  # noqa: F401
import ik
import mission_b as mb
from mission.make_pairs import PHOTO_DEG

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
RETREAT_SIDE_MM = 6.0  # 그리퍼가 열리는 반대 방향으로 이만큼 옮긴 뒤 올라감 (고정 집게가 블록 옆면을 긁지 않게)


def read_load(arm, name: str) -> float:
    """현재 부하 [%] (부호 = 방향)."""
    from go_zero import read_any
    v = read_any(arm.packet, arm.port, arm.ids[name], ADDR_PRESENT_LOAD)
    return (-1 if v & 0x400 else 1) * (v & 0x3FF) / 10.0


class Moves:
    def __init__(self, m: mb.Mover, arm, cal, limits, check):
        self.m, self.arm, self.cal, self.limits, self.check = m, arm, cal, limits, check

    def _sync_q(self):
        from go_zero import to_deg
        self.m.q = {n: to_deg(self.arm.present(n), self.cal[n]) for n in ik.JOINTS}

    def go_photo(self):
        """기본 자세(PHOTO_DEG)로 바로 돌아가기. 그리퍼는 벌림."""
        if self.arm is None:
            self.m._send(dict(PHOTO_DEG))
            return
        raw = {n: self.arm.deg_to_raw(n, PHOTO_DEG[n]) for n in ik.JOINTS}
        self.arm.move_together({**raw, "gripper": self.arm.gripper_to_raw(mb.GRIPPER_OPEN)}, self.check)
        self._sync_q()

    def go_above(self, x, y, z, yaw):
        """기본 자세에서 (x, y) 위로 바로 가기. 그리퍼는 벌림."""
        self.m.pose(x, y, z, yaw, gripper=mb.GRIPPER_OPEN)

    def descend_until_contact(self, x, y, yaw, z_from, z_bottom, touch, *, z_slow=None, use_load=True):
        """(x, y) = 블록 중심. 집게 끝 z_from에서 z_bottom까지 수직으로 내려가며 닿음을 본다.
        - z_slow 없음: 처음부터 1mm씩, 지금 속도로 (미션 1)
        - z_slow 있음: z_slow 위는 10mm씩 지금 속도, z_slow 아래는 1mm씩 SLOW_SPEED 로 (make_pairs)
        닿음 = 뒤처짐(LAG_DEG) 초과, use_load면 부하(LOAD_JUMP_PCT) 초과도. 전 구간 처짐 보정 끔 (닿았을 때 더 밀지 않게).
        touch = 계산상 닿는 집게 끝 높이 (출력용). 반환 (멈춘 집게 끝 z, 설명)."""
        import time
        if self.arm is None:
            self.m.vertical(x, y, z_from, touch, yaw)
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
                arm.speed = SLOW_SPEED if (slow and z_slow is not None) else normal_speed
                z_next = max(z_bottom, z - step)
                try:
                    q = ik.ik_grasp(x, y, z_next, yaw, self.limits)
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

    def retreat_up(self, top_z, yaw, side_mm: float = RETREAT_SIDE_MM):
        """그리퍼를 연 뒤: 지금 높이에서 집게 끝을 '그리퍼가 열리는 반대 방향'으로 side_mm 옮기고
        (고정 집게가 블록 옆면에서 떨어짐) → 그 자리에서 수직으로 top_z까지 올라간다."""
        import math
        m = self.m
        f = ik.fk(m.q)
        tcp, od = f["tcp"], f["open_dir"][:2]
        n = math.hypot(od[0], od[1])
        x, y, z = tcp[0] - side_mm * od[0] / n, tcp[1] - side_mm * od[1] / n, tcp[2]
        m._send(ik.ik_topdown(x, y, z, yaw, self.limits), settle=0.1)

        def ok(zz):
            try:
                ik.ik_topdown(x, y, zz, yaw, self.limits)
                return True
            except ik.Unreachable:
                return False
        while top_z > z + 1 and not ok(top_z):   # 비킨 자리에서는 조금 덜 올라갈 수 있음
            top_z -= 1.0
        steps = max(1, math.ceil((top_z - z) / mb.DESCENT_STEP))
        for i in range(1, steps + 1):
            zi = z + (top_z - z) * i / steps
            m._send(ik.ik_topdown(x, y, zi, yaw, self.limits), settle=0.0 if i < steps else 0.15)

    def carry(self, x, y, z, yaw, label="", gripper=None):
        """지금 자리(블록을 든 채) → (x, y, z). 바로 가면 관절 보간 중 팔이 처지므로,
        안전 반경 SAFE_R(수직 자세로 가장 높이 올라가는 곳)까지 들어와 → 그 반경에서 돌고 → 목표로 나간다.
        중간점은 그 자리에서 갈 수 있는 가장 높은 곳(65mm 이하)으로, 처짐 보정 없이 지나간다."""
        import math
        m = self.m
        # 바로 가도 경로가 처지지 않으면(FK로 20등분 검사) 우회하지 않는다 → 시간 절약
        q_goal = ik.ik_grasp(x, y, z, yaw, self.limits)
        lowest = min(ik.fk({n: m.q[n] + (q_goal[n] - m.q[n]) * k / 20 for n in ik.JOINTS})["tcp"][2]
                     for k in range(1, 20))
        if lowest >= CARRY_MIN_Z:
            if gripper is not None:
                m.pose(x, y, z, yaw, label=label, gripper=gripper)
            else:
                m.pose(x, y, z, yaw, label=label)
            return
        x0, y0 = self._xy_now()
        a0, a1 = math.atan2(y0, x0), math.atan2(y, x)
        da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
        steps = max(1, math.ceil(abs(math.degrees(da)) / 20.0))
        path = [(SAFE_R, a0)] + [(SAFE_R, a0 + da * i / steps) for i in range(1, steps + 1)]
        for i, (r, a) in enumerate(path):
            wx, wy = r * math.cos(a), r * math.sin(a)
            wz = min(mb.TRAVEL_Z_MAX, m.travel_z(wx, wy, yaw))
            self._waypoint(ik.ik_grasp(wx, wy, wz, yaw, self.limits), label, gripper if i == 0 else None)
        m.pose(x, y, z, yaw, min_path_z=CARRY_MIN_Z, label=label)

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
        tz = m.travel_z(x, y, yaw)
        m.check_reachable(x, y, yaw, (tz, mb.GRASP_Z))
        if tz < mb.GRASP_Z + 10:
            raise ik.Unreachable(f"({x:.0f}, {y:.0f}) 위로 내려갈 여유 높이가 없음")
        if from_photo:
            self.go_above(x, y, tz, yaw)
        else:
            self.carry(x, y, tz, yaw, label="블록 위로", gripper=mb.GRIPPER_OPEN)  # 첫 중간점에서 벌림
        m.vertical(x, y, tz, mb.GRASP_Z, yaw)
        m.gripper(mb.GRIPPER_CLOSE)
        if not m.holding():
            m.gripper(mb.GRIPPER_OPEN)
            m.vertical(x, y, mb.GRASP_Z, tz, yaw)
            return False
        m.vertical(x, y, mb.GRASP_Z, tz, yaw)
        return m.holding()
