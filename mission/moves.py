"""미션 1 · 2 공통 동작: 사진 자세, 블록 위로 가기, 블록 집기.

사진 자세 = 접은 자세에서 1번만 +110° (make_pairs.PHOTO_DEG) → 집게가 경기장 밖이라 카메라를 가리지 않음.
오갈 때는 "1번만 먼저 돌리고 → 팔 접기/펴기"로 나눠서, 집게가 낮을 때 블록을 스치지 않게 한다.
arm=None 이면 dry-run (모터 없이 계산만).
"""

from __future__ import annotations

import mission  # noqa: F401
import ik
import mission_b as mb
from mission.make_pairs import PHOTO_DEG

SAFE_R = 160.0                       # 블록을 들고 멀리 옮길 때 지나가는 반경 (수직 자세 최대 높이가 가장 높은 곳)
CARRY_MIN_Z = 25.0 + 5.0 + mb.GRASP_Z  # 든 블록 바닥이 다른 블록(25mm)보다 5mm 위 = 집게 끝 35mm (경고 기준)


class Moves:
    def __init__(self, m: mb.Mover, arm, cal, limits, check):
        self.m, self.arm, self.cal, self.limits, self.check = m, arm, cal, limits, check

    def _sync_q(self):
        from go_zero import to_deg
        self.m.q = {n: to_deg(self.arm.present(n), self.cal[n]) for n in ik.JOINTS}

    def go_photo(self):
        """지금 높이 그대로 1번만 돌린 뒤 → 팔 접기. 그리퍼는 벌림."""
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
