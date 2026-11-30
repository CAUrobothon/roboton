"""
SO-101 역기구학(IK) — 블록을 위에서 수직으로 집는 자세 전용.

입력  : 대회 좌표계 (x, y, z) [mm] + 블록 회전각 yaw [deg]
        대회 좌표계 = 원점: 로봇 1번 회전축 / +x: 오른쪽 / +y: 기둥 쪽(로봇 정면) / z=0: 경기장 판 윗면
출력  : 모터 1~5 각도 [deg] (LeRobot 기준: 캘리브레이션 범위의 가운데 = 0°)

근거  : TheRobotStudio/SO-ARM100 Simulation/SO101/so101_new_calib.urdf 의 관절 값
가정  : (1) LeRobot 각도의 0°와 부호가 URDF와 같다 → 0° 자세 사진과 일치 확인. 부호는 손으로 한 번 더 확인할 것
        (2) 집게 끝 기준점(TCP) = URDF gripper_frame_link
        (3) 로봇 베이스 바닥이 대회 z = BASE_BOTTOM_Z 에 있다 (경기장 판 17.5mm 아래 책상 위라고 가정)

실행하면 자체 검증(미션 B 전 구역에서 IK → FK 왕복 오차)을 한다:
    python ik.py
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ── 설치 조건 (대회장/집에 따라 바꿀 값) ─────────────────────────────────────────
BASE_BOTTOM_Z = -17.5   # 대회 좌표계에서 로봇 베이스 바닥의 z [mm]. 판 없이 책상에서 연습하면 0.0
LIMIT_MARGIN_DEG = 3.0  # 캘리브레이션 한계에서 이만큼 안쪽까지만 사용 (팀원 "권장 범위"와 같음)
# 1번(shoulder_pan)은 ±100°를 넘지 않는다: 로봇 옆에 팔 고정 막대가 있어서 +110°에서 부딪힐 뻔함 (2026-11-28).
# go_zero.Arm 에도 같은 제한이 있다 (모터 명령 단계에서 한 번 더 막음)
PAN_LIMIT_DEG = 100.0
CAL_FILE = Path(__file__).resolve().parent / "calibration" / "roboton_follower.json"
MAX_RES = 4095

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

# ── URDF (so101_new_calib.urdf) 관절 원점: (xyz [m], rpy [rad]) ──────────────────────
_URDF = [
    ("shoulder_pan", [0.0388353, -8.97657e-09, 0.0624], [3.14159, 4.18253e-17, -3.14159]),
    ("shoulder_lift", [-0.0303992, -0.0182778, -0.0542], [-1.5708, -1.5708, 0]),
    ("elbow_flex", [-0.11257, -0.028, 1.73763e-16], [-3.63608e-16, 8.74301e-16, 1.5708]),
    ("wrist_flex", [-0.1349, 0.0052, 3.62355e-17], [4.02456e-15, 8.67362e-16, -1.5708]),
    ("wrist_roll", [5.55112e-17, -0.0611, 0.0181], [1.5708, 0.0486795, 3.14159]),
]
# 실측 보정: z=40으로 명령했을 때 집게 맨 끝이 35mm → 실제 끝이 URDF TCP보다 집게 방향으로 5mm 더 나가 있음
TCP_EXTRA_MM = 5.0
# 실측: 한쪽 집게만 움직이는 구조라 TCP(고정 집게)를 블록 중심에 두면 못 잡음 → 고정 집게를 블록 옆면으로 비킴
# 블록 반폭 12.5mm + 여유. 13mm로 시작했으나 블록이 비스듬하면(회전각 오차) 모서리가 더 튀어나와 15mm로 늘림
GRASP_OFFSET_MM = 15.0
# gripper_frame_joint. gripper_link의 -z 방향 = 집게가 뻗은 방향이므로 z에 보정값을 더 뺀다
_TCP = ([-0.0079, -0.000218121, -0.0981274 - TCP_EXTRA_MM / 1000], [0, 3.14159, 0])
# 관절 0° 보정: 모터가 읽는 각도 − 실제(URDF) 각도 [deg]. fk/ik가 알아서 더하고 빼므로 다른 코드는 모터 각도만 쓰면 된다.
# 실측(2026-11-27): 좌우 150mm 두 점이 353mm로 찍힘 = 어느 방향이든 바깥으로 약 26mm 더 감 (거리 무관 일정)
#   + 옆 사진에서 집게 끝이 바깥으로 기울어 있음 → 손목(4번) 0°가 어긋남. 4번 +1° = 집게 끝 약 2.9mm 안쪽
#   9° → 310mm, 11° → 300mm 확인 (move_to --wrist-offset)
# shoulder_pan: 로봇이 찍은 x축(150,0)–(-150,0) 선이 판의 x축과 평행하도록. +1° = 시계방향(위에서 볼 때)으로 돌려 보냄
#   오른쪽 점이 판 x축보다 기둥 쪽(위)에 찍히면 + 값. 베이스를 놓은 방향에 따라 달라지므로 대회장에서 다시 잴 것
#   집(2026-11-27): 0° → 오른쪽 점이 8mm 낮음, -1.5° → 3mm 높음 → -1.0°
JOINT_OFFSET_DEG = {"shoulder_pan": -1.0, "wrist_flex": 11.0}
# 처짐 보정 (수직 자세만): 멀리 뻗을수록 팔이 처져서 집게 끝이 명령보다 낮아짐 → 그만큼 z를 올려서 명령
#   실측(집, 2026-11-28, z 20 명령): 반경 120 → 0, 160 → -1.5, 200 → -5, 240 → -10mm (240은 z 10·35 모두 -10)
#   처짐(mm) = SAG_K × (반경 − SAG_R0)²  (반경 ≤ SAG_R0 이면 0).  반경 240 → 10mm
SAG_R0 = 120.0
SAG_K = 0.00069
_JAW = ([0.0202, 0.0188, -0.0234], [1.5708, -5.24284e-08, -1.41553e-15])  # gripper 관절 (움직이는 집게 회전축)


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _tf(xyz, rpy):
    m = np.eye(4)
    m[:3, :3] = _rpy(*rpy)
    m[:3, 3] = np.asarray(xyz) * 1000.0  # m → mm
    return m


def _rz(deg):
    m = np.eye(4)
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    m[:2, :2] = [[c, -s], [s, c]]
    return m


_PAN_AXIS_X = _URDF[0][1][0] * 1000.0  # base_link 원점(베이스 바닥)에서 1번 회전축까지 앞쪽 거리 = 38.84mm


# ── 좌표계 변환 ─────────────────────────────────────────────────────────────────
# 로봇 좌표계(URDF base_link를 1번 회전축으로 옮긴 것): +X 로봇 정면, +Y 로봇 왼쪽, +Z 위, z=0 베이스 바닥
def world_to_robot(x, y, z):
    """대회 좌표 → 로봇 좌표. 로봇 정면 = 대회 +y, 로봇 왼쪽 = 대회 -x."""
    return np.array([y, -x, z - BASE_BOTTOM_Z])


def robot_to_world(p):
    return np.array([-p[1], p[0], p[2] + BASE_BOTTOM_Z])


# ── 정기구학 (FK): 모터 각도 → 집게 끝 위치 ──────────────────────────────────────────
def _to_urdf(q_deg: dict) -> dict:
    """모터 각도 → URDF 각도 (JOINT_OFFSET_DEG 빼기)."""
    return {n: v - JOINT_OFFSET_DEG.get(n, 0.0) for n, v in q_deg.items()}


def _to_motor(q_deg: dict) -> dict:
    return {n: v + JOINT_OFFSET_DEG.get(n, 0.0) for n, v in q_deg.items()}


def fk(q_deg: dict) -> dict:
    """모터 각도 → 대회 좌표계의 TCP 위치, 집게 방향, 집게 닫히는 방향 (URDF + 0° 보정)."""
    q_deg = _to_urdf({n: q_deg.get(n, 0.0) for n in JOINTS})
    m = np.eye(4)
    m[0, 3] = -_PAN_AXIS_X  # 원점을 1번 회전축으로
    frames = {}
    for name, xyz, rpy in _URDF:
        m = m @ _tf(xyz, rpy) @ _rz(q_deg.get(name, 0.0))
        frames[name] = m.copy()
    grip = frames["wrist_roll"]
    tcp = grip @ _tf(*_TCP)
    roll_axis = grip[:3, 2]                         # 손목 회전축 (집게가 뻗은 방향과 평행)
    jaw_axis = (grip @ _tf(*_JAW))[:3, 2]           # 움직이는 집게의 경첩 축
    point = -roll_axis if np.dot(-roll_axis, tcp[:3, 3] - grip[:3, 3]) > 0 else roll_axis
    # 움직이는 집게가 "벌어지는" 방향. 실측(2026-11-25): 집게를 수직으로 내렸을 때 좌우로 벌어지고,
    # 움직이는 집게는 로봇 기준 오른쪽으로 열림 → URDF gripper 관절 축의 (집게 방향에 수직인) 성분과 같은 방향
    open_dir = jaw_axis - point * np.dot(jaw_axis, point)
    to_world = lambda v: np.array([-v[1], v[0], v[2]])  # 방향 벡터 회전만
    return {
        "tcp": robot_to_world(tcp[:3, 3]),
        "pointing": to_world(point),
        "open_dir": to_world(open_dir / np.linalg.norm(open_dir)),
    }


def joint_points(q_deg: dict) -> dict:
    """각 관절 중심과 TCP의 대회 좌표 위치 — 바닥과 너무 가까운지 검사할 때 사용. 입력 = 모터 각도."""
    q_deg = _to_urdf({n: q_deg.get(n, 0.0) for n in JOINTS})
    m = np.eye(4)
    m[0, 3] = -_PAN_AXIS_X
    out = {}
    for name, xyz, rpy in _URDF:
        m = m @ _tf(xyz, rpy)
        out[name] = robot_to_world(m[:3, 3])
        m = m @ _rz(q_deg.get(name, 0.0))
    out["tcp"] = robot_to_world((m @ _tf(*_TCP))[:3, 3])
    return out


# ── 평면 IK에 쓰는 상수 (URDF 0° 자세에서 계산) ───────────────────────────────────────
def _planar_constants():
    m = np.eye(4)
    m[0, 3] = -_PAN_AXIS_X
    pts = {}
    for name, xyz, rpy in _URDF:
        m = m @ _tf(xyz, rpy)
        pts[name] = m[:3, 3].copy()
    tcp = (m @ _tf(*_TCP))[:3, 3]
    s = pts["shoulder_lift"]
    up = pts["elbow_flex"] - s
    fo = pts["wrist_flex"] - pts["elbow_flex"]
    gr = tcp - pts["wrist_flex"]
    ang = lambda v: math.degrees(math.atan2(v[2], v[0]))
    return dict(
        S=(s[0], s[2]),                            # 2번 축 위치 (앞쪽, 높이)
        L1=math.hypot(up[0], up[2]), A1=ang(up),   # 위팔 길이, 0°일 때 각도
        L2=math.hypot(fo[0], fo[2]), A2=ang(fo),   # 아래팔
        G=(gr[0], gr[2]),                          # 손목축 → TCP (평면 성분, 0°일 때)
    )


PC = _planar_constants()


class Unreachable(ValueError):
    pass


@dataclass
class Limits:
    lo: dict
    hi: dict

    @classmethod
    def from_calibration(cls, path: Path = CAL_FILE, margin: float = LIMIT_MARGIN_DEG):
        cal = json.loads(path.read_text(encoding="utf-8"))
        lo, hi = {}, {}
        for name in JOINTS:
            half = (cal[name]["range_max"] - cal[name]["range_min"]) / 2 * 360 / MAX_RES
            lo[name], hi[name] = -half + margin, half - margin
            if name == "shoulder_pan":
                lo[name], hi[name] = max(lo[name], -PAN_LIMIT_DEG), min(hi[name], PAN_LIMIT_DEG)
        return cls(lo, hi)

    def check(self, q: dict):
        bad = [f"{n} {q[n]:+.1f}° (허용 {self.lo[n]:+.1f}~{self.hi[n]:+.1f})"
               for n in JOINTS if not self.lo[n] <= q[n] <= self.hi[n]]
        if bad:
            raise Unreachable("관절 한계 초과: " + ", ".join(bad))


def _wrap90(a):
    """정육면체는 90°마다 같은 모양 → -45~45로 접는다."""
    return (a + 45.0) % 90.0 - 45.0


def sag_lift(x: float, y: float) -> float:
    """수직 자세에서 (x, y)로 뻗을 때 팔이 처지는 양 [mm] = 명령 z에 더할 값."""
    return SAG_K * max(0.0, math.hypot(x, y) - SAG_R0) ** 2


def tcp_est(q: dict) -> np.ndarray:
    """각도 q일 때 실제 집게 끝 추정 = fk TCP에서 처짐만큼 낮춘 것. 지금 높이를 읽어 다시 ik_topdown에 넣거나
    경로 높이를 검사할 때는 fk 대신 이것을 쓴다 (fk 그대로 쓰면 처짐 보정이 두 번 들어감)."""
    t = fk(q)["tcp"].copy()
    t[2] -= sag_lift(t[0], t[1])
    return t


def ik_topdown(x: float, y: float, z: float, yaw_deg: float = 0.0, limits: Limits | None = None,
               tol_mm: float = 0.01, roll_quarter: int = 0) -> dict:
    """
    집게를 수직 아래로 향하게 하고 TCP를 대회 좌표 (x, y, z)에 둔다.
    yaw_deg: 블록 한 면의 방향(대회 좌표계, 반시계 +). 집게가 그 면을 마주 보고 닫히도록 손목을 돌린다.
    roll_quarter: 손목(5번)을 기본 각도에서 90° × 이 값만큼 더 돌린다 (0, ±1). 정육면체는 90°마다 같아서
                  똑같이 잡히지만 고정 집게가 블록의 다른 면에 온다 → 경기장 끝 블록에 닿게 할 때 씀.

    TCP가 손목 회전축에서 7.9mm 떨어져 있어서 손목을 돌리면 TCP가 조금 움직인다.
    → 평면 해를 구한 뒤 FK로 오차를 재서 목표를 보정하는 것을 반복한다 (보통 2~3회).
    처짐 보정: 실제로 (x, y, z)에 오도록 모델상으로는 z + sag_lift(x, y) 에 둔다 (fk 결과도 그만큼 높게 나옴).
    """
    target = np.array([x, y, z + sag_lift(x, y)], dtype=float)
    aim = target.copy()
    for _ in range(10):
        q = _ik_once(*aim, yaw_deg, roll_quarter)
        err = fk(q)["tcp"] - target
        if np.linalg.norm(err) < tol_mm:
            break
        aim -= err
    else:
        raise Unreachable(f"보정이 수렴하지 않음 (남은 오차 {np.linalg.norm(err):.2f}mm)")
    if limits is not None:
        limits.check(q)
    return q


def ik_topdown_roll(x: float, y: float, z: float, roll_deg: float, limits: Limits | None = None,
                    tol_mm: float = 0.01) -> dict:
    """ik_topdown 과 같은 수직 자세인데 손목(5번)은 roll_deg(모터 각도) 그대로 둔다.
    블록을 놓은 뒤 빠져나올 때 쓴다: ik_topdown 은 자리마다 손목 각도를 새로 골라서, 블록이 팔 방향과 45°일 때
    몇 mm만 움직여도 손목이 90° 가까이 돌아 블록을 칠 수 있다 (make_pairs P8 · P11, 2026-11-29)."""
    target = np.array([x, y, z + sag_lift(x, y)], dtype=float)
    aim = target.copy()
    for _ in range(10):
        q = _ik_once(*aim, 0.0)
        q["wrist_roll"] = roll_deg
        err = fk(q)["tcp"] - target
        if np.linalg.norm(err) < tol_mm:
            break
        aim -= err
    else:
        raise Unreachable(f"보정이 수렴하지 않음 (남은 오차 {np.linalg.norm(err):.2f}mm)")
    if limits is not None:
        limits.check(q)
    return q


def ik_grasp(x: float, y: float, z: float, yaw_deg: float = 0.0, limits: Limits | None = None,
             roll_quarter: int = 0) -> dict:
    """
    (x, y) = 블록 중심. 고정 집게가 블록 옆면에 오도록, 집게 끝(TCP)을 "움직이는 집게가 벌어지는 방향의 반대쪽"으로
    GRASP_OFFSET_MM 만큼 비킨 자세를 구한다. 블록을 들고 옮길 때도 같은 함수를 쓰면 블록 중심이 (x, y)에 온다.
    roll_quarter: ik_topdown 과 같음 (손목을 90° × 값 더 돌려 고정 집게를 다른 면에).
    """
    tx, ty = x, y
    for _ in range(8):  # 비키는 방향이 자세에 따라 조금씩 바뀌므로 몇 번 반복
        q = ik_topdown(tx, ty, z, yaw_deg, limits, roll_quarter=roll_quarter)
        o = fk(q)["open_dir"][:2]
        o = o / np.linalg.norm(o)
        nx, ny = x - GRASP_OFFSET_MM * o[0], y - GRASP_OFFSET_MM * o[1]
        if math.hypot(nx - tx, ny - ty) < 0.05:
            break
        tx, ty = nx, ny
    return ik_topdown(tx, ty, z, yaw_deg, limits, roll_quarter=roll_quarter)


def _ik_once(x: float, y: float, z: float, yaw_deg: float, roll_quarter: int = 0) -> dict:
    p = world_to_robot(x, y, z)

    # 1번: 위에서 봤을 때 방향. URDF에서 +회전은 로봇 오른쪽(-Y)으로 돈다 → 부호 반대
    pan = -math.degrees(math.atan2(p[1], p[0]))
    r = math.hypot(p[0], p[1])

    # 손목 회전축이 수직(아래)이 되도록: 2+3+4번 합 = 90°
    # 그때 손목축 → TCP 벡터는 0°일 때 벡터를 시계방향 90° 돌린 것
    gx, gz = PC["G"]
    wx = r - gz            # G를 시계방향 90° 회전 = (gz, -gx) → 손목점 = TCP - 회전된 G
    wz = p[2] + gx
    sx, sz = PC["S"]
    dx, dz = wx - sx, wz - sz
    d = math.hypot(dx, dz)
    L1, L2 = PC["L1"], PC["L2"]
    if d > L1 + L2 or d < abs(L1 - L2):
        raise Unreachable(f"팔이 닿지 않음 (필요 {d:.1f}mm, 가능 {abs(L1 - L2):.1f}~{L1 + L2:.1f}mm)")

    # 2링크: 팔꿈치가 위로 가는 해
    gamma = math.degrees(math.acos((L1 ** 2 + d ** 2 - L2 ** 2) / (2 * L1 * d)))
    a_up = math.degrees(math.atan2(dz, dx)) + gamma
    ex = sx + L1 * math.cos(math.radians(a_up))
    ez = sz + L1 * math.sin(math.radians(a_up))
    a_fo = math.degrees(math.atan2(wz - ez, wx - ex))

    q2 = PC["A1"] - a_up               # +회전 = 아래쪽(시계방향)
    q3 = (PC["A2"] - a_fo) - q2
    q4 = 90.0 - q2 - q3

    # 여기까지는 실제(URDF) 각도 → 모터에 보낼 각도로 바꾼다
    q = _to_motor({"shoulder_pan": pan, "shoulder_lift": q2, "elbow_flex": q3, "wrist_flex": q4, "wrist_roll": 0.0})
    q["wrist_roll"] = _solve_roll(q, yaw_deg) + 90.0 * roll_quarter
    return q


def _solve_roll(q: dict, yaw_deg: float) -> float:
    """손목 회전 0°와 +1°에서 집게 닫히는 방향을 FK로 재서, 블록 면에 맞는 각도를 구한다."""
    def open_angle(roll):
        c = fk({**q, "wrist_roll": roll})["open_dir"]
        return math.degrees(math.atan2(c[1], c[0]))
    a0 = open_angle(0.0)
    sign = 1.0 if _wrap90(open_angle(1.0) - a0) > 0 else -1.0
    return _wrap90(yaw_deg - a0) * sign


# ── 수평 자세 (집게가 회전축에서 바깥쪽을 수평으로 가리킴) ──────────────────────────────────
# 수직 자세는 2+3+4번 합이 90°, 수평(바깥쪽)은 0° (0° 자세에서 집게가 정면을 수평으로 봄).
# 블록은 수직으로 집은 뒤 "집게가 닫히는 축 = 옆(접선)"으로 맞추고 그 축을 중심으로 90° 눕힌다 → 반듯한 정육면체 그대로.
# 집게 기준 블록 위치(수직으로 집을 때와 같은 관계): 블록 중심 = TCP + GRASP_OFFSET·open_dir - SIDE_CENTER_BACK·pointing
SIDE_CENTER_BACK_MM = 12.5 - 5.0   # 블록 중심이 집게 끝보다 집게 방향 반대로 7.5mm (수직 집기: 집게 끝 = 바닥 위 5mm)


def _ik_once_side(x: float, y: float, z: float, roll_deg: float, elbow_up: bool = True,
                  alpha_deg: float = 0.0) -> dict:
    """_ik_once 와 같은 계산인데 2+3+4번 합 = alpha (0° = 집게 수평 바깥쪽, 90° = 수직 아래). 손목 회전은 roll_deg 그대로."""
    p = world_to_robot(x, y, z)
    pan = -math.degrees(math.atan2(p[1], p[0]))
    r = math.hypot(p[0], p[1])
    gx, gz = PC["G"]
    a = math.radians(alpha_deg)          # 손목점 = TCP - (G 를 시계방향 alpha 만큼 돌린 것)
    wx = r - (gx * math.cos(a) + gz * math.sin(a))
    wz = p[2] - (-gx * math.sin(a) + gz * math.cos(a))
    sx, sz = PC["S"]
    dx, dz = wx - sx, wz - sz
    d = math.hypot(dx, dz)
    L1, L2 = PC["L1"], PC["L2"]
    if d > L1 + L2 or d < abs(L1 - L2):
        raise Unreachable(f"팔이 닿지 않음 (필요 {d:.1f}mm, 가능 {abs(L1 - L2):.1f}~{L1 + L2:.1f}mm)")
    gamma = math.degrees(math.acos((L1 ** 2 + d ** 2 - L2 ** 2) / (2 * L1 * d))) * (1 if elbow_up else -1)
    a_up = math.degrees(math.atan2(dz, dx)) + gamma
    ex = sx + L1 * math.cos(math.radians(a_up))
    ez = sz + L1 * math.sin(math.radians(a_up))
    a_fo = math.degrees(math.atan2(wz - ez, wx - ex))
    wrap = lambda a: (a + 180.0) % 360.0 - 180.0   # 같은 각도를 -180~180°로 (예: +284° = -76°)
    q2 = wrap(PC["A1"] - a_up)
    q3 = wrap((PC["A2"] - a_fo) - q2)
    q4 = wrap(alpha_deg - q2 - q3)
    q = _to_motor({"shoulder_pan": pan, "shoulder_lift": q2, "elbow_flex": q3, "wrist_flex": q4, "wrist_roll": 0.0})
    q["wrist_roll"] = roll_deg
    return q


def ik_side(x: float, y: float, z: float, roll_deg: float, limits: Limits | None = None,
            tol_mm: float = 0.01, alpha_deg: float = 0.0) -> dict:
    """집게를 수평(회전축에서 바깥쪽)으로 두고 TCP를 (x, y, z)에. 팔꿈치 위 해가 안 되면 아래 해도 본다.
    alpha_deg: 집게 기울기 (0 = 수평, 90 = 수직 아래). 눕히는 도중의 중간 자세용."""
    target = np.array([x, y, z], dtype=float)
    last = None
    for elbow_up in (True, False):
        aim = target.copy()
        try:
            for _ in range(10):
                q = _ik_once_side(*aim, roll_deg, elbow_up, alpha_deg)
                err = fk(q)["tcp"] - target
                if np.linalg.norm(err) < tol_mm:
                    break
                aim -= err
            else:
                raise Unreachable(f"보정이 수렴하지 않음 (남은 오차 {np.linalg.norm(err):.2f}mm)")
            if limits is not None:
                limits.check(q)
            return q
        except Unreachable as e:
            last = e
    raise last


def side_roll(x: float, y: float, z: float) -> float:
    """수평 자세에서 집게가 닫히는 축(open_dir)이 수평(= 옆/접선)이 되는 손목(5번) 각도 중 0°에 가까운 것."""
    q = _ik_once_side(x, y, z, 0.0)
    best = None
    for r10 in range(-1800, 1801, 5):
        r = r10 / 10
        oz = abs(fk({**q, "wrist_roll": r})["open_dir"][2])
        if oz < 0.02 and (best is None or abs(r) < abs(best)):
            best = r
    if best is None:
        raise Unreachable("집게 닫히는 축을 수평으로 만드는 손목 각도가 없음")
    return best


def ik_side_grasp(x: float, y: float, z: float, roll_deg: float, limits: Limits | None = None,
                  alpha_deg: float = 0.0) -> dict:
    """(x, y, z) = 들고 있는 블록의 중심. 수평 자세(alpha_deg 기울기)에서 블록 중심이 그 점에 오도록 TCP를 맞춘다.
    블록 중심 = TCP + GRASP_OFFSET·open_dir - SIDE_CENTER_BACK·pointing (수직으로 집을 때와 같은 관계)."""
    tx, ty, tz = x, y, z
    for _ in range(10):
        q = ik_side(tx, ty, tz, roll_deg, limits, alpha_deg=alpha_deg)
        f = fk(q)
        c = f["tcp"] + GRASP_OFFSET_MM * f["open_dir"] - SIDE_CENTER_BACK_MM * f["pointing"]
        e = np.array([x, y, z]) - c
        if np.linalg.norm(e) < 0.05:
            return q
        tx, ty, tz = tx + e[0], ty + e[1], tz + e[2]
    return ik_side(tx, ty, tz, roll_deg, limits, alpha_deg=alpha_deg)


# ── 자체 검증 ───────────────────────────────────────────────────────────────────
def _self_test():
    np.set_printoptions(precision=2, suppress=True)
    limits = Limits.from_calibration()
    print("URDF 평면 상수:", {k: (tuple(round(x, 2) for x in v) if isinstance(v, tuple) else round(v, 2)) for k, v in PC.items()})
    print(f"베이스 바닥 z = {BASE_BOTTOM_Z} mm (대회 좌표)\n")

    # 1) 0° 자세 FK
    z0 = fk({})
    print("0° 자세 TCP (대회 좌표):", z0["tcp"], " 집게 방향:", z0["pointing"])

    # 2) 미션 B 블록 구역 전체: 반경 90~250, 각도 90~180°, 블록 중심 높이 12.5
    worst_pos, worst_tilt, worst_yaw, fails = 0.0, 0.0, 0.0, []
    count = 0
    for R in range(90, 251, 10):
        for th in range(90, 181, 5):
            for yaw in (0, 17, -30, 44):
                x, y, z = R * math.cos(math.radians(th)), R * math.sin(math.radians(th)), 12.5
                try:
                    q = ik_topdown(x, y, z, yaw, limits)
                except Unreachable as e:
                    fails.append((R, th, str(e)))
                    continue
                f = fk(q)
                count += 1
                worst_pos = max(worst_pos, float(np.linalg.norm(f["tcp"] - [x, y, z + sag_lift(x, y)])))
                worst_tilt = max(worst_tilt, math.degrees(math.acos(min(1, -f["pointing"][2]))))
                ca = math.degrees(math.atan2(f["open_dir"][1], f["open_dir"][0]))
                worst_yaw = max(worst_yaw, abs(_wrap90(ca - yaw)))
    print(f"\n미션 B 구역 {count}개 자세 검증 (IK → FK 왕복)")
    print(f"  최대 위치 오차 : {worst_pos:.3f} mm")
    print(f"  최대 수직 기울기: {worst_tilt:.3f}°")
    print(f"  최대 집게 방향 오차: {worst_yaw:.3f}°")
    uniq = sorted({(R, th) for R, th, _ in fails})
    print(f"  도달 불가: {len(uniq)}곳" + (f" 예: R={uniq[0][0]}, {uniq[0][1]}° → {fails[0][2]}" if fails else ""))

    # 3) 예시
    print("\n예시: 블록 (x=-100, y=100, z=12.5), yaw=0°")
    q = ik_topdown(-100, 100, 12.5, 0, limits)
    for n in JOINTS:
        print(f"  {n:<14} {q[n]:+8.2f}°")


if __name__ == "__main__":
    _self_test()
