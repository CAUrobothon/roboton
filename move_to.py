"""
공중 위치 테스트: 좌표를 입력하면 IK로 각도를 계산해서 집게 끝(TCP)을 그 위치로 천천히 보낸다.
집게는 수직 아래를 향한다. 도착하면 자로 집게 끝 위치를 재서 목표와 비교한다.

좌표 = 규정 좌표계 (원점: 1번 회전축 중심 / +x 오른쪽 / +y 기둥 쪽 = 로봇 정면 / z 위)

실행 (집에서, 판 없이 책상 위):
    python move_to.py --base-z 0 --min-z 10   # 책상 = z 0
    python move_to.py                         # 대회장처럼 판 윗면 = z 0 (베이스 바닥 -17.5)
    (--frame robot: 옛 팀 템플릿용 X 정면·Y 왼쪽 입력. 새 작업에는 쓰지 않음)

입력 예:
    0 170 40        ← 기둥 쪽 170mm, 높이 40
    -50 120 40      ← 기둥 쪽 120, 왼쪽 50 (미션 B 블록 구역은 x < 0)
    -50 120 40 30   ← 블록 회전각 30°까지
    open / close    ← 그리퍼 열기(35) / 닫기(8)
    open 50         ← 그리퍼를 원하는 값(0~100)으로. close 0 = 끝까지 닫기
    home            ← 시작 자세로 돌아가기
    side 0 235 100  ← 집게를 회전축에서 바깥쪽으로 수평으로 뻗은 자세 (집게 끝 = 좌표). 빈 손 시험용.
                       가는 길 전체를 미리 검사해서 너무 낮아지면 거부.
                       실측 보정: --side-pitch 10 (집게 끝 위로), --side-roll -6 (비틀림) — side·sideplace 에만 적용
    sideplace 0 240 3 ← (블록을 수직으로 쥔 상태에서) 탑 (0, 240)의 3층에 수평 자세로 놓기:
                       탑 옆 30°에서 눕힘 → 반경 따라 탑 위로 → 아래층+2mm까지 내려가 놓기 → 옆 6mm·위 30mm 빼기
                       → 다시 30° 옆으로 비켜 멈춤. 시작 전에 경로 전체 검사 (책상·탑에 닿으면 거부)

블록 잡기 테스트:
    python move_to.py --base-z 0 --min-z 3
    grab -50 120 5  ← 블록 위 45mm로 가며 그리퍼 열기 → z=5까지 수직 하강 → 닫기 → 잡았는지 표시
    -50 120 60      ← (블록을 든 채) 수직으로 들어 올리기
    0 170 60        ← 다른 곳으로 이동
    open            ← 놓기
    q               ← 시작 자세로 돌아간 뒤 토크 끄고 종료
Ctrl+C = 그 자리에서 정지
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import ik
from go_zero import CAL_FILE, Arm, StuckError, to_deg
from mission_b import GRASP_MISS_BELOW, GRIPPER_CLOSE, GRIPPER_OPEN
from read_calibration import MOTORS, find_port

GRAB_APPROACH = 40.0  # --grab: 목표보다 이만큼 위에서부터 수직으로 내려감
MIN_TCP_Z = 40.0     # 이 테스트에서는 집게 끝을 이보다 낮게 보내지 않음
MIN_JOINT_Z = 25.0   # 집게 끝을 뺀 관절 중심의 최소 높이 (부품 두께 여유)


def parse_target(text: str, frame: str):
    parts = [float(v) for v in text.replace(",", " ").split()]
    if len(parts) not in (3, 4):
        raise ValueError("x y z 또는 x y z yaw 형식으로 입력하세요.")
    a, b, z = parts[:3]
    yaw = parts[3] if len(parts) == 4 else 0.0
    if frame == "robot":  # X 정면, Y 왼쪽 → 대회 좌표 (x 오른쪽, y 정면)
        a, b = -b, a
    return a, b, z, yaw


def set_gripper(arm, value: float):
    """그리퍼를 0~100 값으로 움직이고 결과를 알려 준다. 닫았을 때는 블록을 잡았는지도 판단."""
    arm.move_together({"gripper": arm.gripper_to_raw(value)}, settle=0.4)
    now = arm.gripper_value()
    msg = f"  그리퍼 {value:.0f} 명령 → 현재 {now:.1f}"
    if value <= GRIPPER_CLOSE:
        msg += "  ✅ 블록 잡음" if now > GRASP_MISS_BELOW else "  ❌ 빈 손 (놓침)"
    print(msg)


def check_heights(q: dict):
    pts = ik.joint_points(q)
    tip_z = ik.tcp_est(q)[2]   # 처짐을 뺀 실제 추정 높이
    if tip_z < MIN_TCP_Z - 0.5:  # IK 계산 오차(0.01mm 수준)로 40.0이 39.99가 돼도 통과하게
        raise ik.Unreachable(f"집게 끝 높이 {tip_z:.1f}mm < {MIN_TCP_Z}mm (공중 테스트 제한)")
    low = {n: p[2] for n, p in pts.items() if n not in ("tcp", "shoulder_pan") and p[2] < MIN_JOINT_Z}
    if low:
        raise ik.Unreachable("관절이 너무 낮음: " + ", ".join(f"{n} z={z:.1f}" for n, z in low.items()))
    return pts


# ── 수평으로 탑에 놓기 (sideplace) ─────────────────────────────────────────────────
SIDE_TILT_DEG = 30.0       # 탑과 같은 반경에서 이만큼 옆으로 비킨 곳에서 눕힌다 (탑을 스치지 않게)
SIDE_LIFT_CLEAR = 15.0     # 눕히고 돌아갈 때 블록 바닥이 탑 꼭대기보다 이만큼 위
SIDE_SLOW_FROM = 5.0       # 놓을 높이보다 이만큼 위부터 1mm씩
SIDE_RELEASE_GAP = 2.0     # 블록 바닥이 아래층 윗면 + 이만큼일 때 놓기 (4층부터)
# 3층만: 높이 보정 후 2mm로는 손목(4번) 한계를 넘어서 더 위에서 놓음 (2026-11-28 계산)
#   대회장(베이스 -17.5, 탑 반경 223) 6mm부터 됨, 집(베이스 0, 탑 (0,240)) 10mm부터 됨
SIDE_RELEASE_GAP_L3_VENUE = 6.0
SIDE_RELEASE_GAP_L3_HOME = 10.0


def side_release_gap(level: int) -> float:
    """수평으로 놓을 때 블록 바닥과 아래층 윗면 사이 틈 [mm]."""
    if level == 3:
        return SIDE_RELEASE_GAP_L3_HOME if ik.BASE_BOTTOM_Z == 0 else SIDE_RELEASE_GAP_L3_VENUE
    return SIDE_RELEASE_GAP
SIDE_RETREAT_MM = 6.0      # 놓은 뒤 그리퍼가 열리는 반대쪽(옆)으로
SIDE_RETREAT_UP = 30.0     # 그다음 위로 (집게 끝이 방금 놓은 블록 윗면보다 약 10mm 위가 되게 → 옆으로 돌아 나갈 때 안 침)
BLOCK_HALF_DIAG = 17.7     # 블록이 비스듬할 때 중심에서 가장 먼 모서리까지 (안전하게 계산)
# 수평 자세 높이 보정: 4번 -10° / 5번 -6° 보정을 넣은 상태에서 집게 끝이 명령보다 높게 감
#   실측(집, 2026-11-28, side 0 250 z): z 70 → 77, 100 → 112, 130 → 145 (+7, +12, +15mm)
#   → 높아지는 양 = SIDE_DZ_K × (베이스 바닥 위 높이) + SIDE_DZ_C  (직선 맞춤). 그만큼 낮춰서 명령
#   집(베이스 바닥 = z 0)에서 잰 값이라 '베이스 바닥 위 높이'로 계산 (대회장은 같은 z라도 팔이 17.5mm 더 높이 뻗음)
SIDE_DZ_K = 0.1333
SIDE_DZ_C = -2.0


# 수평 자세 거리 보정: 같은 y 240 명령에 수직 자세는 245, 수평 자세는 255 (실측 집, 2026-11-28, side 0 240 100)
#   → 수평이 수직보다 10mm 더 멀리 감. 탑은 수직으로 쌓은 자리이므로 수평을 수직에 맞춤: 회전축 쪽으로 10mm 당겨서 명령
SIDE_DR_MM = 10.0


def side_xy(x: float, y: float, t: float = 1.0) -> tuple[float, float]:
    """수평 자세로 (x, y)에 가도록 명령할 (x, y): 회전축 쪽으로 SIDE_DR_MM × t 당김 (t = 눕히는 정도 0~1)."""
    r = math.hypot(x, y)
    k = (r - SIDE_DR_MM * t) / r
    return x * k, y * k


def side_dz(z: float) -> float:
    """수평 자세에서 집게 끝(= 든 블록 중심) 높이 z로 명령하면 실제로 더 높아지는 양 [mm]."""
    return SIDE_DZ_K * (z - ik.BASE_BOTTOM_Z) + SIDE_DZ_C


def side_place_pose(cx, cy, cz, roll, limits, side_pitch, side_roll):
    qm = ik.ik_side_grasp(cx, cy, cz, roll, limits)                  # 실제로 팔이 가는 모양 (검사용)
    qc = ik.ik_side_grasp(*side_xy(cx, cy), cz - side_dz(cz), roll, limits)   # 멀어지고 높아지는 만큼 당기고 낮춰서 명령
    qs = {**qc, "wrist_flex": qc["wrist_flex"] - side_pitch, "wrist_roll": qc["wrist_roll"] + side_roll}
    limits.check(qs)
    return qs, qm


def plan_side_place(tx, ty, level, limits, side_pitch, side_roll, now_deg):
    """수평으로 탑 (tx, ty)의 level 층에 놓는 자세 목록과 검사 결과. 움직이지 않음 (계산만).
    반환 [(이름, 보낼 각도, 모델 각도, 느리게?), ...]. 보낼 각도 = 모델 각도 + 처짐·비틀림 보정.
    모델 각도(보정 전)는 실제로 팔이 가는 모양이라 거리 검사에 쓴다. 안 되면 ik.Unreachable."""
    import math
    r_t, a_t = math.hypot(tx, ty), math.degrees(math.atan2(ty, tx))
    top = 25.0 * (level - 1)                                # 아래층 윗면 (탑 꼭대기)
    release_c = top + 12.5 + side_release_gap(level)       # 놓을 때 블록 중심 높이
    lift_c = top + 12.5 + SIDE_LIFT_CLEAR                  # 눕히고 돌아갈 때 블록 중심 높이
    roll = ik.side_roll(tx, ty, release_c)

    def side_q(cx, cy, cz):
        return side_place_pose(cx, cy, cz, roll, limits, side_pitch, side_roll)

    def at(angle, cz):
        return side_q(r_t * math.cos(math.radians(angle)), r_t * math.sin(math.radians(angle)), cz)

    def try_side(sign):
        steps = []
        a_tilt = a_t + sign * SIDE_TILT_DEG
        # 1 눕히기: 블록 중심을 지금 자리 → 눕힐 자리로 직선으로 옮기면서 집게를 90° → 0° 로 15°씩 눕힘
        #   (한 번에 관절을 움직이면 블록이 크게 휘둘러져 책상·탑 쪽으로 내려감). 보정도 조금씩 늘림
        f0 = ik.fk(now_deg)
        c0 = f0["tcp"] + ik.GRASP_OFFSET_MM * f0["open_dir"] - ik.SIDE_CENTER_BACK_MM * f0["pointing"]
        c1 = (r_t * math.cos(math.radians(a_tilt)), r_t * math.sin(math.radians(a_tilt)), lift_c)
        r0 = now_deg["wrist_roll"]
        n_tilt = 6
        for k in range(1, n_tilt + 1):
            t = k / n_tilt
            cx, cy, cz = (c0[i] + (c1[i] - c0[i]) * t for i in range(3))
            qm = ik.ik_side_grasp(cx, cy, cz, r0 + (roll - r0) * t, limits, alpha_deg=90.0 * (1 - t))
            qc = ik.ik_side_grasp(*side_xy(cx, cy, t), cz - side_dz(cz) * t, r0 + (roll - r0) * t, limits,
                                  alpha_deg=90.0 * (1 - t))
            qs = {**qc, "wrist_flex": qc["wrist_flex"] - side_pitch * t, "wrist_roll": qc["wrist_roll"] + side_roll * t}
            limits.check(qs)
            steps.append((f"1 눕히기 {90 * (1 - t):.0f}°", qs, qm, False))
        n = int(SIDE_TILT_DEG // 5)
        for i in range(1, n + 1):
            steps.append((f"2 탑 쪽으로 {a_tilt - sign * 5 * i:.0f}°", *at(a_tilt - sign * 5 * i, lift_c), False))
        for cz in [c for c in (top + 12.5 + SIDE_LIFT_CLEAR - 5 * k for k in range(1, 10)) if c > release_c + SIDE_SLOW_FROM]:
            steps.append((f"3 내려가기 {cz:.0f}", *side_q(tx, ty, cz), False))
        cz = release_c + SIDE_SLOW_FROM
        while cz > release_c + 1e-6:
            cz = max(release_c, cz - 1.0)
            steps.append((f"3 천천히 {cz:.1f}", *side_q(tx, ty, cz), True))
        f = ik.fk(steps[-1][2])
        od = f["open_dir"]
        rx, ry, rz = f["tcp"][0] - SIDE_RETREAT_MM * od[0], f["tcp"][1] - SIDE_RETREAT_MM * od[1], f["tcp"][2]
        for name, z in (("5 옆으로 빼기", rz), ("5 위로", rz + SIDE_RETREAT_UP)):
            qm = ik.ik_side(rx, ry, z, roll, limits)
            qc = ik.ik_side(*side_xy(rx, ry), z - side_dz(z), roll, limits)
            qs = {**qc, "wrist_flex": qc["wrist_flex"] - side_pitch, "wrist_roll": qc["wrist_roll"] + side_roll}
            limits.check(qs)
            steps.append((name, qs, qm, True))
        back_c = release_c + SIDE_RETREAT_UP
        for i in range(1, n + 1):
            steps.append((f"6 비키기 {a_t + sign * 5 * i:.0f}°", *at(a_t + sign * 5 * i, back_c), False))
        return steps

    last = None
    for sign in (1, -1):        # 반시계 쪽에서 눕혀 보고, 안 되면 시계 쪽
        try:
            steps = try_side(sign)
        except ik.Unreachable as e:
            last = e
            continue
        # 경로 검사 (보정 전 모델 각도로): 지금 자세 → 단계들
        prev = {n: now_deg[n] for n in ik.JOINTS}
        problems = []
        for name, _, qm, _slow in steps:
            for s in range(1, 21):
                q = {n: prev[n] + (qm[n] - prev[n]) * s / 20 for n in ik.JOINTS}
                f = ik.fk(q)
                c = f["tcp"] + ik.GRASP_OFFSET_MM * f["open_dir"] - ik.SIDE_CENTER_BACK_MM * f["pointing"]
                low = c[2] - BLOCK_HALF_DIAG
                holding = not name.startswith(("5", "6"))
                if holding and low < 5.0:
                    problems.append(f"{name}: 든 블록이 책상에 너무 가까움 ({low:.0f}mm)")
                    break
                near = math.hypot(c[0] - tx, c[1] - ty) < 40.0
                if holding and near and not name.startswith("3") and low < top + 3.0:
                    problems.append(f"{name}: 탑 근처에서 블록이 탑 꼭대기보다 낮음 ({low - top:+.0f}mm)")
                    break
                pts = ik.joint_points(q)
                jl = min(p[2] for n, p in pts.items() if n not in ("tcp", "shoulder_pan"))
                if jl < MIN_JOINT_Z:
                    problems.append(f"{name}: 관절이 너무 낮음 ({jl:.0f}mm)")
                    break
            prev = qm
        if problems:
            last = ik.Unreachable("; ".join(problems[:3]))
            continue
        return steps, {"top": top, "release_c": release_c, "lift_c": lift_c, "roll": roll,
                       "tilt_side": "반시계" if sign > 0 else "시계"}
    raise last


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port")
    parser.add_argument("--speed", type=float, default=5.0, help="가장 많이 움직이는 관절 속도 (도/초, 기본 5)")
    parser.add_argument("--frame", choices=["world", "robot"], default="world",
                        help="world(기본, 규정): x 오른쪽, y 기둥 쪽 / robot: 옛 팀 템플릿용 X 정면, Y 왼쪽")
    parser.add_argument("--base-z", type=float, default=0.0,
                        help="좌표 z=0 기준에서 로봇 베이스 바닥의 높이. 책상 위 연습 0, 대회장(판 위가 0) -17.5")
    parser.add_argument("--no-correct", action="store_true", help="도착 후 처짐 보정 끄기 (보정 전후 비교용)")
    parser.add_argument("--min-z", type=float, default=MIN_TCP_Z,
                        help=f"집게 끝 최소 높이 [mm] (기본 {MIN_TCP_Z:.0f}). 오차를 확인한 뒤에만 낮추세요")
    parser.add_argument("--wrist-offset", type=float, default=None,
                        help=f"손목(4번) 0° 보정 [도] 시험용. 생략하면 ik.py 값 ({ik.JOINT_OFFSET_DEG['wrist_flex']:+.1f}). "
                             "+1° = 집게 끝 약 2.9mm 로봇 쪽으로")
    parser.add_argument("--pan-offset", type=float, default=None,
                        help=f"1번 회전 0° 보정 [도] 시험용. 생략하면 ik.py 값 ({ik.JOINT_OFFSET_DEG['shoulder_pan']:+.1f}). "
                             "+ = 시계방향으로 돌려 보냄")
    # 실측 (2026-11-28, side 0 235 100, 폰 수평계): 보정 없이 처짐 10.2° · 비틀림 7.5°
    # → 10/+7.5 일 때 처짐 2.6° · 비틀림 13.5° → 13/-6 일 때 둘 다 2° 이내 (폰 무게 167g 를 얹은 채)
    # → 폰 무게를 손으로 받치고 재니 13 은 끝이 2.4° 위 → 10/-6, 블록을 든 채: 처짐 -0.9° · 비틀림 -0.5°
    parser.add_argument("--side-pitch", type=float, default=10.0,
                        help="side 명령에서만: 집게 끝을 이만큼 위로 [도] (4번 -값). 실측으로 맞춘 값 10")
    parser.add_argument("--side-roll", type=float, default=-6.0,
                        help="side 명령에서만: 5번을 이만큼 더 돌림 [도]. 실측으로 맞춘 값 -6")
    args = parser.parse_args()
    if abs(args.side_pitch) > 20 or abs(args.side_roll) > 20:
        sys.exit("--side-pitch, --side-roll 은 -20~20 사이로 지정하세요.")
    if args.pan_offset is not None:
        if abs(args.pan_offset) > 10:
            sys.exit("--pan-offset 은 -10~10 사이로 지정하세요.")
        ik.JOINT_OFFSET_DEG["shoulder_pan"] = args.pan_offset
    if args.wrist_offset is not None:
        if abs(args.wrist_offset) > 20:
            sys.exit("--wrist-offset 은 -20~20 사이로 지정하세요.")
        ik.JOINT_OFFSET_DEG["wrist_flex"] = args.wrist_offset
    if args.min_z < 3:
        sys.exit("--min-z 는 3mm 이상으로 지정하세요 (집게 끝이 바닥에 닿지 않게).")
    globals()["MIN_TCP_Z"] = args.min_z
    if not 0 < args.speed <= 30:
        sys.exit("--speed 는 0보다 크고 30 이하로 지정하세요.")

    ik.BASE_BOTTOM_Z = args.base_z
    limits = ik.Limits.from_calibration()
    cal = json.loads(CAL_FILE.read_text(encoding="utf-8"))
    arm = Arm(args.port or find_port(), cal, args.speed)
    names = ik.JOINTS  # 그리퍼(6번)는 움직이지 않음

    print(f"좌표계: {'대회 (x 오른쪽, y 정면)' if args.frame == 'world' else '로봇 (X 정면, Y 왼쪽)'}, "
          f"베이스 바닥 z = {args.base_z} mm, 속도 {args.speed}°/s, 집게 끝 최소 높이 {MIN_TCP_Z:.0f} mm, "
          f"손목 보정 {ik.JOINT_OFFSET_DEG['wrist_flex']:+.1f}°, 회전 보정 {ik.JOINT_OFFSET_DEG['shoulder_pan']:+.1f}°")
    try:
        arm.check_status()
        print("\n현재 각도:")
        arm.print_angles()
        start = {n: arm.present(n) for n in names}
        input("\n⚠️ 주변을 비우고 손을 팔 근처에 두세요. Enter → 현재 자세로 고정...")
        arm.hold_all()
        print("고정 완료.")
        holding = False

        while True:
            text = input("\n목표 (x y z [yaw] / grab x y z [yaw] / side x y z / sideplace x y 층 / open [값] / close [값] / home / q): ").strip().lower()
            if text == "q":
                break
            if text == "home":
                print("시작 자세로 이동 중...")
                arm.move_together(start)
                continue
            word = text.split()[0] if text else ""
            if word == "sideplace":  # sideplace x y 층: 들고 있는 블록을 수평 자세로 탑 (x, y)의 그 층에 놓기
                try:
                    parts = text.split()
                    if len(parts) != 4:
                        raise ValueError("예: sideplace 0 240 3   (탑 중심 x y, 놓을 층)")
                    tx, ty, level = float(parts[1]), float(parts[2]), int(parts[3])
                    if level < 3:
                        raise ValueError("수평 놓기는 3층부터 (1~2층은 수직으로)")
                    if arm.gripper_value() <= GRASP_MISS_BELOW:
                        raise ValueError(f"블록을 쥐고 있지 않음 (그리퍼 {arm.gripper_value():.1f}). 먼저 블록을 끼우고 close")
                    now_deg = {n: to_deg(arm.present(n), cal[n]) for n in names}
                    steps, info = plan_side_place(tx, ty, level, limits, args.side_pitch, args.side_roll, now_deg)
                except (ValueError, ik.Unreachable) as e:
                    print(f"  ✗ {e}")
                    continue
                print(f"  수평 놓기: 탑 ({tx:.1f}, {ty:.1f}) {level}층 — 아래층 윗면 {info['top']:.0f}mm, "
                      f"놓을 때 블록 바닥 {info['release_c'] - 12.5:.0f}mm, {info['tilt_side']} 쪽 {SIDE_TILT_DEG:.0f}°에서 눕힘")
                print(f"  보정: 4번 -{args.side_pitch:.1f}°, 5번 {args.side_roll:+.1f}° | 단계 {len(steps)}개, 경로 검사 통과")
                for name, qs, _, _ in steps[:1] + steps[-1:]:
                    print(f"    {name:<16} " + ", ".join(f"{n.split('_')[0][:5]}{n.split('_')[1][:4]} {v:+.0f}°"
                                                     for n, v in qs.items()))
                if input("  ⚠️ 탑 주변을 비우고 손을 근처에. Enter=시작 (Ctrl+C=즉시 정지), 다른 키=취소: ").strip():
                    continue
                normal_speed = arm.speed
                released = False
                try:
                    for name, qs, _, slow in steps:
                        if name.startswith("5") and not released:   # 놓기 (내려가기 끝난 뒤, 빼기 전에)
                            set_gripper(arm, GRIPPER_OPEN)
                            released = True
                            print("  4 놓기: 그리퍼 열림")
                        arm.speed = min(normal_speed, 10.0) if slow else normal_speed
                        arm.move_together({n: arm.deg_to_raw(n, qs[n]) for n in names}, settle=0.1 if slow else 0.0,
                                          correct=False)
                        print(f"  {name}")
                finally:
                    arm.speed = normal_speed
                holding = False
                print("  끝. 블록이 탑 위에 반듯하게 놓였는지 보세요. 그다음 home 을 입력하면 시작 자세로 돌아갑니다.")
                continue
            if word == "side":  # side x y z: 집게를 회전축에서 바깥쪽 수평으로 (빈 손 시험용)
                try:
                    x, y, z, _ = parse_target(text[4:], args.frame)
                    roll = ik.side_roll(x, y, z)
                    q = ik.ik_side(*side_xy(x, y), z - side_dz(z), roll, limits)   # 멀어지고 높아지는 만큼 당기고 낮춰서 명령
                    # 실측 보정 (수평 자세에서만): 집게 끝이 처진 만큼 4번을 빼서 위로, 비틀린 만큼 5번을 돌림
                    q["wrist_flex"] -= args.side_pitch
                    q["wrist_roll"] += args.side_roll
                    limits.check(q)
                    pts = check_heights(q)
                    now_deg = {n: to_deg(arm.present(n), cal[n]) for n in names}
                    # 지금 자세 → 목표까지 가는 길 전체 검사 (수직 → 수평은 집게를 크게 휘두름)
                    path_tip, path_joint = 1e9, 1e9
                    for s in range(41):
                        qi = {n: now_deg[n] + (q[n] - now_deg[n]) * s / 40 for n in names}
                        pp = ik.joint_points(qi)
                        path_tip = min(path_tip, pp["tcp"][2])
                        path_joint = min(path_joint, min(p[2] for n, p in pp.items() if n not in ("tcp", "shoulder_pan")))
                    if path_tip < MIN_TCP_Z - 0.5 or path_joint < MIN_JOINT_Z:
                        raise ik.Unreachable(f"가는 길에 너무 낮아짐 (집게 끝 최저 {path_tip:.0f}mm, 관절 최저 {path_joint:.0f}mm)")
                except (ValueError, ik.Unreachable) as e:
                    print(f"  ✗ {e}")
                    continue
                f = ik.fk(q)
                print(f"  보정: 거리 -{SIDE_DR_MM:.0f}mm, 높이 {-side_dz(z):+.1f}mm, 4번 -{args.side_pitch:.1f}° (집게 끝 위로), 5번 {args.side_roll:+.1f}° (비틀림) "
                      "→ 아래 '집게 방향'은 보정이 들어간 계산값이라 수평이 아니게 보이는 게 정상")
                print(f"  수평 자세: 집게 끝 ({x:.1f}, {y:.1f}, {z:.1f}), 집게 방향 "
                      f"({f['pointing'][0]:+.2f}, {f['pointing'][1]:+.2f}, {f['pointing'][2]:+.2f}), 닫히는 축 "
                      f"({f['open_dir'][0]:+.2f}, {f['open_dir'][1]:+.2f}, {f['open_dir'][2]:+.2f})")
                for n in names:
                    print(f"    {n:<14} {now_deg[n]:+8.2f}° → {q[n]:+8.2f}°")
                print(f"  가는 길: 집게 끝 최저 {path_tip:.0f}mm, 관절 최저 {path_joint:.0f}mm")
                if input("  Enter=이동, 다른 키=취소: ").strip():
                    continue
                targets = {n: arm.deg_to_raw(n, q[n]) for n in names}
                arm.move_together(targets, correct=not args.no_correct)
                now = {n: to_deg(arm.present(n), cal[n]) for n in names}
                g = ik.fk(now)
                print(f"  도착. 실제 각도로 계산한 집게 끝 ({g['tcp'][0]:.1f}, {g['tcp'][1]:.1f}, {g['tcp'][2]:.1f}), "
                      f"집게 방향 ({g['pointing'][0]:+.2f}, {g['pointing'][1]:+.2f}, {g['pointing'][2]:+.2f})")
                print("  → 옆에서 보고 집게가 수평으로 바깥을 향하는지, 주변에 닿는 게 없는지 확인하세요.")
                continue
            if word in ("open", "close"):  # open / close / open 50 / close 0
                parts = text.split()
                try:
                    value = float(parts[1]) if len(parts) > 1 else (GRIPPER_OPEN if word == "open" else GRIPPER_CLOSE)
                except ValueError:
                    print("  ✗ 예: open, open 50, close, close 0")
                    continue
                if not 0 <= value <= 100:
                    print("  ✗ 그리퍼 값은 0~100")
                    continue
                set_gripper(arm, value)
                if word == "open":
                    holding = False
                continue
            grab = text.startswith("grab")
            if grab:
                text = text[4:]
            # 잡기 중이거나 블록을 든 동안에는 좌표 = 블록 중심 (고정 집게를 13mm 비킨 자세)
            solve = ik.ik_grasp if (grab or holding) else ik.ik_topdown
            try:
                x, y, z, yaw = parse_target(text, args.frame)
                q = solve(x, y, z, yaw, limits)
                pts = check_heights(q)
                if grab:  # 블록 위에서 수직으로 내려가기 위한 경유점
                    above_z = z + GRAB_APPROACH
                    q_above = solve(x, y, above_z, yaw, limits)
                    check_heights(q_above)
            except (ValueError, ik.Unreachable) as e:
                print(f"  ✗ {e}")
                continue

            if grab:
                print(f"  잡기: ({x:.1f}, {y:.1f}) 위 {above_z:.0f}mm로 이동하며 그리퍼 {GRIPPER_OPEN:.0f}까지 열기 "
                      f"→ z={z:.0f}까지 수직 하강 → 그리퍼 닫기({GRIPPER_CLOSE:.0f})")
                if input("  Enter=실행, 다른 키=취소: ").strip():
                    continue
                targets = {n: arm.deg_to_raw(n, q_above[n]) for n in names}
                targets["gripper"] = arm.gripper_to_raw(GRIPPER_OPEN)  # 이동하면서 동시에 열기
                arm.move_together(targets, correct=not args.no_correct)
                steps = max(1, round(GRAB_APPROACH / 10))
                for i in range(1, steps + 1):  # 10mm 간격으로 IK → 비스듬히 내려가지 않음
                    qi = solve(x, y, above_z - GRAB_APPROACH * i / steps, yaw, limits)
                    arm.move_together({n: arm.deg_to_raw(n, qi[n]) for n in names}, settle=0.0 if i < steps else 0.3,
                                       correct=not args.no_correct)
                set_gripper(arm, GRIPPER_CLOSE)  # 도착하자마자 닫기
                holding = True
                print("  (블록을 든 상태: 이제 입력하는 좌표는 블록 중심 기준. open 하면 해제)")
                continue

            print(f"  대회 좌표 목표: x={x:.1f}, y={y:.1f}, z={z:.1f}, yaw={yaw:.1f}")
            for n in names:
                print(f"    {n:<14} {to_deg(arm.present(n), cal[n]):+8.2f}° → {q[n]:+8.2f}°")
            lowest = min((p[2], n) for n, p in pts.items() if n != "tcp")
            print(f"  가장 낮은 관절: {lowest[1]} z={lowest[0]:.1f}mm")
            if input("  Enter=이동, 다른 키=취소: ").strip():
                continue

            targets = {n: arm.deg_to_raw(n, q[n]) for n in names}
            arm.move_together(targets, correct=not args.no_correct)
            now = {n: to_deg(arm.present(n), cal[n]) for n in names}
            reached = ik.tcp_est(now)   # 처짐을 뺀 실제 추정 위치
            errs = arm.joint_errors_deg(targets)
            print(f"  관절 오차 (목표−실제, 보정 {'끔' if args.no_correct else '켬'}): "
                  + ", ".join(f"{n.split('_')[0][:5]}{n.split('_')[1][:4]} {e:+.2f}°" for n, e in errs.items()))
            print("  도착. 실제 각도로 계산한 집게 끝 위치 (대회 좌표):")
            print(f"    x={reached[0]:.1f}, y={reached[1]:.1f}, z={reached[2]:.1f}  "
                  f"(목표와 차이 {((reached[0]-x)**2 + (reached[1]-y)**2 + (reached[2]-z)**2) ** 0.5:.1f}mm)")
            print("  → 자로 집게 끝의 실제 위치와 높이를 재서 비교하세요.")

        print("시작 자세로 돌아가는 중...")
        arm.move_together(start)
        input("⚠️ 팔을 받친 뒤 Enter → 토크를 끕니다...")
        if arm.release_all():
            print("토크 꺼짐. 끝.")

    except (KeyboardInterrupt, StuckError, IOError) as e:
        arm.hold_here()
        reason = "Ctrl+C" if isinstance(e, KeyboardInterrupt) else str(e)
        print(f"\n\n정지 ({reason})")
        print("현재 자세에서 멈췄습니다. ⚠️ 팔을 받친 상태에서 토크 끄기: python go_zero.py --release")
    finally:
        arm.close()


if __name__ == "__main__":
    main()
