"""
SO-101 관절을 하나씩 천천히 0°(LeRobot 기준: 캘리브레이션 범위의 가운데)로 보낸다.

실행:
    python go_zero.py                # 포트 자동
    python go_zero.py --port COM7

동작:
    1. 모든 관절 토크를 켜서 현재 자세로 고정 (켜는 순간 튀지 않도록 목표 = 현재 위치)
    2. 어깨 → 팔꿈치 → 손목 → 몸통 → 손목 회전 순서로 하나씩 0°까지 천천히 이동
       Enter = 이 관절 이동 / a = 남은 관절 모두 / s = 건너뛰기 / q = 그만
    3. 끝나면 0° 자세 유지 → 사진 촬영 → 원래 자세로 되돌린 뒤 토크 끄기
    Ctrl+C = 그 자리에서 멈추고 고정

⚠️ 팔이 닿는 범위의 물건을 치우고, 손을 팔 근처에 두고 실행하세요. 그리퍼는 움직이지 않습니다.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import scservo_sdk as scs

from read_calibration import ADDR_PRESENT_POS, BAUDRATE, MAX_RES, MOTORS, find_port

ADDR_TORQUE_ENABLE = 40
ADDR_GOAL_POS = 42

MOVE_ORDER = ["shoulder_lift", "elbow_flex", "wrist_flex", "shoulder_pan", "wrist_roll"]
SPEED_DEG_PER_S = 5.0  # --speed 로 바꿀 수 있음
STEP_S = 0.02
CAL_FILE = Path(__file__).resolve().parent / "calibration" / "roboton_follower.json"


ADDR_STATUS = 65
RETRIES = 3  # 통신 패킷이 가끔 깨질 때 다시 시도하는 횟수
# 도착 후 처짐 보정 (실측 2026-11-25: 보정 전 목표 대비 1.4~4.2mm, 항상 아래·안쪽으로 처짐, 멀리 뻗을수록 큼)
CORRECT_TOL_DEG = 0.3    # 이 안에 들어오면 보정 끝
CORRECT_MAX_DEG = 6.0    # 관절마다 이 이상은 더 밀지 않음 (걸렸을 때 무리하지 않게)
CORRECT_ITERS = 6
CORRECT_WAIT_S = 0.06    # 멈춤 확인 간격
CORRECT_GAIN = 0.8       # 오차의 80%만 더해 조금씩 다가감 (지나침 방지)
FOLLOW_LIMIT_DEG = 8.0  # 목표보다 이만큼 뒤처지면 어딘가 걸린 것으로 보고 멈춤
# 1번(shoulder_pan)은 ±100°를 넘지 않는다: 로봇 옆에 팔 고정 막대가 있어서 +110°에서 부딪힐 뻔함 (2026-11-28).
# ik.PAN_LIMIT_DEG 와 같은 값. 어떤 프로그램이든 모터에 이 밖의 각도를 보내지 않는다
PAN_LIMIT_DEG = 100.0


class StuckError(RuntimeError):
    pass


def read_any(packet, port, motor_id: int, addr: tuple[int, int]) -> int:
    """통신 실패만 오류로 본다. 과부하 같은 상태 플래그가 있어도 값은 읽는다."""
    address, length = addr
    fn = packet.read1ByteTxRx if length == 1 else packet.read2ByteTxRx
    for _ in range(RETRIES):
        value, result, _ = fn(port, motor_id, address)
        if result == scs.COMM_SUCCESS:
            return value
        time.sleep(0.005)
    raise IOError(f"ID {motor_id} 주소 {address} 읽기 실패({RETRIES}회): {packet.getTxRxResult(result)}")


def write(packet, port, motor_id: int, address: int, value: int, size: int, ignore_status: bool = False):
    """ignore_status=True면 모터 상태 플래그(과부하 등)가 켜져 있어도 쓰기를 계속한다 (토크 끄기용)."""
    fn = packet.write1ByteTxRx if size == 1 else packet.write2ByteTxRx
    for _ in range(RETRIES):  # 같은 값을 다시 쓰는 것이라 재시도해도 안전
        result, error = fn(port, motor_id, address, value)
        if result == scs.COMM_SUCCESS:
            break
        time.sleep(0.005)
    else:
        raise IOError(f"ID {motor_id} 주소 {address} 쓰기 실패({RETRIES}회): {packet.getTxRxResult(result)}")
    if error != 0 and not ignore_status:
        raise IOError(f"ID {motor_id} 모터 오류: {packet.getRxPacketError(error)}")


def to_deg(raw: float, cal: dict) -> float:
    return (raw - (cal["range_min"] + cal["range_max"]) / 2) * 360 / MAX_RES


class Arm:
    def __init__(self, port_name: str, calibration: dict, speed: float = SPEED_DEG_PER_S):
        self.cal = calibration
        self.speed = speed
        self.ids = dict(MOTORS)
        self.port = scs.PortHandler(port_name)
        self.packet = scs.PacketHandler(0)
        if not self.port.openPort():
            sys.exit(f"{port_name} 포트를 열 수 없습니다. 다른 프로그램(read_calibration --watch 등)을 닫으세요.")
        if not self.port.setBaudRate(BAUDRATE):
            sys.exit("통신 속도 설정 실패")

    def present(self, name: str) -> int:
        return read_any(self.packet, self.port, self.ids[name], ADDR_PRESENT_POS)

    def goal(self, name: str, raw: float):
        cal = self.cal[name]
        if name == "shoulder_pan":  # ±100° 밖으로 절대 안 나감 (팔 고정 막대)
            lim = PAN_LIMIT_DEG * MAX_RES / 360
            mid = (cal["range_min"] + cal["range_max"]) / 2
            raw = min(max(raw, mid - lim), mid + lim)
        raw = int(round(min(max(raw, cal["range_min"]), cal["range_max"])))  # 범위 밖으로 절대 안 나감
        # 그리퍼는 블록을 꽉 쥐면 과부하 플래그가 켜지는 게 정상 → 플래그를 무시하고 계속 명령
        write(self.packet, self.port, self.ids[name], ADDR_GOAL_POS, raw, 2, ignore_status=(name == "gripper"))

    def gripper_to_raw(self, value_0_100: float) -> float:
        cal = self.cal["gripper"]
        return cal["range_min"] + value_0_100 / 100 * (cal["range_max"] - cal["range_min"])

    def gripper_value(self) -> float:
        cal = self.cal["gripper"]
        return (self.present("gripper") - cal["range_min"]) / (cal["range_max"] - cal["range_min"]) * 100

    def check_status(self):
        """과부하 등 오류 플래그가 남아 있는 모터가 있으면 시작하지 않는다."""
        bad = []
        for name, motor_id in MOTORS:
            if name == "gripper":  # 그리퍼는 블록을 쥐면 플래그가 켜질 수 있어 검사에서 제외
                continue
            status = read_any(self.packet, self.port, motor_id, (ADDR_STATUS, 1))
            if status:
                bad.append(f"{name}(ID {motor_id}, status={status})")
        if bad:
            sys.exit("오류 플래그가 남은 모터: " + ", ".join(bad)
                     + "\n→ 팔을 받치고 모터 전원(12V)을 껐다 켠 뒤 다시 실행하세요.")

    def hold_all(self):
        """목표를 현재 위치로 맞춘 다음 토크를 켠다 → 켜는 순간 튀지 않는다."""
        for name, motor_id in MOTORS:
            self.goal(name, self.present(name))
            write(self.packet, self.port, motor_id, ADDR_TORQUE_ENABLE, 1, 1)

    def hold_here(self):
        """오류가 났을 때: 움직이던 목표를 지우고 지금 위치에서 멈춘다."""
        for name, motor_id in MOTORS:
            try:
                raw = self.present(name)
                cal = self.cal[name]
                raw = int(round(min(max(raw, cal["range_min"]), cal["range_max"])))
                write(self.packet, self.port, motor_id, ADDR_GOAL_POS, raw, 2, ignore_status=True)
            except Exception:
                pass

    def release_all(self):
        failed = []
        for name, motor_id in MOTORS:  # 한 모터가 실패해도 나머지는 계속 끈다
            try:
                write(self.packet, self.port, motor_id, ADDR_TORQUE_ENABLE, 0, 1, ignore_status=True)
            except Exception as e:
                failed.append(f"{name}: {e}")
        if failed:
            print("토크 끄기 실패:", *failed, sep="\n  ")
            print("→ 모터 전원(12V)이 켜져 있는지 확인하세요. 계속 실패하면 팔을 받친 채 전원을 뽑으세요.")
        return not failed

    def move_slowly(self, name: str, target_raw: float):
        start = self.present(name)
        step_raw = self.speed * STEP_S * MAX_RES / 360
        n = max(1, int(abs(target_raw - start) / step_raw))
        limit_raw = FOLLOW_LIMIT_DEG * MAX_RES / 360
        for i in range(1, n + 1):
            goal = start + (target_raw - start) * i / n
            self.goal(name, goal)
            time.sleep(STEP_S)
            if i % 10 == 0:  # 0.2초마다 실제로 따라오고 있는지 확인
                lag = abs(goal - self.present(name))
                if lag > limit_raw:
                    raise StuckError(f"{name}이(가) 목표보다 {lag * 360 / MAX_RES:.1f}° 뒤처짐 — 어딘가 걸렸거나 힘이 부족합니다")
        time.sleep(0.4)  # 도착 대기

    def deg_to_raw(self, name: str, deg: float) -> float:
        cal = self.cal[name]
        return (cal["range_min"] + cal["range_max"]) / 2 + deg * MAX_RES / 360

    def move_together(self, targets_raw: dict, check=None, settle: float = 0.5, correct: bool = True):
        """
        여러 관절을 동시에 출발·동시에 도착하도록 천천히 이동 (가장 많이 움직이는 관절이 speed°/s).
        check: 매 스텝 호출되는 함수 — 예외를 던지면 그 자리에서 멈춘다 (q 키, 시간 초과 등).
        그리퍼는 물체를 잡으면 목표에 못 미치는 게 정상이므로 막힘 감지에서 뺀다.
        """
        if "shoulder_pan" in targets_raw:  # 1번이 ±100°를 넘는 목표면 아예 출발하지 않음
            pan = to_deg(targets_raw["shoulder_pan"], self.cal["shoulder_pan"])
            if abs(pan) > PAN_LIMIT_DEG + 0.5:
                raise StuckError(f"1번 모터 목표 {pan:+.1f}° — ±{PAN_LIMIT_DEG:.0f}° 제한(팔 고정 막대) 밖이라 움직이지 않음")
        start = {n: self.present(n) for n in targets_raw}
        biggest = max(abs(targets_raw[n] - start[n]) for n in targets_raw)
        step_raw = self.speed * STEP_S * MAX_RES / 360
        steps = max(1, int(biggest / step_raw))
        limit_raw = FOLLOW_LIMIT_DEG * MAX_RES / 360
        for i in range(1, steps + 1):
            if check:
                check()
            goals = {n: start[n] + (targets_raw[n] - start[n]) * i / steps for n in targets_raw}
            for n, g in goals.items():
                self.goal(n, g)
            time.sleep(STEP_S)
            if i % 10 == 0:
                for n, g in goals.items():
                    if n == "gripper":
                        continue
                    lag = abs(g - self.present(n))
                    if lag > limit_raw:
                        raise StuckError(f"{n}이(가) 목표보다 {lag * 360 / MAX_RES:.1f}° 뒤처짐 — 어딘가 걸렸거나 힘이 부족합니다")
        if settle > 0 and correct:
            time.sleep(min(settle, 0.2))
            self.correct_sag(targets_raw, check)
        else:
            time.sleep(settle)  # 도착 대기

    def correct_sag(self, targets_raw: dict, check=None):
        """
        도착 후 보정: 팔 무게 때문에 목표보다 덜 간(처진) 만큼 목표를 더 밀어 준다.
        모터는 '목표와의 차이에 비례하는 힘'으로 버티므로, 무게가 걸리면 조금 모자란 곳에서 멈춘다 → 그 차이를 더해 줌.
        관절마다 최대 CORRECT_MAX_DEG까지만 더 밀고, CORRECT_TOL_DEG 안에 들어오면 끝.
        """
        names = [n for n in targets_raw if n != "gripper"]
        tol = CORRECT_TOL_DEG * MAX_RES / 360
        cap = CORRECT_MAX_DEG * MAX_RES / 360
        extra = {n: 0.0 for n in names}
        for _ in range(CORRECT_ITERS):
            if check:
                check()
            now = self.wait_still(names)  # 아직 움직이는 중에 재면 너무 많이 밀어서 지나침 → 멈춘 뒤에 잰다
            err = {n: targets_raw[n] - now[n] for n in names}
            if all(abs(e) <= tol for e in err.values()):
                return
            for n, e in err.items():
                if abs(e) > tol:
                    extra[n] = max(-cap, min(cap, extra[n] + CORRECT_GAIN * e))
                    self.goal(n, targets_raw[n] + extra[n])
        self.wait_still(names)

    def wait_still(self, names, timeout: float = 0.8) -> dict:
        """관절들이 멈출 때까지(연속 두 번 읽은 값 차이 ≤ 1 tick) 기다린 뒤 현재 값을 돌려준다."""
        t_end = time.monotonic() + timeout
        prev = {n: self.present(n) for n in names}
        while True:
            time.sleep(CORRECT_WAIT_S)
            now = {n: self.present(n) for n in names}
            if all(abs(now[n] - prev[n]) <= 1 for n in names) or time.monotonic() > t_end:
                return now
            prev = now

    def joint_errors_deg(self, targets_raw: dict) -> dict:
        """목표 대비 현재 각도 차이 (도). + = 목표에 못 미침."""
        return {n: (targets_raw[n] - self.present(n)) * 360 / MAX_RES for n in targets_raw if n != "gripper"}

    def print_angles(self):
        for name, _ in MOTORS:
            raw = self.present(name)
            if name == "gripper":
                c = self.cal[name]
                print(f"    {name:<14} {(raw - c['range_min']) / (c['range_max'] - c['range_min']) * 100:6.1f} (0~100)")
            else:
                print(f"    {name:<14} {to_deg(raw, self.cal[name]):+8.2f}°")

    def close(self):
        self.port.closePort()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", help="예: COM7 (생략하면 자동)")
    parser.add_argument("--calibration", type=Path, default=CAL_FILE)
    parser.add_argument("--speed", type=float, default=SPEED_DEG_PER_S, help="이동 속도 (도/초, 기본 5)")
    args = parser.parse_args()
    if not 0 < args.speed <= 30:
        sys.exit("--speed 는 0보다 크고 30 이하로 지정하세요.")

    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    arm = Arm(args.port or find_port(), calibration, args.speed)
    print(f"이동 속도: {args.speed}°/s")
    start_pose = {}
    try:
        arm.check_status()
        print("\n현재 각도:")
        arm.print_angles()
        start_pose = {name: arm.present(name) for name, _ in MOTORS}

        input("\n⚠️ 주변을 비우고 손을 팔 근처에 두세요. Enter를 누르면 모든 관절을 현재 자세로 고정합니다...")
        arm.hold_all()
        print("고정 완료.\n")

        run_all = False
        for name in MOVE_ORDER:
            cal = calibration[name]
            now = to_deg(arm.present(name), cal)
            if not run_all:
                key = input(f"[{name}] {now:+.2f}° → 0°  (Enter=이동, a=남은 관절 모두, s=건너뛰기, q=그만): ").strip().lower()
                if key == "q":
                    break
                if key == "s":
                    continue
                run_all = key == "a"
            print(f"  {name} 이동 중 ({now:+.2f}° → 0°)...")
            arm.move_slowly(name, (cal["range_min"] + cal["range_max"]) / 2)
            print(f"  도착: {to_deg(arm.present(name), cal):+.2f}°")

        print("\n0° 자세 (고정 중). 지금 사진을 찍고 + 방향을 확인하세요:")
        arm.print_angles()
        input("\n촬영이 끝나면 Enter → 원래 자세로 천천히 돌아간 뒤 토크를 끕니다...")

        for name in reversed(MOVE_ORDER):
            arm.move_slowly(name, start_pose[name])
        input("원래 자세로 돌아왔습니다. ⚠️ 팔을 받친 뒤 Enter → 토크를 끕니다...")
        if arm.release_all():
            print("토크 꺼짐. 끝.")

    except (KeyboardInterrupt, StuckError, IOError) as e:
        arm.hold_here()
        reason = "Ctrl+C" if isinstance(e, KeyboardInterrupt) else str(e)
        print(f"\n\n정지 ({reason})")
        print("현재 자세에서 멈췄습니다. 토크가 켜진 관절은 자세를 유지합니다.")
        print("⚠️ 팔을 받친 상태에서 토크 끄기: python go_zero.py --release")
    finally:
        arm.close()


def release_only():
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", action="store_true")
    parser.add_argument("--port")
    args = parser.parse_args()
    arm = Arm(args.port or find_port(), json.loads(CAL_FILE.read_text(encoding="utf-8")))
    try:
        input("⚠️ 팔을 손으로 받치세요. Enter → 모든 관절 토크를 끕니다...")
        if arm.release_all():
            print("토크 꺼짐.")
    finally:
        arm.close()


if __name__ == "__main__":
    if "--release" in sys.argv:
        release_only()
    else:
        main()
