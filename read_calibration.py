"""
SO-101 모터에 저장된 캘리브레이션 값을 읽어서 LeRobot 형식 JSON으로 복원한다.

※ 읽기 전용: 모터에 아무것도 쓰지 않고 토크도 켜지 않는다. 로봇은 움직이지 않는다.

실행:
    python read_calibration.py                 # USB 포트 자동 찾기
    python read_calibration.py --port COM5     # 포트 직접 지정
    python read_calibration.py --id my_arm     # 저장할 파일 이름(=LeRobot id)
    python read_calibration.py --watch         # 저장 없이 현재 각도 실시간 표시 (0° 자세 찾기)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import scservo_sdk as scs
from serial.tools import list_ports

BAUDRATE = 1_000_000          # SO-101 기본 통신 속도
MAX_RES = 4095                # STS3215 12비트 엔코더 (0~4095)

# STS3215 컨트롤 테이블 주소 (주소, 바이트 수)
ADDR_MIN_POS = (9, 2)
ADDR_MAX_POS = (11, 2)
ADDR_HOMING_OFFSET = (31, 2)
ADDR_PRESENT_POS = (56, 2)

MOTORS = [  # (LeRobot 이름, 모터 ID)
    ("shoulder_pan", 1),
    ("shoulder_lift", 2),
    ("elbow_flex", 3),
    ("wrist_flex", 4),
    ("wrist_roll", 5),
    ("gripper", 6),
]

# 팀원이 정리해 준 회전 범위(±도) — 복원 결과가 맞는지 비교용
TEAM_HALF_RANGE_DEG = {
    "shoulder_pan": 118.59,
    "shoulder_lift": 113.01,
    "elbow_flex": 100.31,
    "wrist_flex": 104.22,
    "wrist_roll": 180.0,
    "gripper": 66.15,
}


def decode_sign_magnitude(value: int, sign_bit: int) -> int:
    """Feetech는 Homing_Offset을 부호-크기 방식으로 저장한다 (11번 비트가 부호)."""
    if value & (1 << sign_bit):
        return -(value & ((1 << sign_bit) - 1))
    return value


def find_port() -> str:
    usb = [p for p in list_ports.comports() if p.vid is not None]
    if not usb:
        print("USB 시리얼 장치를 찾지 못했습니다. 모터 드라이버 USB 연결과 전원을 확인하세요.")
        print("보이는 포트:", [p.device for p in list_ports.comports()] or "없음")
        sys.exit(1)
    if len(usb) > 1:
        print("USB 시리얼 장치가 여러 개입니다. --port 로 지정하세요:")
        for p in usb:
            print(f"  {p.device}: {p.description}")
        sys.exit(1)
    print(f"포트 자동 선택: {usb[0].device} ({usb[0].description})")
    return usb[0].device


def read(packet, port, motor_id: int, addr: tuple[int, int]) -> int:
    address, length = addr
    if length == 1:
        value, result, error = packet.read1ByteTxRx(port, motor_id, address)
    else:
        value, result, error = packet.read2ByteTxRx(port, motor_id, address)
    if result != scs.COMM_SUCCESS:
        raise IOError(f"ID {motor_id} 주소 {address} 읽기 실패: {packet.getTxRxResult(result)}")
    if error != 0:
        raise IOError(f"ID {motor_id} 모터 오류: {packet.getRxPacketError(error)}")
    return value


def watch(packet, port, calibration: dict):
    """현재 각도를 계속 읽어서 표시한다. 읽기만 하므로 팔은 손으로 움직일 수 있다."""
    if len(calibration) != len(MOTORS):
        sys.exit("일부 모터가 응답하지 않아 실시간 표시를 시작할 수 없습니다.")
    import ik  # FK로 집게 끝 위치 계산

    ik.BASE_BOTTOM_Z = 0.0  # 베이스 바닥 = 높이 0
    print("실시간 각도 표시 중. 팔을 손으로 천천히 움직이세요. 종료: Ctrl+C")
    time.sleep(1.5)
    try:
        while True:
            lines = ["\033[H\033[J실시간 각도 (LeRobot 기준, 범위 가운데 = 0°)   종료: Ctrl+C", ""]
            q = {}
            for name, motor_id in MOTORS:
                cal = calibration[name]
                present = read(packet, port, motor_id, ADDR_PRESENT_POS)
                lo, hi = cal["range_min"], cal["range_max"]
                if name == "gripper":
                    value = (present - lo) / max(hi - lo, 1) * 100
                    lines.append(f"  {motor_id} {name:<14} {value:7.1f}  (0~100)")
                    continue
                deg = (present - (lo + hi) / 2) * 360 / MAX_RES
                q[name] = deg
                mark = "  ◀ 0° 근처" if abs(deg) < 1.0 else ""
                lines.append(f"  {motor_id} {name:<14} {deg:+8.2f}°{mark}")
            f = ik.fk(q)
            t, d = f["tcp"], f["pointing"]
            lines += ["", "집게 끝 위치 (FK, 규정 좌표계: 원점 = 1번 회전축, +x 오른쪽, +y 기둥 쪽, z 0 = 베이스 바닥)",
                      f"  x {t[0]:+7.1f} mm   y {t[1]:+7.1f} mm   z {t[2]:+7.1f} mm",
                      f"  집게 방향 (x, y, z) = ({d[0]:+.2f}, {d[1]:+.2f}, {d[2]:+.2f})"
                      + ("  ◀ 수직 아래" if d[2] < -0.99 else "")]
            o = f["open_dir"][:2]
            o = o / max(float((o[0] ** 2 + o[1] ** 2) ** 0.5), 1e-9)
            bx, by = t[0] + ik.GRASP_OFFSET_MM * o[0], t[1] + ik.GRASP_OFFSET_MM * o[1]
            yaw = (math.degrees(math.atan2(o[1], o[0])) + 45) % 90 - 45
            lines += ["", f"이 자세로 잡는다면 (그립 오프셋 {ik.GRASP_OFFSET_MM:.0f}mm 기준)",
                      f"  블록 중심 x {bx:+7.1f} mm   y {by:+7.1f} mm   블록 회전각 {yaw:+5.1f}°",
                      "  → 실제 블록 위치와 비교하세요 (차이 = 로봇 쪽 오차)"]
            print("\n".join(lines), flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\n종료")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", help="예: COM5 (생략하면 자동)")
    parser.add_argument("--id", default="roboton_follower", help="저장할 캘리브레이션 이름 (LeRobot의 --robot.id)")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "calibration")
    parser.add_argument("--watch", action="store_true",
                        help="파일 저장 없이 현재 각도를 실시간 표시 (팔을 손으로 움직여 0° 자세 찾기)")
    args = parser.parse_args()

    port_name = args.port or find_port()
    port = scs.PortHandler(port_name)
    packet = scs.PacketHandler(0)  # STS 계열은 little-endian(0)

    if not port.openPort():
        sys.exit(f"{port_name} 포트를 열 수 없습니다. 다른 프로그램이 쓰고 있는지 확인하세요.")
    try:
        if not port.setBaudRate(BAUDRATE):
            sys.exit(f"통신 속도 {BAUDRATE} 설정 실패")

        calibration = {}
        print()
        print(f"{'모터':<14}{'ID':>3}{'min':>7}{'max':>7}{'offset':>8}{'현재raw':>9}{'현재각도':>10}{'범위(±°)':>10}{'팀원값':>9}")
        print("-" * 77)
        for name, motor_id in MOTORS:
            _, result, _ = packet.ping(port, motor_id)
            if result != scs.COMM_SUCCESS:
                print(f"{name:<14}{motor_id:>3}  응답 없음 — 케이블/전원/모터 ID 확인")
                continue

            range_min = read(packet, port, motor_id, ADDR_MIN_POS)
            range_max = read(packet, port, motor_id, ADDR_MAX_POS)
            homing = decode_sign_magnitude(read(packet, port, motor_id, ADDR_HOMING_OFFSET), 11)
            present = read(packet, port, motor_id, ADDR_PRESENT_POS)

            half_deg = (range_max - range_min) / 2 * 360 / MAX_RES
            if name == "gripper":
                now = f"{(present - range_min) / max(range_max - range_min, 1) * 100:.1f}"
            else:
                mid = (range_min + range_max) / 2
                now = f"{(present - mid) * 360 / MAX_RES:+.2f}°"
            team = TEAM_HALF_RANGE_DEG[name]
            mark = "✓" if abs(half_deg - team) < 0.05 else "✗ 다름"
            print(f"{name:<14}{motor_id:>3}{range_min:>7}{range_max:>7}{homing:>8}{present:>9}{now:>10}"
                  f"{half_deg:>10.2f}{team:>7.2f} {mark}")

            calibration[name] = {
                "id": motor_id,
                "drive_mode": 0,
                "homing_offset": homing,
                "range_min": range_min,
                "range_max": range_max,
            }
        if args.watch:
            watch(packet, port, calibration)
            return
    finally:
        port.closePort()

    print()
    if len(calibration) != len(MOTORS):
        sys.exit("일부 모터가 응답하지 않아 파일을 저장하지 않았습니다.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{args.id}.json"
    if out.exists():
        sys.exit(f"{out} 가 이미 있습니다. 덮어쓰지 않습니다. --id 를 바꾸거나 기존 파일을 확인하세요.")
    out.write_text(json.dumps(calibration, indent=4), encoding="utf-8")
    print(f"저장: {out}")

    lerobot_dir = Path.home() / ".cache" / "huggingface" / "lerobot" / "calibration" / "robots" / "so101_follower"
    print("LeRobot에서 쓰려면 이 파일을 아래 폴더에 복사하고, 실행할 때 --robot.id 에 같은 이름을 쓰세요:")
    print(f"  {lerobot_dir}")
    print("현재각도는 LeRobot 기준(범위의 가운데 = 0°)입니다. 그리퍼는 0~100입니다.")


if __name__ == "__main__":
    main()
