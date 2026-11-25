"""
미션 B: 블록을 같은 색 바구니에 넣기 — 점수 큰 B(20) → G(15) → R(10) 순서, 나무는 건너뜀.

블록 위치는 blocks.json 에서 읽는다 (비전 팀원 코드가 이 파일을 쓰면 연결 끝).
블록 하나를 옮길 때마다 파일을 다시 읽는다.

    blocks.json 예:
    [
      {"color": "B", "x": -120.0, "y": 150.0, "yaw": 10.0},
      {"color": "R", "x": -200.0, "y":  60.0, "yaw": 0.0},
      {"color": "wood", "x": -90.0, "y": 120.0, "yaw": 0.0}
    ]
    좌표 = 대회 좌표계 [mm] (원점 1번 회전축, +x 오른쪽, +y 기둥 쪽), 블록 윗면 중심
    yaw  = 블록 한 면의 방향 [deg], 반시계 + (90° 단위로 같으므로 아무 면이나)

실행:
    python mission_b.py --dry-run           # 로봇 없이 순서·IK·예상 시간만 확인
    python mission_b.py                     # 실제 실행: Space=시작, q=정지 (3분 지나면 자동 정지)
    python mission_b.py --base-z 0          # 판 없이 책상에서 연습할 때 (기본은 대회장 -17.5)
    python mission_b.py --base-z 0 --vision # blocks.json 대신 카메라로 직접 블록 인식 (vision.py + H)
    python mission_b.py --dry-run --vision  # 로봇 없이: 카메라 인식 결과와 계획만 확인

⚠️ 그리퍼 값(GRIPPER_OPEN/CLOSE)과 높이 값은 실제 테스트로 조정해야 한다.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import ik

# ── 미션 설정 (테스트하면서 조정) ───────────────────────────────────────────────
PRIORITY = ["B", "G", "R"]                      # 점수 높은 순
BASKETS = {                                     # 규정 바구니 위치 (가운데 각도, 놓을 반경들)
    "B": {"angle": 10.0, "radii": [190.0]},     # 좁아서 가장 넓은 곳 한 군데
    "G": {"angle": 35.0, "radii": [150.0, 175.0, 200.0]},
    "R": {"angle": 70.0, "radii": [150.0, 175.0, 200.0]},
}
BLOCK_ZONE = {"angle": (90.0, 180.0), "radius": (90.0, 250.0)}  # 블록 배치 구역

BLOCK = 25.0
TRAVEL_Z_MAX = 65.0     # 이동 높이 상한. 실제 이동 높이 = min(이 값, 그 위치에서 수직 자세가 가능한 최대 높이)
                        # 수직 자세 최대 높이: r=150~170 → 86mm, r=200 → 76mm, r=237 → 약 50mm
GRASP_Z = 5.0           # 집게 끝 높이 (판 위 5mm). TCP = 집게 맨 끝임을 실측으로 확인 → 판에 닿지 않는 한 최대한 깊이 잡기
DROP_Z = 55.0           # 바구니 위 이 높이에서 놓기 (잡은 블록 바닥 42.5mm > 벽 32mm)
MIN_PATH_Z = 40.0       # 블록을 들고 이동하는 중 집게 끝이 이보다 낮아지면 경고 (블록 바닥 27.5mm)
DESCENT_STEP = 10.0     # 수직 이동을 이 간격(mm)으로 나눠서 IK → 비스듬히 가지 않게

# 그리퍼 실측 (0~100, 0 = 닫힘): 블록이 넉넉히 들어감 28 / 블록을 꽉 쥠 15.2 / 빈 채로 끝까지 닫음 0.8
GRIPPER_OPEN = 35.0      # 28보다 여유 → 위치가 몇 mm 어긋나도 블록이 들어감
GRIPPER_CLOSE = 8.0      # 블록에 닿는 15.2보다 더 닫으라고 명령 → 꽉 쥠 (0으로 하면 최대 힘으로 계속 눌러 과부하 위험)
GRASP_MISS_BELOW = 11.5  # 닫은 뒤 값: 블록 있으면 ≈15, 없으면 ≈8 → 그 사이 기준으로 놓침 판정
TIME_LIMIT_S = 180.0


class StopRequested(Exception):
    pass


# ── 블록 목록 ─────────────────────────────────────────────────────────────────
def load_blocks(path: Path) -> list[dict]:
    """비전 코드가 파일을 쓰는 도중에 읽으면 깨진 JSON일 수 있으므로 잠깐 기다렸다 다시 읽는다."""
    for attempt in range(10):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            break
        except (json.JSONDecodeError, OSError):
            if attempt == 9:
                raise
            time.sleep(0.05)
    return normalize_blocks(data)


def normalize_blocks(data: list[dict]) -> list[dict]:
    """파일이든 카메라든 같은 형식으로: color, x, y, yaw + 회전축에서 거리 r, 각도 angle."""
    blocks = []
    for b in data:
        x, y = float(b["x"]), float(b["y"])
        r, th = math.hypot(x, y), math.degrees(math.atan2(y, x))
        blocks.append({"color": str(b["color"]).upper() if b["color"] != "wood" else "wood",
                       "x": x, "y": y, "yaw": float(b.get("yaw", 0.0)), "r": r, "angle": th})
    return blocks


def in_block_zone(b: dict) -> bool:
    a0, a1 = BLOCK_ZONE["angle"]
    r0, r1 = BLOCK_ZONE["radius"]
    return a0 <= b["angle"] <= a1 and r0 <= b["r"] <= r1


def choose_next(blocks: list[dict], skipped: list[tuple]) -> dict | None:
    """B → G → R, 같은 색이면 로봇에서 가까운 것부터. 바구니 안·구역 밖·실패한 위치는 제외."""
    def was_skipped(b):
        return any(math.hypot(b["x"] - sx, b["y"] - sy) < BLOCK for sx, sy in skipped)
    for color in PRIORITY:
        cands = [b for b in blocks if b["color"] == color and in_block_zone(b) and not was_skipped(b)]
        if cands:
            return min(cands, key=lambda b: b["r"])
    return None


def drop_point(color: str, count: int) -> tuple[float, float, float]:
    """바구니 놓을 위치 (x, y, yaw). 같은 바구니에 넣은 개수에 따라 반경을 바꿔 겹침을 줄인다."""
    bk = BASKETS[color]
    r = bk["radii"][count % len(bk["radii"])]
    a = math.radians(bk["angle"])
    return r * math.cos(a), r * math.sin(a), bk["angle"]  # 블록 면을 바구니 벽(반경 방향)과 나란히


# ── 동작 ──────────────────────────────────────────────────────────────────────
class Mover:
    """IK 결과를 로봇에 보내는 층. dry_run이면 로봇 대신 계산만 하고 예상 시간을 더한다."""

    def __init__(self, arm, limits: ik.Limits, speed: float, check):
        self.arm, self.limits, self.speed, self.check = arm, limits, speed, check
        self.q = None          # 마지막 명령 각도 (dry-run에서 시간 추정용)
        self.est_s = 0.0
        self.warnings: list[str] = []

    def _send(self, q: dict, settle=0.15, min_path_z: float | None = None, label="", gripper: float | None = None):
        if self.q is not None:
            biggest = max(abs(q[n] - self.q[n]) for n in ik.JOINTS)
            self.est_s += biggest / self.speed + settle
            if min_path_z is not None:  # 관절을 동시에 돌리면 중간 경로가 낮아질 수 있음 → FK로 미리 검사
                low = min(ik.fk({n: self.q[n] + (q[n] - self.q[n]) * k / 20 for n in ik.JOINTS})["tcp"][2]
                          for k in range(1, 20))
                if low < min_path_z:
                    self.warnings.append(f"{label}: 이동 중 집게 끝이 z={low:.0f}mm까지 내려감 (기준 {min_path_z:.0f})")
        self.q = q
        if self.arm:
            targets = {n: self.arm.deg_to_raw(n, q[n]) for n in ik.JOINTS}
            if gripper is not None:  # 이동하면서 그리퍼도 같이 움직이기
                targets["gripper"] = self.arm.gripper_to_raw(gripper)
            self.arm.move_together(targets, self.check, settle)

    def pose(self, x, y, z, yaw, min_path_z=None, label="", gripper=None):
        """(x, y) = 블록 중심. 5개 관절(손목 회전 = yaw 포함)과 그리퍼를 한 번에 동시에 움직인다."""
        self._send(ik.ik_grasp(x, y, z, yaw, self.limits), min_path_z=min_path_z, label=label, gripper=gripper)

    def travel_z(self, x, y, yaw) -> float:
        """그 위치에서 쓸 이동 높이 = min(상한, 수직 자세 최대 높이 - 2mm)."""
        lo, hi = GRASP_Z, TRAVEL_Z_MAX
        try:
            ik.ik_grasp(x, y, hi, yaw, self.limits)
            return hi
        except ik.Unreachable:
            pass
        for _ in range(12):  # 이분 탐색
            mid = (lo + hi) / 2
            try:
                ik.ik_grasp(x, y, mid, yaw, self.limits)
                lo = mid
            except ik.Unreachable:
                hi = mid
        return max(GRASP_Z, lo - 2.0)

    def vertical(self, x, y, z_from, z_to, yaw):
        """수직 직선 이동 — 중간점마다 IK를 풀어서 집게가 옆으로 흔들리지 않게."""
        n = max(1, math.ceil(abs(z_to - z_from) / DESCENT_STEP))
        for i in range(1, n + 1):
            z = z_from + (z_to - z_from) * i / n
            self._send(ik.ik_grasp(x, y, z, yaw, self.limits), settle=0.0 if i < n else 0.2)

    def gripper(self, value):
        self.est_s += 0.6
        if self.arm:
            self.arm.move_together({"gripper": self.arm.gripper_to_raw(value)}, self.check, settle=0.3)

    def holding(self) -> bool:
        return True if self.arm is None else self.arm.gripper_value() > GRASP_MISS_BELOW

    def check_reachable(self, x, y, yaw, zs):
        for z in zs:
            ik.ik_grasp(x, y, z, yaw, self.limits)


def run_one(m: Mover, b: dict, color_count: dict) -> str:
    x, y, yaw = b["x"], b["y"], b["yaw"]
    dx, dy, dyaw = drop_point(b["color"], color_count[b["color"]])
    tz = m.travel_z(x, y, yaw)                 # 블록 위 이동 높이
    dz = m.travel_z(dx, dy, dyaw)              # 바구니 위 이동 높이
    m.check_reachable(x, y, yaw, (tz, GRASP_Z))     # 출발 전에 전부 계산 가능한지
    m.check_reachable(dx, dy, dyaw, (dz, DROP_Z))
    if tz - BLOCK / 2 < BLOCK + 5:
        raise ik.Unreachable(f"이 위치에서는 블록을 들고 다른 블록 위로 지나갈 높이({tz:.0f}mm)가 안 나옴")

    m.pose(x, y, tz, yaw, label="블록 위로", gripper=GRIPPER_OPEN)  # 블록 위로 가면서 yaw 맞추고 그리퍼 열기
    m.vertical(x, y, tz, GRASP_Z, yaw)                # 수직 하강
    m.gripper(GRIPPER_CLOSE)
    if not m.holding():
        m.gripper(GRIPPER_OPEN)
        m.vertical(x, y, GRASP_Z, tz, yaw)
        return "놓침"
    m.vertical(x, y, GRASP_Z, tz, yaw)                # 수직 상승
    if not m.holding():                               # 들어 올리다 미끄러져 떨어졌는지
        m.gripper(GRIPPER_OPEN)
        return "들다 떨어뜨림"
    m.pose(dx, dy, dz, dyaw, min_path_z=MIN_PATH_Z, label=f"{b['color']} 바구니로")  # 블록 들고 이동
    if not m.holding():                               # 옮기는 중에 떨어졌는지
        m.gripper(GRIPPER_OPEN)
        return "옮기다 떨어뜨림"
    m.vertical(dx, dy, dz, DROP_Z, dyaw)
    m.gripper(GRIPPER_OPEN)
    m.vertical(dx, dy, DROP_Z, dz, dyaw)
    color_count[b["color"]] += 1
    return "성공"


# ── 키 입력 (Windows 터미널) ─────────────────────────────────────────────────────
def make_keys():
    try:
        import msvcrt
    except ImportError:  # Windows가 아니면 Enter로 대체
        return (lambda: input("Enter = 시작") or " "), (lambda: None)

    def wait_space():
        while True:
            if msvcrt.getwch() == " ":
                return

    def pressed_q() -> bool:
        while msvcrt.kbhit():
            if msvcrt.getwch().lower() == "q":
                return True
        return False
    return wait_space, pressed_q


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--blocks", type=Path, default=Path(__file__).resolve().parent / "blocks.json")
    parser.add_argument("--dry-run", action="store_true", help="로봇 없이 계산만")
    parser.add_argument("--speed", type=float, default=20.0, help="관절 최대 속도 (도/초, 기본 20)")
    parser.add_argument("--base-z", type=float, default=-17.5, help="대회 z=0(판 윗면) 기준 베이스 바닥 높이")
    parser.add_argument("--port")
    parser.add_argument("--vision", action="store_true", help="blocks.json 대신 카메라에서 직접 블록 인식 (vision.py)")
    parser.add_argument("--camera", type=int, default=1, help="--vision 일 때 카메라 번호")
    parser.add_argument("--homography", type=Path, help="--vision 일 때 H 파일 (기본: vision.H_FILE)")
    args = parser.parse_args()
    if not 0 < args.speed <= 60:
        sys.exit("--speed 는 0보다 크고 60 이하로 지정하세요.")

    ik.BASE_BOTTOM_Z = args.base_z
    limits = ik.Limits.from_calibration()

    cam = None
    if args.vision:
        import vision
        from camera_capture import Camera
        H, (W, Hh) = vision.load_h(args.homography or vision.H_FILE)
        cam = Camera(args.camera, W, Hh)

    def get_blocks() -> list[dict]:
        if cam is None:
            return load_blocks(args.blocks) if args.blocks.exists() else []
        time.sleep(0.4)  # 팔이 멈추고 흔들림이 가라앉은 뒤의 사진을 쓰기
        frame = None
        for _ in range(50):
            frame = cam.get_frame()
            if frame is not None:
                break
            time.sleep(0.05)
        if frame is None:
            raise RuntimeError("카메라 사진을 받지 못했습니다")
        found = vision.detect_blocks(frame, H)
        print("  카메라 인식:", [(d["color"], d["x"], d["y"], d["yaw"]) for d in found] or "없음")
        return normalize_blocks(found)

    arm = None
    if not args.dry_run:
        from go_zero import CAL_FILE, Arm
        from read_calibration import find_port
        arm = Arm(args.port or find_port(), json.loads(CAL_FILE.read_text(encoding="utf-8")), args.speed)

    wait_space, pressed_q = make_keys()
    t0 = [None]

    def check():
        if pressed_q():
            raise StopRequested("q 키")
        if t0[0] and time.monotonic() - t0[0] > TIME_LIMIT_S:
            raise StopRequested("3분 경과")

    m = Mover(arm, limits, args.speed, check)
    color_count = {c: 0 for c in BASKETS}
    skipped: list[tuple] = []
    log = []
    try:
        if arm:
            arm.check_status()
            arm.hold_all()
            m.q = {n: _to_deg(arm, n) for n in ik.JOINTS}
            print("준비 완료 (현재 자세로 고정). Space = 시작, q = 정지")
            wait_space()
            t0[0] = time.monotonic()
            print("시작!")
        else:
            m.q = {n: 0.0 for n in ik.JOINTS}
            print("[dry-run] 로봇 없이 계산만 합니다. 시작 자세 = 모든 관절 0°로 가정\n")

        while True:
            check()
            blocks = get_blocks()
            b = choose_next(blocks, skipped)
            if b is None:
                print("옮길 블록이 없습니다 → 종료 (q 대신 자동 정지)")
                break
            label = f"{b['color']} 블록 (x={b['x']:.0f}, y={b['y']:.0f}, r={b['r']:.0f}, yaw={b['yaw']:.0f})"
            try:
                result = run_one(m, b, color_count)
            except ik.Unreachable as e:
                result = f"건너뜀 — {e}"
            # 실패한 위치는 다시 시도하지 않음. dry-run에서는 블록이 실제로 안 옮겨지므로 성공해도 제외
            if result != "성공" or args.dry_run:
                skipped.append((b["x"], b["y"]))
            elapsed = (time.monotonic() - t0[0]) if t0[0] else m.est_s
            print(f"[{elapsed:6.1f}s] {label}: {result}")
            log.append((b["color"], result))

    except StopRequested as e:
        print(f"\n정지: {e}")
    except Exception as e:  # 막힘·통신 오류 등
        print(f"\n오류로 정지: {e}")
    finally:
        if arm:
            arm.hold_here()
            print("현재 자세에서 멈춤 (토크 유지). ⚠️ 끄려면 팔을 받치고: python go_zero.py --release")
            arm.close()
        if cam is not None:
            cam.release()

    ok = [c for c, r in log if r == "성공"]
    score = 225 + sum({"R": 10, "G": 15, "B": 20}[c] for c in ok)
    print(f"\n결과: 성공 {len(ok)}개 {ok} → 예상 원점수 {score} (+ 시간 점수)")
    if args.dry_run:
        print(f"예상 소요 시간: {m.est_s:.0f}초 (속도 {args.speed}°/s 기준, 제한 {TIME_LIMIT_S:.0f}초)")
    if m.warnings:
        print("\n⚠️ 경로 경고:", *m.warnings, sep="\n  ")


def _to_deg(arm, name):
    from go_zero import to_deg
    return to_deg(arm.present(name), arm.cal[name])


if __name__ == "__main__":
    main()
