"""
캘리브레이션: 좌표쌍(픽셀 ↔ 로봇 좌표) → H → PixelToWorld (vision_interface 계약).

좌표쌍은 make_pairs.py 가 mission/calibration_for_mission/pairs_YYYYMMDD_HHMM.json 으로 저장한다.
가장 최근 파일을 자동으로 쓴다. 보정값은 따로 없다 → 좌표쌍 파일만 바뀌면 바로 적용된다.

좌표쌍 파일 형식:
    {
      "image_size": [1280, 720],
      "pairs": [
        {"id": "P1", "pixel": [412.5, 300.2], "robot_mm": [-40.0, 120.0]},
        {"id": "P9", "pixel": [330.0, 260.0], "robot_mm": [-100.0, 140.0], "check": true}
      ]
    }
    pixel    : 블록 윗면 중심 (u, v) — 비전이 보고하는 값과 같은 것
    robot_mm : 그 블록을 놓을 때 로봇에 넣은 좌표 (규정 좌표계 x, y)
    check    : true면 H 계산에 쓰지 않고 오차 확인에만 씀 (생략 가능)

다른 코드에서:
    import mission
    from mission.calibration import load_p2w
    from vision_interface import localize
    p2w = load_p2w()                            # 가장 최근 좌표쌍으로
    scene = localize(source.get_scene(), p2w)   # 블록마다 pose (x, y, z, yaw) 채워짐

확인 (roboton 폴더에서):
    python -m mission.calibration               # 가장 최근 좌표쌍의 오차 표
    python -m mission.calibration --file mission/calibration_for_mission/pairs_20261129_1820.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mission  # noqa: E402,F401  (vision_interface import 경로 준비)
from vision_interface import HomographyPixelToWorld, fit_homography  # noqa: E402
from vision_interface.rules import CUBE_TOP_HEIGHT_MM  # noqa: E402

PAIRS_DIR = Path(__file__).resolve().parent / "calibration_for_mission"
BOARD_TOP_Z_MM = 0.0    # 규정 좌표계: 판 윗면 = z 0
WARN_MM = 3.0           # 이보다 오차가 큰 점은 다시 찍기를 권함
MIN_FIT = 4             # H에 필요한 최소 점 수


def latest_pairs_file(folder: Path = PAIRS_DIR) -> Path:
    files = sorted(folder.glob("pairs_*.json"))
    if not files:
        raise FileNotFoundError(f"{folder} 에 좌표쌍 파일(pairs_*.json)이 없습니다. make_pairs.py 로 먼저 만드세요.")
    return files[-1]  # 이름에 날짜·시각이 들어 있어서 마지막 = 가장 최근


def load_pairs(path: Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    pairs = data.get("pairs", [])
    for i, p in enumerate(pairs):
        p.setdefault("id", f"#{i + 1}")
        if len(p.get("pixel", [])) != 2 or len(p.get("robot_mm", [])) != 2:
            raise ValueError(f"{path.name}: {p['id']} 에 pixel [u, v] 와 robot_mm [x, y] 가 둘 다 있어야 합니다")
    fit = [p for p in pairs if not p.get("check")]
    if len(fit) < MIN_FIT:
        raise ValueError(f"{path.name}: H 계산용 점이 {len(fit)}개 (최소 {MIN_FIT}개 필요)")
    if "image_size" not in data:
        raise ValueError(f"{path.name}: image_size [가로, 세로] 가 없습니다")
    return data


def fit_h(pairs: list[dict]):
    return fit_homography([p["pixel"] for p in pairs], [p["robot_mm"] for p in pairs])


def make_p2w(H, name: str) -> HomographyPixelToWorld:
    """H → PixelToWorld. 좌표쌍은 블록 윗면(판 위 25mm)에서 찍으므로 그 평면 기준."""
    return HomographyPixelToWorld(H, calibrated_height_mm=CUBE_TOP_HEIGHT_MM,
                                  board_top_z_mm=BOARD_TOP_Z_MM, name=name)


def load_p2w(path: Path | None = None) -> HomographyPixelToWorld:
    """좌표쌍 파일(생략하면 가장 최근) → PixelToWorld. .image_size 에 좌표쌍을 찍은 해상도가 붙어 있다."""
    path = Path(path) if path else latest_pairs_file()
    data = load_pairs(path)
    p2w = make_p2w(fit_h([p for p in data["pairs"] if not p.get("check")]), name=f"pairs {path.name}")
    p2w.image_size = tuple(data["image_size"])
    return p2w


def _err(p2w, p) -> float:
    x, y, _ = p2w.pixel_to_world(*p["pixel"], CUBE_TOP_HEIGHT_MM)
    return math.hypot(x - p["robot_mm"][0], y - p["robot_mm"][1])


def report(path: Path) -> float:
    """점마다 오차를 보여 주고, 가장 큰 오차(처음 보는 점 기준)를 돌려준다."""
    data = load_pairs(path)
    fit = [p for p in data["pairs"] if not p.get("check")]
    p2w = make_p2w(fit_h(fit), name=path.name)
    print(f"좌표쌍: {path}  (해상도 {data['image_size'][0]}x{data['image_size'][1]}, "
          f"맞춤 {len(fit)}개 · 확인 {len(data['pairs']) - len(fit)}개)\n")
    print(f"{'점':<6}{'용도':<6}{'픽셀 (u, v)':>18}{'로봇 (x, y)':>18}{'맞춤 오차':>10}{'빼고 검증':>10}")
    worst = 0.0
    for p in data["pairs"]:
        e = _err(p2w, p)
        if p.get("check"):
            role, loo = "확인", e                      # 원래 H에 안 들어간 점
        elif len(fit) > MIN_FIT:                       # 이 점을 빼고 만든 H로 맞혀 보기 = 처음 보는 블록에서의 오차
            others = [q for q in fit if q is not p]
            role, loo = "맞춤", _err(make_p2w(fit_h(others), "loo"), p)
        else:
            role, loo = "맞춤", None
        worst = max(worst, loo if loo is not None else e)
        pix = "({:.1f}, {:.1f})".format(*p["pixel"])
        rob = "({:.1f}, {:.1f})".format(*p["robot_mm"])
        loo_s = f"{loo:.1f}mm" if loo is not None else "-"
        mark = "  ⚠️" if (loo if loo is not None else e) > WARN_MM else ""
        print(f"{p['id']:<6}{role:<6}{pix:>18}{rob:>18}{e:>8.1f}mm{loo_s:>10}{mark}")
    print(f"\n가장 큰 오차 {worst:.1f}mm → " + ("좋음 ✅" if worst <= WARN_MM else
          f"⚠️ {WARN_MM:.0f}mm 넘는 점은 블록이 밀렸거나 잘못 인식된 것일 수 있음 → 다시 찍기"))
    if len(fit) <= MIN_FIT and not any(p.get("check") for p in data["pairs"]):
        print("※ 점이 4개뿐이면 오차가 항상 0으로 나옵니다. 6개 이상 또는 확인용 점을 넣어야 검증이 됩니다.")
    return worst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", type=Path, help="좌표쌍 파일 (생략하면 calibration_for_mission 의 가장 최근 파일)")
    args = ap.parse_args()
    try:
        report(args.file or latest_pairs_file())
    except (FileNotFoundError, ValueError) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
