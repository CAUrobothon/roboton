"""
집 연습용 좌표쌍 만들기: make_pairs.py 와 같은 동작인데
  - 추천 자리 없이 매번 내가 입력한 좌표 (x y) 만 쓴다
  - 기본이 집 책상 (--base-z 0)

실행 (roboton 폴더에서):
    python -m mission.make_pairs_home
    python -m mission.make_pairs_home --camera 0
    좌표 입력 예: -50 120   (블록 중심, 규정 좌표 mm) / q = 끝

결과는 make_pairs.py 와 같은 곳(mission/calibration_for_mission/pairs_*.json)에 저장 → calibration.py 가 사용.
※ 모든 점이 H 계산용이다 (확인용 점 없음). 오차는 끝에 나오는 표의 "빼고 검증"으로 본다 → 6개 이상 찍기.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mission  # noqa: E402,F401
from mission import make_pairs  # noqa: E402

if __name__ == "__main__":
    make_pairs.PRESETS = []                      # 추천 자리 끄기 → 입력한 좌표만
    if not any(a.startswith("--base-z") for a in sys.argv[1:]):
        sys.argv[1:1] = ["--base-z", "0"]        # 기본 = 집 책상
    make_pairs.main()
