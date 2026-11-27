"""
집 연습용 좌표쌍 만들기: make_pairs.py 와 같은 동작인데
  - 추천 자리 없이 매번 내가 입력한 좌표 (x y) 만 쓴다
  - 기본이 집 책상 (--base-z 0)
  - 비전 검출기를 집 카메라 높이에 맞춘 값(HOME_OVERRIDES)으로 쓴다
    (make_pairs.py 는 Vision-Kinematics-Bridge 의 배치 16 설정을 그대로 씀)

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

# 집 카메라에 맞춘 검출기 값 (Bridge 의 hsv_batch16.json 에서 이 두 개만 바꿔 씀. 파일은 안 건드림)
HOME_OVERRIDES = {
    "camera_mm": 400.0,   # 집: 판(책상)에서 렌즈까지. 대회는 601 (기둥 201mm 포함)
    "face_px": 89.0,      # 집: 블록 윗면 한 변 픽셀. 대회는 59
}

if __name__ == "__main__":
    make_pairs.PRESETS = []                      # 추천 자리 끄기 → 입력한 좌표만
    make_pairs.DETECTOR_OVERRIDES = HOME_OVERRIDES
    if not any(a.startswith("--base-z") for a in sys.argv[1:]):
        sys.argv[1:1] = ["--base-z", "0"]        # 기본 = 집 책상
    make_pairs.main()
