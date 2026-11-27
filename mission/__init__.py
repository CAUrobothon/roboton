"""대회 미션 코드.

팀 공용 인터페이스(vision_interface)와 비전 검출기(cubevision)를 설치 없이 그대로 쓰기 위해,
roboton 옆 폴더의 Vision-Kinematics-Bridge 를 import 경로에 넣는다.
(Bridge = Interface의 형식 + 실제 HSV 검출기(배치 16) + 카메라 열기 open_camera)

    github/
      roboton/                      ← 이 레포 (ik.py, go_zero.py ...)
        mission/                    ← 미션 코드
      Vision-Kinematics-Bridge/     ← 팀 공용 인터페이스 + 검출기 (git pull 로 최신 유지)
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]                  # roboton/
INTERFACE = ROOT.parent / "Vision-Kinematics-Bridge"

for p in (ROOT, INTERFACE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import vision_interface  # noqa: E402,F401
