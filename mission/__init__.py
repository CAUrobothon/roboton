"""대회 미션 코드.

팀 공용 인터페이스(vision_interface)를 설치 없이 그대로 쓰기 위해,
roboton 옆 폴더의 Vision-Kinematics-Interface 를 import 경로에 넣는다.

    github/
      roboton/                      ← 이 레포 (ik.py, go_zero.py ...)
        mission/                    ← 미션 코드
      Vision-Kinematics-Interface/  ← 팀 공용 인터페이스 (git pull 로 최신 유지)
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]                  # roboton/
INTERFACE = ROOT.parent / "Vision-Kinematics-Interface"

for p in (ROOT, INTERFACE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import vision_interface  # noqa: E402,F401
