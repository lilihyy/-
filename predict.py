"""直接运行即可打开摄像头实时检测：python predict.py；也可用 --source 指定图片/目录/视频。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cigarette_butt.predict import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
