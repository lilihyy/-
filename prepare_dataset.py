"""单独运行：python prepare_dataset.py [参数]。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cigarette_butt.prepare_dataset import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

