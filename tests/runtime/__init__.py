"""Runtime (kotone package) correctness tests. Self-contained: needs only `kotone` and numpy.

Run from the repository root:  python -m unittest discover -s tests -t .
"""

import sys
from pathlib import Path

ROOT = next((p for p in Path(__file__).resolve().parents if (p / "src" / "kotone").is_dir()),
            Path(__file__).resolve().parents[2])
if (ROOT / "src").is_dir() and str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

# Temporary files go to <repo>/.tmp only (DEC-013).
TMP = ROOT / ".tmp" / "tests"
