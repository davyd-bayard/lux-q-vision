"""The scripts import each other by bare name (from data import ...): their folders go on the path."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
for d in ("capture", "bench", "tools"):
    if str(REPO / d) not in sys.path:
        sys.path.insert(0, str(REPO / d))
