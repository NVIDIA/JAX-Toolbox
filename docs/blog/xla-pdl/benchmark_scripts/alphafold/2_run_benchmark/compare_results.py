#!/usr/bin/env python3
"""Model-local entry point for the shared PDL result comparator."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from comparison import main


if __name__ == "__main__":
    raise SystemExit(main())
