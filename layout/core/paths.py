"""Repository directories the tape-out scripts read and write."""

from pathlib import Path

#: Repository root -- the parent of the ``layout`` package.
ROOT = Path(__file__).resolve().parents[2]

#: Where tape-out masks are written and re-imported across scripts.
GDS = ROOT / "gds"
