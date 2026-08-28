"""layout.core — importing this package installs the port helper methods
(``extend``, ``bend_*``, ``flipped``, …) onto ``gf.Port``; see layout.core.ports."""
from pathlib import Path

from layout.core.ports import install as _install_port_methods

_install_port_methods()

#: Repository root -- the parent of the ``layout`` package.
ROOT = Path(__file__).resolve().parents[2]

#: Where tape-out masks are written and re-imported across scripts.
GDS = ROOT / "gds"
