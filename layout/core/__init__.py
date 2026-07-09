"""layout.core — importing this package installs the port helper methods
(``extend``, ``bend_*``, ``flip``, …) onto ``gf.Port``; see layout.core.ports."""
from layout.core.ports import install as _install_port_methods

_install_port_methods()
