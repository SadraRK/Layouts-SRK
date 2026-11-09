"""
Session-wide test configuration.

The PDK is activated here, at conftest import time, so it is active *before*
any test module is collected/imported. Component modules that resolve the
active PDK at import time therefore work without each test file repeating the
``gf.gpdk.PDK.activate()`` call.
"""

import gdsfactory as gf

gf.gpdk.PDK.activate()
