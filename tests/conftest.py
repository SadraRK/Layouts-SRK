"""Session-wide test configuration.

The PDK is activated here, at conftest import time, so it is active *before*
any test module is collected/imported. Component modules that resolve the
active PDK at import time therefore work without each test file repeating the
``gf.gpdk.PDK.activate()`` call.
"""

import gdsfactory as gf

gf.gpdk.PDK.activate()

# mihir_test.py and ref_test.py are scratch/reference scripts (no test functions)
# that import packages/modules no longer present (layout.base, bezier). They are
# excluded from collection so `pytest test/` runs clean.
collect_ignore = ["mihir_test.py", "ref_test.py"]
