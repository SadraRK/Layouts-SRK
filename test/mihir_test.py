"""
This file is used just to run code for quick testing
(specifically on Mihir's laptop, so I disabled some
things because my setup is weird)

Originally made to run code in base.py to
generate an output (gds file) and verify the results

Running with this command in project root:
python -m test.mihir_test
"""

"""
Disables some git dependency, I will look into this more later
"""
import os
os.environ["GIT_PYTHON_REFRESH"] = "s"

import gdsfactory as gf

# TODO: figure out this import stuff
from layout.base.layers import Layers
from layout.base.layers import generate_lyp
from layout.base.base import chip
from layout.markers import marker_ebl
generate_lyp()

# Create a new component
c = gf.Component()

# Add a rectangle
r = gf.components.rectangle(size=(10, 10), layer=Layers.label)
rect = c.add_ref(r)

# Add text elements
t1 = gf.components.text("Hello", size=10, layer=Layers.wg)
t2 = gf.components.text("world", size=10, layer=Layers.globalmarker)

text1 = c.add_ref(t1)
text2 = c.add_ref(t2)

# Position elements
text1.xmin = rect.xmax + 5
text2.xmin = text1.xmax + 2
text2.rotate(30)

# #%%
dev_name = 'YFAv7_250413_AsymAMPMPMDC_WG30cm_v2'

device = chip((10, 10), dev_name)

m = marker_ebl()

m.write_gds(dev_name + ".gds")

"""
To avoid downloading another dependency, I will just
save to a file
"""
# Show the result
#c.write_gds(dev_name + ".gds")
#device.write_gds(dev_name + ".gds")