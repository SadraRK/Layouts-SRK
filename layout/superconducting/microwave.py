"""
Superconducting components.
"""
from layout.core.layers import Layers

from layout.components.rf import get_rf_cross_section


feed_crosssection = get_rf_cross_section(
    width=75,
    gap=5,
    ground=150,
    layer=Layers.metal1,
)

resonator_crosssection = get_rf_cross_section(
    width=1,
    gap=5,
    ground=1,
    layer=Layers.metal1,
)

