"""
Physical constants and default material parameters shared across components.
"""

c0 = 299792458.0  # Speed of light in vacuum, m/s

# Group index of the nominal TFLN strip waveguide at 1550 nm.  Delay lines cut
# to an FSR (MZI unbalances, resonator match paths) scale as 1/n_g, so an arm
# drawn at a different width wants that width's own value passed instead.
n_group_ln = 2.275
