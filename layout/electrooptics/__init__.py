"""
layout.electrooptics -- RF electrodes and the modulators woven onto them.

* ``rf`` -- coplanar waveguides, segmented electrodes and bond pads.
* ``modulators`` -- amplitude and phase modulators over an ``rf`` electrode.
* ``weaving`` -- assemblies that thread one optical path repeatedly through the
  same electrodes.

Electrical ports are named ``rf1``/``rf2`` here, not the ``e1``/``e2`` of
:mod:`layout.superconducting` -- see :mod:`layout.electrooptics.rf` for the full port
contract.
"""
