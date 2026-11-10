"""
layout.superconducting -- nanowire microwave resonators and transducers.

Parts for a superconducting nanowire running alongside a suspended optical waveguide,
all drawn on one stack: the signal wire and its two ground returns on ``metal1``, two
optical waveguides on ``wg``, and the phononic shield that suspends them on
``wg_doubleetch`` (drawn by :mod:`layout.acoustics.phononics`). ``resonators.resonator``
and ``transducers.transducer`` extrude that same five-section
``microwave.get_wire_crosssection`` along one continuous centerline.

* ``microwave`` -- coplanar impedance with kinetic inductance, and the Klopfenstein
  taper that matches the high-impedance wire down onto a bond pad.
* ``resonators`` -- the feedline stub and the meandered nanowire hanging off it.
* ``transducers`` -- the same meander run as a through line between two tapers.

Ports follow the package convention: ``e1``/``e2`` electrical, ``g1``/``g2`` ground,
``p1`` phononic, ``r1`` the hand-off from a stub to the resonator it feeds, and
``o1``-``o4`` on the four optical arms ``transducers.transducer`` publishes. The shields
(:mod:`layout.acoustics.phononics`) publish nothing, and neither do the padded assemblies
``resonators.resonator_coupled`` and ``resonators.resonator_pair``;
:mod:`layout.electrooptics` follows the same shape with ``rf1``/``rf2`` in place of
``e1``/``e2``.
"""
