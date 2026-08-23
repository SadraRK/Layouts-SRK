"""layout.components.superconducting -- nanowire microwave resonators and transducers.

Parts for a superconducting nanowire running alongside a suspended optical waveguide,
all drawn on one stack: the signal wire and its two ground returns on ``metal1``, two
optical waveguides on ``wg``, and the phononic shield that suspends them on
``wg_doubleetch``. ``resonators.resonator`` and ``transducers.transducer`` extrude that
same five-section ``gf.CrossSection`` along one continuous centerline.

* ``microwave`` -- coplanar impedance with kinetic inductance, and the Klopfenstein
  taper that takes the high-impedance wire up to 50 ohm and into a bond pad.
* ``phononics`` -- the phononic-crystal tether, the shield tiled or extruded from it,
  and the cap terminating it.
* ``resonators`` -- the feedline stub and the meandered nanowire hanging off it.
* ``transducers`` -- the same meander run as a through line between two tapers.

Ports follow the package convention: ``e1``/``e2`` electrical, ``g1``/``g2`` ground,
``p1`` phononic, ``r1`` the hand-off from a stub to the resonator it feeds.
"""
