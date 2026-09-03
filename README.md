# Layout

Group layout library using `gdsfactory`.

Wouldn't it be dumb if everyone wrote their own layout code independently? Let's not do that anymore.

- The main installable package `layout` contains shared elements.
  * `layout.devices` contains the basic building blocks: couplers, Bragg gratings, interferometers, and coiled delay lines.
  * `layout.resonators` contains rings, racetracks, spirals, photonic crystal cavities, and OPOs.
  * `layout.coupling` contains the ways light gets on and off the chip: tapered fibers, edge couplers, gratings, and the test structures built from them.
  * `layout.electrooptics` contains RF electrodes, modulators, and the woven assemblies built on them.
  * `layout.nonlinear` contains the poling electrodes for periodically poled devices.
  * `layout.superconducting` contains microwave tapers, phononic structures, resonators, and transducers.
  * `layout.pdk` stores `.json` files with inverse-designed components, importable via `load_component`.
  * `layout.core` contains elements that are not exactly photonic components but are used to build layouts, such as waveguide `routing`, `markers`, `logos`, etc.
- The `tapeout` folder contains the tapeout scripts for various projects for reference.
Some of the older ones might not be compatible with the current version of `gdsfactory` or `layout`, but they can be used as a reference.

## Features beyond `gdsfactory`


### Connecting two devices with minimal effort.

Supports the following 'methods' of connection (which sometimes fall back to each other):
- ``"intersection"`` - rounds the intersection of the two ports.
- ``"ata"`` - arc-tangent-arc (fixed radius).
- ``"aaa"`` - arc-arc-arc (fixed radius).
- ``"circular"`` - connects with two arcs of variable radius.
- ``"spline"`` - bezier spline.
- ``"manhattan"`` - connects with horizontal and vertical segments.
- ``"linear"`` - doesn't round curves, just connects the two ports with a straight line.

```python
import gdsfactory as gf
from layout.core.routing import connect

gf.gpdk.PDK.activate()   # gdsfactory resolves layers through the active PDK

c = gf.Component()

# Add device references, these contain port information.
dev1 = c.add_ref(my_device1())
dev2 = c.add_ref(my_device2())

# Connect the devices with the arc-tangent-arc method.
connect(dev1.ports["o1"], dev2.ports["o1"], method="ata", add_to_component=c)
```
### Freeform drawing of waveguides.
The `layout.core.ports` module upgrades all `gdsfactory` ports with additional features.
Bend radius and other customizations can be specified by passing additional keyword arguments.
```python
import gdsfactory as gf
from layout.core.ports import Port

gf.gpdk.PDK.activate()

p = Port(name="o1", center=(0, 0), width=0.5, orientation=0, layer=(1, 0))

c = gf.Component()

# Go 10 um forward.
p = p.extend(10, add_to_component=c)

# Add a bend of 20 degrees.
p = p.bend_by(20, add_to_component=c)

# Head south.
p = p.bend_south(add_to_component=c)
```

### ASML reticles.

See `layout.core.asml`. `Reticle.write_gds` assembles a DUV reticle out of `Reticle.metadata`-wrapped patterns.
Then `Reticle.from_gds` imports the results and assembles a `Wafer` out of them for export as
a GDS and an ASML job file, using [ASML_JobCreator](https://github.com/demisjohn/ASML_JobCreator) as a dependency.

```python
from layout.core.asml import Reticle, Wafer
from layout.core.layers import Layers

# Assembling a plate: wrap each pattern so its name, layer and size travel with it.
patterns = gf.Component("2608_harq")
patterns.add_ref(Reticle.metadata(waveguides, "WG", layer=Layers.wg)).move((0, 5000))
# ... margin= declares room around the drawn geometry (100 um a side by default), so a blade
# landing short of where the image says still clears it, capped by the exposure field. The
# plate has to carry it: Reticle warns when two declared fields overlap.
patterns.add_ref(Reticle.metadata(pads, "METAL", layer=Layers.metal1)).move((0, -5000))
Reticle.write_gds(patterns, "gds/2608_harq_duv.gds", name="2608_harq")

# ... and stepping it, from the plate on disk.
reticle = Reticle.from_gds("gds/2608_harq_duv.gds")
print(reticle)              # every patch, with its layer, size and place on the plate
reticle.plot()              # See the reticle

wafer = Wafer(reticle)                        # sizes in um, as everywhere else

wafer.place("WG", [(0, 0), (22000, 0)])       # positions in um
wafer.place("YFA", sites)                     # many positions

# Dose and focus ride on the image, so a setting per site is a call per site.
for site, focus in zip(sites, focuses):
    wafer.place("WG", site, focus=focus)      # ... which is a focus-exposure matrix

wafer.plot()                                  # coloured by layer, faded by dose within it
wafer.plot(layer="wg")                        # ... or one layer at a time; drawn like the
                                              #     reticle, so the two read side by side
wafer.write_gds("gds/2608_harq_wafer.gds")    # a subcell per layer, plus wafer and clearance
wafer.export("gds/2608_harq_wafer.txt")       # one job per layer: _WG.txt, _METAL1.txt, ...
```

# Installation

Install conda, python, and git (GitHub Desktop GUI) by following the [gitgood](https://github.com/Mengjie-Yu-Group/gitgood) tutorial. This will culminate with `pip install -e .` in the layout folder which installs the package in editable mode.

## Common issues:
- An error regarding gdspy installation may appear. Try the following two solutions and retry installing the packages.
    1. Fast way: Bring in a pre-built binary from conda forge. This might not work if the python version is too new.
        -c conda-forge gdspy
    2. Install Microsoft C++ build tools. IMPORTANT: Select "Desktop development with C++" workload during installation.
- Check the gdsfactory version after all the packages are installed successfully. It should be version 9 to avoid API compatibility errors.

## Try generating a layout
* Make sure you can build a recent tapeout. Try the [generic loss-testing layout](https://github.com/Mengjie-Yu-Group/layout/blob/main/tapeout/ichr/2608_loss.py).
