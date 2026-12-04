# Layout

Group layout library using `gdsfactory`.

Wouldn't it be dumb if everyone wrote their own layout code independently? Let's not do that anymore.

The `tapeout` folder holds each project's tapeout scripts, for reference. Some of the older
ones may not run against the current `gdsfactory` or `layout`, but they still show how a mask
was built.

The installable package `layout` holds the shared elements:

| Module | |
|---|---|
| `layout.acoustics` | Phononic crystal shielding and piezoelectric transducers. |
| `layout.core` | What builds layouts without being a photonic component: waveguide `routing`, `markers`, `logos`, ASML reticles, etc. |
| `layout.coupling` | The ways light gets on and off the chip: tapered fibers, edge couplers, gratings, and the test structures built from them. |
| `layout.devices` | The basic building blocks: couplers, Bragg gratings, interferometers, coiled delay lines, and exact-length Euler meanders. |
| `layout.electrooptics` | RF electrodes, modulators, and the woven assemblies built on them. |
| `layout.nonlinear` | Poling electrodes for periodically poled devices. |
| `layout.pdk` | `.json` files with inverse-designed components, imported with `load_component`. |
| `layout.resonators` | Rings, racetracks, spirals, photonic crystal cavities, and OPOs. |
| `layout.superconducting` | Microwave tapers, resonators, and transducers. |

## Features beyond `gdsfactory`


### Connecting two devices with minimal effort.

`connect` takes one of these methods, some of which fall back to others:

| `method` | |
|---|---|
| `"intersection"` | Rounds the intersection of the two ports. |
| `"ata"` | Arc-tangent-arc, at a fixed radius. |
| `"aaa"` | Arc-arc-arc, at a fixed radius. |
| `"circular"` | Two arcs of variable radius. |
| `"spline"` | A Bezier spline. |
| `"manhattan"` | Horizontal and vertical segments. |
| `"linear"` | A straight line between the two ports, with no rounding. |

```python
import gdsfactory as gf
from layout.core.routing import connect

gf.gpdk.PDK.activate()  # gdsfactory resolves layers through the active PDK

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
import gdsfactory as gf
from layout.core.asml import Reticle, Wafer
from layout.core.layers import Layers

# Assembling a plate: wrap each pattern so its name, layer and size travel with it.
patterns = gf.Component("2608_harq")
patterns.add_ref(Reticle.metadata(waveguides, "WG", layer=Layers.wg)).move((0, 5000))
# ... margin= declares room around the drawn geometry (100 um a side by default), so a blade
# landing short of where the image says still clears it, capped by the exposure field. The
# plate has to carry it: Reticle warns when two declared fields overlap. Packed patterns may
# share margins on purpose; each margin then shows what its stamp picks up from a neighbor.
patterns.add_ref(Reticle.metadata(pads, "METAL", layer=Layers.metal1)).move((0, -5000))
Reticle.write_gds(patterns, "gds/2608_harq_duv.gds", name="2608_harq")

# ... and stepping it, from the plate on disk.
reticle = Reticle.from_gds("gds/2608_harq_duv.gds")
print(reticle)  # every patch, with its layer, size and place on the plate
reticle.plot()  # See the reticle

wafer = Wafer(reticle)  # sizes in um, as everywhere else

wafer.place("WG", [(0, 0), (22000, 0)])  # positions in um
wafer.place("YFA", sites)  # many positions
wafer.stamp(["WG", "METAL"], offset=500)  # the patches as on the plate, stepped over the
#     whole wafer on their bounding box plus 500 um a side

# Dose and focus ride on the image, so a setting per site is a call per site.
for site, focus in zip(sites, focuses):
    wafer.place("WG", site, focus=focus)  # ... which is a focus-exposure matrix

wafer.plot()  # colored by layer, faded by dose within it
wafer.plot(layer="wg")  # ... or one layer at a time; drawn like the
#     reticle, so the two read side by side
wafer.write_gds("gds/2608_harq_wafer.gds")  # a subcell per layer, plus wafer, clearance
#     and the prealignment mark zones on (0, 2)

# Outlines (0, 0), datatype-1 shapes and every label only, turned into another tool's
# frame. A multiple of 90 degrees keeps references; any other angle flattens each exposure.
frame = Wafer(reticle, name="2608_harq_frame", geometry=False, rotation=90)
wafer.export("gds/2608_harq_wafer.txt")  # one job per layer: _WG.txt, _METAL1.txt, ...
```

A wafer GDS for autopoling is written with `geometry=False`, which keeps every label and none
of the geometry, and its patches extract the QR layer too, e.g.
`Reticle.metadata(chip, "LOSS", layer=[Layers.wg, Layers.label])`.

# Installation

Install conda, python, and git (GitHub Desktop GUI) by following the [gitgood](https://github.com/Mengjie-Yu-Group/gitgood) tutorial. This will culminate with `pip install -e .` in the layout folder which installs the package in editable mode.

## Common issues

An error about installing `gdspy` may appear. Try either fix, then install the packages again:

1. Bring in a pre-built binary from conda-forge with `conda install -c conda-forge gdspy`. This
   may not work if the Python version is too new.
2. Install the Microsoft C++ build tools, selecting the "Desktop development with C++" workload.

Once everything is installed, check that `gdsfactory` is version 9; other versions break the API.
`pip install -e ".[test]"` and `pytest` run the suite.

## Try generating a layout

Make sure you can build a recent tapeout, such as the
[generic loss-testing layout](https://github.com/Mengjie-Yu-Group/layout/blob/main/tapeout/ichr/2608_loss.py).
