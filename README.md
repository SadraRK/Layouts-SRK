# Layout

Group layout library using `gdsfactory`.

Wouldn't it be dumb if everyone wrote their own layout code independently? Let's not do that anymore.

- The main installable package `layout` contains shared elements.
  * `layout.components` contains building block devices (mostly photonic or microwave).
  * `layout.components.pdk` stores `.json` files with inverse-designed components, importable via `load_component`.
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

p = Port(name="o1", center=(0, 0), width=0.5, orientation=0, layer=(1, 0))

c = gf.Component()

# Go 10 um forward.
p = p.extend(10, add_to_component=c)

# Add a bend of 20 degrees.
p = p.bend_by(20, add_to_component=c)

# Head south.
p = p.bend_south(add_to_component=c)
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
