"""
Tests for layout.core.sweep.
"""

import gdsfactory as gf
import numpy as np
import pytest

from layout.core.layers import Layers
from layout.core.sweep import sweep


def _recorder(records):
    """A device factory that records every kwarg set it is called with."""

    def device(label="", **kwargs):
        records.append(dict(kwargs, label=label))
        c = gf.Component()
        c.add_polygon([(0, 0), (10, 0), (10, 10), (0, 10)], layer=Layers.wg)
        return c

    return device


def _origins(c):
    """Placement origin of every instance, in microns, in creation order."""
    return [(inst.dtrans.disp.x, inst.dtrans.disp.y) for inst in c.insts]


class TestSweep:
    """layout.core.sweep"""

    def test_grid_is_a_centered_lattice(self, subtests):
        with subtests.test("one axis: pitch spacing, centered on the origin"):
            c = sweep(_recorder([]), pitch=(500, 300), sweep={"w": [1, 2, 3, 4]}, label="lat1d")
            xs, ys = zip(*_origins(c))
            assert sorted(xs) == pytest.approx([-750, -250, 250, 750])
            assert ys == pytest.approx([0, 0, 0, 0])

        with subtests.test("two axes: x pitch on x, y pitch on y"):
            c = sweep(
                _recorder([]),
                pitch=(500, 300),
                sweep=({"w": [1, 2]}, {"h": [1, 2, 3]}),
                label="lat2d",
            )
            got = sorted(_origins(c))
            want = sorted((x, y) for y in (-300.0, 0.0, 300.0) for x in (-250.0, 250.0))
            np.testing.assert_allclose(got, want, atol=1e-9)

        with subtests.test("single placement sits exactly at the origin"):
            c = sweep(_recorder([]), pitch=(500, 300), label="lat0d")
            np.testing.assert_allclose(_origins(c), [(0.0, 0.0)], atol=1e-9)

        with subtests.test("odd count puts a device on the origin, even count straddles it"):
            odd = sweep(_recorder([]), pitch=(400, 400), sweep={"w": [1, 2, 3]}, label="latodd")
            even = sweep(_recorder([]), pitch=(400, 400), sweep={"w": [1, 2]}, label="lateven")
            assert 0.0 in [x for x, _ in _origins(odd)]
            assert 0.0 not in [x for x, _ in _origins(even)]
            for c in (odd, even):
                assert np.mean([x for x, _ in _origins(c)]) == pytest.approx(0.0)

    def test_one_placement_per_point_carrying_its_own_value(self, subtests):
        records = []
        values = [1.5, 2.5, 3.5, 4.5]
        c = sweep(_recorder(records), pitch=(500, 500), sweep={"w": values}, label="perpoint")

        with subtests.test("one instance per sweep point"):
            assert len(_origins(c)) == len(values)

        with subtests.test("the factory sees each swept value exactly once, in order"):
            assert [r["w"] for r in records] == values

        with subtests.test("the k-th value lands on the k-th grid column"):
            xs = [x for x, _ in _origins(c)]
            assert xs == pytest.approx([-750, -250, 250, 750])

        with subtests.test("a distinct cell is drawn per point"):
            assert len({inst.cell.name for inst in c.insts}) == len(values)

    def test_two_axes_cover_the_cross_product(self, subtests):
        records = []
        c = sweep(
            _recorder(records),
            pitch=(500, 300),
            sweep=({"w": [1.0, 2.0]}, {"h": [10.0, 20.0, 30.0]}),
            label="cross",
        )

        with subtests.test("every (x, y) combination appears once"):
            assert sorted((r["w"], r["h"]) for r in records) == sorted(
                (w, h) for w in (1.0, 2.0) for h in (10.0, 20.0, 30.0)
            )

        with subtests.test("x varies fastest"):
            assert [(r["w"], r["h"]) for r in records] == [
                (1.0, 10.0),
                (2.0, 10.0),
                (1.0, 20.0),
                (2.0, 20.0),
                (1.0, 30.0),
                (2.0, 30.0),
            ]

        with subtests.test("each device sits at the grid point of its own values"):
            placed = {(r["w"], r["h"]): xy for r, xy in zip(records, _origins(c))}
            assert placed[(1.0, 10.0)] == pytest.approx((-250.0, -300.0))
            assert placed[(2.0, 30.0)] == pytest.approx((250.0, 300.0))

    def test_generated_labels(self, subtests):
        records = []
        sweep(
            _recorder(records),
            pitch=(500, 500),
            sweep={"w": [1.0, 2.0, 3.0]},
            label="lbl",
        )
        labels = [r["label"] for r in records]

        with subtests.test("one distinct label per point"):
            assert len(set(labels)) == len(labels)

        with subtests.test("labels carry the caller label, the device index and the value"):
            assert labels == [
                "lbl\ndev=0\nw=1.000",
                "lbl\ndev=1\nw=2.000",
                "lbl\ndev=2\nw=3.000",
            ]

        with subtests.test("a two-axis label names both swept parameters"):
            records2 = []
            sweep(
                _recorder(records2),
                sweep=({"w": [1.0]}, {"h": [2.0]}),
                label="lbl2",
            )
            assert records2[0]["label"] == "lbl2\ndev=0\nw=1.000\nh=2.000"

    def test_non_numeric_sweep_values(self, subtests):
        records = []
        c = sweep(
            _recorder(records),
            pitch=(500, 500),
            sweep={"mode": ["te", "tm"]},
            label="strsweep",
        )

        with subtests.test("string values reach the factory unchanged"):
            assert [r["mode"] for r in records] == ["te", "tm"]

        with subtests.test("string values are formatted verbatim into the label"):
            assert [r["label"] for r in records] == [
                "strsweep\ndev=0\nmode=te",
                "strsweep\ndev=1\nmode=tm",
            ]

        with subtests.test("integers keep their integer formatting"):
            records2 = []
            sweep(_recorder(records2), sweep={"n": [1, 2]}, label="intsweep")
            assert [r["label"].splitlines()[-1] for r in records2] == ["n=1", "n=2"]

        with subtests.test("the grid is still built"):
            assert len(_origins(c)) == 2

    def test_duplicate_label_raises_with_guidance(self, subtests):
        sweep(_recorder([]), sweep={"w": [1.0]}, label="dupe")

        with subtests.test("a second sweep with the same label raises ValueError"):
            with pytest.raises(ValueError) as excinfo:
                sweep(_recorder([]), sweep={"w": [2.0]}, label="dupe")

        with subtests.test("the message names the cell and asks for a distinct label"):
            message = str(excinfo.value)
            assert "sweep_dupe" in message
            assert "distinct label" in message

    def test_rejects_malformed_sweep_specs(self, subtests):
        with subtests.test("a multi-key x dict is rejected"):
            with pytest.raises(ValueError, match="x_sweep"):
                sweep(_recorder([]), sweep={"w": [1.0], "h": [2.0]}, label="badx")

        with subtests.test("a multi-key y dict is rejected"):
            with pytest.raises(ValueError, match="y_sweep"):
                sweep(
                    _recorder([]),
                    sweep=({"w": [1.0]}, {"h": [2.0], "g": [3.0]}),
                    label="bady",
                )

        with subtests.test("a non-iterable sweep is rejected"):
            with pytest.raises(ValueError, match="dict or a tuple of dicts"):
                sweep(_recorder([]), sweep=None, label="badnone")

        with subtests.test("an empty axis leaves that axis alone"):
            records = []
            c = sweep(
                _recorder(records),
                pitch=(500, 300),
                sweep=({}, {"h": [1.0, 2.0]}),
                label="emptyx",
            )
            assert [r["h"] for r in records] == [1.0, 2.0]
            assert "w" not in records[0]
            np.testing.assert_allclose(_origins(c), [(0.0, -150.0), (0.0, 150.0)], atol=1e-9)
