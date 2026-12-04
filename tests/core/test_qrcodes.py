"""
Tests for layout.core.qrcodes.
"""

import re

import cv2
import gdsfactory as gf
import numpy as np
import pytest
from kfactory import kdb

from layout.core.layers import Layers
from tests.helpers import load_module, merged_region, poly_count

_qrcodes = load_module("layout/core/qrcodes.py", "layout.core.qrcodes")
pixel = _qrcodes.pixel
qrcode = _qrcodes.qrcode
get_coordinate_qrcode_data = _qrcodes.get_coordinate_qrcode_data
add_coordinate_qrcode = _qrcodes.add_coordinate_qrcode
qrcode_array = _qrcodes.qrcode_array


def _label_count(component):
    return len(_label_texts(component))


def _label_texts(component):
    import klayout.db as kdb

    cell = component.kdb_cell
    return [
        t.text.string
        for li in cell.layout().layer_indexes()
        for t in cell.shapes(li).each(kdb.Shapes.STexts)
    ]


def _decode(component, layer, scale):
    """The payload OpenCV reads off the drawn modules, rasterized at the module pitch."""
    bb, dbu = component.dbbox(), component.kcl.dbu
    n, step = round(bb.width() / scale), round(scale / dbu)
    cover = merged_region(component, layer).rasterize(
        kdb.Point(round(bb.left / dbu), round(bb.bottom / dbu)), kdb.Vector(step, step), n, n
    )
    dark = np.array([[cover[j][i] for i in range(n)] for j in range(n)], float) > 0.2 * step**2
    modules = np.pad(np.where(dark[::-1], 0, 255).astype(np.uint8), 4, constant_values=255)
    image = cv2.resize(modules, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    return cv2.QRCodeDetector().detectAndDecode(image)[0]


class TestQrcodes:
    """layout.core.qrcodes"""

    def test_pixel(self, subtests):
        with subtests.test("square bbox spans half size"):
            c = pixel(size=2, layer=Layers.wg, pixel_type="square")
            assert poly_count(c) == 1
            bb = c.dbbox()
            assert bb.left == pytest.approx(-1.0, abs=1e-6)
            assert bb.right == pytest.approx(1.0, abs=1e-6)
            assert bb.bottom == pytest.approx(-1.0, abs=1e-6)
            assert bb.top == pytest.approx(1.0, abs=1e-6)

        with subtests.test("lines type returns multiple polygons"):
            assert poly_count(pixel(size=2, layer=Layers.wg, pixel_type="lines")) > 1

        with subtests.test("square bbox scales with size"):
            bb2 = pixel(size=2, layer=Layers.wg, pixel_type="square").dbbox()
            bb4 = pixel(size=4, layer=Layers.wg, pixel_type="square").dbbox()
            assert (bb4.right - bb4.left) == pytest.approx(2 * (bb2.right - bb2.left), abs=1e-6)
            assert (bb4.top - bb4.bottom) == pytest.approx(2 * (bb2.top - bb2.bottom), abs=1e-6)

        with subtests.test("unknown pixel type raises"):
            for bad in ("nonexistent", "Square", "squares"):
                with pytest.raises(ValueError, match="pixel_type"):
                    pixel(size=2, layer=Layers.wg, pixel_type=bad)

    def test_qrcode(self, subtests):
        # A third-party decoder reads the drawn geometry, independent of the qrcode library.
        for layer, pixel_type in (
            (Layers.wg, None),
            (Layers.label, None),
            (Layers.metal1, None),
            (Layers.wg, "lines"),
        ):
            with subtests.test(
                "the drawn code decodes to its payload", layer=str(layer), pixel_type=pixel_type
            ):
                data = get_coordinate_qrcode_data(scale=5, pattern_name="decode")
                c = qrcode(data=data, scale=5, layer=layer, pixel_type=pixel_type)
                n = round(c.dbbox().width() / 5)
                assert _decode(c, layer, 5) == data.replace("??", f"{n:02d}")

        with subtests.test("an unknown layer draws square"):
            unknown = qrcode(data="qr_unknown_abc", scale=5, layer=(99, 0))
            square = qrcode(data="qr_unknown_abc", scale=5, layer=(99, 0), pixel_type="square")
            assert not merged_region(unknown, (99, 0)).is_empty()
            assert (merged_region(unknown, (99, 0)) ^ merged_region(square, (99, 0))).is_empty()

        with subtests.test("the name carries the serial"):
            data = get_coordinate_qrcode_data(scale=2, pattern_name="name_check")
            serial = re.search(r"n=(\d+)", data).group(1)
            name = qrcode(data=data, scale=2, layer=Layers.wg).name
            assert re.fullmatch(rf"qrcode_{serial}(\$\d+)?", name), name

        with subtests.test("a repeated call draws a cell of its own"):
            first = qrcode(data="qr_repeat_abc", scale=2, layer=Layers.wg)
            second = qrcode(data="qr_repeat_abc", scale=2, layer=Layers.wg)
            assert first.name != second.name

        with subtests.test("has label"):
            assert _label_count(qrcode(data="qr_label_abc", scale=2, layer=Layers.wg)) > 0

        with subtests.test("d= stamp matches the placed matrix dimension"):
            scale = 5
            data = get_coordinate_qrcode_data(scale=scale, pattern_name="dim_check")
            c = qrcode(data=data, scale=scale, layer=Layers.label)
            label = next(t for t in _label_texts(c) if t.startswith("__qr__"))
            stamped = int(re.search(r"d=(\d+)", label).group(1))
            n_placed = round(c.dbbox().width() / scale)
            assert stamped == n_placed

    def test_get_coordinate_qrcode_data(self, subtests):
        # Payload: pattern name + unique n= counter + s= scale + d= dimension
        # + v= version. Position comes from the GDS label, indexed by n=.
        with subtests.test("returns string"):
            assert isinstance(get_coordinate_qrcode_data(), str)

        with subtests.test("contains pattern name"):
            assert "MyPattern" in get_coordinate_qrcode_data(pattern_name="MyPattern")

        with subtests.test("contains counter, scale and version keys"):
            result = get_coordinate_qrcode_data(scale=7)
            assert "n=" in result and "s=7" in result and "v=" in result

        with subtests.test("counter increments per call"):
            n1 = int(re.search(r"n=(\d+)", get_coordinate_qrcode_data()).group(1))
            n2 = int(re.search(r"n=(\d+)", get_coordinate_qrcode_data()).group(1))
            assert n2 == n1 + 1

        with subtests.test("contains dimension placeholder"):
            assert "d=??" in get_coordinate_qrcode_data()

    def test_add_coordinate_qrcode(self, subtests):
        with subtests.test("adds geometry to parent"):
            parent = gf.Component()
            add_coordinate_qrcode(parent, coordinate=(0, 0))
            assert len(parent.insts) > 0

        with subtests.test("adds instance to parent"):
            parent = gf.Component()
            before = len(parent.insts)
            add_coordinate_qrcode(parent, coordinate=(100, 200))
            assert len(parent.insts) > before

    def test_qrcode_array(self, subtests):
        def placements(c):
            return sorted(
                (round(i.dcplx_trans.disp.x, 6), round(i.dcplx_trans.disp.y, 6)) for i in c.insts
            )

        def serials(c):
            return [
                re.search(r"n=(\d+)", text).group(1)
                for inst in c.insts
                for text in _label_texts(inst.cell)
                if text.startswith("__qr__")
            ]

        kw = dict(
            array_shape=(3, 2),
            array_pitch=(500, 400),
            array_offset=(1000, -200),
            pattern_name="lattice",
            scale=5,
        )
        lattice = qrcode_array(**kw)
        with subtests.test("placements fill the offset lattice but for its bottom-right corner"):
            assert placements(lattice) == sorted(
                (1000 + dx, -200 + dy)
                for dx in (-500, 0, 500)
                for dy in (-200, 200)
                if (dx, dy) != (500, -200)
            )

        with subtests.test("the serials within one array are distinct"):
            assert len(serials(lattice)) == 5 and len(set(serials(lattice))) == 5

        with subtests.test("a repeated call draws the same lattice with fresh serials"):
            again = qrcode_array(**kw)
            assert placements(again) == placements(lattice)
            assert not set(serials(again)) & set(serials(lattice))

        with subtests.test("a long pattern name still gives each array its own writable name"):
            names = {qrcode_array(array_shape=(1, 1), pattern_name="p" * 80).name for _ in range(2)}
            assert len(names) == 2 and all(len(n) <= gf.CONF.max_cellname_length for n in names)

        host = gf.Component()
        host.add_polygon(
            [(3000, 1000), (5000, 1000), (5000, 2000), (3000, 2000)], layer=Layers.metal1
        )
        with subtests.test("an inferred array covers and centers on the component"):
            c = qrcode_array(
                array_shape=None,
                array_pitch=(1000, 1000),
                component=host,
                pattern_name="inferred",
                scale=5,
                avoid_layers=[Layers.wg],
            )
            assert placements(c) == sorted(
                (4000 + dx, 1500 + dy)
                for dx in (-1000, 0, 1000)
                for dy in (-500, 500)
                if (dx, dy) != (1000, -500)
            )

        with subtests.test("avoid_layers blocks only its own layers"):
            kept = {
                avoid.name: len(
                    qrcode_array(
                        array_shape=(3, 3),
                        array_pitch=(1000, 1000),
                        array_offset=(4000, 1500),
                        component=host,
                        pattern_name=f"avoid_{avoid.name}",
                        scale=5,
                        avoid_layers=[avoid],
                    ).insts
                )
                for avoid in (Layers.metal1, Layers.wg)
            }
            assert kept == {"metal1": 5, "wg": 8}

        with subtests.test("none shape and none component raises"):
            with pytest.raises(ValueError):
                qrcode_array(array_shape=None, component=None)

        with subtests.test("overlap avoidance suppresses placements"):
            blocker = gf.Component("qrarray_test_blocker")
            blocker.add_polygon(
                [(-1e4, -1e4), (1e4, -1e4), (1e4, 1e4), (-1e4, 1e4)], layer=Layers.wg
            )
            c_blocked = qrcode_array(
                array_shape=(3, 3),
                array_pitch=(500, 500),
                scale=5,
                component=blocker,
                pattern_name="overlap_blocked",
            )
            c_free = qrcode_array(
                array_shape=(3, 3), array_pitch=(500, 500), scale=5, pattern_name="overlap_free"
            )
            assert len(c_blocked.insts) == 0 and len(c_free.insts) == 8
