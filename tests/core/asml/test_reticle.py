"""
Tests for layout.core.asml.reticle.
"""

import warnings

import gdsfactory as gf
import pytest

from layout.core.asml import FIELD_SHAPE, MARGIN, Patch, Reticle
from layout.core.layers import Layers
from tests.core.asml.conftest import PATCHES, SHIFTS, device


def written(top, tmp_path, name):
    """*top* written to a GDS under *tmp_path*, for ``from_gds`` to read back."""
    filename = tmp_path / f"{name}.gds"
    top.write_gds(filename)
    return filename


class TestReticle:
    """layout.core.asml.reticle"""

    def test_from_gds(self, mask, subtests):
        read = Reticle.from_gds(mask)

        with subtests.test("finds the pattern cell, not the fiducials"):
            assert read.name == "asml_test"

        with subtests.test("reads every patch"):
            assert read.names == [name for name, _, _ in PATCHES]

        with subtests.test("reads size, layer and shift off the cell name"):
            for (name, lay, size), shift in zip(PATCHES, SHIFTS):
                assert read[name].size == tuple(s + 2 * MARGIN for s in size)
                assert read[name].layer == lay.name
                assert read[name].shift == shift

        with subtests.test("each outline label gives size and center on the plate in mm"):
            for name, _, _ in PATCHES:
                cell = read[name].cell
                index = cell.kcl.layout.find_layer(Layers.outline[0], 1)
                (label,) = cell.kdb_cell.shapes(index).each(gf.kdb.Shapes.STexts)
                (w, h), (x, y) = read[name].size, read[name].shift
                assert label.text_string.endswith(
                    f"\nwidth={w / 1e3:.3f}\nheight={h / 1e3:.3f}\nx={x / 1e3:.3f}\ny={y / 1e3:.3f}"
                )

        with subtests.test("keeps the cell for re-placing"):
            spare = gf.Component("asml_test_replace")
            for patch in read:
                spare.add_ref(patch.cell)
            assert len(list(spare.insts)) == len(PATCHES)
            assert spare.dbbox().width() > 0

    def test_lookup(self, reticle, subtests):
        with subtests.test("indexes and contains by name"):
            assert reticle["BETA"].layer == "metal1"
            assert "BETA" in reticle and "NOPE" not in reticle

        with subtests.test("unknown name raises"):
            with pytest.raises(KeyError):
                reticle["NOPE"]

        with subtests.test("iterates in assembly order"):
            assert [patch.name for patch in reticle] == reticle.names
            assert len(reticle) == len(PATCHES)

        with subtests.test("prints one line per patch"):
            assert len(str(reticle).splitlines()) == len(reticle) + 1

    def test_colors_are_shared_with_the_wafer(self, reticle, subtests):
        """One mapping, in plate order, so a layer keeps its color across both plots."""
        colors = reticle.colors()

        with subtests.test("one color per layer, in the order the plate lays them down"):
            assert list(colors) == list(dict.fromkeys(patch.layer for patch in reticle))
            assert len(set(colors.values())) == len(colors)

        with subtests.test("a layer the plate does not carry appends without moving the rest"):
            extended = reticle.colors(extra=["polewindow"])
            assert extended["polewindow"] not in colors.values()
            assert all(extended[name] == color for name, color in colors.items())

    def test_duplicate_name_warns(self):
        twice = [
            Patch("SAME", "wg", (1.0, 1.0), (0.0, 0.0)),
            Patch("SAME", "metal1", (1.0, 1.0), (0.0, 0.0)),
        ]
        with pytest.warns(UserWarning, match="two patches"):
            held = Reticle("dupe", twice)
        assert len(held) == 1 and held["SAME"].layer == "wg"

    def test_crowded_fields_warn(self, subtests):
        """Padded fields need room on the plate, or one exposure prints into the next."""
        side_by_side = [
            Patch("LEFT", "wg", (2200.0, 2200.0), (-1100.0, 0.0)),
            Patch("RIGHT", "wg", (2200.0, 2200.0), (1100.0, 0.0)),
        ]

        with subtests.test("abutting fields are not crowded"):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                Reticle("roomy", side_by_side)

        with subtests.test("overlapping ones name the pair"):
            closer = [side_by_side[0], Patch("RIGHT", "wg", (2200.0, 2200.0), (1000.0, 0.0))]
            with pytest.warns(UserWarning, match="LEFT over RIGHT"):
                Reticle("tight", closer)

        with subtests.test("geometry past the exposure field is refused; its margin may overhang"):
            flush = device("asml_flush", (2000.0, 2000.0), Layers.wg)
            edge = FIELD_SHAPE[0] / 2 - 1000.0
            Reticle("flush", [Patch("FLUSH", "wg", (2200.0, 2200.0), (edge, 0.0), cell=flush)])
            with pytest.raises(ValueError, match="PAST"):
                Reticle(
                    "past", [Patch("PAST", "wg", (2200.0, 2200.0), (edge + 1.0, 0.0), cell=flush)]
                )
            far = Reticle("far", [Patch("FAR", "wg", (2000.0, 2000.0), (FIELD_SHAPE[0] / 2, 0.0))])
            assert far["FAR"].size == pytest.approx((1000.0, 2000.0))  # nothing drawn: clipped

    def test_rejects_wrong_hierarchy(self, mask, tmp_path, subtests):
        with subtests.test("missing top cell raises"):
            with pytest.raises(ValueError, match="ASML_TEST_ABSENT"):
                Reticle.from_gds(mask, top="ASML_TEST_ABSENT")

        with subtests.test("two pattern cells raise"):
            crowded = gf.Component("ASML_TEST_CROWDED")
            crowded.add_ref(device("asml_two_a", (10.0, 10.0), Layers.wg))
            crowded.add_ref(device("asml_two_b", (10.0, 10.0), Layers.wg))
            with pytest.raises(ValueError, match="one pattern cell"):
                Reticle.from_gds(written(crowded, tmp_path, "crowded"), top=crowded.name)

    def test_skips_cells_without_metadata(self, tmp_path):
        pattern = gf.Component("ASML_TEST_ODD")
        pattern.add_ref(
            Reticle.metadata(
                device("asml_odd_good", (2000.0, 2000.0), Layers.wg), "GOOD", layer=Layers.wg
            )
        )
        pattern.add_ref(device("asml_odd_bare", (10.0, 10.0), Layers.wg))
        top = gf.Component("ASML_TEST_ODD_TOP")
        top.add_ref(pattern)

        with pytest.warns(UserWarning, match="no patch metadata"):
            read = Reticle.from_gds(written(top, tmp_path, "odd"), top=top.name)
        assert read.names == ["GOOD"]

    def test_rotated_patch(self, tmp_path, subtests):
        pattern = gf.Component("ASML_TEST_TURNED")
        pattern.add_ref(
            Reticle.metadata(
                device("asml_turned", (2000.0, 6000.0), Layers.wg), "TURNED", layer=Layers.wg
            )
        ).rotate(90)
        top = gf.Component("ASML_TEST_TURNED_TOP")
        top.add_ref(pattern)

        turned = Reticle.from_gds(written(top, tmp_path, "turned"), top=top.name)["TURNED"]

        with subtests.test("declared size follows the turn"):
            assert turned.size == (6000.0 + 2 * MARGIN, 2000.0 + 2 * MARGIN)

        with subtests.test("the turn is kept, so the patch can be re-placed as it lies"):
            assert turned.angle == 90.0 and turned.mirror is False

    def test_array_is_not_silently_dropped(self, tmp_path):
        pattern = gf.Component("ASML_TEST_ARRAY")
        pattern.add_ref(
            Reticle.metadata(
                device("asml_arrayed", (2000.0, 2000.0), Layers.wg), "ARRAYED", layer=Layers.wg
            ),
            columns=3,
            column_pitch=5000,
        )
        top = gf.Component("ASML_TEST_ARRAY_TOP")
        top.add_ref(pattern)

        with pytest.warns(UserWarning, match="array"):
            Reticle.from_gds(written(top, tmp_path, "arrayed"), top=top.name)

    def test_pattern_cell_transform_is_carried(self, tmp_path):
        """A plate not placed at the origin still reports shifts about the reticle center."""
        pattern = gf.Component("ASML_TEST_MOVED")
        pattern.add_ref(
            Reticle.metadata(
                device("asml_moved", (2000.0, 2000.0), Layers.wg), "MOVED", layer=Layers.wg
            )
        ).move((1000, 2000))
        top = gf.Component("ASML_TEST_MOVED_TOP")
        top.add_ref(pattern).move((5000, -3000))

        read = Reticle.from_gds(written(top, tmp_path, "moved"), top=top.name)
        assert read["MOVED"].shift == (6000.0, -1000.0)

    def test_metadata_layers(self, subtests):
        """The name carries the first layer written; the patch layers keep their labels."""

        def dev(tag):
            c = gf.Component(f"asml_layers_{tag}")
            for i, lay in enumerate((Layers.wg, Layers.label)):
                c.add_ref(
                    gf.components.rectangle(
                        size=(2000.0, 1000.0 + 500 * i), centered=True, layer=lay
                    )
                )
            return c

        with subtests.test("a list keeps the order it was written in"):
            listed = Reticle.metadata(dev("list"), "LISTED", layer=[Layers.wg, Layers.label])
            assert "__layer=wg__" in listed.name

        with subtests.test("a bare tuple is one layer, and reads back by its package name"):
            raw = Reticle.metadata(dev("raw"), "RAW", layer=(1, 0))
            assert "__layer=label__" in raw.name

        with subtests.test("a layer the package does not name says so, and uses the spec"):
            with pytest.warns(UserWarning, match="has no name in Layers"):
                odd = Reticle.metadata(dev("odd"), "ODD", layer=(199, 3))
            assert "__layer=(199,_3)__" in odd.name

        with subtests.test("a set is accepted, but says its order is not the one written"):
            with pytest.warns(UserWarning, match="decided by hash"):
                Reticle.metadata(dev("set"), "SET", layer={Layers.wg, Layers.label})

        with subtests.test("labels on the patch layer's text purposes survive"):
            labeled = dev("labeled")
            for purpose in (1, 2):
                labeled.add_label(
                    text=f"__qr__\ncarry\nn={purpose}",
                    position=(567.25, -278.5),
                    layer=(Layers.wg.layer, purpose),
                )
            carried = Reticle.metadata(labeled, "CARRIED", layer=Layers.wg)
            for purpose in (1, 2):
                assert [
                    (t.string, t.x, t.y)
                    for t in carried.get_labels(layer=(Layers.wg.layer, purpose))
                ] == [(f"__qr__\ncarry\nn={purpose}", 567.25, -278.5)]

    def test_outline_sets_the_image(self, subtests):
        """A pattern with an outline is declared at the outline, and geometry past it warns."""

        def outlined(tag, bar):
            c = gf.Component(f"asml_outlined_{tag}")
            c.add_ref(device(f"asml_outlined_box_{tag}", (2000.0, 1000.0), Layers.outline))
            c.add_ref(device(f"asml_outlined_bar_{tag}", bar, Layers.wg))
            return c

        with subtests.test("geometry inside the outline: the outline is declared"):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                patch = Reticle.metadata(outlined("in", (500.0, 10.0)), "OUTLINED", margin=0.0)
            assert "__width=2000__height=1000" in patch.name

        with subtests.test("geometry past the outline warns"):
            with pytest.warns(UserWarning, match="past the 2000 x 1000 um"):
                Reticle.metadata(outlined("over", (3000.0, 10.0)), "OVERHANG", margin=0.0)

        with subtests.test("a shrink that cuts the geometry warns"):
            with pytest.warns(UserWarning, match="past the 1000 x 1000 um"):
                Reticle.metadata(
                    outlined("shrunk", (1500.0, 10.0)), "SHRUNK", shrink=(1000.0, 0.0), margin=0.0
                )

    def test_reserved_area_is_clipped_to_the_field(self):
        """A patch that draws nothing and hangs past the field is trimmed to it, not refused."""
        x = FIELD_SHAPE[0] / 2 - 1500  # a 3200 um image reaching 100 um past the edge
        reserved = Patch(name="R", layer="wg", size=(3200.0, 1000.0), shift=(x, 0.0))
        read = Reticle("asmlreserve", [reserved])
        assert read["R"].size == pytest.approx((3100.0, 1000.0))
        assert read["R"].shift == pytest.approx((x - 50, 0.0))

    def test_labels_follow_the_latest_plate(self, tmp_path):
        """A patch on two plates written in turn carries the second plate's position."""
        patch = Reticle.metadata(device("asml_twice", (1000.0, 1000.0), Layers.wg), "TWICE")
        index = patch.kcl.layout.find_layer(Layers.outline[0], 1)
        for k, at in enumerate([(1000.0, 0.0), (-3000.0, 2000.0)]):
            plate = gf.Component(f"ASML_TEST_TWICE_{k}")
            plate.add_ref(patch).move(at)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                Reticle.write_gds(
                    plate, str(tmp_path / f"twice{k}.gds"), name=f"twice{k}", top=f"ASML_TWICE_{k}"
                )
        (label,) = patch.kdb_cell.shapes(index).each(gf.kdb.Shapes.STexts)
        assert label.text_string.endswith("\nx=-3.000\ny=2.000")

    def test_margin_widens_the_declared_image(self, subtests):
        """The declared image stands off the drawn one, so a blade landing short still clears it."""

        def dev(tag):
            return device(f"asml_pad_{tag}", (2000.0, 3000.0), Layers.wg)

        with subtests.test("the default margin is declared on every side"):
            wide = Reticle.metadata(dev("default"), "P")
            assert f"__width={int(2000 + 2 * MARGIN)}__height={int(3000 + 2 * MARGIN)}" in wide.name

        with subtests.test("and drawn, so the plate carries the room it needs"):
            box = wide.dbbox()
            assert (box.width(), box.height()) == pytest.approx(
                (2000 + 2 * MARGIN, 3000 + 2 * MARGIN)
            )

        with subtests.test("one figure per axis where the blades need different margins"):
            sided = Reticle.metadata(dev("sided"), "Q", margin=(50.0, 0.0))
            assert "__width=2100__height=3000" in sided.name

        with subtests.test("it composes with a shrink, which takes off the geometry"):
            tight = Reticle.metadata(dev("tight"), "R", shrink=(500.0, 0.0), margin=50.0)
            assert "__width=1600__height=3100" in tight.name

        with subtests.test("and margin=0 declares the geometry itself"):
            assert (
                "__width=2000__height=3000" in Reticle.metadata(dev("bare"), "S", margin=0.0).name
            )

        with subtests.test("the grid warning reads the geometry, not the margin"):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                Reticle.metadata(dev("grid"), "T")

        with subtests.test("a negative margin is refused, since shrink= is how to declare less"):
            with pytest.raises(ValueError, match="declare less with shrink="):
                Reticle.metadata(dev("negative"), "U", margin=-10.0)

    def test_margin_gives_way_to_the_field(self, subtests):
        """The blades cannot open past the field, so the margin is what gets cropped."""
        wide = device("asml_toowide", (FIELD_SHAPE[0], 2000.0), Layers.wg)
        cropped = Reticle.metadata(wide, "WIDE")

        with subtests.test("the declared image stops at the field"):
            assert f"__width={int(FIELD_SHAPE[0])}__height={int(2000 + 2 * MARGIN)}" in cropped.name

        with subtests.test("and stays centered, so the patch stamps where it always did"):
            box = cropped.dbbox()
            assert (box.center().x, box.center().y) == pytest.approx((0.0, 0.0))

        with subtests.test("geometry that does not fit on its own is called out"):
            over = device("asml_overwide", (FIELD_SHAPE[0] + 500, 2000.0), Layers.wg)
            with pytest.warns(UserWarning, match="past the .* the blades open to"):
                Reticle.metadata(over, "OVER")

    def test_off_center_geometry_spends_its_margin(self, subtests):
        """The field is centered on the cell, so geometry drawn off center loses one side."""
        skewed = gf.Component("asml_skewed")
        skewed.add_ref(
            gf.components.rectangle(size=(2000.0, 2000.0), centered=True, layer=Layers.wg)
        ).move((MARGIN, 0.0))

        with subtests.test("a whole margin spent on one side is called out"):
            with pytest.warns(UserWarning, match="off the center"):
                Reticle.metadata(skewed, "SKEWED")

        with subtests.test("padding that axis further covers it again"):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                Reticle.metadata(skewed, "SKEWED_WIDE", margin=(2 * MARGIN, MARGIN))

    def test_static_methods_reject_a_filename_first(self, tmp_path, subtests):
        """Both take the geometry first, so a filename there is the arguments in the wrong order."""
        with subtests.test("write_gds says which argument is the component"):
            with pytest.raises(TypeError, match="takes the component to draw first"):
                Reticle.write_gds(
                    str(tmp_path / "slid.gds"), device("asml_slid", (10.0, 10.0), Layers.wg)
                )

        with subtests.test("metadata says the same"):
            with pytest.raises(TypeError, match="takes the component to wrap first"):
                Reticle.metadata("SLID", "SLID", layer=Layers.wg)

    def test_compiled_plate(self, tmp_path, subtests):
        """What the mask shop is sent: one layer, at plate scale, with no annotation left."""
        from klayout import db

        pattern = gf.Component("ASML_TEST_SHOP")
        pattern.add_ref(
            Reticle.metadata(
                device("asml_shop", (2000.0, 2000.0), Layers.wg), "SHOP", layer=Layers.wg
            )
        )
        pattern.add_label("keep out", position=(0.0, 0.0), layer=Layers.wg)

        filename = tmp_path / "shop.gds"
        Reticle.write_gds(pattern, str(filename), name="shop", compiled=True, top="ASML_SHOP_TOP")

        layout = db.Layout()
        layout.read(str(filename))
        top = layout.cell("ASML_SHOP_TOP")
        own = {info: top.shapes(layout.layer(info)) for info in layout.layer_infos()}

        with subtests.test("the flattened pattern lands on the one mask layer"):
            drawn = {(info.layer, info.datatype) for info, shapes in own.items() if shapes.size()}
            assert drawn == {tuple(Layers.aligncheck)}

        with subtests.test("at plate scale, four times the design"):
            box = next(iter(own[db.LayerInfo(*Layers.aligncheck)])).dbbox()
            assert (box.width(), box.height()) == pytest.approx((4 * 2000.0, 4 * 2000.0))

        with subtests.test("and nothing anywhere is left to annotate the plate"):
            assert not [
                text
                for cell in layout.each_cell()
                for index in layout.layer_indexes()
                for text in cell.shapes(index).each(db.Shapes.STexts)
            ]

    def test_rotate_says_it_cannot_be_stepped(self, tmp_path):
        """A turned plate moves the fiducials, not the patches, so its shifts do not step."""
        pattern = gf.Component("ASML_TEST_TURNPLATE")
        pattern.add_ref(
            Reticle.metadata(
                device("asml_turnplate", (2000.0, 2000.0), Layers.wg), "TURNED", layer=Layers.wg
            )
        )
        with pytest.warns(UserWarning, match="quarter turn out"):
            Reticle.write_gds(
                pattern,
                str(tmp_path / "turned.gds"),
                name="turned",
                rotate=True,
                top="ASML_TURNPLATE_TOP",
            )
