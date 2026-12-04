"""
Tests for layout.core.asml.wafer.
"""

import re
import warnings

import gdsfactory as gf
import numpy as np
import pytest

from layout.core.asml import FIELD_SHAPE, MARGIN, REDUCTION, Patch, Reticle, Wafer
from layout.core.asml.wafer import IMAGE_CHARS
from layout.core.layers import Layers
from tests.core.asml.conftest import PATCHES

#: One stepping cell, which the job grid is one exposure field of.
STEP = FIELD_SHAPE


def placed(wafer):
    """The patch references in the rearrangement, which sit inside the per-layer groups."""
    names = {patch.cell.name for patch in wafer.reticle if patch.cell}
    return [
        inst
        for group in wafer.component.insts
        for inst in group.cell.insts
        if inst.cell.name in names
    ]


@pytest.fixture
def asml():
    """Skip the test where ``ASML_JobCreator`` is not on the path."""
    try:
        return Wafer._jobcreator()
    except ImportError as error:
        pytest.skip(str(error).splitlines()[0])


@pytest.fixture
def wafer(reticle, request, asml):
    """A wafer stepping the shared reticle, kept off its edge by ASML's own 2 mm."""
    return Wafer(reticle, edge_clearance=2e3, name=f"wafer_{request.node.name}")


class TestWafer:
    """layout.core.asml.wafer"""

    def test_place(self, wafer, subtests):
        positions = [(0.0, 0.0), (STEP[0], 0.0), (0.0, STEP[1])]
        wafer.place("ALPHA", positions)

        with subtests.test("one instance per position, exactly there"):
            assert len(placed(wafer)) == len(positions)
            for position, inst in zip(positions, placed(wafer)):
                disp = inst.dcplx_trans.disp
                assert (disp.x, disp.y) == position

        with subtests.test("one image, distributed to the cell each position falls in"):
            (image,) = wafer.job.ImageList
            assert image.ImageID == "ALPHA"
            assert [tuple(c) for c in image.Cells] == [(0, 0), (1, 0), (0, 1)]
            assert image.Shifts == [(0.0, 0.0)] * 3

        with subtests.test("image carries the patch size and reticle shift, in mm"):
            patch = wafer.reticle["ALPHA"]
            assert image.sizeXY == tuple(s / 1e3 for s in patch.size)
            assert image.shiftXY == tuple(s / 1e3 for s in patch.shift)

        with subtests.test("the barcode on the plate is what the job asks for"):
            assert image.ReticleID == wafer.reticle_id

    def test_place_accepts_one_position(self, wafer):
        wafer.place("ALPHA", (STEP[0], -STEP[1]))
        assert [tuple(c) for c in wafer.job.ImageList[0].Cells] == [(1, -1)]

    def test_place_off_center(self, wafer, subtests):
        wafer.place("ALPHA", (1000.0, -500.0))

        with subtests.test("gds puts it exactly where it was asked to"):
            (inst,) = placed(wafer)
            assert (inst.dcplx_trans.disp.x, inst.dcplx_trans.disp.y) == (1000.0, -500.0)

        with subtests.test("job offsets it from the cell it falls in"):
            (image,) = wafer.job.ImageList
            assert [tuple(c) for c in image.Cells] == [(0, 0)]
            assert image.Shifts == [(1.0, -0.5)]

    def test_cell_inverts_a_position(self, wafer, subtests):
        """The cell/offset split must agree with ASML's own ``Wafer2Cell``, boundaries included."""
        for position in [
            (0.0, 0.0),
            (12000.0, -3000.0),
            (-25400.0, 41100.0),
            (5499.0, 6849.0),
            (STEP[0] / 2, STEP[1] / 2),
            (-STEP[0], STEP[1]),
            (-5500.0, -6850.0),
        ]:
            cell, shift = wafer._cell(position)

            with subtests.test("round trips", position=position):
                pitch = wafer.job.Cell.get_CellSize()
                center = [1e3 * pitch[i] * cell[i] for i in (0, 1)]
                assert [c + s for c, s in zip(center, shift)] == pytest.approx(position)

            with subtests.test("agrees with ASML", position=position):
                want_cell, want_shift = wafer.job.Cell.Wafer2Cell([p / 1e3 for p in position])
                assert list(cell) == want_cell
                assert [s / 1e3 for s in shift] == pytest.approx(want_shift, abs=1e-6)

    def test_unknown_patch_warns_and_places_nothing(self, wafer):
        with pytest.warns(UserWarning, match="has no patch 'NOPE'"):
            wafer.place("NOPE", (0, 0))
        assert not placed(wafer) and not wafer.job.ImageList

    def test_second_exposure_in_a_cell_gets_its_own_image(self, wafer):
        wafer.place("ALPHA", (0.0, 0.0))
        with pytest.warns(UserWarning, match="exposed 2 times close"):
            wafer.place("ALPHA", (0.0, 4000.0))

        first, second = wafer.job.ImageList
        assert (first.ImageID, second.ImageID) == ("ALPHA", "ALPHA_1")
        assert first.sizeXY == second.sizeXY
        assert len(placed(wafer)) == 2

    def test_collision_warns(self, wafer, subtests):
        """The blades open on the whole image, so neighbors can print over each other."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            wafer.place("ALPHA", [(0.0, 0.0), (11000.0, 0.0)])  # 10000 um wide, 1000 um apart

        with subtests.test("a straddling exposure on another layer is a different step"):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                wafer.place("BETA", (4000.0, 0.0))  # metal1, prints separately

        with subtests.test("one on the same layer names what it lands on"):
            with pytest.warns(UserWarning, match="exposes over ALPHA"):
                wafer.place("BETA", (4000.0, 0.0), layer="wg")

        with subtests.test("one spot at a second setting stacks two exposures on one die"):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                wafer.place("GAMMA", (0.0, 10000.0), focus=0.0)
            with pytest.warns(UserWarning, match="exposes over GAMMA"):
                wafer.place("GAMMA", (0.0, 10000.0), focus=0.1)
            assert (
                sum(
                    len(image.Cells)
                    for image in wafer.job.ImageList
                    if image.ImageID.startswith("GAMMA")
                )
                == 2
            )

    def test_two_patches_share_a_cell(self, wafer):
        """Different patches in one cell are different images, so neither is renamed."""
        wafer.place("ALPHA", (0.0, 0.0))
        wafer.place("BETA", (8000.0, 0.0))
        assert [image.ImageID for image in wafer.job.ImageList] == ["ALPHA", "BETA"]
        assert [tuple(c) for c in wafer.job.ImageList[1].Cells] == [(0, 0)]

    def test_reticle_id_is_the_printed_barcode(self, reticle, asml, subtests):
        """The operator's reader returns what is printed on the plate, not the cell name."""
        with subtests.test("a name Code 39 cannot carry is warned about and encoded"):
            with pytest.warns(UserWarning, match="Code 39"):
                named = Wafer(Reticle("2608_harq", list(reticle)), name="barcoded")
            assert named.reticle_id == "2608.HARQ"

        with subtests.test("every image asks for that id"):
            named.place(next(iter(reticle)).name, (0.0, 0.0))
            assert named.job.ImageList[0].ReticleID == "2608.HARQ"

    def test_off_wafer_placement_warns(self, wafer):
        with pytest.warns(UserWarning, match="hang off the wafer"):
            wafer.place("ALPHA", (400000.0, 0.0))

    def test_dose_per_stamp(self, wafer, subtests):
        """Focus and energy live on the image, so each setting needs its own."""
        wafer.place("ALPHA", (0.0, 0.0), focus=-0.1)
        wafer.place("ALPHA", (STEP[0], 0.0), focus=0.1)
        wafer.place("ALPHA", (0.0, STEP[1]), focus=-0.1)

        with subtests.test("one image per setting, not one per exposure"):
            assert [image.ImageID for image in wafer.job.ImageList] == ["ALPHA", "ALPHA_1"]

        with subtests.test("a repeated setting reuses its image"):
            assert [tuple(c) for c in wafer.job.ImageList[0].Cells] == [(0, 0), (0, 1)]
            assert [tuple(c) for c in wafer.job.ImageList[1].Cells] == [(1, 0)]

        with subtests.test("the job carries each focus, against one shared layer"):
            _, wg = wafer.job.LayerList
            assert wg.FocusList == [-0.1, 0.1]
            assert wg.EnergyList == [wafer.energy, wafer.energy]

        with subtests.test("energy splits images the same way"):
            wafer.place("ALPHA", (0.0, -STEP[1]), energy=25.0)
            assert [image.ImageID for image in wafer.job.ImageList][-1] == "ALPHA_2"
            assert wg.EnergyList[-1] == 25.0

    def test_plot_fades_exposures_by_dose(self, wafer, subtests):
        """Alpha is the dose against the strongest exposure on the same layer."""
        matplotlib = pytest.importorskip("matplotlib")
        matplotlib.use("Agg")
        from matplotlib.patches import Rectangle

        def alphas(ax):
            """What the exposure fills were drawn with; their edges and the wafer are separate."""
            return sorted(
                round(p.get_alpha(), 3)
                for p in ax.patches
                if isinstance(p, Rectangle) and p.get_fill()
            )

        with subtests.test("one energy on a layer draws it solid"):
            wafer.place("ALPHA", [(0.0, 0.0), (STEP[0], 0.0)])
            assert alphas(wafer.plot()) == [1.0, 1.0]

        with subtests.test("a weaker exposure fades in proportion"):
            wafer.place("ALPHA", (0.0, STEP[1]), energy=wafer.energy / 2)
            assert alphas(wafer.plot()) == [0.5, 1.0, 1.0]

        with subtests.test("layers normalize separately, so another layer stays solid"):
            wafer.place("BETA", (-STEP[0], 0.0), energy=wafer.energy / 4)
            assert alphas(wafer.plot()) == [0.5, 1.0, 1.0, 1.0]

    def test_one_layer_per_patch_layer(self, wafer, subtests):
        wafer.place("ALPHA", (0.0, 0.0))  # wg
        wafer.place("GAMMA", (STEP[0], 0.0))  # wg
        wafer.place("BETA", (0.0, STEP[1]))  # metal1

        with subtests.test("zero layer first, then one per patch layer"):
            assert [lay.LayerID for lay in wafer.job.LayerList] == ["", "WG", "METAL1"]

        with subtests.test("images land on their patch's layer"):
            _, wg, metal = wafer.job.LayerList
            assert [i.ImageID for i in wg.ImageList] == ["ALPHA", "GAMMA"]
            assert [i.ImageID for i in metal.ImageList] == ["BETA"]

    def test_gds_groups_the_layers(self, wafer, subtests):
        """One subcell per layer, so a viewer can switch a layer off."""
        wafer.place("ALPHA", [(0.0, 0.0), (STEP[0], 0.0)])  # wg
        wafer.place("BETA", (0.0, STEP[1]))  # metal1

        with subtests.test("the top holds a group per layer, named for it"):
            assert sorted(inst.cell.name for inst in wafer.component.insts) == sorted(
                f"{wafer.name}_{layer}" for layer in ("wg", "metal1")
            )

        with subtests.test("each group holds that layer's exposures and no others"):
            groups = {inst.cell.name: inst.cell for inst in wafer.component.insts}
            assert len(list(groups[f"{wafer.name}_wg"].insts)) == 2
            assert len(list(groups[f"{wafer.name}_metal1"].insts)) == 1

        with subtests.test("and the wafer itself stays on the top, not in a layer"):
            assert wafer.component.get_polygons()[Layers.outline]
            assert not any(
                gf.Component(base=group.cell.base).get_polygons().get(Layers.outline)
                for group in wafer.component.insts
            )

    def test_export_writes_one_job_per_layer(self, wafer, tmp_path, subtests):
        wafer.place("ALPHA", [(0.0, 0.0), (STEP[0], 0.0), (0.0, STEP[1])])  # wg
        wafer.place("BETA", (-STEP[0], 0.0))  # metal1

        written = wafer.export(tmp_path / "job.txt")

        with subtests.test("one file per layer, named for it"):
            assert [path.name for path in written] == ["job_WG.txt", "job_METAL1.txt"]

        with subtests.test("each job holds only its own layer's images"):
            wg, metal = (path.read_text() for path in written)
            assert '"ALPHA"' in wg and '"BETA"' not in wg
            assert '"BETA"' in metal and '"ALPHA"' not in metal

        with subtests.test("and one distribution record per exposure of it"):
            assert wg.count("START_SECTION IMAGE_DISTRIBUTION") == 3
            assert metal.count("START_SECTION IMAGE_DISTRIBUTION") == 1

        with subtests.test("both name the reticle barcode, and open with a zero layer"):
            for text in (wg, metal):
                assert f'"{wafer.reticle_id}"' in text
                assert text.count("START_SECTION LAYER_DEFINITION") == 2

    def test_place_chooses_the_layer(self, wafer, tmp_path, subtests):
        """An alignment marker belongs on every layer it has to line up."""
        wafer.place("ALPHA", (0.0, 0.0))  # its own layer, wg
        wafer.place("BETA", (STEP[0], 0.0), layer="wg")  # metal1 patch, exposed on wg
        wafer.place("BETA", (STEP[0], 0.0), layer="metal1")  # ... and on its own

        with subtests.test("the named layer wins over the patch's own"):
            assert [lay.LayerID for lay in wafer.job.LayerList] == ["", "WG", "METAL1"]
            _, wg, metal = wafer.job.LayerList
            assert [i.ImageID for i in wg.ImageList] == ["ALPHA", "BETA"]
            assert [i.ImageID for i in metal.ImageList] == ["BETA_1"]

        with subtests.test("one position on two layers is two exposures, not a collision"):
            assert len(placed(wafer)) == 3

        with subtests.test("each layer's job carries its own copy"):
            written = wafer.export(tmp_path / "marks.txt")
            assert [path.name for path in written] == ["marks_WG.txt", "marks_METAL1.txt"]
            wg_text, metal_text = (path.read_text() for path in written)
            assert '"BETA"' in wg_text and '"BETA_1"' not in wg_text
            assert '"BETA_1"' in metal_text and '"ALPHA"' not in metal_text

    def test_exported_job_and_gds_agree(self, wafer, tmp_path, subtests):
        """The point of the pair: every exposure the job asks for is where the GDS draws it."""
        wafer.job.Cell.set_CellSize([5.0, 5.0])  # a die grid, not one field per cell
        wafer.place("ALPHA", [(0.0, 0.0), (10000.0, 5000.0)])
        wafer.place("BETA", (-10000.0, 5000.0))
        pitch = [1e3 * p for p in wafer.job.Cell.get_CellSize()]

        exposures = []
        for path in wafer.export(tmp_path / "agree.txt"):
            text = path.read_text()
            size = [
                1e3 * float(v) for v in re.search(r"CELL_SIZE\s+([\d.]+)\s+([\d.]+)", text).groups()
            ]
            with subtests.test(
                "the file carries the grid the positions were worked out on", file=path.name
            ):
                assert size == pitch
            for block in text.split("START_SECTION IMAGE_DISTRIBUTION")[1:]:
                cell = [
                    float(v)
                    for v in re.search(r'CELL_SELECTION\s+"(-?\d+)"\s+"(-?\d+)"', block).groups()
                ]
                shift = [
                    1e3 * float(v)
                    for v in re.search(
                        r"IMAGE_CELL_SHIFT\s+(-?[\d.]+)\s+(-?[\d.]+)", block
                    ).groups()
                ]
                exposures.append(tuple(cell[i] * size[i] + shift[i] for i in (0, 1)))

        with subtests.test("one distribution per placement, at the same micron"):
            drawn = [(inst.dcplx_trans.disp.x, inst.dcplx_trans.disp.y) for inst in placed(wafer)]
            assert sorted(exposures) == pytest.approx(sorted(drawn))

    def test_export_carries_this_wafers_diameter(self, reticle, asml, tmp_path):
        """The diameter lives on a Defaults every job shares, so writing has to set it."""
        big = Wafer(reticle, diameter=150e3, name="diameter_big")
        big.place("ALPHA", (0.0, 0.0))
        Wafer(reticle, diameter=100e3, name="diameter_small")  # moves the shared default

        (written,) = big.export(tmp_path / "big.txt")
        assert re.search(r"WFR_DIAMETER\s+([\d.]+)", written.read_text()).group(1) == "150.000000"

    def test_export_keeps_what_the_job_carries(self, wafer, tmp_path, subtests):
        """A file is the job with other layers hidden, so its own furniture has to survive."""
        mark = wafer.job.Alignment.Mark("PM1", "PM", waferXY=(40000.0, 0.0))
        wafer.job.Alignment.add_marks(mark)
        wafer.job.LayerList[0].expose_Marks([mark], -1)
        wafer.place("ALPHA", (0.0, 0.0))
        wafer.place("BETA", (STEP[0], 0.0))

        written = wafer.export(tmp_path / "carry.txt")

        for path in written:
            text = path.read_text()
            defined = set(
                re.findall(r'START_SECTION IMAGE_DEFINITION\s+IMAGE_ID\s+"([^"]+)"', text)
            )
            with subtests.test("every image the file names is defined in it", file=path.name):
                assert not set(re.findall(r'IMAGE_ID\s+"([^"]+)"', text)) - defined

            with subtests.test(
                "the marks and the layer that exposes them come too", file=path.name
            ):
                assert '"PM1"' in text
                assert re.findall(r'LAYER_NO\s+(\d+)\s+LAYER_ID\s+"([^"]*)"', text)[0] == ("0", "0")

    def test_export_covers_a_layer_added_to_the_job(self, wafer, tmp_path):
        """``job`` is the escape hatch, so a layer put there directly still gets a file."""
        wafer.place("ALPHA", (0.0, 0.0))
        hand = wafer.job.Layer(LayerID="EXTRA")
        image = wafer.job.Image("EXTRAIMG", wafer.reticle_id, sizeXY=[2.0, 2.0], shiftXY=[0.0, 0.0])
        hand.expose_Image(image, Energy=wafer.energy, Focus=wafer.focus)
        image.distribute(cellCR=[1, 1], shiftXY=[0.0, 0.0])

        written = wafer.export(tmp_path / "hand.txt")
        assert [path.name for path in written] == ["hand_WG.txt", "hand_EXTRA.txt"]
        assert '"EXTRAIMG"' in written[1].read_text()

    def test_declared_margin_reaches_the_job(self, mask, asml, tmp_path, subtests):
        """What the blades open to is the declared field, margin included, all the way out."""
        plate = Reticle.from_gds(mask)
        wafer = Wafer(plate, edge_clearance=2e3, name="margin_to_job")
        patch = plate["ALPHA"]
        geometry = next(size for name, _, size in PATCHES if name == "ALPHA")
        wafer.place("ALPHA", (0.0, 0.0))

        with subtests.test("the patch declares its geometry plus the margin"):
            assert patch.size == tuple(one + 2 * MARGIN for one in geometry)

        with subtests.test("the image asks the blades for that, in mm"):
            (image,) = wafer.job.ImageList
            assert image.sizeXY == tuple(one / 1e3 for one in patch.size)

        with subtests.test("and the written file carries it at reticle scale"):
            (written,) = wafer.export(tmp_path / "margin.txt")
            asked = re.search(r"IMAGE_SIZE\s+(-?[\d.]+)\s+(-?[\d.]+)", written.read_text()).groups()
            assert [float(v) for v in asked] == pytest.approx(
                [REDUCTION * one / 1e3 for one in patch.size]
            )

    def test_wafer_is_drawn_and_sized(self, reticle, asml, subtests):
        """The wafer is drawn filled, at the diameter asked for, before anything is placed."""
        with subtests.test("drawn at the default diameter"):
            drawn = Wafer(reticle, name="drawn")
            assert placed(drawn) == []
            assert drawn.component.dbbox().width() == pytest.approx(100e3, abs=100)

        with subtests.test("a larger wafer is drawn larger, and the job says so"):
            big = Wafer(reticle, diameter=150e3, name="drawn_big")
            assert big.component.dbbox().width() == pytest.approx(150e3, abs=100)
            assert big.job.get_WaferDiameter() == 150.0

        with subtests.test("what fits the larger wafer does not fit the smaller"):
            far = (45000.0, 0.0)
            big.place("BETA", far)
            with pytest.warns(UserWarning, match="hang off the wafer"):
                Wafer(reticle, name="drawn_small").place("BETA", far)

    def test_edge_clearance(self, reticle, asml, subtests):
        """The clearance is how far off the edge the process keeps, and the job carries it."""
        near = (38000.0, 0.0)  # 38 mm out on a 100 mm wafer: inside the edge, not the default

        with subtests.test("the default keeps 2 cm off the edge"):
            wafer = Wafer(reticle, name="clearance_default")
            assert wafer.edge_clearance == 20e3
            with pytest.warns(UserWarning, match="hang off the wafer"):
                wafer.place("BETA", near)

        with subtests.test("the outline keeps as far off the flat as off the round edge"):
            dbu = wafer.component.kcl.dbu
            whole, inside = sorted(
                (p.bbox().to_dtype(dbu) for p in wafer.component.get_polygons()[Layers.outline]),
                key=lambda box: -box.height(),
            )
            assert whole.top - inside.top == pytest.approx(wafer.edge_clearance, abs=dbu)
            assert inside.bottom - whole.bottom == pytest.approx(wafer.edge_clearance, abs=dbu)

        with subtests.test("an exposure warns past the flat's clearance, not short of it"):
            # A chord of length F sits sqrt(R^2 - F^2/4) below the center.
            half_flat = 1e3 * wafer.job.defaults.WFR_FLAT_LENGTH / 2
            line = wafer.edge_clearance - ((wafer.diameter / 2) ** 2 - half_flat**2) ** 0.5
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                wafer.place("BETA", (0.0, line + wafer.reticle["BETA"].size[1] / 2 + 1.0))
            with pytest.warns(UserWarning, match="hang off the wafer"):
                wafer.place("GAMMA", (0.0, line + wafer.reticle["GAMMA"].size[1] / 2 - 1.0))

        with subtests.test("a smaller clearance lets the same exposure through"):
            close = Wafer(reticle, edge_clearance=2e3, name="clearance_small")
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                close.place("BETA", near)

        with subtests.test("and the job carries it, so the machine keeps the same margin"):
            assert close.job.Cell.get_RoundEdgeClearance() == 2.0
            assert close.job.Cell.get_FlatEdgeClearance() == 2.0

        with subtests.test("one that swallows the wafer is refused"):
            with pytest.raises(ValueError, match="nothing of a"):
                Wafer(reticle, diameter=100e3, edge_clearance=50e3, name="clearance_absurd")

    def test_turned_patch_is_placed_as_it_lies(self, reticle, asml):
        """A patch turned on the plate must be turned in the rearrangement too."""
        upright = next(iter(reticle))
        turned = Patch(
            "TURNED", upright.layer, upright.size[::-1], (0.0, 0.0), cell=upright.cell, angle=90.0
        )
        wafer = Wafer(Reticle("turned", [turned]), name="turned_wafer")
        wafer.place("TURNED", (0.0, 0.0))

        (inst,) = placed(wafer)
        assert inst.dbbox().width() == pytest.approx(turned.size[0])
        assert inst.dbbox().height() == pytest.approx(turned.size[1])

    def test_outlines_only(self, reticle, asml, subtests):
        wafer = Wafer(reticle, name="outlines_only", geometry=False)
        wafer.place("ALPHA", [(0.0, 0.0), (STEP[0], 0.0)])
        (group,) = [inst.cell for inst in wafer.component.insts]

        with subtests.test("one outline cell per patch, referenced per exposure"):
            assert {inst.cell.name for inst in group.insts} == {"outlines_only_ALPHA_outline"}
            assert len(list(group.insts)) == 2

        with subtests.test("the outline is the declared image, and no geometry is stamped"):
            inst = next(iter(group.insts))
            assert (inst.dbbox().width(), inst.dbbox().height()) == pytest.approx(
                wafer.reticle["ALPHA"].size
            )
            assert Layers.wg not in wafer.component.layers

        with subtests.test("every label survives, on its own layer"):
            cell = gf.Component("outlines_only_labeled")
            cell.add_ref(gf.components.rectangle(size=(500, 500), centered=True, layer=Layers.wg))
            cell.add_label("__qr__\nx", position=(10, 20), layer=(1, 1))
            cell.add_label("phc", position=(-30, 40), layer=(1, 2))
            labeled = Patch("LABELED", "wg", (700.0, 700.0), (0.0, 0.0), cell=cell)
            light = Wafer(Reticle("labeled", [labeled]), name="outlines_labeled", geometry=False)
            light.place("LABELED", (STEP[0], 0.0))
            texts = {(t.string, t.x, t.y) for t in light.component.get_labels(layer=(1, 1))}
            texts |= {(t.string, t.x, t.y) for t in light.component.get_labels(layer=(1, 2))}
            assert texts == {("__qr__\nx", STEP[0] + 10, 20), ("phc", STEP[0] - 30, 40)}

    def test_rotation(self, reticle, asml, subtests):
        with subtests.test("a quarter turn keeps references, turned about the center"):
            wafer = Wafer(reticle, name="rotation_90", rotation=90)
            wafer.place("ALPHA", (STEP[0], 0.0))
            (inst,) = placed(wafer)
            assert (inst.dcplx_trans.disp.x, inst.dcplx_trans.disp.y) == pytest.approx(
                (0.0, STEP[0])
            )
            assert [tuple(c) for c in wafer.job.ImageList[0].Cells] == [(1, 0)]

        with subtests.test("any other angle flattens the exposure"):
            wafer = Wafer(reticle, name="rotation_30", rotation=30, geometry=False)
            wafer.place("ALPHA", (0.0, 0.0))
            (group,) = [inst.cell for inst in wafer.component.insts]
            assert not list(group.insts)
            assert gf.Component(base=group.base).get_polygons()[Layers.outline]

    def test_stamp(self, reticle, asml, subtests):
        wafer = Wafer(reticle, name="stamped_wafer")
        sites = wafer.stamp(["ALPHA", "BETA"], offset=500.0)
        alpha, beta = wafer.reticle["ALPHA"], wafer.reticle["BETA"]
        pitch = (
            5000.0 + 9000.0 + 2 * 500.0,
            6750.0 + 7000.0 + 2 * 500.0,
        )  # ALPHA right to BETA left

        with subtests.test("one stamp centered on the wafer, the rest a pitch apart, all inside"):
            assert sites.tolist().count([0.0, 0.0]) == 1
            assert np.allclose(np.round(sites / pitch), sites / pitch)
            assert all(wafer._on_wafer(site, pitch) for site in sites)

        with subtests.test("each stamp holds the patches as they sit on the plate"):
            here = {name: [] for name in ("ALPHA", "BETA")}
            for patch, position, _, _ in wafer._placements:
                here[patch.name].append(position)
            offset = np.subtract(here["ALPHA"], here["BETA"])
            assert len(here["ALPHA"]) == len(here["BETA"]) == len(sites)
            assert np.allclose(offset, np.subtract(alpha.shift, beta.shift))

        with subtests.test("the job steps the stamp, so each patch is one image"):
            assert wafer.job.Cell.get_CellSize() == pytest.approx([p / 1e3 for p in pitch])
            assert len(wafer.job.ImageList) == 2

        with subtests.test("no patch of any stamp hangs off the wafer, whatever the offset"):
            for n, offset in enumerate((-1000.0, 0.0, 2000.0)):
                with warnings.catch_warnings():
                    warnings.filterwarnings("error", message=".*hang off")
                    Wafer(reticle, name=f"stamp_offset_{n}").stamp(["ALPHA", "BETA"], offset)

        with subtests.test("a patch the reticle does not carry is refused"):
            with pytest.raises(ValueError, match="no patch"):
                wafer.stamp(["ALPHA", "DELTA"])

    def test_mark_zones(self, reticle, asml, subtests):
        with subtests.test("a mark centered anywhere in a zone passes set_PreAlignment's rule"):
            wafer = Wafer(reticle, edge_clearance=15e3, name="zones")
            inner = 1e3 * wafer.job.defaults.AlignmentMark_PreAlignLocation_MinRadius
            half = 1640.0 / REDUCTION / 2
            assert len(wafer.mark_zones) >= 3
            for zone in wafer.mark_zones:
                for point in zone.each_point_hull():
                    for dx, dy in [(-half, -half), (half, -half), (-half, half), (half, half)]:
                        x, y = point.x + dx, point.y + dy
                        assert inner < np.hypot(x, y) < wafer.diameter / 2 - wafer.edge_clearance
                        angle = np.degrees(np.arctan2(y, x)) % 90
                        assert angle <= 20 + 1e-6 or angle >= 70 - 1e-6

        with subtests.test("none where the clearance reaches inside the camera's radius"):
            assert Wafer(reticle, name="zones_none").mark_zones == []


class TestIdentifier:
    """layout.core.asml.wafer identifier sanitising"""

    def test_identifier(self, subtests):
        with subtests.test("upper cases without complaint"):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                assert Wafer._identifier("metal1", IMAGE_CHARS) == "METAL1"

        with subtests.test("truncates and warns"):
            with pytest.warns(UserWarning, match="not an ASML identifier"):
                assert Wafer._identifier("2608_harq_marker", IMAGE_CHARS) == "2608_HARQ_MARKE"

        with subtests.test("replaces characters the job rejects"):
            with pytest.warns(UserWarning):
                assert Wafer._identifier("a/b", IMAGE_CHARS) == "A_B"

        with subtests.test("numbers a name already taken"):
            assert Wafer._identifier("ALPHA", IMAGE_CHARS, taken=["ALPHA"]) == "ALPHA_1"
