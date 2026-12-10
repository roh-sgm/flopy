"""UnstructuredGrid.from_gridspec plan outlines with split_vertices, and the
grid of a USG-T model with a DISU package to which a grid with cell vertices
is assigned.

The GSF, DISU and BAS6 files are written by hand. USG-T does not read the GSF
file: the cell elevations, the connectivity, the length units and the
IBOUND array of the model grid come from the DISU and BAS6 input
(gwf2basu1.f, SDIS2GLO8AR and SGWF2DIS8UR).
"""

import gc
import inspect
import warnings
from pathlib import Path

import numpy as np
import pytest

from autotest.usgt_exe import USGT_EXE, requires_usgt
from flopy.discretization import UnstructuredGrid
from flopy.mbase import run_model
from flopy.mfusg import MfUsg, MfUsgDisU, MfUsgGsf, MfUsgLpf, MfUsgOc, MfUsgSms
from flopy.modflow import ModflowBas, ModflowDis
from flopy.utils import HeadUFile

# name: (GSF text, expected iverts, {split_vertices: (top, botm)})
GSF_CASES = {
    # shared-vertex form, flat cell: top ring then bottom ring
    "shared_flat": (
        "UNSTRUCTURED\n1 1 1 1\n8\n"
        "0 0 10\n1 0 10\n1 1 10\n0 1 10\n0 0 0\n1 0 0\n1 1 0\n0 1 0\n"
        "1 0.5 0.5 5 1 8 1 2 3 4 5 6 7 8\n",
        [0, 1, 2, 3],
        {False: (10.0, 0.0), True: (10.0, 0.0)},
    ),
    # own-vertex form with a tilted top and a tilted bottom
    "own_tilted": (
        "UNSTRUCTURED\n1 1 1 1\n8\n"
        "0 0 10\n1 0 12\n1 1 14\n0 1 12\n0 0 0\n1 0 2\n1 1 4\n0 1 2\n"
        "1 0.5 0.5 7 1 8 1 2 3 4 5 6 7 8\n",
        [0, 1, 2, 3],
        {False: (14.0, 0.0), True: (12.0, 2.0)},
    ),
    # the bottom ring starts at another vertex than the top ring
    "rotated_bottom": (
        "UNSTRUCTURED\n1 1 1 1\n8\n"
        "0 0 10\n1 0 10\n1 1 10\n0 1 10\n0 0 0\n1 0 0\n1 1 0\n0 1 0\n"
        "1 0.5 0.5 5 1 8 1 2 3 4 6 7 8 5\n",
        [0, 1, 2, 3],
        {False: (10.0, 0.0), True: (10.0, 0.0)},
    ),
    # a single ring with an odd number of vertices
    "single_ring": (
        "UNSTRUCTURED\n1 1 1 1\n3\n0 0 10\n1 0 10\n0.5 1 10\n1 0.5 0.333 5 1 3 1 2 3\n",
        [0, 1, 2],
        {False: (10.0, 10.0), True: (10.0, 10.0)},
    ),
    # top and bottom rings at different (x, y) positions
    "offset_rings": (
        "UNSTRUCTURED\n1 1 1 1\n8\n"
        "3 0 10\n4 0 10\n4 1 10\n3 1 10\n3.5 0 0\n4.5 0 0\n4.5 1 0\n3.5 1 0\n"
        "1 3.75 0.5 5 1 8 1 2 3 4 5 6 7 8\n",
        [0, 1, 2, 3, 4, 5, 6, 7],
        {False: (10.0, 0.0), True: (10.0, 0.0)},
    ),
    # a ring that repeats its first vertex at the end
    "closed_ring": (
        "UNSTRUCTURED\n1 1 1 1\n4\n0 0 10\n1 0 10\n1 1 10\n0 1 10\n"
        "1 0.5 0.5 10 1 5 1 2 3 4 1\n",
        [0, 1, 2, 3],
        {False: (10.0, 10.0), True: (10.0, 10.0)},
    ),
    # two-token header, tilted triangle listed as top ring then bottom ring
    "gwf_header_tri": (
        "UNSTRUCTURED GWF\n1 1 1 1\n6\n"
        "0 0 10\n1 0 11\n0.5 1 12\n0 0 0\n1 0 1\n0.5 1 2\n"
        "1 0.5 0.333 6 1 6 1 2 3 4 5 6\n",
        [0, 1, 2],
        {False: (12.0, 0.0), True: (11.0, 1.0)},
    ),
}


@pytest.mark.parametrize("split", [False, True], ids=["split_false", "split_true"])
@pytest.mark.parametrize("name", list(GSF_CASES))
def test_gridspec_split_vertices_plan_outline(function_tmpdir, name, split):
    text, iverts, elevations = GSF_CASES[name]
    path = function_tmpdir / f"{name}.gsf"
    path.write_text(text)
    vertices = [line.split() for line in text.splitlines()[3:]]
    grid = UnstructuredGrid.from_gridspec(path, split_vertices=split)

    assert grid.iverts == [iverts]
    assert grid.get_cell_vertices(0) == [
        (float(vertices[i][0]), float(vertices[i][1])) for i in iverts
    ]
    top, botm = elevations[split]
    np.testing.assert_allclose(grid.top, [top])
    np.testing.assert_allclose(grid.botm, [botm])


def test_gridspec_split_vertices_signature():
    parameter = inspect.signature(UnstructuredGrid.from_gridspec).parameters[
        "split_vertices"
    ]
    assert parameter.default is False
    assert parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD


# two quad cells side by side, one surface (hand-written)
TWO_QUADS_GSF = (
    "UNSTRUCTURED\n2 1 1 1\n6\n"
    "0 0 10\n1 0 10\n1 1 10\n0 1 10\n2 0 10\n2 1 10\n"
    "1 0.5 0.5 10 1 4 1 2 3 4\n"
    "2 1.5 0.5 10 1 4 2 5 6 3\n"
)


@pytest.mark.parametrize("vertex_mode", ["shared", "cell"])
def test_mfusggsf_to_grid_plan_outline(function_tmpdir, vertex_mode):
    src = function_tmpdir / "two_quads.gsf"
    src.write_text(TWO_QUADS_GSF)
    grid = UnstructuredGrid.from_gridspec(src)

    m = MfUsg(structured=False, model_ws=str(function_tmpdir))
    ModflowDis(m, nlay=1, nrow=1, ncol=1, nper=1)
    gsf = MfUsgGsf.from_grid(
        m,
        grid,
        top_zverts=[10.0] * 6,
        bot_zverts=[0.0] * 6,
        vertex_mode=vertex_mode,
    )
    gsf.fn_path = str(function_tmpdir / f"{vertex_mode}.gsf")
    gsf.write_file()
    assert all(len(node["vertices"]) == 8 for node in gsf.node_data)

    result = gsf.to_grid()
    for node in range(2):
        assert len(result.iverts[node]) == 4
        assert result.get_cell_vertices(node) == grid.get_cell_vertices(node)
    np.testing.assert_allclose(result.top, 10.0)
    np.testing.assert_allclose(result.botm, 0.0)
    assert result.intersect(0.5, 0.5) == 0
    assert result.intersect(1.5, 0.5) == 1


# 2 x 2 cells of size 1, one layer (hand-written). The GSF elevations (100 and
# -100) differ from the DISU ones (top 10 to 13, bottom 0 to 3).
GRID_GSF = (
    "UNSTRUCTURED\n4 1 1 1\n18\n"
    + "".join(f"{i % 3} {i // 3} 100\n" for i in range(9))
    + "".join(f"{i % 3} {i // 3} -100\n" for i in range(9))
    + "1 0.5 0.5 0 1 8 1 2 5 4 10 11 14 13\n"
    "2 1.5 0.5 0 1 8 2 3 6 5 11 12 15 14\n"
    "3 0.5 1.5 0 1 8 4 5 8 7 13 14 17 16\n"
    "4 1.5 1.5 0 1 8 5 6 9 8 14 15 18 17\n"
)
GRID_IVERTS = [[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]]
DISU = """# hand DISU: 2 x 2 nodes, 1 layer, LENUNI 2
4 1 12 0 1 4 2 0
0
CONSTANT 4
INTERNAL 1 (FREE) -1
10.0 11.0 12.0 13.0
INTERNAL 1 (FREE) -1
0.0 1.0 2.0 3.0
CONSTANT 1.0
INTERNAL 1 (FREE) -1
3 3 3 3
INTERNAL 1 (FREE) -1
1 2 3 2 1 4 3 1 4 4 2 3
CONSTANT 0.5
CONSTANT 1.0
1.0 1 1.0 SS
"""


def bas_text(head4=5.0):
    return (
        "# hand BAS: fixed heads at nodes 1 and 4\nFREE\n"
        "INTERNAL 1 (FREE) -1\n-1 1 1 -1\n-999.0\n"
        f"INTERNAL 1 (FREE) -1\n10.0 10.0 10.0 {head4}\n"
    )


def hand_model(ws, head4=5.0):
    ws = Path(ws)
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "m.disu").write_text(DISU)
    (ws / "m.bas").write_text(bas_text(head4))
    (ws / "m.gsf").write_text(GRID_GSF)
    (ws / "m.nam").write_text("LIST 7 m.lst\nBAS6 1 m.bas\nDISU 11 m.disu\n")
    return ws / "m.nam"


@pytest.mark.parametrize("bas6", [True, False], ids=["with_bas6", "without_bas6"])
def test_usgt_modelgrid_assigned_gsf_grid(function_tmpdir, bas6):
    nam = hand_model(function_tmpdir)
    load_only = ["disu", "bas6"] if bas6 else ["disu"]
    m = MfUsg.load(nam.name, model_ws=str(nam.parent), check=False, load_only=load_only)
    assert (m.get_package("bas6") is not None) == bas6

    grid = UnstructuredGrid.from_gridspec(nam.parent / "m.gsf", split_vertices=True)
    np.testing.assert_allclose(grid.top, 100.0)
    m.modelgrid = grid

    mg = m.modelgrid
    assert isinstance(mg, UnstructuredGrid) and mg.is_valid
    assert mg.iverts == grid.iverts == GRID_IVERTS
    np.testing.assert_allclose(mg.xcellcenters, [0.5, 1.5, 0.5, 1.5])
    np.testing.assert_allclose(mg.top, [10.0, 11.0, 12.0, 13.0])
    np.testing.assert_allclose(mg.botm, [0.0, 1.0, 2.0, 3.0])
    if bas6:
        np.testing.assert_array_equal(np.ravel(mg.idomain), [-1, 1, 1, -1])
    else:
        assert mg.idomain is None
    assert mg.lenuni == 2
    np.testing.assert_array_equal(mg.iac, [3, 3, 3, 3])
    np.testing.assert_array_equal(mg.ja, [0, 1, 2, 1, 0, 3, 2, 0, 3, 3, 1, 2])
    # the assigned grid keeps its own elevations
    np.testing.assert_allclose(grid.top, 100.0)
    np.testing.assert_allclose(grid.botm, -100.0)

    m.disu.top = np.array([20.0, 21.0, 22.0, 23.0])
    m.update_modelgrid()
    mg = m.modelgrid
    assert mg.iverts == GRID_IVERTS
    np.testing.assert_allclose(mg.top, [20.0, 21.0, 22.0, 23.0])


def flow_model(nam, ws_out=None, grid=None):
    """Load the hand model, add LPF, SMS and OC, and write it. With ws_out,
    every file is written by FloPy there; otherwise only the added packages
    are written next to the hand DISU and BAS6 files."""
    m = MfUsg.load(nam.name, model_ws=str(nam.parent), check=False, exe_name=USGT_EXE)
    MfUsgLpf(m, laytyp=0, hk=1.0, ipakcb=0)
    MfUsgSms(
        m, hclose=1e-9, hiclose=1e-11, mxiter=100, iter1=100, nonlinmeth=1, linmeth=1
    )
    MfUsgOc(m, stress_period_data={(0, 0): ["save head"]})
    if grid is not None:
        m.modelgrid = grid
        assert m.modelgrid.is_valid
    if ws_out is None:
        m.write_input(SelPackList=["LPF", "SMS", "OC"])
    else:
        m.model_ws = str(ws_out)
        m.write_input()
    return m


def test_usgt_modelgrid_assign_does_not_change_files(function_tmpdir):
    nam = hand_model(function_tmpdir / "hand")
    grid = UnstructuredGrid.from_gridspec(nam.parent / "m.gsf")
    flow_model(nam, ws_out=function_tmpdir / "plain")
    flow_model(nam, ws_out=function_tmpdir / "grid", grid=grid)

    names = sorted(p.name for p in (function_tmpdir / "plain").iterdir())
    assert {"m.nam", "m.disu", "m.bas", "m.lpf", "m.sms", "m.oc"} <= set(names)
    assert names == sorted(p.name for p in (function_tmpdir / "grid").iterdir())
    for name in names:
        plain = (function_tmpdir / "plain" / name).read_bytes()
        assert (function_tmpdir / "grid" / name).read_bytes() == plain, name


def run_heads(ws):
    success, buff = run_model(
        USGT_EXE, "m.nam", model_ws=str(ws), silent=True, report=True
    )
    assert success and any("normal termination" in b.lower() for b in buff)
    return np.ravel(HeadUFile(str(Path(ws) / "m.hds")).get_data()[0])


@requires_usgt
def test_usgt_exe_modelgrid_assigned_disu_run(function_tmpdir):
    # hand DISU and BAS6 run as written, against the files FloPy writes for
    # the same model after a grid with cell vertices is assigned
    nam = hand_model(function_tmpdir / "hand")
    grid = UnstructuredGrid.from_gridspec(nam.parent / "m.gsf", split_vertices=True)
    flow_model(nam, ws_out=function_tmpdir / "grid", grid=grid)
    flow_model(nam)  # rewrites m.nam of the hand folder, so it goes last
    heads_hand = run_heads(nam.parent)
    np.testing.assert_allclose(heads_hand, [10.0, 7.5, 7.5, 5.0], atol=1e-6)

    heads_grid = run_heads(function_tmpdir / "grid")
    np.testing.assert_allclose(heads_grid, heads_hand, rtol=0, atol=1e-6)

    # sensitivity: another fixed head at node 4 changes the result
    nam6 = hand_model(function_tmpdir / "hand6", head4=6.0)
    flow_model(nam6, ws_out=function_tmpdir / "grid6", grid=grid)
    heads6 = run_heads(function_tmpdir / "grid6")
    np.testing.assert_allclose(heads6, [10.0, 8.0, 8.0, 6.0], atol=1e-6)


def disu_model(ws, grid=None):
    """Model with the 4-node DISU package; grid, if given, is assigned before
    the DISU package is created, so it is not checked against it."""
    m = MfUsg(modelname="m", model_ws=str(ws))
    if grid is not None:
        m.modelgrid = grid
    MfUsgDisU(
        m,
        nodes=4,
        nlay=1,
        njag=12,
        ivsd=0,
        iac=[3, 3, 3, 3],
        ja=np.array([0, 1, 2, 1, 0, 3, 2, 0, 3, 3, 1, 2]),
        cl12=0.5,
        fahl=1.0,
        nodelay=[4],
        top=[10.0, 11.0, 12.0, 13.0],
        bot=[0.0, 1.0, 2.0, 3.0],
        area=1.0,
        lenuni=2,
    )
    ModflowBas(m, ibound=[-1, 1, 1, -1], strt=10.0)
    return m


def write_and_collect(m, match):
    """Write the model, expect a ValueError and return the ResourceWarnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match=match):
            m.write_input()
        gc.collect()
    return [str(w.message) for w in caught if issubclass(w.category, ResourceWarning)]


def test_usgt_write_unmatched_grid_no_name_file(function_tmpdir):
    # 2 grid cells against 4 DISU nodes: the error comes before the name file
    # is opened
    src = function_tmpdir / "two_quads.gsf"
    src.write_text(TWO_QUADS_GSF)
    m = disu_model(function_tmpdir, grid=UnstructuredGrid.from_gridspec(src))
    leaks = write_and_collect(m, "2 cells, which does not match the 4 nodes")
    assert leaks == []
    assert not (function_tmpdir / "m.nam").exists()


def test_usgt_write_name_file_error_closes_file(function_tmpdir, monkeypatch):
    # an error after the name file is opened does not leave it open
    m = disu_model(function_tmpdir)

    def fail():
        raise ValueError("name file entries")

    monkeypatch.setattr(m, "get_name_file_entries", fail)
    leaks = write_and_collect(m, "name file entries")
    assert leaks == []
