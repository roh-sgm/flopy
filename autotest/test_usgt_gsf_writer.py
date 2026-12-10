"""MfUsgGsf.from_disu: grid specification file of a DISU model from its cell
polygons, with the elevations of every node.

USG-T does not read a GSF (in the 2.8.1 source "GSF" only appears as
GSFLOW). The format is the one PLPROC reads with read_mf_usg_grid_specs()
(PLPROC manual, April 2023 edition, function read_mf_usg_grid_specs()):
line 1 UNSTRUCTURED [GWF], line 2 NNODE NLAY IZ IC (both 1), line 3
NVERTEX, one "x y z" line per vertex, then one line per node, "inode x y
z lay m ivertex(1..m)", nodes numbered from 1 in increasing order. Each
node gets its own vertices: the top ones at the node TOP, then the bottom
ones at the node BOT, so that UnstructuredGrid.from_gridspec(...,
split_vertices=True) reads back TOP and BOT. Verification level:
input/output only.
"""

from pathlib import Path

import numpy as np
import pytest

from flopy.discretization import UnstructuredGrid
from flopy.mfusg import MfUsg, MfUsgDisU, MfUsgGsf
from flopy.utils.voronoi import get_disu5_gridprops

LX, LY = 1000.0, 500.0


def _clip(poly, mid, d):
    """Part of the convex polygon poly where (x - mid) . d <= 0."""
    out = []
    s = (poly - mid) @ d
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        sa, sb = s[i], s[(i + 1) % len(poly)]
        if sa <= 0.0:
            out.append(a)
        if (sa < 0.0 < sb) or (sb < 0.0 < sa):
            out.append(a + (b - a) * sa / (sa - sb))
    out = np.array(out)
    keep = [0] + [
        i for i in range(1, len(out)) if np.hypot(*(out[i] - out[i - 1])) > 1e-9
    ]
    out = out[keep]
    if np.hypot(*(out[0] - out[-1])) <= 1e-9:
        out = out[:-1]
    return out


def _voronoi_grid(seed=5, nx=6, ny=4):
    """Generator points, verts and iverts of a voronoi grid in [0, LX] x
    [0, LY] (numpy only)."""
    rng = np.random.default_rng(seed)
    dx, dy = LX / nx, LY / ny
    xi, yi = np.meshgrid(dx * (np.arange(nx) + 0.5), dy * (np.arange(ny) + 0.5))
    points = np.column_stack([xi.ravel(), yi.ravel()])
    points += rng.uniform(-0.2, 0.2, points.shape) * [dx, dy]
    box = np.array([[0.0, 0.0], [LX, 0.0], [LX, LY], [0.0, LY]])
    polys = []
    for i, p in enumerate(points):
        poly = box
        for j, q in enumerate(points):
            if j != i:
                poly = _clip(poly, 0.5 * (p + q), q - p)
        polys.append(poly)
    verts = np.vstack(polys)
    iverts, start = [], 0
    for poly in polys:
        iverts.append(list(range(start, start + len(poly))))
        start += len(poly)
    return points, verts, iverts


def _model(ws, points, verts, iverts, nlay):
    x, y = points[:, 0], points[:, 1]
    top = 40.0 + 0.01 * x + 3.0 * np.sin(y / 60.0)
    botm = [25.0 - 0.005 * x + 2.0 * np.cos(x / 90.0), 12.0 + np.sin(y / 50.0), 0.0]
    g = get_disu5_gridprops(verts, iverts, points, top, botm[3 - nlay :])
    m = MfUsg(modelname="g", model_ws=str(ws), structured=False)
    MfUsgDisU(m, **{**g, "ja": g["ja"].copy()}, nper=1, perlen=1.0, nstp=1)
    return m


def _node_elevations(disu):
    top = np.concatenate([np.ravel(disu.top[k].array) for k in range(disu.nlay)])
    bot = np.concatenate([np.ravel(disu.bot[k].array) for k in range(disu.nlay)])
    return top.astype(float), bot.astype(float)


@pytest.mark.parametrize("nlay", [1, 3], ids=["1lay", "3lay"])
@pytest.mark.parametrize("per_node", [False, True], ids=["per_layer", "per_node"])
def test_disu_to_gsf_roundtrip(function_tmpdir, nlay, per_node):
    """Written and read back with from_gridspec(split_vertices=True): the
    same cells per layer, centers, TOP and BOT of every node, and the polygon
    of every cell (its first k vertices). The comparison holds with the
    contour from_gridspec reads today (top and bottom vertices) and with a
    contour of the top vertices only."""
    points, verts, iverts = _voronoi_grid()
    ncpl = len(points)
    m = _model(function_tmpdir, points, verts, iverts, nlay)
    top, bot = _node_elevations(m.disu)
    assert np.ptp(top - bot) > 1.0
    if per_node:
        gsf = MfUsgGsf.from_disu(
            m, m.disu, verts, iverts * nlay, np.tile(points, (nlay, 1))
        )
    else:
        gsf = MfUsgGsf.from_disu(m, m.disu, verts, iverts, points)
    gsf.write_file()
    ug = UnstructuredGrid.from_gridspec(gsf.fn_path, split_vertices=True)

    np.testing.assert_array_equal(ug.ncpl, np.full(nlay, ncpl))
    np.testing.assert_array_equal(ug.xcellcenters, np.tile(points[:, 0], nlay))
    np.testing.assert_array_equal(ug.ycellcenters, np.tile(points[:, 1], nlay))
    np.testing.assert_array_equal(np.ravel(ug.top), top)
    np.testing.assert_array_equal(np.ravel(ug.botm), bot)
    gverts = np.asarray(ug.verts)
    for n in range(nlay * ncpl):
        iv = iverts[n % ncpl]
        np.testing.assert_array_equal(gverts[ug.iverts[n][: len(iv)]], verts[iv])

    text = Path(gsf.fn_path).read_text().splitlines()
    assert text[0] == "UNSTRUCTURED"
    assert text[1].split() == [str(nlay * ncpl), str(nlay), "1", "1"]
    lay = [int(line.split()[4]) for line in text[3 + int(text[2]) :]]
    assert lay == list(np.repeat(np.arange(1, nlay + 1), ncpl))

    loaded = MfUsgGsf.load(
        gsf.fn_path, MfUsg(structured=False, model_ws=str(function_tmpdir)), parse=True
    )
    np.testing.assert_array_equal(loaded.vertices, gsf.vertices)
    assert loaded.node_data == gsf.node_data


# Two cells, generator points (1, 1) and (3, 1) in [0, 4] x [0, 2], two
# layers: node 1 TOP 10 BOT 4, node 2 TOP 12 BOT 5, node 3 TOP 4 BOT 0,
# node 4 TOP 5 BOT 0. Written by hand from the PLPROC specification.
_HAND_GSF = """\
UNSTRUCTURED
4 2 1 1
32
0.0 0.0 10.0
2.0 0.0 10.0
2.0 2.0 10.0
0.0 2.0 10.0
0.0 0.0 4.0
2.0 0.0 4.0
2.0 2.0 4.0
0.0 2.0 4.0
2.0 0.0 12.0
4.0 0.0 12.0
4.0 2.0 12.0
2.0 2.0 12.0
2.0 0.0 5.0
4.0 0.0 5.0
4.0 2.0 5.0
2.0 2.0 5.0
0.0 0.0 4.0
2.0 0.0 4.0
2.0 2.0 4.0
0.0 2.0 4.0
0.0 0.0 0.0
2.0 0.0 0.0
2.0 2.0 0.0
0.0 2.0 0.0
2.0 0.0 5.0
4.0 0.0 5.0
4.0 2.0 5.0
2.0 2.0 5.0
2.0 0.0 0.0
4.0 0.0 0.0
4.0 2.0 0.0
2.0 2.0 0.0
1 1.0 1.0 7.0 1 8 1 2 3 4 5 6 7 8
2 3.0 1.0 8.5 1 8 9 10 11 12 13 14 15 16
3 1.0 1.0 2.0 2 8 17 18 19 20 21 22 23 24
4 3.0 1.0 2.5 2 8 25 26 27 28 29 30 31 32
"""


def test_disu_to_gsf_hand_file(function_tmpdir):
    """FloPy writes the same text as the GSF written by hand, and
    from_gridspec reads both to the same grid."""
    points = np.array([[1.0, 1.0], [3.0, 1.0]])
    verts = np.array([[0, 0], [2, 0], [4, 0], [4, 2], [2, 2], [0, 2]], float)
    iverts = [[0, 1, 4, 5], [1, 2, 3, 4]]
    g = get_disu5_gridprops(verts, iverts, points, [10.0, 12.0], [[4.0, 5.0], 0.0])
    m = MfUsg(modelname="h", model_ws=str(function_tmpdir), structured=False)
    MfUsgDisU(m, **{**g, "ja": g["ja"].copy()}, nper=1, perlen=1.0, nstp=1)
    gsf = MfUsgGsf.from_disu(m, m.disu, verts, iverts, points)
    gsf.write_file()
    assert Path(gsf.fn_path).read_text() == _HAND_GSF

    hand = Path(function_tmpdir) / "hand.gsf"
    hand.write_text(_HAND_GSF)
    a = UnstructuredGrid.from_gridspec(gsf.fn_path, split_vertices=True)
    b = UnstructuredGrid.from_gridspec(hand, split_vertices=True)
    for name in ("ncpl", "xcellcenters", "ycellcenters", "top", "botm", "verts"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert a.iverts == b.iverts
    np.testing.assert_array_equal(np.ravel(b.top), [10.0, 12.0, 4.0, 5.0])
    np.testing.assert_array_equal(np.ravel(b.botm), [4.0, 5.0, 0.0, 0.0])


def test_disu_to_gsf_closing_vertex(function_tmpdir):
    """Polygons closed with their first vertex give the same GSF as the
    open ones: the closing vertex is dropped."""
    points = np.array([[1.0, 1.0], [3.0, 1.0]])
    verts = np.array([[0, 0], [2, 0], [4, 0], [4, 2], [2, 2], [0, 2]], float)
    iverts = [[0, 1, 4, 5, 0], [1, 2, 3, 4, 1]]
    g = get_disu5_gridprops(
        verts, [iv[:-1] for iv in iverts], points, [10.0, 12.0], [[4.0, 5.0], 0.0]
    )
    m = MfUsg(modelname="c", model_ws=str(function_tmpdir), structured=False)
    MfUsgDisU(m, **{**g, "ja": g["ja"].copy()}, nper=1, perlen=1.0, nstp=1)
    gsf = MfUsgGsf.from_disu(m, m.disu, verts, iverts, points)
    gsf.write_file()
    assert Path(gsf.fn_path).read_text() == _HAND_GSF


def _rejects():
    verts = np.array([[0, 0], [2, 0], [4, 0], [4, 2], [2, 2], [0, 2]], float)
    iverts = [[0, 1, 4, 5], [1, 2, 3, 4]]
    points = np.array([[1.0, 1.0], [3.0, 1.0]])
    return [
        ("iverts_length", verts, iverts[:1], points[:1], "iverts"),
        ("vertex_out_of_range", verts, [[0, 1, 4, 9], iverts[1]], points, "range"),
        ("too_few_vertices", verts, [[0, 1], iverts[1]], points, "3"),
        ("xcyc_shape", verts, iverts, points[:1], "xcyc"),
        ("verts_shape", verts[:, :1], iverts, points, "verts"),
        ("not_integer", verts, [[0, 1, 4.5, 5], iverts[1]], points, "integer"),
    ]


@pytest.mark.parametrize("case", _rejects(), ids=[c[0] for c in _rejects()])
def test_disu_to_gsf_rejects(function_tmpdir, case):
    """Wrong input raises ValueError before the package is created: no GSF
    package is added to the model and no file is written."""
    _, verts, iverts, points, match = case
    g = get_disu5_gridprops(
        np.array([[0, 0], [2, 0], [4, 0], [4, 2], [2, 2], [0, 2]], float),
        [[0, 1, 4, 5], [1, 2, 3, 4]],
        np.array([[1.0, 1.0], [3.0, 1.0]]),
        10.0,
        [0.0],
    )
    m = MfUsg(modelname="r", model_ws=str(function_tmpdir), structured=False)
    MfUsgDisU(m, **{**g, "ja": g["ja"].copy()}, nper=1, perlen=1.0, nstp=1)
    with pytest.raises(ValueError, match=match):
        MfUsgGsf.from_disu(m, m.disu, verts, iverts, points)
    assert m.get_package("GSF") is None
    assert not list(Path(function_tmpdir).glob("*.gsf"))


def test_disu_to_gsf_rejects_unequal_layers_per_layer_iverts(function_tmpdir):
    """Polygons given for one layer need the same number of cells in every
    layer."""
    m = MfUsg(modelname="u", model_ws=str(function_tmpdir), structured=False)
    MfUsgDisU(
        m,
        nodes=3,
        nlay=2,
        njag=5,
        nodelay=[2, 1],
        iac=np.array([2, 2, 1]),
        ja=np.array([0, 1, 1, 0, 2]),
        cl12=np.array([0.0, 1.0, 0.0, 1.0, 0.0]),
        fahl=np.array([0.0, 2.0, 0.0, 2.0, 0.0]),
        top=[[10.0, 10.0], [4.0]],
        bot=[[4.0, 4.0], [0.0]],
        area=[[4.0, 4.0], [8.0]],
        nper=1,
        perlen=1.0,
        nstp=1,
    )
    verts = np.array([[0, 0], [2, 0], [4, 0], [4, 2], [2, 2], [0, 2]], float)
    with pytest.raises(ValueError, match="nodelay"):
        MfUsgGsf.from_disu(
            m, m.disu, verts, [[0, 1, 4, 5], [1, 2, 3, 4]], [[1.0, 1.0], [3.0, 1.0]]
        )
    assert m.get_package("GSF") is None
