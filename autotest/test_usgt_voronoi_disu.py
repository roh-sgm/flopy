"""DISU arrays of flopy.utils.voronoi.get_disu5_gridprops checked against an
independent calculation and against USG-T.

USG-T 2.8.1 contract for an unstructured DISU with IVSD = 0 and IDSYMRD = 0:

- IVC is computed by the code, 1 when the connected node is in a lower layer
  (glo2basu1.f:750-768).
- CL12 is read as one unsymmetric array: the upper triangle is CL1, the
  distance from node n to the shared face, the lower triangle CL2
  (gwf2basu1.f:970).
- FAHL is read as an area (gwf2basu1.f:975). For a horizontal connection
  (IVC = 0) it is divided by the mean thickness of the two nodes,
  0.5 * ((TOP - BOT)n + (TOP - BOT)m), to give the face width
  (gwf2basu1.f:983-991); for a vertical connection it stays the face area.
- LPF (LAYCON 0) horizontal conductance: width / (CL1 + CL2) times the
  CL-weighted harmonic mean of K * thickness (gwf2bcf-lpf-u1.f:912-915,
  :4108). Vertical conductance: FAHL / ((TOP - BOT)n / 2 / Kvn +
  (TOP - BOT)m / 2 / Kvm) (gwf2bcf-lpf-u1.f:4341, :4370, :4377); the vertical
  CL12 is not used there.

The voronoi cells are built here by clipping a rectangle with the
perpendicular bisectors of the generator points (numpy only, no scipy), and
the expected arrays come from that construction, not from FloPy.
"""

from pathlib import Path

import numpy as np
import pytest

from autotest.usgt_exe import USGT_EXE, requires_usgt
from flopy.mfusg import MfUsg, MfUsgBas, MfUsgDisU, MfUsgLpf, MfUsgOc, MfUsgSms
from flopy.modflow import ModflowChd, ModflowDis
from flopy.utils import HeadFile, HeadUFile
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


def _voronoi(points):
    """Counterclockwise voronoi polygon of each point inside [0, LX] x [0, LY]."""
    box = np.array([[0.0, 0.0], [LX, 0.0], [LX, LY], [0.0, LY]])
    polys = []
    for i, p in enumerate(points):
        poly = box
        for j, q in enumerate(points):
            if j != i:
                poly = _clip(poly, 0.5 * (p + q), q - p)
        polys.append(poly)
    return polys


def _points(seed=5, nx=6, ny=4):
    """Points on x = 0 and x = LX (one per row), and a jittered lattice."""
    rng = np.random.default_rng(seed)
    dy = LY / ny
    yrow = dy * (np.arange(ny) + 0.5)
    left = np.column_stack([np.zeros(ny), yrow])
    right = np.column_stack([np.full(ny, LX), yrow])
    dx = LX / nx
    xi, yi = np.meshgrid(dx * (np.arange(nx) + 0.5), yrow)
    inner = np.column_stack([xi.ravel(), yi.ravel()])
    inner += rng.uniform(-0.2, 0.2, inner.shape) * [dx, dy]
    return np.vstack([left, right, inner]), np.arange(ny), ny + np.arange(ny)


def _grid(points):
    """verts, iverts (one vertex list per cell, vertices not shared) and the
    polygons."""
    polys = _voronoi(points)
    verts = np.vstack(polys)
    iverts, start = [], 0
    for poly in polys:
        iverts.append(list(range(start, start + len(poly))))
        start += len(poly)
    return verts, iverts, polys


def _faces(points, polys):
    """{(i, j): face width} for cells i < j that share an edge: the edges of
    cell i that lie on the bisector of i and j."""
    faces = {}
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            d = points[j] - points[i]
            mid = 0.5 * (points[i] + points[j])
            poly = polys[i]
            on = np.abs((poly - mid) @ d) <= 1e-9 * np.hypot(*d) * LX
            width = sum(
                np.hypot(*(poly[(k + 1) % len(poly)] - poly[k]))
                for k in range(len(poly))
                if on[k] and on[(k + 1) % len(poly)]
            )
            if width > 1e-6 * LX:
                faces[(i, j)] = width
    return faces


def _area(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


def _elevations(points, nlay):
    """Top and layer bottoms that change from cell to cell."""
    x, y = points[:, 0], points[:, 1]
    top = 40.0 + 0.01 * x + 3.0 * np.sin(y / 60.0)
    if nlay == 1:
        return top, [np.zeros(len(points))]
    bot1 = 25.0 - 0.005 * x + 2.0 * np.cos(x / 90.0)
    bot2 = 12.0 + 1.5 * np.sin(x / 70.0 + y / 50.0)
    return top, [bot1, bot2, np.zeros(len(points))]


def _expected(points, polys, top, botm):
    """{(n, m): (ivc, distance from n to the face, fahl)} and the node areas,
    from the construction and the USG-T contract in the module docstring."""
    ncpl, nlay = len(points), len(botm)
    tops = np.vstack([top, *botm[:-1]])
    thk = tops - np.array(botm)
    area = np.array([_area(p) for p in polys])
    conn = {}
    for (i, j), w in _faces(points, polys).items():
        half = 0.5 * np.hypot(*(points[j] - points[i]))
        for k in range(nlay):
            n, m = k * ncpl + i, k * ncpl + j
            fa = w * 0.5 * (thk[k, i] + thk[k, j])
            conn[(n, m)] = (0, half, fa)
            conn[(m, n)] = (0, half, fa)
    for i in range(ncpl):
        for k in range(nlay - 1):
            n, m = k * ncpl + i, (k + 1) * ncpl + i
            conn[(n, m)] = (1, 0.5 * thk[k, i], area[i])
            conn[(m, n)] = (1, 0.5 * thk[k + 1, i], area[i])
    return conn, np.tile(area, nlay), thk


def _rows(g):
    """{(n, m): (ivc, cl12, fahl)} from the JA rows of g."""
    out = {}
    pos = 0
    for n, nc in enumerate(g["iac"]):
        assert g["ja"][pos] == n
        row = g["ja"][pos + 1 : pos + nc]
        assert list(row) == sorted(row)
        for p in range(pos + 1, pos + nc):
            out[(n, int(g["ja"][p]))] = (
                int(g["ivc"][p]),
                float(g["cl12"][p]),
                float(g["fahl"][p]),
            )
        pos += nc
    assert pos == g["njag"] == len(g["ja"])
    return out


@pytest.mark.parametrize("nlay", [1, 3], ids=["1lay", "3lay"])
def test_disu5_matches_independent(nlay):
    """IAC, JA, IVC, CL12, FAHL and AREA of every node and connection equal
    the independent calculation, including the cells on the boundary (their
    generator points lie on x = 0 and x = LX) and neighbours of different
    thickness."""
    points, left, right = _points()
    verts, iverts, polys = _grid(points)
    top, botm = _elevations(points, nlay)
    g = get_disu5_gridprops(verts, iverts, points, top, botm)
    conn, area, thk = _expected(points, polys, top, botm)
    ncpl = len(points)

    assert g["nodes"] == nlay * ncpl and g["nlay"] == nlay
    assert g["ivsd"] == 0 and g["idsymrd"] == 0
    np.testing.assert_array_equal(g["nodelay"], np.full(nlay, ncpl))
    got = _rows(g)
    assert set(got) == set(conn)
    for key, (ivc, cl, fa) in conn.items():
        assert got[key][0] == ivc, key
        assert got[key][1] == pytest.approx(cl, rel=1e-9), key
        assert got[key][2] == pytest.approx(fa, rel=1e-9), key
    for n in range(g["nodes"]):
        assert g["iac"][n] == 1 + sum(1 for (a, _) in conn if a == n)
    np.testing.assert_allclose(g["area"], area, rtol=1e-9)
    np.testing.assert_allclose(g["top"] - g["bot"], thk.ravel(), rtol=1e-12)
    # the grid has what the test claims: boundary cells, unequal neighbours
    widths = list(_faces(points, polys).values())
    assert len(widths) > 2 * ncpl and min(widths) > 1.0
    for c in (*left, *right):
        assert np.min(np.abs(polys[c][:, 0] - points[c, 0])) == 0.0
    if nlay == 3:
        n, m = next(k for k, v in conn.items() if v[0] == 0)
        assert abs(thk.ravel()[n] - thk.ravel()[m]) > 0.1


# Three cells in a row (generator points x = 1, 3, 7 in [0, 10] x [0, 2]):
# faces on x = 2 and x = 5, both 2 wide. Two layers; tops 10, 12, 14, layer 1
# bottoms 4, 5, 6, layer 2 bottom 0. Written by hand from the contract.
_HAND_DISU = """\
# DISU written by hand
6 2 20 0 1 4 2 0
0 0
INTERNAL 1 (FREE) -1
3 3
INTERNAL 1.0 (FREE) -1
10.0 12.0 14.0
INTERNAL 1.0 (FREE) -1
4.0 5.0 6.0
INTERNAL 1.0 (FREE) -1
4.0 5.0 6.0
INTERNAL 1.0 (FREE) -1
0.0 0.0 0.0
INTERNAL 1.0 (FREE) -1
4.0 6.0 10.0
INTERNAL 1.0 (FREE) -1
4.0 6.0 10.0
INTERNAL 1 (FREE) -1
3 4 3 3 4 3
INTERNAL 1 (FREE) -1
1 2 4
2 1 3 5
3 2 6
4 1 5
5 2 4 6
6 3 5
INTERNAL 1.0 (FREE) -1
0.0 1.0 3.0
0.0 1.0 2.0 3.5
0.0 2.0 4.0
0.0 2.0 1.0
0.0 2.5 1.0 2.0
0.0 3.0 2.0
INTERNAL 1.0 (FREE) -1
0.0 13.0 4.0
0.0 13.0 15.0 6.0
0.0 15.0 10.0
0.0 4.0 9.0
0.0 6.0 9.0 11.0
0.0 10.0 11.0
1.0 1 1.0 SS
"""


def test_disu5_written_file_matches_hand(function_tmpdir):
    """The DISU FloPy writes from get_disu5_gridprops loads to the same arrays
    as the file written by hand."""
    points = np.array([[1.0, 1.0], [3.0, 1.0], [7.0, 1.0]])
    verts = np.array(
        [[0, 0], [2, 0], [5, 0], [10, 0], [10, 2], [5, 2], [2, 2], [0, 2]], float
    )
    iverts = [[0, 1, 6, 7], [1, 2, 5, 6], [2, 3, 4, 5]]
    g = get_disu5_gridprops(verts, iverts, points, [10.0, 12.0, 14.0], [[4, 5, 6], 0])
    m = MfUsg(modelname="f", model_ws=str(function_tmpdir), structured=False)
    MfUsgDisU(m, **{**g, "ja": g["ja"].copy()}, nper=1, perlen=1.0, nstp=1)
    m.disu.write_file()
    hand = Path(function_tmpdir) / "hand.disu"
    hand.write_text(_HAND_DISU)

    loaded = []
    for path in (Path(m.disu.fn_path), hand):
        mm = MfUsg(modelname="l", model_ws=str(function_tmpdir), structured=False)
        loaded.append(MfUsgDisU.load(str(path), mm, check=False))
    a, b = loaded
    assert (a.nodes, a.nlay, a.njag, a.ivsd, a.idsymrd) == (6, 2, 20, 0, 0)
    for name in ("nodelay", "iac", "ja", "cl12", "fahl"):
        np.testing.assert_allclose(
            getattr(a, name).array, getattr(b, name).array, rtol=1e-6, err_msg=name
        )
    for name in ("top", "bot", "area"):
        for k in range(2):
            np.testing.assert_allclose(
                getattr(a, name)[k].array, getattr(b, name)[k].array, rtol=1e-6
            )


def _run_disu(ws, g, chd, hk, vka, strt=0.5):
    """Steady confined LPF model on the DISU arrays g: heads per node."""
    m = MfUsg(modelname="v", model_ws=str(ws), exe_name=USGT_EXE, structured=False)
    MfUsgDisU(m, **{**g, "ja": g["ja"].copy()}, nper=1, perlen=1.0, nstp=1)
    MfUsgBas(m, ibound=1, strt=strt, structured=False)
    MfUsgLpf(m, laytyp=0, hk=hk, vka=vka)
    MfUsgSms(m, hclose=1e-9, hiclose=1e-10, mxiter=50, iter1=1000, linmeth=1)
    MfUsgOc(m, stress_period_data={(0, 0): ["save head"]})
    ModflowChd(m, stress_period_data={0: [[n, h, h] for n, h in chd]})
    m.write_input()
    success, buff = m.run_model(silent=True, report=True)
    assert success and any("normal termination" in b.lower() for b in buff)
    assert "FAILED TO CONVERGE" not in (Path(ws) / "v.list").read_text().upper()
    return np.concatenate(HeadUFile(str(Path(ws) / "v.hds")).get_data())


def _chd_lr(left, right, ncpl, nlay):
    """Head 1 on the cells of x = 0 and 0 on those of x = LX, all layers."""
    return [(k * ncpl + c, 1.0) for k in range(nlay) for c in left] + [
        (k * ncpl + c, 0.0) for k in range(nlay) for c in right
    ]


@requires_usgt
@pytest.mark.parametrize("nlay", [1, 3], ids=["1lay", "3lay"])
def test_usgt_exe_voronoi_disu_linear(function_tmpdir, nlay):
    """Heads 1 and 0 on the cells centred on x = 0 and x = LX, no-flow sides,
    layers of uniform thickness: the head is linear in x within 1e-5 (the
    sum of width times unit normal over the faces of a cell is zero, so the
    voronoi two-point flux is exact for a linear head)."""
    points, left, right = _points()
    verts, iverts, _ = _grid(points)
    ncpl = len(points)
    botm = [np.zeros(ncpl)] if nlay == 1 else [30.0, 15.0, 0.0]
    g = get_disu5_gridprops(verts, iverts, points, 40.0, botm)
    hk = [np.full(ncpl, k) for k in (5.0, 1.0, 3.0)[:nlay]]
    vka = [np.full(ncpl, k) for k in (0.5, 0.1, 0.3)[:nlay]]
    heads = _run_disu(function_tmpdir, g, _chd_lr(left, right, ncpl, nlay), hk, vka)
    exact = np.tile(1.0 - points[:, 0] / LX, nlay)
    assert np.max(np.abs(heads - exact)) <= 1e-5


@requires_usgt
def test_usgt_exe_voronoi_disu_rect_equivalent(function_tmpdir):
    """A regular lattice of points gives rectangular voronoi cells: the DISU
    of get_disu5_gridprops and a structured DIS model of the same grid (cell
    tops that change from cell to cell) give the same heads within 1e-5."""
    nx, ny = 8, 5
    dx, dy = LX / nx, LY / ny
    xc, yc = np.meshgrid(dx * (np.arange(nx) + 0.5), LY - dy * (np.arange(ny) + 0.5))
    points = np.column_stack([xc.ravel(), yc.ravel()])
    verts, iverts, _ = _grid(points)
    top = 30.0 + 0.01 * points[:, 0] + 4.0 * np.sin(points[:, 1] / 90.0)
    g = get_disu5_gridprops(verts, iverts, points, top, [0.0])
    hk = 2.0 + points[:, 0] / LX
    left = [r * nx for r in range(ny)]
    right = [r * nx + nx - 1 for r in range(ny)]
    chd = [(c, 1.0) for c in left] + [(c, 0.0) for c in right]
    hu = _run_disu(function_tmpdir / "disu", g, chd, [hk], [hk])

    ws = function_tmpdir / "dis"
    m = MfUsg(modelname="s", model_ws=str(ws), exe_name=USGT_EXE)
    ModflowDis(
        m,
        nlay=1,
        nrow=ny,
        ncol=nx,
        delr=dx,
        delc=dy,
        top=top.reshape(ny, nx),
        botm=0.0,
        nper=1,
        perlen=1.0,
        nstp=1,
    )
    MfUsgBas(m, ibound=1, strt=0.5)
    MfUsgLpf(m, laytyp=0, hk=hk.reshape(ny, nx), vka=hk.reshape(ny, nx))
    MfUsgSms(m, hclose=1e-9, hiclose=1e-10, mxiter=50, iter1=1000, linmeth=1)
    MfUsgOc(m, stress_period_data={(0, 0): ["save head"]})
    ModflowChd(
        m,
        stress_period_data={
            0: [[0, c // nx, c % nx, h, h] for c, h in chd],
        },
    )
    m.write_input()
    success, buff = m.run_model(silent=True, report=True)
    assert success and any("normal termination" in b.lower() for b in buff)
    hs = HeadFile(str(ws / "s.hds")).get_data().ravel()
    assert np.ptp(hu) > 0.9
    assert np.max(np.abs(hu - hs)) <= 1e-5


def _reference(points, polys, top, botm, hk, vka, chd):
    """Independent numpy solution of the LPF equations in the module
    docstring (LAYCON 0, LAYAVG 0) on the construction's geometry."""
    ncpl, nlay = len(points), len(botm)
    tops = np.vstack([top, *botm[:-1]])
    thk = tops - np.array(botm)
    nodes = nlay * ncpl
    cond = np.zeros((nodes, nodes))
    for (i, j), w in _faces(points, polys).items():
        half = 0.5 * np.hypot(*(points[j] - points[i]))
        for k in range(nlay):
            t1, t2 = hk[k] * thk[k, i], hk[k] * thk[k, j]
            n, m = k * ncpl + i, k * ncpl + j
            cond[n, m] = cond[m, n] = w * t1 * t2 / (t1 * half + t2 * half)
    for i in range(ncpl):
        a = _area(polys[i])
        for k in range(nlay - 1):
            c = a / (0.5 * thk[k, i] / vka[k] + 0.5 * thk[k + 1, i] / vka[k + 1])
            n, m = k * ncpl + i, (k + 1) * ncpl + i
            cond[n, m] = cond[m, n] = c
    mat = np.diag(cond.sum(axis=1)) - cond
    rhs = np.zeros(nodes)
    for n, h in chd:
        mat[n, :] = 0.0
        mat[n, n] = 1.0
        rhs[n] = h
    return np.linalg.solve(mat, rhs)


def _thickness_case():
    points, left, right = _points(seed=1)
    verts, iverts, polys = _grid(points)
    top, botm = _elevations(points, 3)
    ncpl = len(points)
    # head 1 on the left cells of layer 1 and 0 on the right cells of layer 3
    chd = [(c, 1.0) for c in left] + [(2 * ncpl + c, 0.0) for c in right]
    return points, polys, verts, iverts, top, botm, chd


@requires_usgt
def test_usgt_exe_voronoi_disu_thickness_reference(function_tmpdir):
    """Three layers whose thickness changes between neighbours, horizontal
    and vertical flow: USG-T heads equal the independent reference within
    1e-5."""
    points, polys, verts, iverts, top, botm, chd = _thickness_case()
    ncpl = len(points)
    hk, vka = (4.0, 0.5, 2.0), (0.04, 0.01, 0.2)
    g = get_disu5_gridprops(verts, iverts, points, top, botm)
    heads = _run_disu(
        function_tmpdir,
        g,
        chd,
        [np.full(ncpl, k) for k in hk],
        [np.full(ncpl, k) for k in vka],
    )
    ref = _reference(points, polys, top, botm, hk, vka, chd)
    assert np.ptp(ref) > 0.9
    assert np.max(np.abs(heads - ref)) <= 1e-5


@requires_usgt
def test_usgt_exe_voronoi_disu_fahl_sensitivity(function_tmpdir):
    """The same model with the horizontal FAHL given as the face width (the
    MODFLOW 6 HWVA convention) gives heads that differ from the reference by
    more than 1e-3: the engine reads an area."""
    points, polys, verts, iverts, top, botm, chd = _thickness_case()
    ncpl = len(points)
    hk, vka = (4.0, 0.5, 2.0), (0.04, 0.01, 0.2)
    g = get_disu5_gridprops(verts, iverts, points, top, botm)
    rows = np.repeat(np.arange(g["nodes"]), g["iac"])
    thk = g["top"] - g["bot"]
    mean = 0.5 * (thk[rows] + thk[g["ja"]])
    g["fahl"] = np.where(g["ivc"] == 0, g["fahl"] / mean, g["fahl"])
    heads = _run_disu(
        function_tmpdir,
        g,
        chd,
        [np.full(ncpl, k) for k in hk],
        [np.full(ncpl, k) for k in vka],
    )
    ref = _reference(points, polys, top, botm, hk, vka, chd)
    assert np.max(np.abs(heads - ref)) > 1e-3
