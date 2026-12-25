"""Well names of the CLN nodes and the well table of MfUsgCln.

USG-T 2.8.1 reads the CLN node record into a 400 character LINE (URDCOM,
cln2basu1.f :13, :335; utl7u1.f :335) and reads from it only the fields up
to ICCWADI: (4I10,3F10.3,2I10) or 9 words with ISHAPE, (3I10,3F10.3,2I10)
or 8 words without (cln2basu1.f :336-375). The six coordinates and any text
after them are not read: Groundwater Vistas writes the well name there.
Only a "#" in column 1 makes a comment line (utl7u1.f :338).

Hand-written files follow these formats. Engine tests (requires_usgt) use a
one-layer DISU line and check that the names do not change the heads, and
that the heads depend on the data.
"""

import doctest
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from autotest.usgt_exe import USGT_EXE, requires_usgt
from flopy.mfusg import (
    MfUsg,
    MfUsgBas,
    MfUsgCln,
    MfUsgDisU,
    MfUsgLpf,
    MfUsgOc,
    MfUsgSms,
)
from flopy.modflow import ModflowChd, ModflowDis

NGW = 7  # groundwater nodes of the DISU line
UNITS = [71, 0, 72, 0, 0, 0, 0, 0]  # CLN heads saved on unit 72
NAMES = ["Noria3", "Cerro 7", "Cerro 7", "12", "2  norte"]
HASH_NAMES = ["Noria3", "#2 pozo", "#2 pozo", "a#b", "2  norte #"]
COORDS = (100.5, 200.25, 10.0, 100.5, 200.25, 0.0)
GWC5 = [[c, c + 1, 0, 0.0, 10.0, 1.0, 0] for c in range(1, 6)]
GEN_TABLE = [[0.0, 0.0, 0.0, 0.0], [0.2, 0.08, 0.6, 0.4], [0.4, 0.16, 1.2, 0.4]]
FORMS = [(s, f) for s in (False, True) for f in (True, False)]
FORM_IDS = ["noshape-free", "noshape-fixed", "ishape-free", "ishape-fixed"]
# shape "rect": node records with ISHAPE through RECTANGULAR (free format
# only: FloPy does not write RECTANGULAR in fixed format)
ENGINE_FORMS = [*FORMS, ("rect", True)]
ENGINE_FORM_IDS = [*FORM_IDS, "ishape-rect-free"]
RECT = [[1, 0.5, 0.5, 1000.0]]


def _model(ws, free=True, exe=None):
    """NGW-node DISU line (one layer), CHD at both ends."""
    ml = MfUsg(
        modelname="m", model_ws=str(ws), structured=False, exe_name=exe or "mfusgt"
    )
    ja = []
    for i in range(NGW):
        ja += [i] + [j for j in (i - 1, i + 1) if 0 <= j < NGW]
    MfUsgDisU(
        ml,
        nodes=NGW,
        nlay=1,
        njag=len(ja),
        iac=np.array([2] + [3] * (NGW - 2) + [2]),
        ja=np.array(ja),
        ivsd=0,
        cl12=5.0,
        fahl=100.0,
        top=10.0,
        bot=0.0,
        area=100.0,
        nper=1,
        perlen=10.0,
        nstp=1,
        steady=True,
    )
    MfUsgBas(ml, ibound=1, strt=5.0, ifrefm=free)
    MfUsgLpf(ml, laytyp=0, hk=1.0, ss=1.0e-3)
    MfUsgSms(ml, linmeth=1)
    ModflowChd(ml, stress_period_data={0: [[0, 10.0, 10.0], [NGW - 1, 0.0, 0.0]]})
    MfUsgOc(ml, stress_period_data={(0, 0): ["save head"]})
    return ml


def _node_rows(shape):
    if shape:
        return [[i, 1, 1, 0, 10.0, 0.5, 1.57, 0, 0] for i in range(1, 6)]
    return [[i, 1, 0, 10.0, 0.5, 1.57, 0, 0] for i in range(1, 6)]


def _cln(ml, shape=False, gwc=GWC5, **kw):
    """Five CLN nodes in one segment, node n connected to cell n + 1."""
    shape_kw = {}
    if shape == "rect":
        shape_kw = {"nrectyp": 1, "cln_rect": RECT}
    elif shape:  # GENERAL_SEC gives the node records with ISHAPE
        shape_kw = {"ngenshptyp": 1, "ngentabrows": 3}
        shape_kw["cln_gen"] = [(1, 500.0, GEN_TABLE)]
    return MfUsgCln(
        ml,
        ncln=1,
        iclnnds=-1,
        nndcln=5,
        node_prop=_node_rows(shape),
        nclngwc=len(gwc),
        cln_gwc=gwc,
        cln_circ=[[1, 0.5, 1000.0]],
        strt=5.0,
        unitnumber=list(UNITS),
        **shape_kw,
        **kw,
    )


def _i10(*values):
    return "".join(f"{v:10d}" for v in values)


def _f10(*values):
    return "".join(f"{v:10.3f}" for v in values)


def _hand_node(row, free, coords, name):
    """A node record as USG-T reads it, then the coordinates and the name."""
    nint = len(row) - 5
    ints, reals, tail = row[:nint], row[nint : nint + 3], row[nint + 3 :]
    if free:
        text = " ".join(str(v) for v in [*ints, *reals, *tail])
        if coords:
            text += " " + " ".join(str(c) for c in COORDS)
    else:
        text = _i10(*ints) + _f10(*reals) + _i10(*tail)
        if coords:
            text += _f10(*COORDS)
    if name is not None:
        text += "    " + name
    return text + "\n"


def _hand(shape, free, coords=True, names=NAMES, gwc=GWC5):
    """CLN file written by hand: five nodes in one segment."""
    item1 = [1, -1, 0, 72, 0, 0, len(gwc), 1]
    text = "# CLN written by hand\n"
    text += " ".join(map(str, item1)) if free else _i10(*item1)
    if shape == "rect":
        text += " RECTANGULAR 1"
    elif shape:
        text += " GENERAL_SEC 1 3"
    text += "\nCONSTANT 5\n"
    for row, name in zip(_node_rows(shape), names):
        text += _hand_node(row, free, coords, name)
    for c, g, con, sk, fl, an, wadi in gwc:
        if free:
            text += f"{c} {g} {con} {sk} {fl} {an} {wadi}\n"
        else:
            text += _i10(c, g, con) + _f10(sk, fl, an) + _i10(wadi) + "\n"
    text += ("1 0.5 1000.0" if free else _i10(1) + _f10(0.5, 1000.0)) + "\n"
    if shape == "rect":
        text += " ".join(map(str, RECT[0])) + "\n"
    elif shape:
        text += ("1 500.0" if free else _i10(1) + _f10(500.0)) + "\n"
        for row in GEN_TABLE:
            text += (" ".join(map(str, row)) if free else _f10(*row)) + "\n"
    return text + "CONSTANT 1\nCONSTANT 5.0\n"


def _load(text, ws, free=True):
    ws = Path(ws)
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "h.cln").write_text(text, encoding="utf-8")
    return MfUsgCln.load(str(ws / "h.cln"), _model(ws / "load", free=free))


def _coords(cln):
    names = ["x1", "y1", "z1", "x2", "y2", "z2"]
    return [[float(v) for v in row] for row in cln.node_prop[names]]


def _node_lines(path, shape):
    """The five node records of a CLN file written for _cln."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    i = next(k for k, ln in enumerate(lines) if "#nndcln" in ln or "CONSTANT" in ln)
    return lines[i + 1 : i + 6]


def _written(row, shape, free, name):
    """The record FloPy writes: %10d integers, %16.9G reals separated by a
    blank (free) or %10.2e reals (fixed), the six coordinates, four blanks
    and the name."""
    fmt_f = "%16.9G" if free else "%10.2e"
    nint = 4 if shape else 3
    kinds = "I" * nint + "FFF" + "II" + "F" * 6
    values = list(row) + [0.0] * (len(kinds) - len(row))
    out = (" " if free else "").join(
        "%10d" % int(v) if kind == "I" else fmt_f % np.float32(v)
        for kind, v in zip(kinds, values)
    )
    return out + ("    " + name if name is not None else "")


# T1 ---------------------------------------------------------------------
@pytest.mark.parametrize("coords", [True, False], ids=["coords", "nocoords"])
@pytest.mark.parametrize("shape,free", FORMS, ids=FORM_IDS)
def test_cln_wellnames_hand_file_loads(function_tmpdir, shape, free, coords):
    """Names with blanks, repeated, a number, starting or ending with a
    number, two inner blanks, with and without the six coordinates. Without
    the coordinates, "12" and "2  norte" are the declared limit: the number
    is read as X1."""
    cln = _load(_hand(shape, free, coords), function_tmpdir, free=free)
    if coords:
        assert cln.well_names == NAMES
        expected = [list(COORDS)] * 5
    else:
        assert cln.well_names == ["Noria3", "Cerro 7", "Cerro 7", None, "norte"]
        expected = [[0.0] * 6] * 3 + [[x1] + [0.0] * 5 for x1 in (12.0, 2.0)]
    np.testing.assert_allclose(_coords(cln), expected, rtol=1e-6)
    np.testing.assert_allclose(cln.node_prop["felev"], 0.5)
    np.testing.assert_allclose(cln.node_prop["fangle"], 1.57, rtol=1e-6)


@pytest.mark.parametrize("shape,free", FORMS, ids=FORM_IDS)
def test_cln_wellnames_with_hash_load(function_tmpdir, shape, free):
    """A "#" in a name is text of the name: only a "#" in column 1 makes a
    comment line (utl7u1.f :338)."""
    cln = _load(_hand(shape, free, names=HASH_NAMES), function_tmpdir, free=free)
    assert cln.well_names == HASH_NAMES


def test_cln_wellnames_partly_named_and_blank(function_tmpdir):
    """Nodes without text after the numbers have no name."""
    names = [None, "P 1", None, None, "P 1"]
    cln = _load(_hand(False, True, names=names), function_tmpdir)
    assert cln.well_names == names
    cln = _load(_hand(False, True, names=[None] * 5), function_tmpdir / "none")
    assert cln.well_names == [None] * 5


# T2 ---------------------------------------------------------------------
@pytest.mark.parametrize("shape,free", FORMS, ids=FORM_IDS)
def test_cln_wellnames_hand_file_rewritten(function_tmpdir, shape, free):
    """Load, write and load again: the names follow the six coordinates.
    Fixed format reals are written with three significant digits (%10.2e)."""
    cln = _load(_hand(shape, free), function_tmpdir, free=free)
    out = function_tmpdir / "out.cln"
    cln.write_file(f=str(out))
    expected = [
        _written(row, shape, free, name)
        for row, name in zip(cln.node_prop.tolist(), NAMES)
    ]
    assert _node_lines(out, shape) == expected
    again = MfUsgCln.load(str(out), _model(function_tmpdir / "again", free=free))
    assert again.well_names == NAMES
    for field in cln.node_prop.dtype.names:
        rtol = 0 if free or field[0] == "i" else 5e-3
        np.testing.assert_allclose(again.node_prop[field], cln.node_prop[field], rtol)


# T3 ---------------------------------------------------------------------
@pytest.mark.parametrize("shape,free", FORMS, ids=FORM_IDS)
def test_cln_wellnames_built_and_written(function_tmpdir, shape, free):
    """Names given to the constructor are written after the coordinates;
    blanks at the ends are not kept and an empty name is no name."""
    ml = _model(function_tmpdir, free=free)
    names = [" Noria3 ", "Cerro 7", "Cerro 7", "", None]
    cln = _cln(ml, shape=shape, well_names=names)
    assert cln.well_names == ["Noria3", "Cerro 7", "Cerro 7", None, None]
    out = function_tmpdir / "built.cln"
    cln.write_file(f=str(out))
    rows = _node_rows(shape)
    assert _node_lines(out, shape) == [
        _written(row, shape, free, name) for row, name in zip(rows, cln.well_names)
    ]


# T4 ---------------------------------------------------------------------
# Written by the base FloPy (002c5fa9) for _cln without names: the first
# node record, and the sha256 of the file after its heading line (which
# holds the FloPy version)
BASE_FREE = (
    "         1          1          0               10              0.5"
    "       1.57000005          0          0                0                0"
    "                0                0                0                0"
)
BASE_FIXED = (
    "         1         1         0  1.00e+01  5.00e-01  1.57e+00         0"
    "         0  0.00e+00  0.00e+00  0.00e+00  0.00e+00  0.00e+00  0.00e+00"
)
BASE_SHA256 = {
    "noshape-free": "47c7b33da24f8abe460f1f2fc6e8985e0b0f7435e64c863f5d940127f2ce8c3b",
    "noshape-fixed": "621b3ab951a0981e32986b7a41f5bd48fa50310a7b7452a50867b448e5b2617f",
    "ishape-free": "e6915911ab30326b6a3fe10ba12c3dd0628d7500f74500c7043aa77c8db76284",
    "ishape-fixed": "17c52bc0a4fe04f06e0bc4cfd39d16b255b628f8ce9a3651193502fb9c899553",
}


@pytest.mark.parametrize("names", [None, [None] * 5, ["", " ", None, "", ""]])
@pytest.mark.parametrize("shape,free", FORMS, ids=FORM_IDS)
def test_cln_wellnames_none_same_file(function_tmpdir, shape, free, names):
    """Without names the file is the one written without the argument."""
    ref = function_tmpdir / "ref.cln"
    _cln(_model(function_tmpdir / "a", free=free), shape=shape).write_file(f=str(ref))
    out = function_tmpdir / "out.cln"
    _cln(
        _model(function_tmpdir / "b", free=free), shape=shape, well_names=names
    ).write_file(f=str(out))
    assert out.read_bytes() == ref.read_bytes()
    body = out.read_text(encoding="utf-8").split("\n", 1)[1].encode()
    form = FORM_IDS[FORMS.index((shape, free))]
    assert hashlib.sha256(body).hexdigest() == BASE_SHA256[form]


@pytest.mark.parametrize("free", [True, False], ids=["free", "fixed"])
def test_cln_wellnames_none_base_record(function_tmpdir, free):
    """The first node record without names is the one the base FloPy
    wrote."""
    out = function_tmpdir / "out.cln"
    _cln(_model(function_tmpdir, free=free)).write_file(f=str(out))
    assert _node_lines(out, False)[0] == (BASE_FREE if free else BASE_FIXED)


# T5 ---------------------------------------------------------------------
@pytest.mark.parametrize(
    "names,match",
    [
        (["a"] * 4, "5 CLN nodes"),
        ("abcde", "5 CLN nodes"),
        (["a", "b", 3, "d", "e"], "node 3"),
        (["a", "b\nc", "c", "d", "e"], "line break"),
        (["a", "b", "c", "d", "e\r"], "line break"),
    ],
    ids=["short", "string", "number", "newline", "return"],
)
def test_cln_wellnames_invalid(function_tmpdir, names, match):
    """ValueError at construction, and in write_file before the file is
    opened when the attribute was changed."""
    with pytest.raises(ValueError, match=match):
        _cln(_model(function_tmpdir / "a"), well_names=names)
    cln = _cln(_model(function_tmpdir / "b"))
    cln.well_names = names
    out = function_tmpdir / "never.cln"
    with pytest.raises(ValueError, match=match):
        cln.write_file(f=str(out))
    assert not out.exists()


# T6 ---------------------------------------------------------------------
COLS = [
    "well_name",
    "cln_node_0based",
    "cln_node_1based",
    "segment_0based",
    "segment_1based",
    "gw_node_0based",
    "gw_node_1based",
]
NA = None


def _expected(rows, cols=COLS):
    """Table from rows of (name, cln node, segment, cell), 1-based, or
    with layer, row and column at the end for DIS."""
    out = []
    for row in rows:
        name, node, seg, cell = row[:4]
        rec = {
            "well_name": name,
            "cln_node_0based": node - 1,
            "cln_node_1based": node,
            "segment_0based": NA if seg is None else seg - 1,
            "segment_1based": seg,
            "gw_node_0based": NA if cell is None else cell - 1,
            "gw_node_1based": cell,
        }
        for key, value in zip(("layer", "row", "column"), row[4:]):
            rec[f"{key}_0based"] = NA if value is None else value - 1
            rec[f"{key}_1based"] = value
        out.append(rec)
    df = pd.DataFrame(out, columns=cols)
    for col in cols[1:]:
        df[col] = df[col].astype("Int64")
    return df


def _check_table(cln, expected):
    table = cln.get_well_table()
    assert list(table.columns) == list(expected.columns)
    pd.testing.assert_frame_equal(table, expected)


def test_cln_well_table_linear_segments(function_tmpdir):
    """Two segments of two nodes; node 1 has two cells, node 3 none."""
    ml = _model(function_tmpdir)
    cln = MfUsgCln(
        ml,
        ncln=2,
        iclnnds=-1,
        nndcln=[2, 2],
        node_prop=[[i, 1, 0, 10.0, 0.5, 1.57, 0, 0] for i in range(1, 5)],
        nclngwc=4,
        cln_gwc=[
            [c, g, 0, 0.0, 10.0, 1.0, 0] for c, g in ((1, 2), (1, 3), (2, 4), (4, 6))
        ],
        cln_circ=[[1, 0.5, 1000.0]],
        well_names=["P-1", "P-1", "pozo #2", "pozo #2"],
    )
    _check_table(
        cln,
        _expected(
            [
                ("P-1", 1, 1, 2),
                ("P-1", 1, 1, 3),
                ("P-1", 2, 1, 4),
                ("pozo #2", 3, 2, None),
                ("pozo #2", 4, 2, 6),
            ]
        ),
    )


def test_cln_well_table_network_product(function_tmpdir):
    """Y network: node 2 is in three segments and has two cells, so it has
    3 x 2 = 6 rows (one row per segment and cell)."""
    ml = _model(function_tmpdir)
    cln = MfUsgCln(
        ml,
        ncln=3,
        iclnnds=4,
        nndcln=[2, 2, 2],
        clncon=[[1, 2], [2, 3], [2, 4]],
        node_prop=[[i, 1, 0, 10.0, 0.5, 1.57, 0, 0] for i in range(1, 5)],
        nclngwc=4,
        cln_gwc=[
            [c, g, 0, 0.0, 10.0, 1.0, 0] for c, g in ((1, 2), (2, 1), (2, 5), (3, 4))
        ],
        cln_circ=[[1, 0.5, 1000.0]],
        well_names=["A", "Y", "B", None],
    )
    rows = [("A", 1, 1, 2)]
    rows += [("Y", 2, s, c) for s in (1, 2, 3) for c in (1, 5)]
    rows += [("B", 3, 2, 4), (None, 4, 3, None)]
    table = cln.get_well_table()
    assert (table["cln_node_1based"] == 2).sum() == 6
    _check_table(cln, _expected(rows))


def test_cln_well_table_ncln0(function_tmpdir):
    """NCLN = 0 (IA/JA): no segments."""
    ml = _model(function_tmpdir)
    cln = MfUsgCln(
        ml,
        ncln=0,
        iclnnds=2,
        nja_cln=4,
        iac_cln=[2, 2],
        ja_cln=[1, 2, 2, 1],
        node_prop=[[i, 1, 0, 10.0, 0.5, 1.57, 0, 0] for i in (1, 2)],
        nclngwc=2,
        cln_gwc=[[1, 3, 0, 0.0, 10.0, 1.0, 0], [2, 7, 0, 0.0, 10.0, 1.0, 0]],
        cln_circ=[[1, 0.5, 1000.0]],
        well_names=["W", "W"],
    )
    _check_table(cln, _expected([("W", 1, None, 3), ("W", 2, None, 7)]))


def test_cln_well_table_structured(function_tmpdir):
    """DIS: the cell number as USG-T computes it (cln2basu1.f :595) and the
    layer, row and column in both numberings."""
    ml = MfUsg(modelname="s", model_ws=str(function_tmpdir))
    ModflowDis(ml, nlay=2, nrow=3, ncol=4, top=10.0, botm=[0.0, -10.0])
    cln = MfUsgCln(
        ml,
        ncln=1,
        iclnnds=-1,
        nndcln=2,
        node_prop=[[i, 1, 0, 10.0, 0.5, 1.57, 0, 0] for i in (1, 2)],
        nclngwc=2,
        cln_gwc=[
            [1, 1, 1, 1, 0, 0.0, 10.0, 1.0, 0],
            [2, 2, 3, 4, 0, 0.0, 10.0, 1.0, 0],
        ],
        cln_circ=[[1, 0.5, 1000.0]],
        well_names=["S 1", "S 1"],
    )
    cols = COLS + [
        f"{k}_{b}" for b in ("0based", "1based") for k in ("layer", "row", "column")
    ]
    expected = _expected([("S 1", 1, 1, 1, 1, 1, 1), ("S 1", 2, 1, 24, 2, 3, 4)], cols)
    _check_table(cln, expected)


def test_cln_well_table_without_names(function_tmpdir):
    """Without names the name column is empty."""
    cln = _cln(_model(function_tmpdir))
    expected = _expected([(None, n, 1, n + 1) for n in range(1, 6)])
    _check_table(cln, expected)


# T7 ---------------------------------------------------------------------
TABLE_CSV = (
    "well_name,cln_node_0based,cln_node_1based,segment_0based,segment_1based,"
    "gw_node_0based,gw_node_1based\n"
    "Noria3,0,1,0,1,1,2\n"
    "Cerro 7,1,2,0,1,2,3\n"
    "Cerro 7,2,3,0,1,3,4\n"
    "12,3,4,0,1,4,5\n"
    "2  norte,4,5,0,1,5,6\n"
)


def test_cln_write_well_table(function_tmpdir):
    """CSV to a path and to an open handle, which is not closed."""
    cln = _cln(_model(function_tmpdir), well_names=NAMES)
    path = function_tmpdir / "wells.csv"
    cln.write_well_table(str(path))
    assert path.read_bytes().decode() == TABLE_CSV
    handle = io.StringIO()
    cln.write_well_table(handle)
    assert not handle.closed
    assert handle.getvalue() == TABLE_CSV


def _table_cases(ws):
    """NCLN = 0 with a node without connection, a node without a name and a
    well named "NA"; and a DIS model (layer, row and column columns)."""
    ml = _model(ws / "u")
    ncln0 = MfUsgCln(
        ml,
        ncln=0,
        iclnnds=3,
        nja_cln=7,
        iac_cln=[2, 3, 2],
        ja_cln=[1, 2, 2, 1, 3, 3, 2],
        node_prop=[[i, 1, 0, 10.0, 0.5, 1.57, 0, 0] for i in (1, 2, 3)],
        nclngwc=2,
        cln_gwc=[[1, 3, 0, 0.0, 10.0, 1.0, 0], [3, 7, 0, 0.0, 10.0, 1.0, 0]],
        cln_circ=[[1, 0.5, 1000.0]],
        well_names=["NA", None, "2  norte #"],
    )
    ml = MfUsg(modelname="s", model_ws=str(ws / "s"))
    ModflowDis(ml, nlay=2, nrow=3, ncol=4, top=10.0, botm=[0.0, -10.0])
    dis = MfUsgCln(
        ml,
        ncln=1,
        iclnnds=-1,
        nndcln=2,
        node_prop=[[i, 1, 0, 10.0, 0.5, 1.57, 0, 0] for i in (1, 2)],
        nclngwc=1,
        cln_gwc=[[2, 2, 3, 4, 0, 0.0, 10.0, 1.0, 0]],
        cln_circ=[[1, 0.5, 1000.0]],
        well_names=["12", "12"],
    )
    return {"ncln0": ncln0, "dis": dis}


@pytest.mark.parametrize("case", ["ncln0", "dis"])
def test_cln_write_well_table_read_again(function_tmpdir, case):
    """The CSV read with pandas.read_csv (empty fields as missing values
    only) gives the table: same values, <NA> in the same places."""
    cln = _table_cases(function_tmpdir)[case]
    table = cln.get_well_table()
    path = function_tmpdir / "wells.csv"
    cln.write_well_table(path)
    dtype = dict.fromkeys(table.columns[1:], "Int64")
    again = pd.read_csv(
        path,
        dtype={"well_name": object, **dtype},
        keep_default_na=False,
        na_values=[""],
    )
    # str with pandas 3, object before
    again["well_name"] = again["well_name"].astype(table["well_name"].dtype)
    pd.testing.assert_frame_equal(again, table)
    names = table["well_name"]
    if case == "ncln0":
        assert table["segment_1based"].isna().all()
        assert names.isna().tolist() == [False, True, False]
        assert [names[0], names[2]] == ["NA", "2  norte #"]
        assert table["gw_node_1based"].isna().tolist() == [False, True, False]
    else:
        assert table["gw_node_1based"].tolist()[1] == 24
        assert table["layer_0based"].isna().tolist() == [True, False]


# T8 ---------------------------------------------------------------------
def test_cln_wellnames_text_in_read_fields_rejected(function_tmpdir):
    """Free format: a word USG-T 2.8.1 and 2.7.0 stop at in a field they
    read raises ValueError (utl7u1.f :100-149); before, FloPy dropped it."""
    text = _hand(False, True).replace("2 1 0 10.0 0.5 1.57", "2 1 0 10.0 abc 1.57")
    with pytest.raises(ValueError, match=r"node record 2: field 5 \(FELEV\) 'abc'"):
        _load(text, function_tmpdir)


def test_cln_wellnames_limit_number_without_coords(function_tmpdir):
    """Declared limit: without the six coordinates, a name that starts with
    a number gives that number as X1 (FloPy always writes the six)."""
    names = ["2 norte"] + [None] * 4
    cln = _load(_hand(False, True, coords=False, names=names), function_tmpdir)
    assert cln.well_names == ["norte"] + [None] * 4
    assert float(cln.node_prop["x1"][0]) == 2.0


# T9 ---------------------------------------------------------------------
def test_cln_wellnames_example_header_text(function_tmpdir, example_data_path):
    """The text after the node fields of ex3.cln (column headers) is read as
    the name, written again and gives the same nodes."""
    ws = example_data_path / "mfusg_test" / "03_conduit_confined"
    ml = MfUsg.load(
        "ex3.nam", model_ws=str(ws), check=False, load_only=["dis", "bas6", "cln"]
    )
    header = "IFNO IFTYP IFDIR FLENG FELEV FANGLE IFLIN ICCWADI"
    assert ml.cln.well_names == [header, header]
    # OC is not loaded: its outputs must not keep the original files
    ml.remove_external(unit=50)
    ml.remove_external(unit=30)
    ml.remove_external(unit=31)
    ml.change_model_ws(str(function_tmpdir))
    ml.write_input()
    again = MfUsg.load(
        "ex3.nam",
        model_ws=str(function_tmpdir),
        check=False,
        load_only=["dis", "bas6", "cln"],
    )
    assert again.cln.well_names == [header, header]
    np.testing.assert_array_equal(again.cln.node_prop, ml.cln.node_prop)


# T10 --------------------------------------------------------------------
def _run(ml, cln_text=None):
    ml.write_input()
    ws = Path(ml.model_ws)
    if cln_text is not None:
        (ws / "m.cln").write_text(cln_text, encoding="utf-8")
    success, buff = ml.run_model(silent=True, report=True)
    assert success and any("normal termination" in str(b).lower() for b in buff)
    return [(ws / name).read_bytes() for name in ("m.clnhd", "m.hds")]


@requires_usgt
@pytest.mark.parametrize("shape,free", ENGINE_FORMS, ids=ENGINE_FORM_IDS)
def test_cln_wellnames_engine(function_tmpdir, shape, free):
    """The hand-written file with names (with and without coordinates, a
    "#" inside a name) and the file FloPy writes with names give the heads
    of the file without names; another connection changes the heads."""
    outs = {}
    for case in ("plain", "flopy_names", "hand_names", "hand_nocoords", "sens"):
        ml = _model(function_tmpdir / case, free=free, exe=USGT_EXE)
        gwc = GWC5
        if case == "sens":
            gwc = GWC5[:4] + [[5, 7, 0, 0.0, 10.0, 1.0, 0]]
        names = HASH_NAMES if case == "flopy_names" else None
        _cln(ml, shape=shape, gwc=gwc, well_names=names)
        text = None
        if case == "hand_names":
            text = _hand(shape, free, names=HASH_NAMES)
        elif case == "hand_nocoords":
            text = _hand(shape, free, coords=False, names=NAMES)
        outs[case] = _run(ml, cln_text=text)
    written = (function_tmpdir / "flopy_names" / "m.cln").read_text(encoding="utf-8")
    assert HASH_NAMES[1] in written
    for case in ("flopy_names", "hand_names", "hand_nocoords"):
        assert outs[case] == outs["plain"], case
    assert outs["sens"][0] != outs["plain"][0]


# T11 --------------------------------------------------------------------
SEP_VARIANTS = ["commas", "comma_blank", "tabs", "quotes", "dexp"]


def _sep_node(row, variant, name):
    """A free format node record with the coordinates and the name, its
    words separated or written in another way URWORD reads."""
    fields = [str(v) for v in row]
    coords = [str(c) for c in COORDS]
    sep = {"commas": ",", "comma_blank": ", ", "tabs": "\t"}.get(variant, " ")
    if variant == "quotes":
        fields = [f"'{f}'" for f in fields]
    elif variant == "dexp":
        nint = len(row) - 5
        reals = [f"{v:.4E}".replace("E", "D") for v in row[nint : nint + 3]]
        fields[nint : nint + 3] = reals
        coords = [f"{c:.5E}".replace("E", "d") for c in COORDS]
    return sep.join(fields + coords) + sep + name + "\n"


def _sep_hand(shape, variant):
    """_hand (free format, coordinates, NAMES) with the node records of
    _sep_node."""
    text = _hand(shape, True)
    for row, name in zip(_node_rows(shape), NAMES):
        old = _hand_node(row, True, True, name)
        assert old in text
        text = text.replace(old, _sep_node(row, variant, name))
    return text


@pytest.mark.parametrize("variant", SEP_VARIANTS)
@pytest.mark.parametrize("shape", [False, True], ids=["noshape", "ishape"])
def test_cln_wellnames_free_separators(function_tmpdir, shape, variant):
    """Free format: commas, a comma and a blank, tabs, quoted words and an
    exponent D (in the fields USG-T reads and in the coordinates) give the
    nodes and names of the records separated by blanks, as URWORD reads
    them (utl7u1.f :43-107). Tabs were read before (control)."""
    plain = _load(_hand(shape, True), function_tmpdir / "plain")
    cln = _load(_sep_hand(shape, variant), function_tmpdir / "sep")
    assert cln.well_names == NAMES
    assert cln.node_prop.tolist() == plain.node_prop.tolist()


@requires_usgt
@pytest.mark.parametrize("variant", SEP_VARIANTS)
@pytest.mark.parametrize("shape", [False, True], ids=["noshape", "ishape"])
def test_cln_wellnames_free_separators_engine(function_tmpdir, shape, variant):
    """USG-T reads the records of _sep_node as the records separated by
    blanks (same heads), and FloPy loads the same nodes and names."""
    outs = {}
    for case in ("plain", variant):
        ml = _model(function_tmpdir / case, exe=USGT_EXE)
        _cln(ml, shape=shape)
        text = _hand(shape, True) if case == "plain" else _sep_hand(shape, variant)
        outs[case] = _run(ml, cln_text=text)
    assert outs[variant] == outs["plain"]
    plain = _load(_hand(shape, True), function_tmpdir / "load_plain")
    cln = _load(_sep_hand(shape, variant), function_tmpdir / "load")
    assert cln.well_names == NAMES
    assert cln.node_prop.tolist() == plain.node_prop.tolist()


def _node_lines_replaced(lines):
    """_hand (free format, no coordinates, no names) with node records
    replaced by lines."""
    text = _hand(False, True, coords=False, names=[None] * 5)
    for row, line in zip(_node_rows(False), lines):
        text = text.replace(_hand_node(row, True, False, None), line + "\n")
    return text


def test_cln_wellnames_free_rest_after_comma(function_tmpdir):
    """Free format: the rest of the line starts after the last field USG-T
    reads (after its closing quote); its words are separated by blanks,
    commas or tabs, and the name keeps its inner commas and quotes. A name
    that goes past column 400 is kept whole: USG-T reads the fields in
    columns 1-399 only."""
    long_name = "L" * 380 + " fin"
    lines = [
        "1,1,0,10.0,0.5,1.57,0,0,1.5,2.5,pozo,2",
        "2 1 0 10.0 0.5 1.57 0 '0'pozo 'P 1'",
        "3 1 0 10.0 0.5 1.57 0 0 , sur   ",
        "4 1 0 10.0 0.5 1.57 0 0,\t1,2,3,4,5,6,7,8",
        f"5 1 0 10.0 0.5 1.57 0 0 {long_name}",
    ]
    assert len(lines[4]) > 400
    cln = _load(_node_lines_replaced(lines), function_tmpdir)
    assert cln.well_names == ["pozo,2", "pozo 'P 1'", "sur", "7,8", long_name]
    zeros = [0.0] * 6
    assert _coords(cln) == [
        [1.5, 2.5, 0, 0, 0, 0],
        zeros,
        zeros,
        [1, 2, 3, 4, 5, 6],
    ] + [zeros]
    assert cln.node_prop["iccwadi"].tolist() == [0] * 5
    np.testing.assert_allclose(cln.node_prop["felev"], 0.5)


# A word in FELEV, IFTYP, IFLIN or ICCWADI of node 2 and what USG-T 2.8.1
# and 2.7.0 read from it, the same in both and with and without ISHAPE: the
# value, or None where they stop (ERROR CONVERTING)
GUARD_WORDS = {
    "FELEV": [
        ("0.5", 0.5),
        ("abc", None),
        ("+", 0.0),
        ("-", 0.0),
        (".", 0.0),
        ("+.", 0.0),
        ("1.0E", 1.0),
        ("1.0E+", 1.0),
        ("e5", 0.0),
        ("E", 0.0),
        ("D5", 0.0),
        ("1..0", None),
        ("0.5D0", 0.5),
        ("0.5d0", 0.5),
        ("5.0-1", 0.5),
        ("5Q-1", 0.5),
        ("5.0q-1", 0.5),
        (".5", 0.5),
        ("+.5", 0.5),
        ("5.E-1", 0.5),
        ("'0.5'", 0.5),
        ("''", 0.0),
        ("'0 5'", 5.0),
        ("'0,5'", 0.0),
        ("1.0Ex", None),
        ("1.0E5.0", None),
        ("1+", 1.0),
        ("1.0+", 1.0),
        ("1-", 1.0),
        ("--1", -0.0),
        ("+-1", 0.0),
        ("1e+5", 1.0e5),
        ("1E-", 1.0),
        ("1.5E+0", 1.5),
        ("5E-1", 0.5),
        ("5-1", 0.5),
        ("1.0D", 1.0),
        ("'0 5", None),
        ("'0\t5'", None),
        ("',5'", 0.0),
        ("' 0.5 '", 0.5),
        ("'5 E - 1'", 0.5),
        ("'+ .5'", 0.5),
        ("'0.5,9'", 0.5),
        ("'0.5''", None),
        ("x1", None),
        ("1.0x", None),
        ("123456789012345678901234567890", 1.2345678901234568e29),
        ("'1234567890123456789012345678901'", None),
    ],
    "IFTYP": [
        ("1", 1),
        ("abc", None),
        ("+", None),
        ("-", None),
        ("1D0", None),
        ("+1", 1),
        ("01", 1),
        ("'1'", 1),
        ("0x1", None),
        ("'1 '", 1),
        ("' 1'", 1),
        ("'0 1'", 1),
        ("'1,0'", 1),
        ("',1'", 0),
        ("'1\t'", None),
        ("'1", None),
        ("1+", None),
        ("1-", None),
        ("+-1", None),
        ("0" * 29 + "1", 1),
        ("''", 0),
        (f"'{'0' * 30}1'", None),
    ],
    "IFLIN": [("0", 0), ("1D0", None), ("0D0", None), ("abc", None), ("'0'", 0)],
    "ICCWADI": [("0", 0), ("1D0", None), ("0D0", None), ("abc", None), ("'0'", 0)],
}
GUARD_CASES = [
    pytest.param(field, word, value, id=f"{field.lower()}{k:02d}")
    for field, words in GUARD_WORDS.items()
    for k, (word, value) in enumerate(words)
]


def _word_in_node2(shape, field, word):
    """_hand (free format, no coordinates, no names) with word in FELEV,
    IFTYP, IFLIN or ICCWADI of node 2."""
    text = _hand(shape, True, coords=False, names=[None] * 5)
    row = _node_rows(shape)[1]
    new = [str(v) for v in row]
    index = {"IFTYP": 1, "FELEV": 4, "IFLIN": 6, "ICCWADI": 7}[field]
    new[index + (1 if shape else 0)] = word
    old = _hand_node(row, True, False, None)
    assert old in text
    return text.replace(old, " ".join(new) + "\n")


@pytest.mark.parametrize("field,word,value", GUARD_CASES)
@pytest.mark.parametrize("shape", [False, True], ids=["noshape", "ishape"])
def test_cln_wellnames_guard_words(function_tmpdir, shape, field, word, value):
    """A word in a field USG-T reads is read with the value USG-T 2.8.1 and
    2.7.0 read from it (with the sign of a zero), and raises ValueError
    where they stop."""
    text = _word_in_node2(shape, field, word)
    if value is None:
        with pytest.raises(ValueError, match=r"USG-T 2\.8\.1 and 2\.7\.0 stop at it"):
            _load(text, function_tmpdir)
        return
    cln = _load(text, function_tmpdir)
    read = cln.node_prop[field.lower()][1]
    assert float(read) == np.float32(value)
    assert np.signbit(read) == np.signbit(value)  # "-" is +0, "--1" is -0


@pytest.mark.parametrize(
    "field,word,value",
    [
        ("FELEV", "nan", np.nan),
        ("FELEV", "inf", np.inf),
        ("FELEV", "Infinity", np.inf),
        ("FELEV", "1_0.0", 10.0),
        ("FELEV", "1234567890123456789012345678901", 1.2345678901234568e30),
        ("IFTYP", "1.0", 1),
        ("IFTYP", "1e0", 1),
        ("IFTYP", "1_0", 10),
        ("IFTYP", "0" * 30 + "1", 1),
    ],
    ids=[
        "nan",
        "inf",
        "infinity",
        "underscore",
        "real31",
        "decimal",
        "exp",
        "int_",
        "int31",
    ],
)
def test_cln_wellnames_words_read_as_before(function_tmpdir, field, word, value):
    """Behaviour kept from earlier versions of FloPy: an unquoted word that
    Python's float() reads is read so, although USG-T 2.8.1 and 2.7.0 stop
    at it (ERROR CONVERTING; NaN and Inf are read and the run stops
    later)."""
    cln = _load(_word_in_node2(False, field, word), function_tmpdir)
    np.testing.assert_equal(float(cln.node_prop[field.lower()][1]), np.float32(value))


# T12 --------------------------------------------------------------------
@pytest.mark.parametrize("free", [True, False], ids=["free", "fixed"])
@pytest.mark.parametrize(
    "tail,coords,name",
    [
        ("NaN", [0.0] * 6, "NaN"),
        ("Inf Norte", [0.0] * 6, "Inf Norte"),
        ("Infinity", [0.0] * 6, "Infinity"),
        ("1_2 pozo", [0.0] * 6, "1_2 pozo"),
        ("1Q2 pozo", [0.0] * 6, "1Q2 pozo"),
        ("1.0+2 pozo", [0.0] * 6, "1.0+2 pozo"),
        ("1.0D2 2 3 4 5 6 pozo", [100.0, 2, 3, 4, 5, 6], "pozo"),
        ("-1.5d-1 pozo", [-0.15] + [0.0] * 5, "pozo"),
    ],
    ids=["nan", "inf", "infinity", "underscore", "qexp", "signexp", "dexp", "dlower"],
)
def test_cln_wellnames_coord_words(function_tmpdir, free, tail, coords, name):
    """A coordinate is a number as a file writes it (digits, a sign, a
    point, an exponent E or D); NaN, Inf, Infinity, a number with an
    underscore, an exponent Q or with only a sign are part of the name."""
    names = [tail] + [None] * 4
    cln = _load(_hand(False, free, coords=False, names=names), function_tmpdir, free)
    assert cln.well_names == [name] + [None] * 4
    np.testing.assert_allclose(_coords(cln)[0], coords, rtol=1e-6)


@pytest.mark.parametrize(
    "names",
    [dict(zip("abcde", "abcde")), set("abcde"), frozenset("abcde"), 5],
    ids=["dict", "set", "frozenset", "int"],
)
def test_cln_wellnames_names_rejected(function_tmpdir, names):
    """well_names: a mapping, a set (no order) and an object that is not
    iterable raise ValueError."""
    with pytest.raises(ValueError, match="well_names is a"):
        _cln(_model(function_tmpdir), well_names=names)


@pytest.mark.parametrize("kind", ["generator", "tuple", "array"])
def test_cln_wellnames_names_iterable(function_tmpdir, kind):
    """well_names: a generator, a tuple or an array is taken as a list."""
    names = {
        "generator": (n for n in NAMES),
        "tuple": tuple(NAMES),
        "array": np.array(NAMES),
    }[kind]
    cln = _cln(_model(function_tmpdir), well_names=names)
    assert cln.well_names == NAMES


def test_cln_wellnames_unencodable_name(function_tmpdir):
    """A name the encoding of the file cannot write raises ValueError
    before the first line is written: nothing is written to an open handle
    (cp1252, as Windows opens a file with some locales), and a file given
    by name is left empty (declared limit)."""
    cln = _cln(_model(function_tmpdir), well_names=["井戸1", None, None, None, None])
    raw = io.BytesIO()
    handle = io.TextIOWrapper(raw, encoding="cp1252")
    with pytest.raises(ValueError, match=r"node 1 '井戸1' cannot be written.*cp1252"):
        cln.write_file(f=handle)
    handle.flush()
    assert raw.getvalue() == b""
    cln.well_names = ["P\ud800", None, None, None, None]
    out = function_tmpdir / "empty.cln"
    with pytest.raises(ValueError, match=r"node 1 .* cannot be written"):
        cln.write_file(f=str(out))
    assert out.read_bytes() == b""
    # a handle that replaces what it cannot write is used as it is
    cln.well_names = ["井戸1", None, None, None, None]
    out = function_tmpdir / "replaced.cln"
    cln.write_file(f=open(out, "w", encoding="cp1252", errors="replace"))
    assert "    ??1\n" in out.read_text(encoding="cp1252")


def test_cln_wellnames_fixed_glued_coords(function_tmpdir):
    """Declared limit: in fixed format, coordinates written without a blank
    between them (a number wider than its 10 columns) are not numbers and
    go into the name; X1 to Z2 are 0."""
    glued = "".join(f"{c:10.3f}" for c in (1234567.891, 7654321.123, 1234.568))
    name = f"{glued.strip()}  pozo"
    cln = _load(
        _hand(False, False, coords=False, names=[name] + [None] * 4),
        function_tmpdir,
        free=False,
    )
    assert cln.well_names == [name] + [None] * 4
    assert _coords(cln)[0] == [0.0] * 6


def test_cln_wellnames_docstring_example():
    """The examples of the MfUsgCln docstring run and give the output shown
    (the well table merged with the CLN wells of MfUsgWel)."""
    finder = doctest.DocTestFinder()
    (test,) = [t for t in finder.find(MfUsgCln, "MfUsgCln") if t.name == "MfUsgCln"]
    result = doctest.DocTestRunner().run(test)
    assert result.attempted > 0
    assert result.failed == 0


@pytest.mark.parametrize("quoted", [False, True], ids=["plain", "quoted"])
def test_cln_wellnames_fields_col399(function_tmpdir, quoted):
    """Free format: the fields are read in columns 1-399, as URWORD reads
    them in the 400 character LINE. FELEV "0.55" with "0.5" in columns
    397-399 is read as 0.5 and the fields after it are missing (0); with a
    quote in column 397 and no closing quote it is "0." (0). Then the rest
    of the line starts at column 400. USG-T 2.8.1 and 2.7.0 read FELEV so."""
    head = "2 1 0 10.0 "
    word = "'0.55'" if quoted else "0.55"
    line = head + " " * (396 - len(head)) + word + " 1.57 0 0"
    assert line[396:399] == word[:3]
    lines = [_hand_node(row, True, False, None)[:-1] for row in _node_rows(False)]
    lines[1] = line
    cln = _load(_node_lines_replaced(lines), function_tmpdir)
    node = cln.node_prop[1]
    assert (float(node["felev"]), float(node["fangle"])) == (0.0 if quoted else 0.5, 0)
    assert int(node["iflin"]) == int(node["iccwadi"]) == 0
    if quoted:
        assert cln.well_names[1] == "55' 1.57 0 0"
        assert _coords(cln)[1] == [0.0] * 6
    else:
        assert cln.well_names[1] is None
        np.testing.assert_allclose(_coords(cln)[1], [5, 1.57, 0, 0, 0, 0], rtol=1e-6)


# T13 --------------------------------------------------------------------
@pytest.mark.parametrize("name", [",Pozo", "  ,Pozo", ",", "\t,Pozo"])
def test_cln_wellnames_name_starting_with_comma(function_tmpdir, name):
    """A name that starts with a comma (after its blanks) raises
    ValueError: load reads a comma there as a separator (URWORD) and would
    drop it."""
    names = [name, None, None, None, None]
    with pytest.raises(ValueError, match="node 1 starts with a comma"):
        _cln(_model(function_tmpdir), well_names=names)


@pytest.mark.parametrize("free", [True, False], ids=["free", "fixed"])
def test_cln_wellnames_name_inner_comma_and_tab(function_tmpdir, free):
    """A tab before a name is removed with the blanks; a comma inside a name
    is kept: both are written and loaded again as given."""
    names = ["\tPozo", "a,b", "1,5 sur", "'Q 1'", None]
    cln = _cln(_model(function_tmpdir / "a", free=free), well_names=names)
    assert cln.well_names == ["Pozo", "a,b", "1,5 sur", "'Q 1'", None]
    out = function_tmpdir / "out.cln"
    cln.write_file(f=str(out))
    again = MfUsgCln.load(str(out), _model(function_tmpdir / "b", free=free))
    assert again.well_names == cln.well_names


def test_cln_wellnames_unencodable_name_file_closed(function_tmpdir, monkeypatch):
    """With a file name, write_file raises ValueError and closes the file
    it opened when a name cannot be written in its encoding (the default
    encoding of the platform; the message is tested with fixed encodings
    in test_cln_wellnames_unencodable_name_encoding_spelling)."""
    from flopy.utils import utils_def

    opened = []

    def recording_open(*args, **kwargs):
        f_obj = open(*args, **kwargs)
        opened.append(f_obj)
        return f_obj

    monkeypatch.setattr(utils_def, "open", recording_open, raising=False)
    cln = _cln(_model(function_tmpdir), well_names=["P\ud800", None, None, None, None])
    out = function_tmpdir / "empty.cln"
    with pytest.raises(ValueError, match=r"cannot be written in the encoding"):
        cln.write_file(f=str(out))
    assert len(opened) == 1 and opened[0].closed
    assert out.read_bytes() == b""


def test_cln_wellnames_fixed_coord_at_rest_start(function_tmpdir):
    """Fixed format: a coordinate that starts in the first column after the
    fields (column 71, or 81 with ISHAPE) is read whole."""
    for shape in (False, True):
        row = _node_rows(shape)[0]
        nint = len(row) - 5
        record = _i10(*row[:nint]) + _f10(*row[nint : nint + 3]) + _i10(0, 0)
        line = record + "100.5 200.25 10 1 2 3 pozo"
        assert line[len(record)] == "1"
        lines = [_hand_node(r, False, False, None) for r in _node_rows(shape)]
        text = _hand(shape, False, coords=False, names=[None] * 5)
        text = text.replace(lines[0], line + "\n")
        cln = _load(text, function_tmpdir / str(shape), free=False)
        assert cln.well_names[0] == "pozo"
        np.testing.assert_allclose(
            _coords(cln)[0], [100.5, 200.25, 10, 1, 2, 3], rtol=1e-6
        )


UTF8_MESSAGE = "(utf-8); change the name."
CP1252_MESSAGE = (
    "(cp1252); open the file with another encoding (for example utf-8) or "
    "change the name."
)


@pytest.mark.parametrize(
    "encoding,end",
    [
        ("UTF-8", UTF8_MESSAGE),
        ("utf8", UTF8_MESSAGE),
        ("utf-8", UTF8_MESSAGE),
        ("cp1252", CP1252_MESSAGE),
        ("CP1252", CP1252_MESSAGE),
    ],
)
def test_cln_wellnames_unencodable_name_encoding_spelling(
    function_tmpdir, encoding, end
):
    """The message gives the normalized name of the encoding, the same on
    every platform however the file spells it, and suggests another
    encoding only when it is not utf-8."""
    cln = _cln(_model(function_tmpdir), well_names=["P\ud800", None, None, None, None])
    handle = io.TextIOWrapper(io.BytesIO(), encoding=encoding)
    with pytest.raises(ValueError) as err:
        cln.write_file(f=handle)
    message = str(err.value)
    assert message.endswith(f"the encoding of the file {end}"), message
