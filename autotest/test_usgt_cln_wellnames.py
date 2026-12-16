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
NAMES = ["Well1", "test 2", "test 2", "12", "2  norte"]
HASH_NAMES = ["Well1", "#2 pozo", "#2 pozo", "a#b", "2  norte #"]
COORDS = (100.5, 200.25, 10.0, 100.5, 200.25, 0.0)
GWC5 = [[c, c + 1, 0, 0.0, 10.0, 1.0, 0] for c in range(1, 6)]
GEN_TABLE = [[0.0, 0.0, 0.0, 0.0], [0.2, 0.08, 0.6, 0.4], [0.4, 0.16, 1.2, 0.4]]
FORMS = [(s, f) for s in (False, True) for f in (True, False)]
FORM_IDS = ["noshape-free", "noshape-fixed", "ishape-free", "ishape-fixed"]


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
    if shape:  # GENERAL_SEC gives the node records with ISHAPE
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
    text += (" GENERAL_SEC 1 3" if shape else "") + "\nCONSTANT 5\n"
    for row, name in zip(_node_rows(shape), names):
        text += _hand_node(row, free, coords, name)
    for c, g, con, sk, fl, an, wadi in gwc:
        if free:
            text += f"{c} {g} {con} {sk} {fl} {an} {wadi}\n"
        else:
            text += _i10(c, g, con) + _f10(sk, fl, an) + _i10(wadi) + "\n"
    text += ("1 0.5 1000.0" if free else _i10(1) + _f10(0.5, 1000.0)) + "\n"
    if shape:
        text += ("1 500.0" if free else _i10(1) + _f10(500.0)) + "\n"
        for row in GEN_TABLE:
            text += (" ".join(map(str, row)) if free else _f10(*row)) + "\n"
    return text + "CONSTANT 1\nCONSTANT 5.0\n"


def _load(text, ws, free=True):
    ws = Path(ws)
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "h.cln").write_text(text)
    return MfUsgCln.load(str(ws / "h.cln"), _model(ws / "load", free=free))


def _coords(cln):
    names = ["x1", "y1", "z1", "x2", "y2", "z2"]
    return [[float(v) for v in row] for row in cln.node_prop[names]]


def _node_lines(path, shape):
    """The five node records of a CLN file written for _cln."""
    lines = Path(path).read_text().splitlines()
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
        assert cln.well_names == ["Well1", "test 2", "test 2", None, "norte"]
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
    names = [" Well1 ", "test 2", "test 2", "", None]
    cln = _cln(ml, shape=shape, well_names=names)
    assert cln.well_names == ["Well1", "test 2", "test 2", None, None]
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
    body = out.read_text().split("\n", 1)[1].encode()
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
    """DIS: the cell number as USG-T computes it (cln2basu1.f :589) and the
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
    "Well1,0,1,0,1,1,2\n"
    "test 2,1,2,0,1,2,3\n"
    "test 2,2,3,0,1,3,4\n"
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
    """Free format: a word that is not a number in a field USG-T reads
    raises ValueError (USG-T stops, utl7u1.f :100-149); before, FloPy
    dropped it."""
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
        (ws / "m.cln").write_text(cln_text)
    success, buff = ml.run_model(silent=True, report=True)
    assert success and any("normal termination" in str(b).lower() for b in buff)
    return [(ws / name).read_bytes() for name in ("m.clnhd", "m.hds")]


@requires_usgt
@pytest.mark.parametrize("shape,free", FORMS, ids=FORM_IDS)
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
    assert HASH_NAMES[1] in (function_tmpdir / "flopy_names" / "m.cln").read_text()
    for case in ("flopy_names", "hand_names", "hand_nocoords"):
        assert outs[case] == outs["plain"], case
    assert outs["sens"][0] != outs["plain"][0]
