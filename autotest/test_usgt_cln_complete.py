"""CLN forms that USG-T 2.8.1 reads (cln2basu1.f, cln2props1.f, utl7u1.f).

- CLN network (NCLN > 0, ICLNNDS > 0): CLNCON, one record set per segment,
  read with (200I10) in fixed format or with a list-directed READ in free
  format (cln2basu1.f :255-265).
- NCLN = 0: NJA_CLN, IA_CLN (connections per node) and JA_CLN, negative
  entries made positive (:279-306).
- RECTANGULAR (cln2props1.f :83-133), BHEDETAIL (:2-81, read only with BCT:
  glo2basu1.f :95-96), PRINTIAJA (cln2basu1.f :59-63, :436-444).
- Comment lines: only a "#" in column 1 (URDCOM, utl7u1.f :335-348).
- An integer array read with a fixed control record with a negative LOCAT, or
  with EXTERNAL and a negative unit, is the constant ICNSTNT (U1DINT,
  utl7u1.f :957-958, :973, :987-994).

Hand-written files follow the Fortran formats. Engine tests (requires_usgt)
use a one-layer DISU line or a one-layer DIS row and compare the file FloPy
writes with the hand-written file, and check that the result depends on the
data.
"""

import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

from autotest.usgt_exe import USGT_EXE, requires_usgt
from flopy.mfusg import (
    MfUsg,
    MfUsgBas,
    MfUsgBct,
    MfUsgCln,
    MfUsgDdf,
    MfUsgDisU,
    MfUsgLpf,
    MfUsgOc,
    MfUsgSms,
)
from flopy.modflow import ModflowChd, ModflowDis
from flopy.utils import HeadFile

NGW = 7  # groundwater nodes
HEAT = {
    "iheat": 1,
    "htcondw": 0.58,
    "rhow": 1000.0,
    "htcapw": 4186.0,
    "htcaps": 800.0,
    "htconds": 2.0,
    "heat": 20.0,
    "bulkd": 1600.0,
}
BCT_KW = {
    "itrnsp": 1,
    "mcomp": 1,
    "idisp": 1,
    "dl": 0.0,
    "dt": 0.0,
    "diffnc": 0.0,
    "prsity": 0.2,
    "conc": 1.0,
}
UNITS = [71, 0, 72, 0, 0, 0, 0, 0]  # CLN heads saved on unit 72
UNITS_HEAT = [71, 0, 72, 0, 0, 37, 0, 0]  # and CLN temperatures on unit 37

# Y network: segments 1-2, 2-3 and 2-4 share node 2
Y_CLNCON = [[1, 2], [2, 3], [2, 4]]
Y_IAC = [2, 4, 2, 2]
Y_JA = [1, 2, 2, 1, 3, 4, 3, 2, 4, 2]
NODE4 = [[i, 1, 0, 10.0, 0.5, 1.57, 0, 0] for i in (1, 2, 3, 4)]
GWC_Y = [[c, g, 0, 0.0, 10.0, 1.0, 0] for c, g in ((1, 2), (3, 4), (4, 6))]
NODE3 = [[i, 1, 0, 10.0, 0.5, 1.57, 0, 0] for i in (1, 2, 3)]
GWC3 = [[c, g, 0, 0.0, 10.0, 1.0, 0] for c, g in ((1, 2), (2, 4), (3, 6))]
GWC3_DIS = [[c, 1, 1, g + 1, 0, 0.0, 10.0, 1.0, 0] for c, g in ((1, 2), (2, 4), (3, 6))]
CIRC = [[1, 0.5, 1.0e3]]


def _disu(ws, free=True, exe=None, heat=False, nper=1):
    """NGW-node DISU line (one layer), CHD at both ends; heat=True adds a BCT
    with heat (IDISP=1) and a transient period."""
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
        nper=nper,
        perlen=10.0,
        nstp=5 if heat else 1,
        steady=not heat,
    )
    MfUsgBas(ml, ibound=1, strt=5.0, ifrefm=free)
    MfUsgLpf(ml, laytyp=0, hk=1.0, ss=1.0e-3)
    MfUsgSms(ml, linmeth=1)
    ModflowChd(ml, stress_period_data={0: [[0, 10.0, 10.0], [NGW - 1, 0.0, 0.0]]})
    if heat:
        MfUsgBct(ml, **{**BCT_KW, **HEAT})
        MfUsgOc(ml, stress_period_data={(0, 4): ["save head", "save concentration"]})
    else:
        MfUsgOc(ml, stress_period_data={(0, 0): ["save head"]})
    return ml


def _dis(ws, free=True, exe=None):
    """One-layer DIS row of NGW cells, CHD at both ends."""
    ml = MfUsg(modelname="m", model_ws=str(ws), exe_name=exe or "mfusgt")
    ModflowDis(ml, nlay=1, nrow=1, ncol=NGW, delr=10.0, delc=10.0, top=10.0, botm=0.0)
    MfUsgBas(ml, ibound=1, strt=5.0, ifrefm=free)
    MfUsgLpf(ml, laytyp=0, hk=1.0, ss=1.0e-3)
    MfUsgSms(ml, linmeth=1)
    ModflowChd(
        ml,
        stress_period_data={0: [[0, 0, 0, 10.0, 10.0], [0, 0, NGW - 1, 0.0, 0.0]]},
    )
    MfUsgOc(ml, stress_period_data={(0, 0): ["save head"]})
    return ml


def _network(ml, clncon=Y_CLNCON, **kw):
    return MfUsgCln(
        ml,
        ncln=len(clncon),
        iclnnds=4,
        nndcln=[len(c) for c in clncon],
        clncon=clncon,
        node_prop=NODE4,
        nclngwc=3,
        cln_gwc=GWC_Y,
        cln_circ=CIRC,
        strt=5.0,
        unitnumber=list(UNITS),
        **kw,
    )


def _ncln0(ml, iac=Y_IAC, ja=Y_JA, node_prop=NODE4, gwc=GWC_Y, **kw):
    return MfUsgCln(
        ml,
        ncln=0,
        iclnnds=len(iac),
        nja_cln=len(ja),
        iac_cln=iac,
        ja_cln=ja,
        node_prop=node_prop,
        nclngwc=len(gwc),
        cln_gwc=gwc,
        cln_circ=CIRC,
        strt=5.0,
        unitnumber=list(UNITS),
        **kw,
    )


def _i10(*values):
    return "".join(f"{v:10d}" for v in values) + "\n"


def _f10(*values):
    return "".join(f"{v:10.3f}" for v in values)


def _free(*rows):
    return "".join(" ".join(str(v) for v in row) + "\n" for row in rows)


def _fixed_node(row):
    i, t, d, fl, fe, fa, lin, wadi = row
    return _i10(i, t, d)[:-1] + _f10(fl, fe, fa) + _i10(lin, wadi)


def _fixed_gwc(row):
    c, g, con, sk, fl, an, wadi = row
    return _i10(c, g, con)[:-1] + _f10(sk, fl, an) + _i10(wadi)


# CLN network as USG-T reads it: free format, CLNCON across lines and commas
Y_HAND_FREE = (
    "# CLN network written by hand\n"
    "3 4 0 72 0 0 3 1\n"
    "INTERNAL 1 (FREE) -1\n"
    "2 2 2\n"
    "1 2\n"
    "2\n"
    "3\n"
    "2, 4\n" + _free(*NODE4) + _free(*GWC_Y) + "1 0.5 1000.0\n"
    "CONSTANT 1\n"
    "CONSTANT 5.0\n"
)
# fixed format: (8I10), (200I10) for each segment, (3I10,3F10.3,2I10), ...
Y_HAND_FIXED = (
    "# CLN network written by hand\n"
    + _i10(3, 4, 0, 72, 0, 0, 3, 1)
    + "INTERNAL 1 (3I10) -1\n"
    + _i10(2, 2, 2)
    + "".join(_i10(*c) for c in Y_CLNCON)
    + "".join(_fixed_node(r) for r in NODE4)
    + "".join(_fixed_gwc(r) for r in GWC_Y)
    + _i10(1)[:-1]
    + _f10(0.5, 1000.0)
    + "\n"
    "CONSTANT 1\n"
    "CONSTANT 5.0\n"
)
# NCLN = 0, same network, JA with negative diagonal entries (made positive)
Y_NCLN0_FREE = (
    "0 4 0 72 0 0 3 1\n"
    "10\n"
    "INTERNAL 1 (FREE) -1\n"
    "2 4 2 2\n"
    "INTERNAL 1 (FREE) -1\n"
    "-1 2 -2 1 3 4 -3 2 -4 2\n" + _free(*NODE4) + _free(*GWC_Y) + "1 0.5 1000.0\n"
    "CONSTANT 1\n"
    "CONSTANT 5.0\n"
)
Y_NCLN0_FIXED = (
    _i10(0, 4, 0, 72, 0, 0, 3, 1)
    + _i10(10)
    + "INTERNAL 1 (4I10) -1\n"
    + _i10(*Y_IAC)
    + "INTERNAL 1 (10I10) -1\n"
    + _i10(-1, 2, -2, 1, 3, 4, -3, 2, -4, 2)
    + "".join(_fixed_node(r) for r in NODE4)
    + "".join(_fixed_gwc(r) for r in GWC_Y)
    + _i10(1)[:-1]
    + _f10(0.5, 1000.0)
    + "\n"
    "CONSTANT 1\n"
    "CONSTANT 5.0\n"
)


def _clncon_block(text, ncln):
    """The CLNCON lines: after the NNDCLN array (CONSTANT record, or
    INTERNAL record and one line of values)."""
    lines = text.splitlines()
    i = next(k for k, ln in enumerate(lines) if "#nndcln" in ln)
    i += 1 if lines[i].split()[0] == "CONSTANT" else 2
    return lines[i : i + ncln]


def _load(text, ws, model=_disu, free=True):
    ws = Path(ws)
    ws.mkdir(parents=True, exist_ok=True)
    path = ws / "h.cln"
    path.write_text(text)
    return MfUsgCln.load(str(path), model(ws / "load", free=free))


def _rewrite(cln):
    cln.write_file()
    return Path(cln.fn_path).read_text()


# ------------------------------------------------------------ network (A1)


@pytest.mark.parametrize("free", [True, False], ids=["free", "fixed"])
def test_cln_network_written_as_engine_reads(function_tmpdir, free):
    """ICLNNDS > 0: one CLNCON record per segment, I10 fields."""
    cln = _network(_disu(function_tmpdir, free=free))
    text = _rewrite(cln)
    assert _clncon_block(text, 3) == [_i10(*c)[:-1] for c in Y_CLNCON]
    assert cln.clncon == Y_CLNCON
    np.testing.assert_array_equal(cln.nodeno, [1, 2, 3, 4])


@pytest.mark.parametrize("free", [True, False], ids=["free", "fixed"])
def test_cln_network_hand_file_loads_and_rewrites(function_tmpdir, free):
    text = Y_HAND_FREE if free else Y_HAND_FIXED
    cln = _load(text, function_tmpdir, free=free)
    assert (cln.ncln, cln.iclnnds, cln.nclnnds) == (3, 4, 4)
    assert cln.clncon == Y_CLNCON
    again = _load(_rewrite(cln), function_tmpdir / "again", free=free)
    assert again.clncon == Y_CLNCON
    np.testing.assert_array_equal(again.node_prop, cln.node_prop)
    np.testing.assert_array_equal(again.cln_gwc, cln.cln_gwc)


def _long_segment_text(n, fixed_records, free=True):
    """One segment of n nodes; NCLNGWC = 1. With free=False the item 1,
    node, connection and conduit records are in columns."""
    nodes = [[i, 1, 0, 1.0, 0.5, 0.0, 0, 0] for i in range(1, n + 1)]
    gwc = [1, 1, 0, 0.0, 1.0, 1.0, 0]
    if free:
        records = f"1 {n} 0 0 0 0 1 1\n", _free(*nodes) + _free(gwc), "1 0.5 1000.0\n"
    else:
        records = (
            _i10(1, n, 0, 0, 0, 0, 1, 1),
            "".join(_fixed_node(r) for r in nodes) + _fixed_gwc(gwc),
            _i10(1)[:-1] + _f10(0.5, 1000.0) + "\n",
        )
    return (
        records[0]
        + f"CONSTANT {n}\n"
        + fixed_records
        + records[1]
        + records[2]
        + "CONSTANT 1\n"
        "CONSTANT 5.0\n"
    )


def test_cln_network_fixed_record_reversion(function_tmpdir):
    """(200I10): a segment of 205 nodes takes two records; FloPy writes
    them the same way."""
    n = 205
    seg = list(range(n, 0, -1))
    records = _i10(*seg[:200]) + _i10(*seg[200:])
    text = _long_segment_text(n, records, free=False)
    cln = _load(text, function_tmpdir, free=False)
    assert cln.clncon == [seg]
    lines = _rewrite(cln).splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.strip() == _i10(*seg[:200]).strip())
    assert lines[i + 1] == _i10(*seg[200:])[:-1]


def test_cln_network_fixed_short_record_reads_blanks(function_tmpdir):
    """A short (200I10) record is padded with blanks, read as 0: node 0 is
    rejected (it is not a CLN node)."""
    text = _long_segment_text(3, _i10(1, 2), free=False)
    with pytest.raises(ValueError, match="between 1 and iclnnds"):
        _load(text, function_tmpdir, free=False)


def test_cln_network_free_reads_across_lines(function_tmpdir):
    """List-directed READ: the values of a segment may span lines and the
    rest of the last line is not read."""
    seg = [3, 1, 2]
    text = _long_segment_text(3, "3\n1, 2 99 not read\n")
    cln = _load(text, function_tmpdir)
    assert cln.clncon == [seg]


@pytest.mark.parametrize(
    "clncon, match",
    [
        (None, "clncon"),
        ([[1, 2], [2, 3]], "segments"),
        ([[1, 2], [2, 3, 4], [2, 4]], "nodes"),
        ([[1, 2], [2, 3], [2, 5]], "between 1 and"),
        ([[1, 2], [2, 3], [0, 4]], "between 1 and"),
    ],
    ids=["none", "nsegments", "length", "above", "zero"],
)
def test_cln_network_invalid_rejected(function_tmpdir, clncon, match):
    ml = _disu(function_tmpdir)
    with pytest.raises(ValueError, match=match):
        MfUsgCln(
            ml,
            ncln=3,
            iclnnds=4,
            nndcln=[2, 2, 2],
            clncon=clncon,
            node_prop=NODE4,
            nclngwc=3,
            cln_gwc=GWC_Y,
            cln_circ=CIRC,
        )
    assert ml.get_package("CLN") is None
    assert not (Path(function_tmpdir) / "m.cln").exists()


# -------------------------------------------------- NCLN = 0, shapes, options


@pytest.mark.parametrize("free", [True, False], ids=["free", "fixed"])
def test_cln_ncln0_hand_file_loads_and_rewrites(function_tmpdir, free):
    text = Y_NCLN0_FREE if free else Y_NCLN0_FIXED
    cln = _load(text, function_tmpdir, free=free)
    assert (cln.ncln, cln.nclnnds, cln.nja_cln) == (0, 4, 10)
    np.testing.assert_array_equal(cln.iac_cln.array.ravel(), Y_IAC)
    ja = [-1, 2, -2, 1, 3, 4, -3, 2, -4, 2]
    np.testing.assert_array_equal(cln.ja_cln.array.ravel(), ja)
    again = _load(_rewrite(cln), function_tmpdir / "again", free=free)
    np.testing.assert_array_equal(again.ja_cln.array.ravel(), ja)
    np.testing.assert_array_equal(again.iac_cln.array.ravel(), Y_IAC)


RECT_NODES = [[i, 2, 1, 0, 10.0, 0.5, 1.57, 0, 0] for i in (1, 2, 3)]
RECT_HAND = (
    "1 -1 0 72 0 0 3 1 RECTANGULAR 1\n"
    "CONSTANT 3\n" + _free(*RECT_NODES) + _free(*GWC3) + "1 0.5 1000.0\n"
    "1 2.0 1.0 1000.0\n"
    "CONSTANT 1\n"
    "CONSTANT 5.0\n"
)


def test_cln_rect_hand_file_loads_and_rewrites(function_tmpdir):
    cln = _load(RECT_HAND, function_tmpdir)
    assert cln.nrectyp == 1 and "ishape" in cln.node_prop.dtype.names
    assert list(cln.node_prop["ishape"]) == [2, 2, 2]
    assert tuple(cln.cln_rect[0])[:4] == (1, 2.0, 1.0, 1000.0)
    again = _load(_rewrite(cln), function_tmpdir / "again")
    np.testing.assert_array_equal(again.node_prop, cln.node_prop)
    np.testing.assert_array_equal(again.cln_rect, cln.cln_rect)


BHE_ROW = [1, 0.5, 1000.0, 1.0, 0.01, 0.6, 100.0]


def _bhe_text(transport):
    text = (
        "1 -1 0 72 0 0 3 1 BHEDETAIL SAVECLNCON 37\n"
        "CONSTANT 3\n" + _free(*NODE3) + _free(*GWC3) + _free(BHE_ROW) + "CONSTANT 1\n"
        "CONSTANT 5.0\n"
    )
    if transport:  # DLX, ATXY (IDISP=1), CONC and TEMP
        text += "CONSTANT 0.0\nCONSTANT 0.0\nCONSTANT 5.0\nCONSTANT 60.0\n"
    return text


@pytest.mark.parametrize("bct", [True, False], ids=["bct", "nobct"])
def test_cln_bhe_hand_file_loads_and_rewrites(function_tmpdir, bct):
    def model(ws, free=True):
        return _disu(ws, heat=bct)

    cln = _load(_bhe_text(bct), function_tmpdir, model=model)
    assert cln.bhe
    assert [float(v) for v in tuple(cln.cln_circ[0])] == pytest.approx(BHE_ROW)
    text = _rewrite(cln)
    assert "BHEDETAIL" in text.splitlines()[1]
    again = _load(text, function_tmpdir / "again", model=model)
    np.testing.assert_array_equal(again.cln_circ, cln.cln_circ)


def test_cln_printiaja_hand_file_loads_and_rewrites(function_tmpdir):
    text = "OPTIONS PRINTIAJA\n" + Y_HAND_FREE.split("\n", 1)[1]
    cln = _load(text, function_tmpdir)
    assert cln.printiaja
    out = _rewrite(cln)
    assert out.splitlines()[1].split() == ["OPTIONS", "PRINTIAJA"]
    assert _load(out, function_tmpdir / "again").printiaja


def test_cln_gwc_disu_hand_file_loads_and_rewrites(function_tmpdir):
    """CLN-GW connections on DISU (3I10,3F10.3,I10), fixed format."""
    text = (
        _i10(1, -1, 0, 72, 0, 0, 3, 1)
        + "CONSTANT 3\n"
        + "".join(_fixed_node(r) for r in NODE3)
        + "".join(_fixed_gwc(r) for r in GWC3)
        + _i10(1)[:-1]
        + _f10(0.5, 1000.0)
        + "\nCONSTANT 1\nCONSTANT 5.0\n"
    )
    cln = _load(text, function_tmpdir, free=False)
    assert cln.cln_gwc.dtype.names[:2] == ("ifnod", "igwnod")
    np.testing.assert_array_equal(cln.cln_gwc["igwnod"], [2, 4, 6])
    again = _load(_rewrite(cln), function_tmpdir / "again", free=False)
    np.testing.assert_array_equal(again.cln_gwc, cln.cln_gwc)


# -------------------------------------------------- comment lines, OPTIONS (A3)

COMMENTS_HAND = (
    "# heading\n"
    "  OPTIONS PRINTIAJA\n"
    "1 -1 0 0 0 0 2 1 RECTANGULAR 1 GENERAL_SEC 1 2 # words not read\n"
    "CONSTANT 3\n"
    "# before the node records\n"
    "1 2 1 0 10.0 -1.0 1.57 0 0\n"
    "# between node records\n"
    "2 1 1 0 10.0 -2.0 1.57 0 0\n"
    "3 3 1 0 10.0 -3.0 1.57 0 0\n"
    "# before the CLN-GW records\n"
    "1 2 0 0.0 10.0 1.0 0\n"
    "#\n"
    "3 6 0 0.0 10.0 1.0 0\n"
    "# before the conduit record\n"
    "1 0.5 1000.0\n"
    "# before the rectangular record\n"
    "1 2.0 1.0 1000.0\n"
    "# before the general section\n"
    "1 1000.0\n"
    "# between the table rows\n"
    "0.0 0.0 0.0 0.0\n"
    "1.0 2.0 3.0 4.0\n"
    "CONSTANT 1\n"
    "CONSTANT 5.0\n"
)


def test_cln_comment_lines_and_options_blanks(function_tmpdir):
    """Only a "#" in column 1 starts a comment line (URDCOM); OPTIONS may
    follow blanks (URWORD)."""
    cln = _load(COMMENTS_HAND, function_tmpdir)
    assert cln.printiaja
    assert (cln.ncln, cln.nclngwc, cln.nrectyp, cln.ngenshptyp) == (1, 2, 1, 1)
    np.testing.assert_array_equal(cln.node_prop["ishape"], [2, 1, 3])
    np.testing.assert_array_equal(cln.node_prop["felev"], [-1.0, -2.0, -3.0])
    np.testing.assert_array_equal(cln.cln_gwc["igwnod"], [2, 6])
    assert tuple(cln.cln_rect[0])[:4] == (1, 2.0, 1.0, 1000.0)
    assert cln.cln_gen[0][0] == 1
    np.testing.assert_array_equal(cln.cln_gen[0][2], [[0, 0, 0, 0], [1, 2, 3, 4]])


def test_cln_options_separated_by_commas(function_tmpdir):
    """URWORD also separates the OPTIONS words at commas
    ("OPTIONS,PRINTIAJA", utl7u1.f :52-54)."""
    head = "# CLN network written by hand\n"
    assert Y_HAND_FREE.startswith(head)
    text = Y_HAND_FREE.replace(head, head + "OPTIONS,PRINTIAJA\n")
    cln = _load(text, function_tmpdir)
    assert cln.printiaja and not cln.transient and not cln.processccf
    assert cln.clncon == Y_CLNCON
    assert _rewrite(cln).splitlines()[1].split() == ["OPTIONS", "PRINTIAJA"]


def test_cln_gravity_viscosity_precision(function_tmpdir):
    """GRAVITY and VISCOSITY are written with nine significant digits: the
    single precision value USG-T keeps (REAL GRAV, VISK, gmodules.f :195,
    read with F30.0) is exact; more digits of a double are not kept
    (declared limit), and a second load and write keeps the same values."""
    ml = _disu(function_tmpdir)
    grav, visk = 9.80665012345, 1.78712345678e-6  # 12 significant digits
    cln = _network(ml, grav=grav, visk=visk)
    text = _rewrite(cln)
    words = text.splitlines()[1].split()
    written = [float(words[words.index(k) + 1]) for k in ("GRAVITY", "VISCOSITY")]
    np.testing.assert_array_equal(np.float32(written), np.float32([grav, visk]))
    assert written == [float(f"{grav:.9G}"), float(f"{visk:.9G}")]
    again = _load(text, function_tmpdir / "again")
    assert [again.grav, again.visk] == written
    twice = _load(_rewrite(again), function_tmpdir / "twice")
    assert [twice.grav, twice.visk] == written


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"grav": 9.81}, "GRAVITY is given without VISCOSITY"),
        ({"visk": 1.0e-6}, "VISCOSITY is given without GRAVITY"),
        ({"grav": 9.81, "visk": 1.0e-6}, None),
        ({}, None),
    ],
    ids=["gravity", "viscosity", "both", "neither"],
)
def test_cln_gravity_or_viscosity_alone_warns(function_tmpdir, kw, match):
    """GRAVITY or VISCOSITY alone: UserWarning (USG-T 2.8.1 and 2.7.0
    stopped with such a file in the probes); the package is written as
    given."""
    ml = _disu(function_tmpdir)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cln = _network(ml, **kw)
    alone = [w for w in caught if "given without" in str(w.message)]
    if match is None:
        assert alone == []
    else:
        assert len(alone) == 1 and alone[0].category is UserWarning
        assert match in str(alone[0].message)
    words = _rewrite(cln).splitlines()[1].split()
    assert ("GRAVITY" in words) == ("grav" in kw)
    assert ("VISCOSITY" in words) == ("visk" in kw)


# -------------------------------------------------- guards (A6, R2)


def test_cln_rect_fixed_format_rejected(function_tmpdir):
    """USG-T 2.8.1 and 2.7.0 stop on a rectangular section in fixed format
    (cln2props1.f :106, :114, :121; probe case a6_rect_fixed). The file
    loads; FloPy does not write it."""
    text = (
        _i10(1, -1, 0, 72, 0, 0, 3, 1)[:-1]
        + " RECTANGULAR 1\n"
        + "CONSTANT 3\n"
        + "".join(_i10(*r[:4])[:-1] + _f10(*r[4:7]) + _i10(*r[7:]) for r in RECT_NODES)
        + "".join(_fixed_gwc(r) for r in GWC3)
        + _i10(1)[:-1]
        + _f10(0.5, 1000.0)
        + "\n"
        + _i10(1)[:-1]
        + _f10(2.0, 1.0, 1000.0)
        + "\nCONSTANT 1\nCONSTANT 5.0\n"
    )
    cln = _load(text, function_tmpdir, free=False)
    assert cln.nrectyp == 1
    cln.fn_path = str(function_tmpdir / "out.cln")
    with pytest.raises(NotImplementedError, match="RECTANGULAR"):
        cln.write_file()
    assert not (function_tmpdir / "out.cln").exists()
    # the same package writes with BAS FREE
    cln.parent.free_format_input = True
    cln.write_file()
    assert (function_tmpdir / "out.cln").exists()


@pytest.mark.parametrize("shape", ["rect", "gen"])
@pytest.mark.parametrize("itype", [1, 2])
def test_cln_bhe_shape_type_above_nconduityp(function_tmpdir, shape, itype):
    """With BHEDETAIL and heat, USG-T reads BHEPROP(NCONDUITYP, 4) with the
    type of every CLN node, whatever its shape (glo2btnu1.f :5487, :5519,
    :5547-5550): a rectangular or general type above NCONDUITYP gave
    different CLN temperatures from run to run (probe cases r2_rect2_bhe
    and r2_gen2_bhe). Type 1 uses the circular row 1."""
    ml = _disu(function_tmpdir, heat=True)
    ishape = 2 if shape == "rect" else 3
    kw = {"nrectyp": 2, "cln_rect": [[1, 2.0, 1.0, 1e3], [2, 2.0, 1.0, 1e3]]}
    if shape == "gen":
        table = [[0.0, 0.0, 0.0, 0.0], [1.0, 2.0, 4.0, 2.0]]
        kw = {
            "ngenshptyp": 2,
            "ngentabrows": 2,
            "cln_gen": [(1, 1e3, table), (2, 1e3, table)],
        }
    cln = MfUsgCln(
        ml,
        ncln=1,
        iclnnds=-1,
        nndcln=3,
        nclngwc=3,
        node_prop=[[i, ishape, itype, 0, 10.0, 0.5, 1.57, 0, 0] for i in (1, 2, 3)],
        cln_gwc=GWC3,
        cln_circ=[BHE_ROW],
        bhe=True,
        dll=0.0,
        dlm=0.0,
        conc=[5.0, 60.0],
        unitnumber=list(UNITS_HEAT),
        **kw,
    )
    if itype == 1:
        cln.write_file()
        assert Path(cln.fn_path).exists()
        return
    with pytest.raises(NotImplementedError, match="BHEDETAIL"):
        cln.write_file()
    assert not Path(cln.fn_path).exists()
    # without heat BHEPROP is not used
    ml.remove_package("BCT")
    MfUsgBct(ml, **BCT_KW)
    ml.remove_package("CLN")
    cln = MfUsgCln(
        ml,
        ncln=1,
        iclnnds=-1,
        nndcln=3,
        nclngwc=3,
        node_prop=[[i, ishape, itype, 0, 10.0, 0.5, 1.57, 0, 0] for i in (1, 2, 3)],
        cln_gwc=GWC3,
        cln_circ=[BHE_ROW],
        bhe=True,
        dll=0.0,
        dlm=0.0,
        conc=[5.0],
        unitnumber=list(UNITS_HEAT),
        **kw,
    )
    cln.write_file()
    assert Path(cln.fn_path).exists()


# -------------------------------------------------- F1: negative unit (A5)


def _f1_record(form, value):
    if form == "fixed":
        return f"{-55:10d}{value:10d}{'(FREE)':20s}{-1:10d}\n"
    return f"EXTERNAL -55 {value} (FREE) -1\n"


def _f1_case(name, form):
    """(model factory, CLN text, getter, constant) with the array `name`
    read with a negative unit."""
    rec = lambda v: _f1_record(form, v)  # noqa: E731
    base = _free(*NODE3) + _free(*GWC3) + "1 0.5 1000.0\n"
    if name == "nndcln":
        return (
            _disu,
            "1 -1 0 0 0 0 3 1\n" + rec(3) + base + "CONSTANT 1\nCONSTANT 5.0\n",
            lambda c: c.nndcln.array,
            3,
        )
    if name in ("iac_cln", "ja_cln"):
        iac = rec(2) if name == "iac_cln" else "INTERNAL 1 (FREE) -1\n2 2 2\n"
        ja = rec(1) if name == "ja_cln" else "INTERNAL 1 (FREE) -1\n1 2 2 1 3 2\n"
        return (
            _disu,
            "0 3 0 0 0 0 3 1\n6\n" + iac + ja + base + "CONSTANT 1\nCONSTANT 5.0\n",
            lambda c: getattr(c, name).array,
            2 if name == "iac_cln" else 1,
        )
    if name == "ibound":
        return (
            _disu,
            "1 -1 0 0 0 0 3 1\nCONSTANT 3\n" + base + rec(1) + "CONSTANT 5.0\n",
            lambda c: c.ibound.array,
            1,
        )
    if name == "icbund":

        def model(ws, free=True):
            ml = _disu(ws)
            MfUsgBct(ml, **{**BCT_KW, "icbndflg": 0})
            return ml

        return (
            model,
            "1 -1 0 0 0 0 3 1\nCONSTANT 3\n"
            + base
            + "CONSTANT 1\nCONSTANT 5.0\n"
            + rec(1)
            + "CONSTANT 0.0\nCONSTANT 0.0\nCONSTANT 5.0\n",
            lambda c: c.icbund.array,
            1,
        )
    assert name == "ib0"
    return (
        _disu,
        "OPTIONS TRANSIENT\n1 -1 0 0 0 0 3 1\nCONSTANT 3\n"
        + base
        + "CONSTANT 1\nCONSTANT 5.0\n"
        + "         1         0         0\n"
        + rec(2),
        lambda c: c.transient_ibound[0]["ib0"],
        2,
    )


F1_ARRAYS = ["nndcln", "iac_cln", "ja_cln", "ibound", "icbund", "ib0"]


@pytest.mark.parametrize("form", ["fixed", "external"])
@pytest.mark.parametrize("name", F1_ARRAYS)
def test_cln_int_array_negative_unit_is_constant(function_tmpdir, name, form):
    """U1DINT sets the array to ICNSTNT and does not read the unit; FloPy
    does the same with a UserWarning and rewrites it as CONSTANT."""
    model, text, get, value = _f1_case(name, form)
    with pytest.warns(UserWarning, match="negative unit"):
        cln = _load(text, function_tmpdir, model=model)
    np.testing.assert_array_equal(np.ravel(get(cln)), value)
    out = _rewrite(cln)
    if name != "ib0":  # the NIB0 list is always written INTERNAL
        line = next(ln for ln in out.splitlines() if f"#{name}" in ln)
        assert line.split()[:2] == ["CONSTANT", str(value)]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        again = _load(out, function_tmpdir / "again", model=model)
    assert not [w for w in caught if "negative unit" in str(w.message)]
    np.testing.assert_array_equal(np.ravel(get(again)), value)


class _NoPosition:
    """A file object without tell and seek."""

    def __init__(self, f):
        self._f = f
        self.name = f.name

    def readline(self):
        return self._f.readline()

    def read(self, *args):
        return self._f.read(*args)

    def close(self):
        self._f.close()


@pytest.mark.parametrize("negative", [False, True], ids=["plain", "negative_unit"])
def test_cln_load_object_without_position(function_tmpdir, negative):
    """The control record is read once and given back to Util2d.load: no
    tell or seek is needed."""
    text = Y_HAND_FREE
    if negative:
        text = text.replace("CONSTANT 1\n", _f1_record("fixed", 1))
    path = Path(function_tmpdir) / "h.cln"
    path.write_text(text)
    ml = _disu(function_tmpdir / "load")
    with open(path) as f, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cln = MfUsgCln.load(_NoPosition(f), ml)
    assert cln.clncon == Y_CLNCON
    np.testing.assert_array_equal(cln.ibound.array.ravel(), [1, 1, 1, 1])
    np.testing.assert_array_equal(cln.nndcln.array.ravel(), [2, 2, 2])


def test_cln_sharp_ddf_rejected_zetanode(function_tmpdir):
    """ISHARP != 0 with CLN stays refused (ZETANODE clips the saved
    interface elevation of the groundwater cells, probe p1_zetanode):
    before writing, and when loading with DDF listed before
    CLN in the name file."""
    ml = _disu(function_tmpdir)
    _ncln0(ml)
    ddf = MfUsgDdf(ml, isharp=1, hsea=5.0)
    with pytest.raises(NotImplementedError, match="ZETANODE"):
        ddf.write_file()
    assert not Path(ddf.fn_path).exists()
    ml.remove_package("DDF")
    ml.write_input()
    ws = Path(function_tmpdir)
    (ws / "m.ddf").write_text(" 1000.0 1025.0 35.0 0 0 1\n 5.0 0\nCONSTANT 0.0\n")
    nam = [
        ln
        for ln in (ws / "m.nam").read_text().splitlines(True)
        if not ln.startswith("CLN")
    ]
    cln = [
        ln for ln in (ws / "m.nam").read_text().splitlines(True) if ln.startswith("CLN")
    ]
    assert len(cln) == 1
    (ws / "m.nam").write_text("".join(nam) + "DDF  152  m.ddf\n" + cln[0])
    with pytest.raises(NotImplementedError, match="ZETANODE"):
        MfUsg.load("m.nam", model_ws=str(ws), check=False)


# ------------------------------------------------- fixed columns (B1)


@pytest.mark.parametrize(
    "field, kind, value",
    [
        ("        20", "F", 0.02),  # three implied decimals
        ("       500", "F", 0.5),
        ("     -1250", "F", -1.25),
        ("      20.0", "F", 20.0),  # the decimal point wins
        ("        2.", "F", 2.0),
        ("       5E2", "F", 0.5),  # implied decimals, then the exponent
        ("     1.0+1", "F", 10.0),  # exponent without a letter
        ("  -1.5D-01", "F", -0.15),
        ("  1. 5    ", "F", 1.5),  # blanks are ignored
        ("          ", "F", 0.0),  # a blank field is 0
        ("", "F", 0.0),  # short record: padded with blanks
        ("    1    2", "I", 12),
        ("        -3", "I", -3),
        ("          ", "I", 0),
    ],
)
def test_cln_fixed_field_rules(field, kind, value):
    from flopy.mfusg.mfusgcln import _fixed_fields

    values, rest = _fixed_fields(field, kind, "probe")
    assert values == [pytest.approx(value, rel=1e-15)] and rest == ""


@pytest.mark.parametrize("field, kind", [("  1.5     ", "I"), ("    abc   ", "F")])
def test_cln_fixed_field_rejected(field, kind):
    from flopy.mfusg.mfusgcln import _fixed_fields

    with pytest.raises(ValueError, match="probe: field 1"):
        _fixed_fields(field, kind, "probe")


@pytest.mark.parametrize(
    "field, kind, match",
    [
        ("    1,    ", "I", "has a comma: FloPy does not implement"),
        ("   5.0,   ", "F", "has a comma: FloPy does not implement"),
        ("\t        5", "I", "has a tab"),
        ("   5.0\t   ", "F", "has a tab"),
    ],
    ids=["comma_i", "comma_f", "tab_i", "tab_f"],
)
def test_cln_fixed_field_comma_or_tab_rejected(field, kind, match):
    """A comma ends a fixed format field in Fortran; FloPy does not
    implement that rule and rejects the record, also with a tab."""
    from flopy.mfusg.mfusgcln import _fixed_fields

    with pytest.raises(ValueError, match=f"probe: field 1 '.*' {match}"):
        _fixed_fields(field, kind, "probe")


def test_cln_fixed_record_with_comma_rejected(function_tmpdir):
    """A comma in the FLENGW field of a fixed format CLN-GW record."""
    record = _fixed_gwc(GWC_Y[0])
    assert Y_HAND_FIXED.count(record) == 1
    text = Y_HAND_FIXED.replace(record, record[:40] + "   10.0,  " + record[50:])
    with pytest.raises(ValueError, match=r"property record: field 5 .* has a comma"):
        _load(text, function_tmpdir, free=False)


# fixed format CLN as USG-T reads it: GRAVITY after column 80, FLENG and
# FELEV of node 2 without a blank between them, FELEV of node 3 and FRAD
# without a decimal point, FSKIN and FLENG of connection 2 joined
B1_HAND_FIXED = (
    "# CLN written by hand, fixed columns\n"
    + _i10(1, -1, 0, 72, 0, 0, 3, 1)[:-1]
    + " GRAVITY 9.81\n"
    + "CONSTANT 3\n"
    + _fixed_node(NODE3[0])
    + _i10(2, 1, 0)[:-1]
    + "1.0000E+015.0000E-01"
    + _f10(1.57)
    + _i10(0, 0)
    + _i10(3, 1, 0)[:-1]
    + _f10(10.0)
    + "        20"
    + _f10(1.57)
    + _i10(0, 0)
    + _fixed_gwc(GWC3[0])
    + _i10(2, 4, 0)[:-1]
    + "0.0000E+001.0000E+01"
    + _f10(1.0)
    + _i10(0)
    + _fixed_gwc(GWC3[2])
    + _i10(1)[:-1]
    + "       500"
    + _f10(1000.0)
    + "\nCONSTANT 1\nCONSTANT 5.0\n"
)
B1_FELEV = [0.5, 0.5, 0.02]


def _check_b1(cln):
    np.testing.assert_allclose(cln.node_prop["fleng"], [10.0, 10.0, 10.0])
    np.testing.assert_allclose(cln.node_prop["felev"], B1_FELEV, rtol=1e-6)
    np.testing.assert_allclose(cln.cln_gwc["flengw"], [10.0, 10.0, 10.0])
    np.testing.assert_allclose(cln.cln_gwc["faniso"], [1.0, 1.0, 1.0])
    np.testing.assert_allclose(cln.cln_circ["frad"], [0.5])
    assert cln.grav == pytest.approx(9.81)


def test_cln_fixed_columns_hand_file_loads_and_rewrites(function_tmpdir):
    cln = _load(B1_HAND_FIXED, function_tmpdir, free=False)
    _check_b1(cln)
    again = _load(_rewrite(cln), function_tmpdir / "again", free=False)
    _check_b1(again)
    np.testing.assert_array_equal(again.node_prop, cln.node_prop)
    np.testing.assert_array_equal(again.cln_gwc, cln.cln_gwc)


def test_cln_free_format_reads_words_control(function_tmpdir):
    """Control: with BAS FREE the same FELEV token 20 is 20."""
    text = (
        "1 -1 0 72 0 0 3 1\nCONSTANT 3\n"
        + _free(*NODE3[:2], [3, 1, 0, 10.0, 20, 1.57, 0, 0])
        + _free(*GWC3)
        + "1 0.5 1000.0\nCONSTANT 1\nCONSTANT 5.0\n"
    )
    cln = _load(text, function_tmpdir, free=True)
    np.testing.assert_allclose(cln.node_prop["felev"], [0.5, 0.5, 20.0])


def test_cln_fixed_columns_rect_and_general_types(function_tmpdir):
    """(I10,3F10.3), (I10,F10.3) and (4F10.3) without decimal points."""
    nodes = [[1, 2, 1, 0, 10.0, 0.5, 1.57, 0, 0], [2, 3, 1, 0, 10.0, 0.5, 1.57, 0, 0]]
    text = (
        _i10(1, -1, 0, 0, 0, 0, 2, 1)[:-1]
        + " RECTANGULAR 1 GENERAL_SEC 1 2\n"
        + "CONSTANT 2\n"
        + "".join(_i10(*r[:4])[:-1] + _f10(*r[4:7]) + _i10(*r[7:]) for r in nodes)
        + "".join(_fixed_gwc(r) for r in GWC3[:2])
        + _i10(1)[:-1]
        + _f10(0.5, 1000.0)
        + "\n"
        + _i10(1)[:-1]
        + "      2000      1000   1000000\n"
        + _i10(1)[:-1]
        + "   1000000\n"
        + "         0         0         0         0\n"
        + "      1000      2000      3000      4000\n"
        + "CONSTANT 1\nCONSTANT 5.0\n"
    )
    cln = _load(text, function_tmpdir, free=False)
    np.testing.assert_allclose(
        list(cln.cln_rect[0])[:4], [1, 2.0, 1.0, 1000.0], rtol=1e-6
    )
    assert cln.cln_gen[0][1] == pytest.approx(1000.0)
    np.testing.assert_allclose(cln.cln_gen[0][2], [[0, 0, 0, 0], [1, 2, 3, 4]])


# GENERAL_SEC: three vertical nodes of general section type 1
GEN_NODES = [[i, 3, 1, 1, 10.0, 1.0, 0.0, 0, 0] for i in (1, 2, 3)]
GEN_TABLE = [[0.0, 0.0, 0.0, 0.0], [0.2, 0.08, 0.6, 0.4], [0.4, 0.16, 1.2, 0.4]]


def _gen(ml, conduitk=500.0):
    return MfUsgCln(
        ml,
        ncln=1,
        iclnnds=-1,
        nndcln=3,
        nclngwc=3,
        node_prop=GEN_NODES,
        cln_gwc=GWC3,
        cln_circ=[[1, 0.25, 500.0]],
        ngenshptyp=1,
        ngentabrows=3,
        cln_gen=[(1, conduitk, GEN_TABLE)],
        strt=5.0,
        unitnumber=list(UNITS),
    )


def _gen_hand_fixed(conduitk=500.0):
    return (
        _i10(1, -1, 0, 72, 0, 0, 3, 1)[:-1]
        + " GENERAL_SEC 1 3\n"
        + "CONSTANT 3\n"
        + "".join(_i10(*r[:4])[:-1] + _f10(*r[4:7]) + _i10(*r[7:]) for r in GEN_NODES)
        + "".join(_fixed_gwc(r) for r in GWC3)
        + _i10(1)[:-1]
        + _f10(0.25, 500.0)
        + "\n"
        + _i10(1)[:-1]
        + _f10(conduitk)
        + "\n"
        + "".join(_f10(*row) + "\n" for row in GEN_TABLE)
        + "CONSTANT 1\nCONSTANT 5.0\n"
    )


@pytest.mark.parametrize("free", [True, False], ids=["free", "fixed"])
def test_cln_general_sec_written_and_read_again(function_tmpdir, free):
    """In fixed format GENERAL_SEC is written in 10-column fields, as USG-T
    reads it ((I10,F10.3) and (4F10.3), cln2props1.f :167-184); the written
    file is read again with the same values."""
    from flopy.mfusg.mfusgcln import _fixed_fields

    text = _rewrite(_gen(_disu(function_tmpdir, free=free)))
    if not free:
        lines = text.splitlines()
        i = lines.index(f"{1:10d}{500.0:10.2e}")
        assert _fixed_fields(lines[i], "IF", "probe") == ([1, 500.0], "")
        for line, row in zip(lines[i + 1 : i + 4], GEN_TABLE):
            values, rest = _fixed_fields(line, "FFFF", "probe")
            np.testing.assert_allclose(values, row, rtol=1e-6)
            assert rest == ""
    again = _load(text, function_tmpdir / "again", free=free)
    assert again.cln_gen[0][0] == 1
    assert again.cln_gen[0][1] == pytest.approx(500.0)
    np.testing.assert_allclose(again.cln_gen[0][2], GEN_TABLE, rtol=1e-6)


def test_cln_fixed_nja_cln_reads_columns(function_tmpdir):
    """NJA_CLN (I10): blanks inside the field are ignored (1 0 is 10)."""
    text = (
        _i10(0, 4, 0, 72, 0, 0, 3, 1)
        + "       1 0\n"
        + "INTERNAL 1 (FREE) -1\n"
        + " ".join(map(str, Y_IAC))
        + "\nINTERNAL 1 (FREE) -1\n"
        + " ".join(map(str, Y_JA))
        + "\n"
        + "".join(_fixed_node(r) for r in NODE4)
        + "".join(_fixed_gwc(r) for r in GWC_Y)
        + _i10(1)[:-1]
        + _f10(0.5, 1000.0)
        + "\nCONSTANT 1\nCONSTANT 5.0\n"
    )
    cln = _load(text, function_tmpdir, free=False)
    assert cln.nja_cln == 10
    np.testing.assert_array_equal(np.ravel(cln.ja_cln.array), Y_JA)


def _b1_model_files(ws, free, cln_first):
    """Model files with the B1 hand CLN file (fixed) or its free control;
    CLN listed before or after BAS6 in the name file."""
    ml = _disu(ws, free=free)
    _ncln0(ml)
    ml.write_input()
    ws = Path(ws)
    if free:
        (ws / "m.cln").write_text(
            "1 -1 0 72 0 0 3 1\nCONSTANT 3\n"
            + _free(*NODE3[:2], [3, 1, 0, 10.0, 20, 1.57, 0, 0])
            + _free(*GWC3)
            + "1 0.5 1000.0\nCONSTANT 1\nCONSTANT 5.0\n"
        )
    else:
        (ws / "m.cln").write_text(B1_HAND_FIXED)
    nam = (ws / "m.nam").read_text().splitlines(True)
    cln = [ln for ln in nam if ln.startswith("CLN")]
    rest = [ln for ln in nam if not ln.startswith("CLN")]
    if cln_first:
        i = next(k for k, ln in enumerate(rest) if ln.startswith("BAS6"))
        nam = rest[:i] + cln + rest[i:]
    else:
        nam = rest + cln
    (ws / "m.nam").write_text("".join(nam))
    order = [ln.split()[0] for ln in nam if ln.split()[:1] in (["CLN"], ["BAS6"])]
    assert order == (["CLN", "BAS6"] if cln_first else ["BAS6", "CLN"])


@pytest.mark.parametrize("cln_first", [True, False], ids=["cln_first", "bas_first"])
@pytest.mark.parametrize("free", [True, False], ids=["free", "fixed"])
def test_cln_format_follows_bas_in_name_file(function_tmpdir, free, cln_first):
    """IFREFM is the FREE option of BAS, also when CLN comes first in the
    name file (BAS not loaded yet: its options line is read)."""
    _b1_model_files(function_tmpdir, free, cln_first)
    m = MfUsg.load("m.nam", model_ws=str(function_tmpdir), check=False)
    felev = m.cln.node_prop["felev"]
    np.testing.assert_allclose(felev, [0.5, 0.5, 20.0] if free else B1_FELEV, rtol=1e-6)


@pytest.mark.parametrize("cln_first", [True, False], ids=["cln_first", "bas_first"])
def test_cln_format_from_bas_file_not_loaded(function_tmpdir, cln_first):
    """BAS6 in the name file but not loaded (load_only): its options line."""
    _b1_model_files(function_tmpdir, False, cln_first)
    m = MfUsg.load(
        "m.nam", model_ws=str(function_tmpdir), check=False, load_only=["disu", "cln"]
    )
    assert m.get_package("BAS6") is None
    np.testing.assert_allclose(m.cln.node_prop["felev"], B1_FELEV, rtol=1e-6)


@pytest.mark.parametrize("free_input", [True, False], ids=["default", "fixed"])
def test_cln_format_without_bas(function_tmpdir, free_input):
    """No BAS package and no name file: model.free_format_input, the format
    FloPy writes with (True for a new model)."""
    path = Path(function_tmpdir) / "h.cln"
    text = (
        _i10(1, -1, 0, 72, 0, 0, 3, 1)
        + "CONSTANT 3\n"
        + "".join(_fixed_node(r) for r in NODE3[:2])
        + _i10(3, 1, 0)[:-1]
        + _f10(10.0)
        + "        20"
        + _f10(1.57)
        + _i10(0, 0)
        + "".join(_fixed_gwc(r) for r in GWC3)
        + _i10(1)[:-1]
        + _f10(0.5, 1000.0)
        + "\nCONSTANT 1\nCONSTANT 5.0\n"
    )
    path.write_text(text)
    assert MfUsg(modelname="m").free_format_input
    m = _disu(Path(function_tmpdir) / "m")
    m.remove_package("BAS6")
    assert m.get_package("BAS6") is None
    m.free_format_input = free_input
    cln = MfUsgCln.load(str(path), m)
    assert cln.node_prop["felev"][2] == pytest.approx(20.0 if free_input else 0.02)


@pytest.mark.parametrize("cln_first", [True, False], ids=["cln_first", "bas_first"])
def test_cln_format_bas_options_separated_by_commas(function_tmpdir, cln_first):
    """BAS options separated by a comma ("PRINTTIME,FREE") give free
    format, as URWORD (utl7u1.f :52-54) and MfUsgBas.load read them, also
    with CLN before BAS in the name file."""
    _b1_model_files(function_tmpdir, True, cln_first)
    path = Path(function_tmpdir) / "m.bas"
    lines = path.read_text().splitlines(True)
    i = next(k for k, ln in enumerate(lines) if not ln.startswith("#"))
    assert lines[i].split() == ["UNSTRUCTURED", "FREE"]
    lines[i] = "UNSTRUCTURED PRINTTIME,FREE\n"
    path.write_text("".join(lines))
    m = MfUsg.load("m.nam", model_ws=str(function_tmpdir), check=False)
    assert m.bas6.ifrefm
    np.testing.assert_allclose(m.cln.node_prop["felev"], [0.5, 0.5, 20.0], rtol=1e-6)


def _words_records(path, nfield, start, count):
    lines = [ln for ln in Path(path).read_text().splitlines() if ln[:1] != "#"]
    return [
        [float(w) for w in ln.split()[:nfield]] for ln in lines[start : start + count]
    ]


@pytest.mark.parametrize(
    "rel",
    [
        "mfusg_test/03A_conduit_unconfined/ex3A.nam",
        "mfusg_test/03B_conduit_unconfined/ex3B.nam",
        "mfusg_test/03C_conduit_unconfined/ex3C.nam",
        "mfusg_test/03D_conduit_unconfined/ex3D.nam",
        "mfusg_transport/Ex3_CLN_Conduit/Conduit/Conduit.nam",
        "mfusg_transport/Ex3_CLN_Conduit/Dispersion/Conduit_Dispersion.nam",
    ],
)
def test_cln_fixed_examples_columns_equal_words(example_data_path, rel):
    """Control: the fixed format examples have aligned columns with decimal
    points, so reading them by columns gives the values read as words."""
    nam = example_data_path / rel
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = MfUsg.load(
            nam.name,
            model_ws=str(nam.parent),
            check=False,
            load_only=["dis", "bas6", "cln"],
        )
    assert not m.bas6.ifrefm
    c = m.cln
    path = next(nam.parent.glob("*.cln"))
    n, ng, nt = int(c.nclnnds), c.nclngwc, c.nconduityp
    nodes = _words_records(path, 6, 2, n)
    gwc = _words_records(path, 8, 2 + n, ng)
    circ = _words_records(path, 3, 2 + n + ng, nt)
    np.testing.assert_allclose([list(r)[:6] for r in c.node_prop.tolist()], nodes)
    np.testing.assert_allclose([list(r)[:8] for r in c.cln_gwc.tolist()], gwc)
    np.testing.assert_allclose([list(r)[:3] for r in c.cln_circ.tolist()], circ)


def test_cln_fixed_item1_blank_field_reads_zero(function_tmpdir):
    """Item 1 by columns (8I10): a blank ICLNCB field is 0, not a missing
    word (read by words the later values would move one place)."""
    item1 = _i10(1, -1, 0, 72, 0, 0, 3, 1)
    item1 = item1[:20] + " " * 10 + item1[30:]
    text = (
        item1
        + "CONSTANT 3\n"
        + "".join(_fixed_node(r) for r in NODE3)
        + "".join(_fixed_gwc(r) for r in GWC3)
        + _i10(1)[:-1]
        + _f10(0.5, 1000.0)
        + "\nCONSTANT 1\nCONSTANT 5.0\n"
    )
    cln = _load(text, function_tmpdir, free=False)
    assert (cln.ncln, cln.iclnnds, cln.nclngwc, cln.nconduityp) == (1, -1, 3, 1)


def test_cln_fixed_bhe_circular_record_by_columns(function_tmpdir):
    """With BHEDETAIL the conduit record is (I10,6F10.3): a BHE field
    without a decimal point has three implied decimals."""
    row = _i10(1)[:-1] + _f10(*BHE_ROW[1:6]) + "    100000\n"
    text = (
        _i10(1, -1, 0, 72, 0, 0, 3, 1)[:-1]
        + " BHEDETAIL SAVECLNCON 37\n"
        + "CONSTANT 3\n"
        + "".join(_fixed_node(r) for r in NODE3)
        + "".join(_fixed_gwc(r) for r in GWC3)
        + row
        + "CONSTANT 1\nCONSTANT 5.0\n"
    )
    cln = _load(text, function_tmpdir, free=False)
    assert cln.bhe
    assert [float(v) for v in tuple(cln.cln_circ[0])] == pytest.approx(BHE_ROW)


def test_cln_transient_counters_follow_bas_in_name_file(function_tmpdir):
    """OPTIONS TRANSIENT counters (3I10) with CLN before a fixed format BAS
    in the name file: a blank field is NIB1 = 0, so the node is NIBM1."""
    _b1_model_files(function_tmpdir, free=False, cln_first=True)
    path = function_tmpdir / "m.cln"
    head, rest = path.read_text().split("\n", 1)
    path.write_text(
        head
        + "\nOPTIONS TRANSIENT\n"
        + rest
        + "         0"
        + " " * 10
        + "         1\n3\n"
    )
    m = MfUsg.load(
        "m.nam",
        model_ws=str(function_tmpdir),
        check=False,
        load_only=["disu", "bas6", "cln"],
    )
    assert list(m.cln.transient_ibound[0]) == ["ibm1"]


# ----------------------------------------- binary and DPIN real arrays (B2)

STRT_B2 = [7.123456789012, 6.5, 4.75]
B2_TRANSPORT = {"dll": 0.0, "dlm": 0.0, "conc": [5.0, 60.0]}
# BCT data that make USG-T read SPTLRCT, ZODRW and FODRW of the CLN nodes
B2_DECAY_BCT = {
    "izod": 1,
    "ifod": 1,
    "chaindecay": True,
    "nparent": [0],
    "jparent": [0],
    "spatialreact": True,
    "sptlrct": [0],
    "zodrw": 0.0,
    "fodrw": 0.0,
}
B2_DECAY_CLN = {"sptlrct": 0.0, "zodrw": 0.0, "fodrw": 0.0}


def _write_bin(path, values, double=False):
    """U1DREL / U1DREL8 binary input: header KSTP KPER PERTIM TOTIM TEXT
    NSTRT NNDLAY ILAY (times REAL*8 with double) and the values."""
    prec = np.float64 if double else np.float32
    head = np.dtype(
        [
            ("kstp", "<i4"),
            ("kper", "<i4"),
            ("pertim", prec),
            ("totim", prec),
            ("text", "S16"),
            ("nstrt", "<i4"),
            ("nndlay", "<i4"),
            ("ilay", "<i4"),
        ]
    )
    with open(path, "wb") as f:
        np.array(
            [(1, 1, 0.0, 0.0, b"            HEAD", 1, len(values), 1)], head
        ).tofile(f)
        np.asarray(values, dtype=prec).tofile(f)


def _b2_text(arrays, free=True):
    """NCLN = 1, 3 nodes; arrays are the records from IBOUND on."""
    if free:
        head = (
            "1 -1 0 72 0 0 3 1\nCONSTANT 3\n"
            + _free(*NODE3)
            + _free(*GWC3)
            + "1 0.5 1000.0\n"
        )
    else:
        head = (
            _i10(1, -1, 0, 72, 0, 0, 3, 1)
            + "CONSTANT 3\n"
            + "".join(_fixed_node(r) for r in NODE3)
            + "".join(_fixed_gwc(r) for r in GWC3)
            + _i10(1)[:-1]
            + _f10(0.5, 1000.0)
            + "\n"
        )
    return head + arrays


def _b2_model(
    ws, arrays, bins=(), free=True, dpin=False, heat=False, dpout=False, decay=False
):
    """Model files with a hand CLN file; bins are (unit, values, double)
    written as DATA(BINARY) files of the name file. decay: the BCT package
    of B2_DECAY_BCT (with heat)."""
    ws = Path(ws)
    ml = _disu(ws, free=free, heat=heat)
    ml.bas6.double_prec = dpin
    ml.bas6.double_out = dpout
    cln_kw = B2_TRANSPORT if heat else {}
    if decay:
        ml.remove_package("BCT")
        MfUsgBct(ml, **{**BCT_KW, **HEAT, **B2_DECAY_BCT})
        cln_kw = {**cln_kw, **B2_DECAY_CLN}
    _ncln0(ml, **cln_kw)
    ml.write_input()
    (ws / "m.cln").write_text(_b2_text(arrays, free))
    with open(ws / "m.nam", "a") as f:
        for unit, values, double in bins:
            _write_bin(ws / f"b{unit}.bin", values, double)
            f.write(f"DATA(BINARY)  {unit}  b{unit}.bin\n")


def _b2_load(ws):
    """Only the packages the CLN load needs (BCT for the transport data)."""
    nam = (Path(ws) / "m.nam").read_text().upper().split()
    load_only = [p for p in ("disu", "bas6", "bct", "cln") if p.upper() in nam]
    return MfUsg.load("m.nam", model_ws=str(ws), check=False, load_only=load_only)


def _b2_reload(m, ws):
    """Rewrite in ws and load again: arrays read from a binary file are
    written as text."""
    # OC is not loaded: its outputs must not keep the original files
    m.remove_external(unit=51)
    m.change_model_ws(str(ws))
    m.write_input()
    text = (Path(ws) / "m.cln").read_text()
    assert "-80" not in text and "EXTERNAL" not in text.upper()
    return _b2_load(ws)


@pytest.mark.parametrize(
    "free, record",
    [(True, "EXTERNAL -80 1.0\n"), (False, "       -80       1.0(FREE)    -1\n")],
    ids=["external", "fixed_locat"],
)
def test_cln_strt_binary_negative_unit(function_tmpdir, free, record):
    """U1DREL with a negative unit: binary REAL with a header."""
    _b2_model(
        function_tmpdir, "CONSTANT 1\n" + record, [(80, STRT_B2, False)], free=free
    )
    m = _b2_load(function_tmpdir)
    assert m.cln.strt.dtype == np.float32
    np.testing.assert_array_equal(m.cln.strt.array.ravel(), np.float32(STRT_B2))
    again = _b2_reload(m, function_tmpdir / "again")
    np.testing.assert_array_equal(again.cln.strt.array.ravel(), np.float32(STRT_B2))


def test_cln_strt_binary_multiplier_not_applied(function_tmpdir):
    """U1DREL returns after the binary data: CNSTNT 3 is not applied."""
    _b2_model(function_tmpdir, "CONSTANT 1\nEXTERNAL -80 3.0\n", [(80, STRT_B2, False)])
    with pytest.warns(UserWarning, match="multiplier 3.0 is not applied"):
        m = _b2_load(function_tmpdir)
    np.testing.assert_array_equal(m.cln.strt.array.ravel(), np.float32(STRT_B2))


@pytest.mark.parametrize("binary", [True, False], ids=["binary", "text"])
def test_cln_strt_dpin_double_precision(function_tmpdir, binary):
    """U1DREL8 with BAS DPIN: REAL*8 binary (header with REAL*8 times) or
    text, kept as float64 and written with 17 digits."""
    if binary:
        arrays, bins = "CONSTANT 1\nEXTERNAL -80 1.0\n", [(80, STRT_B2, True)]
    else:
        arrays = "CONSTANT 1\nINTERNAL 1.0 (FREE) -1\n 7.123456789012 6.5 4.75\n"
        bins = []
    _b2_model(function_tmpdir, arrays, bins, dpin=True)
    m = _b2_load(function_tmpdir)
    assert m.bas6.double_prec and m.cln.strt.dtype == np.float64
    np.testing.assert_array_equal(m.cln.strt.array.ravel(), STRT_B2)
    again = _b2_reload(m, function_tmpdir / "again")
    np.testing.assert_array_equal(again.cln.strt.array.ravel(), STRT_B2)


@pytest.mark.parametrize(
    "record, match",
    [
        ("OPEN/CLOSE b80.bin 1.0 (BINARY) -1\n", "OPEN/CLOSE"),
        ("EXTERNAL 80 1.0 (BINARY) -1\n", "positive unit"),
    ],
    ids=["open_close", "positive_unit"],
)
def test_cln_strt_binary_without_negative_unit_rejected(function_tmpdir, record, match):
    """U1DREL reads binary data only through a negative unit."""
    _b2_model(function_tmpdir, "CONSTANT 1\n" + record, [(80, STRT_B2, False)])
    with pytest.raises(ValueError, match=match):
        _b2_load(function_tmpdir)


@pytest.mark.parametrize("name", ["dll", "dlm", "sptlrct", "zodrw", "fodrw"])
def test_cln_transport_arrays_binary_dpin(function_tmpdir, name):
    """A real transport array (U1DREL, REAL, multiplier not applied) and
    CONC (U1DREL8 with DPIN) from binary files. DLM, SPTLRCT, ZODRW and
    FODRW are read as DLL; SPTLRCT, ZODRW and FODRW with BCT CHAINDECAY,
    SPATIALREACT, IZOD=1 and IFOD=1 (load and write only)."""
    values = [0.1, 0.2, 0.3]
    conc = [1.000000000001, 2.5, 3.25]
    decay = name not in ("dll", "dlm")
    order = ["dll", "dlm"] + (["sptlrct", "zodrw", "fodrw"] if decay else [])
    records = dict.fromkeys(order, "CONSTANT 0.0\n")
    records[name] = "EXTERNAL -81 3.0\n"
    arrays = (
        "CONSTANT 1\nCONSTANT 5.0\n"
        + "".join(records[k] for k in order)
        + "EXTERNAL -82 1.0\n"
        + ("CONSTANT 0.0\n" if decay else "")  # SPTLRCT of the temperature
        + "CONSTANT 60.0\n"
    )
    _b2_model(
        function_tmpdir,
        arrays,
        [(81, values, False), (82, conc, True)],
        dpin=True,
        heat=True,
        decay=decay,
    )
    with pytest.warns(UserWarning, match="multiplier 3.0 is not applied"):
        m = _b2_load(function_tmpdir)
    array = getattr(m.cln, name)
    if decay:
        array = array[0][0] if name == "sptlrct" else array[0]
    assert array.dtype == np.float32
    np.testing.assert_array_equal(array.array.ravel(), np.float32(values))
    for other in order:
        if other != name:
            first = getattr(m.cln, other)
            first = first if other in ("dll", "dlm") else first[0]
            first = first[0] if other == "sptlrct" else first
            np.testing.assert_array_equal(first.array.ravel(), 0.0)
    assert m.cln.conc[0].dtype == np.float64 and m.cln.conc[1].dtype == np.float64
    np.testing.assert_array_equal(m.cln.conc[0].array.ravel(), conc)
    np.testing.assert_array_equal(m.cln.conc[1].array.ravel(), 60.0)


@pytest.mark.parametrize("dpin", [True, False], ids=["dpin", "single"])
def test_cln_strt_conc_precision_follows_bas(function_tmpdir, dpin):
    """Built after BAS: strt and conc are REAL*8 input with DPIN."""
    ml = _disu(function_tmpdir, heat=True)
    ml.bas6.double_prec = dpin
    cln = _ncln0(ml, **B2_TRANSPORT)
    dtype = np.float64 if dpin else np.float32
    assert cln.strt.dtype == dtype and cln.conc[0].dtype == dtype
    assert cln.dll.dtype == np.float32


# ------------------------------------------------------ engine (requires_usgt)


def _run(ml, cln_text=None, extra_nam="", outputs=("m.clnhd", "m.hds")):
    skip = ("CLN",) if cln_text is not None else ()
    ml.write_input(
        SelPackList=[p.name[0] for p in ml.packagelist if p.name[0] not in skip]
    )
    ws = Path(ml.model_ws)
    if cln_text is not None:
        (ws / "m.cln").write_text(cln_text)
    if extra_nam:
        with open(ws / "m.nam", "a") as f:
            f.write(extra_nam)
    success, buff = ml.run_model(silent=True, report=True)
    assert success and any("normal termination" in str(b).lower() for b in buff)
    return [(ws / name).read_bytes() for name in outputs]


def _cln_heads(data):
    """Values of the last CLN head record (header: NCLNNDS, 1, 1)."""
    n = int(np.frombuffer(data[32:36], "<i4")[0])
    return np.frombuffer(data[-4 * n :], "<f4")


@requires_usgt
@pytest.mark.parametrize("free", [True, False], ids=["free", "fixed"])
def test_cln_engine_network(function_tmpdir, free):
    """Y network: FloPy = hand-written file; other connectivity changes the
    heads; the same network given as NCLN = 0 with IA/JA gives the same
    heads."""
    ml = _disu(function_tmpdir / "flopy", free=free, exe=USGT_EXE)
    _network(ml)
    flopy_out = _run(ml)
    ml = _disu(function_tmpdir / "hand", free=free, exe=USGT_EXE)
    _network(ml)
    hand = _run(ml, cln_text=Y_HAND_FREE if free else Y_HAND_FIXED)
    assert flopy_out == hand
    ml = _disu(function_tmpdir / "chain", free=free, exe=USGT_EXE)
    _network(ml, clncon=[[1, 2], [2, 3], [3, 4]])
    other = _run(ml)
    assert not np.allclose(_cln_heads(other[0]), _cln_heads(flopy_out[0]))
    ml = _disu(function_tmpdir / "ncln0", free=free, exe=USGT_EXE)
    _ncln0(ml)
    same = _run(ml)
    np.testing.assert_allclose(
        _cln_heads(same[0]), _cln_heads(flopy_out[0]), rtol=0, atol=1e-5
    )


@requires_usgt
@pytest.mark.parametrize("free", [True, False], ids=["free", "fixed"])
def test_cln_engine_ncln0(function_tmpdir, free):
    """NCLN = 0 on a DIS row (structured CLN-GW records): the hand-written
    file (negative diagonal JA) = FloPy; a removed connection changes the
    heads; the same line as NCLN = 1, ICLNNDS < 0 gives the same heads."""
    iac, ja = [2, 3, 2], [1, 2, 2, 1, 3, 3, 2]

    def model(ws):
        return _dis(ws, free=free, exe=USGT_EXE)

    ml = model(function_tmpdir / "flopy")
    _ncln0(ml, iac, ja, NODE3, GWC3_DIS)
    flopy_out = _run(ml)
    if free:
        hand_text = (
            "0 3 0 72 0 0 3 1\n7\nINTERNAL 1 (FREE) -1\n2 3 2\n"
            "INTERNAL 1 (FREE) -1\n-1 2 -2 1 3 -3 2\n"
            + _free(*NODE3)
            + _free(*GWC3_DIS)
            + "1 0.5 1000.0\nCONSTANT 1\nCONSTANT 5.0\n"
        )
    else:
        gwc = "".join(_i10(*r[:5])[:-1] + _f10(*r[5:8]) + _i10(r[8]) for r in GWC3_DIS)
        hand_text = (
            _i10(0, 3, 0, 72, 0, 0, 3, 1)
            + _i10(7)
            + "INTERNAL 1 (3I10) -1\n"
            + _i10(*iac)
            + "INTERNAL 1 (7I10) -1\n"
            + _i10(-1, 2, -2, 1, 3, -3, 2)
            + "".join(_fixed_node(r) for r in NODE3)
            + gwc
            + _i10(1)[:-1]
            + _f10(0.5, 1000.0)
            + "\nCONSTANT 1\nCONSTANT 5.0\n"
        )
    ml = model(function_tmpdir / "hand")
    _ncln0(ml, iac, ja, NODE3, GWC3_DIS)
    assert _run(ml, cln_text=hand_text) == flopy_out
    ml = model(function_tmpdir / "cut")
    _ncln0(ml, [2, 2, 1], [1, 2, 2, 1, 3], NODE3, GWC3_DIS)
    other = _run(ml)
    assert not np.allclose(_cln_heads(other[0]), _cln_heads(flopy_out[0]))
    ml = model(function_tmpdir / "linear")
    MfUsgCln(
        ml,
        ncln=1,
        iclnnds=-1,
        nndcln=3,
        node_prop=NODE3,
        nclngwc=3,
        cln_gwc=GWC3_DIS,
        cln_circ=CIRC,
        strt=5.0,
        unitnumber=list(UNITS),
    )
    np.testing.assert_allclose(
        _cln_heads(_run(ml)[0]), _cln_heads(flopy_out[0]), rtol=0, atol=1e-5
    )


def _rect(ml, width=2.0):
    return MfUsgCln(
        ml,
        ncln=1,
        iclnnds=-1,
        nndcln=3,
        node_prop=RECT_NODES,
        nclngwc=3,
        cln_gwc=GWC3,
        cln_circ=CIRC,
        nrectyp=1,
        cln_rect=[[1, width, 1.0, 1000.0]],
        strt=5.0,
        unitnumber=list(UNITS),
    )


@requires_usgt
def test_cln_engine_rect(function_tmpdir):
    ml = _disu(function_tmpdir / "flopy", exe=USGT_EXE)
    _rect(ml)
    flopy_out = _run(ml)
    ml = _disu(function_tmpdir / "hand", exe=USGT_EXE)
    _rect(ml)
    assert _run(ml, cln_text=RECT_HAND) == flopy_out
    ml = _disu(function_tmpdir / "wide", exe=USGT_EXE)
    _rect(ml, width=4.0)
    assert not np.allclose(_cln_heads(_run(ml)[0]), _cln_heads(flopy_out[0]))


def _bhe(ml, bhe=True):
    return MfUsgCln(
        ml,
        ncln=1,
        iclnnds=-1,
        nndcln=3,
        node_prop=NODE3,
        nclngwc=3,
        cln_gwc=GWC3,
        cln_circ=[BHE_ROW] if bhe else CIRC,
        bhe=bhe,
        strt=5.0,
        dll=0.0,
        dlm=0.0,
        conc=[5.0, 60.0],
        unitnumber=list(UNITS_HEAT),
    )


@requires_usgt
def test_cln_engine_bhe(function_tmpdir):
    """BHEDETAIL with heat (MCOMP=1 and IHEAT=1, IDISP=1): FloPy = hand;
    without BHEDETAIL the matrix temperatures change."""
    outs = ("m.clncn", "m.con", "m.clnhd")
    ml = _disu(function_tmpdir / "flopy", exe=USGT_EXE, heat=True)
    _bhe(ml)
    flopy_out = _run(ml, outputs=outs)
    ml = _disu(function_tmpdir / "hand", exe=USGT_EXE, heat=True)
    _bhe(ml)
    assert _run(ml, cln_text=_bhe_text(True), outputs=outs) == flopy_out
    ml = _disu(function_tmpdir / "nobhe", exe=USGT_EXE, heat=True)
    _bhe(ml, bhe=False)
    assert _run(ml, outputs=outs)[1] != flopy_out[1]


@requires_usgt
@pytest.mark.parametrize("option", [True, False], ids=["printiaja", "none"])
def test_cln_engine_printiaja(function_tmpdir, option):
    """PRINTIAJA prints IA_CLN and NJA_CLN of the network to the listing."""
    ml = _disu(function_tmpdir, exe=USGT_EXE)
    _network(ml, printiaja=option)
    _run(ml)
    lines = (Path(function_tmpdir) / "m.list").read_text().splitlines()
    heads = [k for k, ln in enumerate(lines) if "IA_CLN IS BELOW" in ln]
    if not option:
        assert heads == []
        return
    assert len(heads) == 1
    assert [int(v) for v in lines[heads[0] + 1].split()] == [1, 3, 7, 9, 11]
    assert lines[heads[0] + 2].split()[-1] == "10"  # NJA_CLN


@requires_usgt
def test_cln_engine_options_separated_by_commas(function_tmpdir):
    """OPTIONS,PRINTIAJA: USG-T prints IA_CLN; FloPy reads PRINTIAJA and
    the file it writes gives the same heads and prints the same IA_CLN."""
    ws = Path(function_tmpdir) / "hand"
    ml = _disu(ws, exe=USGT_EXE)
    _network(ml)
    ml.write_input()
    head = "# CLN network written by hand\n"
    (ws / "m.cln").write_text(Y_HAND_FREE.replace(head, head + "OPTIONS,PRINTIAJA\n"))
    hand, flopy_out, m = _engine_hand_vs_flopy(ws)
    assert m.cln.printiaja and flopy_out == hand
    for d in (ws, ws / "flopy"):
        lines = (d / "m.list").read_text().splitlines()
        heads = [k for k, ln in enumerate(lines) if "IA_CLN IS BELOW" in ln]
        assert len(heads) == 1
        assert [int(v) for v in lines[heads[0] + 1].split()] == [1, 3, 7, 9, 11]


@requires_usgt
@pytest.mark.parametrize("form", ["fixed", "external"])
def test_cln_engine_int_negative_unit(function_tmpdir, form):
    """CLN IBOUND read with a negative unit (a binary file of zeros is in
    the name file): the engine uses the constant; the file FloPy loads and
    rewrites gives the same heads; constant 0 changes them."""
    ws = Path(function_tmpdir) / "hand"
    text = Y_HAND_FREE.replace("CONSTANT 1\n", _f1_record(form, 1))
    nam = "DATA(BINARY)  55  m.ib.bin\n"

    def hand_run(ws, text):
        ml = _disu(ws, exe=USGT_EXE)
        _network(ml)
        ws.mkdir(parents=True, exist_ok=True)
        (ws / "m.ib.bin").write_bytes(np.zeros(4, np.int32).tobytes())
        return _run(ml, cln_text=text, extra_nam=nam)

    hand = hand_run(ws, text)
    with pytest.warns(UserWarning, match="negative unit"):
        m2 = MfUsg.load("m.nam", model_ws=str(ws), check=False)
    m2.change_model_ws(str(function_tmpdir / "load"))
    rewritten = _rewrite(m2.get_package("CLN"))
    ml = _disu(function_tmpdir / "flopy", exe=USGT_EXE)
    _network(ml)
    assert _run(ml, cln_text=rewritten) == hand
    zero = hand_run(
        Path(function_tmpdir) / "zero",
        text.replace(_f1_record(form, 1), _f1_record(form, 0)),
    )
    assert zero[0] != hand[0]


# ------------------------------------------- engine: fixed columns and B2


def _engine_hand_vs_flopy(ws, outputs=("m.hds", "m.clnhd")):
    """Runs the hand-written model files in ws as they are, and a copy in
    ws/flopy where only the CLN file is written by FloPy after loading it.
    Returns the outputs of both runs and the loaded model."""
    ws = Path(ws)
    out = ws / "flopy"
    out.mkdir()
    for path in ws.iterdir():
        if path.is_file():
            shutil.copy(path, out / path.name)
    nam = (ws / "m.nam").read_text().upper().split()
    load_only = [p for p in ("disu", "dis", "bas6", "bct", "cln") if p.upper() in nam]
    m = MfUsg.load(
        "m.nam", model_ws=str(ws), check=False, exe_name=USGT_EXE, load_only=load_only
    )
    runs = []
    for d in (ws, out):
        m.change_model_ws(str(d))
        if d == out:
            m.cln.write_file()
        success, buff = m.run_model(silent=True, report=True)
        assert success and any("normal termination" in str(b).lower() for b in buff)
        runs.append([(d / name).read_bytes() for name in outputs])
    return runs[0], runs[1], m


def _clnhd(path, double=False):
    h = HeadFile(
        str(path), text="cln heads", precision="double" if double else "single"
    )
    return np.ravel(h.get_data())


@requires_usgt
def test_cln_engine_fixed_columns(function_tmpdir):
    """FELEV and FRAD without a decimal point and joined fields: FloPy
    writes what USG-T read from the hand-written file (same heads); FELEV
    20.0 instead of 0.020 changes the CLN heads. GRAVITY or VISCOSITY
    alone stopped both engines (division by VISK or by the square root of
    GRAV, cln2props1.f :278, :379), so VISCOSITY is added."""
    for name in ("hand", "felev20"):
        _b1_model_files(function_tmpdir / name, free=False, cln_first=False)
        path = function_tmpdir / name / "m.cln"
        text = path.read_text()
        assert text.count(" GRAVITY 9.81\n") == 1
        path.write_text(
            text.replace(" GRAVITY 9.81\n", " GRAVITY 9.81 VISCOSITY 1.0E-6\n")
        )
    hand, flopy_out, m = _engine_hand_vs_flopy(function_tmpdir / "hand")
    assert flopy_out == hand
    np.testing.assert_allclose(m.cln.node_prop["felev"], B1_FELEV, rtol=1e-6)
    path = function_tmpdir / "felev20" / "m.cln"
    text = path.read_text()
    assert text.count("        20") == 1
    path.write_text(text.replace("        20", "      20.0"))
    other, _, _ = _engine_hand_vs_flopy(function_tmpdir / "felev20")
    assert not np.allclose(
        _clnhd(function_tmpdir / "felev20" / "m.clnhd"),
        _clnhd(function_tmpdir / "hand" / "m.clnhd"),
    )


@requires_usgt
def test_cln_engine_general_sec_fixed(function_tmpdir):
    """GENERAL_SEC in fixed format: the file FloPy writes gives the heads
    of the hand-written file; another CONDUITK changes the CLN heads."""
    ml = _disu(function_tmpdir / "flopy", free=False, exe=USGT_EXE)
    _gen(ml)
    flopy_out = _run(ml)
    ml = _disu(function_tmpdir / "hand", free=False, exe=USGT_EXE)
    _gen(ml)
    assert _run(ml, cln_text=_gen_hand_fixed()) == flopy_out
    ml = _disu(function_tmpdir / "k50", free=False, exe=USGT_EXE)
    _gen(ml, conduitk=50.0)
    other = _run(ml)
    assert not np.allclose(_cln_heads(other[0]), _cln_heads(flopy_out[0]))


B2_IBOUND = "INTERNAL 1 (FREE) -1\n -1 1 1\n"  # node 1: strt is its head
B2_IBOUND_FIXED = (
    "        71         1(3I5)                         -1\n   -1    1    1\n"
)


@requires_usgt
@pytest.mark.parametrize(
    "case",
    ["external", "fixed_locat", "multiplier", "dpin_binary", "dpin_text"],
)
def test_cln_engine_strt_binary_and_dpin(function_tmpdir, case):
    """The constant-head CLN node keeps strt: FloPy writes the values
    USG-T read from the binary file (without the multiplier) or with DPIN
    (REAL*8, saved with DPOUT), and the engine gives the same heads."""
    dpin = case.startswith("dpin")
    free = case != "fixed_locat"
    record = {
        "external": "EXTERNAL -80 1.0\n",
        "fixed_locat": "       -80       1.0(FREE)    -1\n",
        "multiplier": "EXTERNAL -80 3.0\n",
        "dpin_binary": "EXTERNAL -80 1.0\n",
        "dpin_text": "INTERNAL 1.0 (FREE) -1\n 7.123456789012 6.5 4.75\n",
    }[case]
    bins = [] if case == "dpin_text" else [(80, STRT_B2, dpin)]
    ws = function_tmpdir / "hand"
    _b2_model(
        ws,
        (B2_IBOUND if free else B2_IBOUND_FIXED) + record,
        bins,
        free=free,
        dpin=dpin,
        dpout=dpin,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hand, flopy_out, _ = _engine_hand_vs_flopy(ws)
    assert flopy_out == hand
    heads = _clnhd(ws / "m.clnhd", double=dpin)
    expected = STRT_B2[0] if dpin else np.float32(STRT_B2[0])
    assert heads[0] == expected


@requires_usgt
def test_cln_engine_strt_binary_sensitivity(function_tmpdir):
    """Another value in the binary file changes the CLN heads."""
    heads = []
    for name, first in (("a", STRT_B2[0]), ("b", 8.0)):
        ws = function_tmpdir / name
        _b2_model(
            ws, B2_IBOUND + "EXTERNAL -80 1.0\n", [(80, [first, 6.5, 4.75], False)]
        )
        _engine_hand_vs_flopy(ws)
        heads.append(_clnhd(ws / "m.clnhd"))
    assert heads[1][0] == 8.0 and not np.allclose(heads[0], heads[1])


def test_cln_and_dpf_with_classic_bas(function_tmpdir):
    """MfUsgCln and MfUsgDpf with the classic ModflowBas, which has no
    double_prec or double_io: single precision, written and read again."""
    from flopy.mfusg import MfUsgBcf, MfUsgDpf
    from flopy.modflow import ModflowBas

    ml = MfUsg(modelname="cb", model_ws=function_tmpdir, structured=True)
    ModflowDis(ml, nlay=1, nrow=10, ncol=10, top=0.0, botm=-10.0)
    ModflowBas(ml, ibound=1, strt=10.0)
    MfUsgBcf(ml)
    MfUsgDpf(ml)
    MfUsgCln(
        ml,
        ncln=1,
        iclnnds=-1,
        nndcln=2,
        nclngwc=2,
        node_prop=[
            [1, 1, 0, 10.0, 0.0, 1.57, 0, 0],
            [2, 1, 0, 10.0, -20.0, 1.57, 0, 0],
        ],
        cln_gwc=[[1, 1, 5, 5, 0, 0, 10.0, 1.0, 0], [2, 1, 5, 6, 0, 0, 10.0, 1.0, 0]],
        cln_circ=[[1, 0.5, 3.23e10]],
        strt=[10.0, 30.0],
    )
    assert MfUsgDpf._hnewim_dtype(ml) == np.float32
    ml.write_input()

    m2 = MfUsg.load("cb.nam", model_ws=function_tmpdir, check=False)
    cln = m2.get_package("CLN")
    assert cln is not None and cln.strt.array.dtype == np.float32
    np.testing.assert_allclose(cln.strt.array.ravel(), [10.0, 30.0])
