"""MfUsgDpt (USG-T DPT): output units IDPTCB and IDPTCON, the format of the
IDPTCON file, the A-W check against the BCT package and the decay rates of
option 4 that USG-T reads and does not apply.

Contract from GWT2DPTU1 (USG-T 2.8.1 gwt2dptu1.f):

- item 1 is read as 7I10 or free (60-75); IDPTCB and IDPTCON are assigned
  only there;
- IDPTCON > 0 writes the immobile concentration on that unit as the name
  file opened it (2392-2430 DIS, 2590-2629 DISU); 0 or negative writes
  nothing; with BCT MULTIFILE the engine writes <root><species>_DPT.CON on
  its own unit instead and IDPTCON is only a flag;
- the IDPTCON file is REAL*8 binary with DPOUT or DPIO (glo2basu1.f
  173-182), single-precision binary when the OC has no CONC SAVE FORMAT,
  and text otherwise;
- IDPTCB > 0 writes the cell-by-cell budget on that unit (1581-1582,
  1654-1660), < 0 prints it in the listing.

Name files and DPT files used as controls are written by hand from that
contract, never by the FloPy writer. Engine tests (requires_usgt) compare a
run against a hand-written control under the same executable.
"""

import hashlib
import io
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

from autotest.conftest import get_example_data_path
from autotest.usgt_exe import USGT_EXE, requires_usgt
from flopy.mbase import run_model
from flopy.mfusg import (
    MfUsg,
    MfUsgBas,
    MfUsgBct,
    MfUsgDisU,
    MfUsgDpt,
    MfUsgLpf,
    MfUsgOc,
    MfUsgSms,
)
from flopy.modflow import ModflowBas, ModflowOc
from flopy.utils import Util3d

EX4 = get_example_data_path() / "mfusg_transport" / "Ex4_Dual_Domain"
SENTINEL = "SENTINEL DPT FILE\n"
DPT = {"phif": 0.4, "prsityim": 0.2, "ddtr": 0.05, "concim": 0.0}
BCT = {
    "itrnsp": 1,
    "mcomp": 1,
    "prsity": 0.2,
    "idisp": 1,
    "dl": 0.0,
    "dt": 0.0,
    "diffnc": 0.0,
    "conc": 10.0,
}
BCT_AW = {
    "aw_adsorb": True,
    "iarea_fn": 4,
    "ikawi_fn": 1,
    "awarea_x2": 0.0,
    "awarea_x1": 0.0,
    "awarea_x0": 50.0,
    "alangaw": 0.01,
    "blangaw": 0.1,
}
DPT_AW = {
    "aw_adsorbim": True,
    "iarea_fnim": 4,
    "ikawi_fnim": 1,
    "awarea_x2im": 0.0,
    "awarea_x1im": 0.0,
    "awarea_x0im": 50.0,
    "alangawim": 0.01,
    "blangawim": 0.1,
}
MULTI = {"mcomp": 2, "conc": [10.0, 20.0], "crootname": "mroot"}

# name-file entries every model of this file has (by hand)
NAM_PACKAGES = [
    ("LIST", 2, "m.list"),
    ("DISU", 11, "m.disu"),
    ("BAS6", 13, "m.bas"),
    ("LPF", 15, "m.lpf"),
    ("SMS", 32, "m.sms"),
    ("BCT", 150, "m.bct"),
    ("OC", 14, "m.oc"),
]
NAM_DPT = ("DPT", 158, "m.dpt")
NAM_OUT = [("DATA(BINARY)", 51, "m.hds"), ("DATA(BINARY)", 55, "m.con")]


def _model(
    ws, bct=None, lpf_ipakcb=0, budget=False, cspcfm=None, free=True, external=None
):
    """DISU of 5 nodes in one layer, one period of 10 d in 2 steps."""
    ml = MfUsg(
        modelname="m",
        model_ws=str(ws),
        structured=False,
        exe_name=USGT_EXE,
        external_path=external,
    )
    MfUsgDisU(
        ml,
        nodes=5,
        nlay=1,
        njag=13,
        iac=np.array([2, 3, 3, 3, 2]),
        ja=np.array([0, 1, 1, 0, 2, 2, 1, 3, 3, 2, 4, 4, 3]),
        ivsd=0,
        cl12=5.0,
        fahl=100.0,
        top=10.0,
        bot=0.0,
        area=100.0,
        nper=1,
        perlen=10.0,
        nstp=2,
        steady=False,
    )
    MfUsgBas(ml, ibound=1, strt=9.5, ifrefm=free)
    hk = np.array([1.0, 1.1, 1.2, 1.3, 1.4])  # not constant: external if asked
    MfUsgLpf(ml, laytyp=0, hk=hk, ss=1.0e-3, ipakcb=lpf_ipakcb)
    MfUsgSms(ml, linmeth=1)
    MfUsgBct(ml, **{**BCT, **(bct or {})})
    words = ["save head", "save concentration"]
    if budget:
        words += ["save budget", "print budget"]
    MfUsgOc(ml, stress_period_data={(0, 1): words}, cspcfm=cspcfm)
    return ml


def _write(ml):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        ml.write_input()


def _nam_entries(path):
    """(type, unit, name) of each entry of a name file, comments left out."""
    out = []
    for line in Path(path).read_text().splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            ftype, unit, name = line.split()[:3]
            out.append((ftype, int(unit), name))
    return out


def _data_entries(path):
    return [e for e in _nam_entries(path) if e[0].startswith("DATA")]


def _hand_nam(extra, before_dpt):
    """A name file by hand: the packages, then ``extra`` before or after DPT."""
    rows = list(NAM_PACKAGES)
    rows += list(extra) + [NAM_DPT] if before_dpt else [NAM_DPT] + list(extra)
    rows += NAM_OUT
    return "".join(f"{t:<14s}{u:>5d}  {n}\n" for t, u, n in rows)


def _hand_dpt(ipakcb, idptcon, concim=0.0):
    """Item 1 (7I10), then PHIF PRSITYIM DDTTR CONCIM (gwt2dptu1.f 60-75,
    one component, no sorption, no decay, no A-W)."""
    head = "".join(f"{v:10d}" for v in (ipakcb, idptcon, 1, 0, 0, 0, 0))
    vals = (0.4, 0.2, 0.05, concim)
    return head + "\n" + "".join(f"CONSTANT {v}\n" for v in vals)


def _hand_files(ws, ipakcb, idptcon, extra, before_dpt=True, model_kw=None):
    """Package files written by FloPy, name file and DPT file by hand."""
    ml = _model(ws, **(model_kw or {}))
    MfUsgDpt(ml, unitnumber=158, **DPT)
    _write(ml)
    (Path(ws) / "m.nam").write_text(_hand_nam(extra, before_dpt))
    (Path(ws) / "m.dpt").write_text(_hand_dpt(ipakcb, idptcon))


def _load(ws):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return MfUsg.load("m.nam", model_ws=str(ws), exe_name=USGT_EXE, check=False)


def _snap(folder):
    return {
        p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(Path(folder).rglob("*"))
        if p.is_file()
    }


def _assert_rejected_untouched(dpt, exc, match):
    """write_file raises before opening: the file and a handle stay intact."""
    p = Path(dpt.fn_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(SENTINEL)
    with pytest.raises(exc, match=match):
        dpt.write_file()
    assert p.read_text() == SENTINEL
    buf = io.StringIO("PREFIX\n")
    buf.seek(0, io.SEEK_END)
    pos = buf.tell()
    with pytest.raises(exc, match=match):
        dpt.write_file(f=buf)
    assert not buf.closed and buf.getvalue() == "PREFIX\n" and buf.tell() == pos


# ---------------------------------------------------------- built in memory


@pytest.mark.parametrize(
    "model_kw, dpt_kw, expected",
    [
        ({}, {"idptcon": 33}, [("DATA(BINARY)", 33, "m.cim")]),
        ({"budget": True}, {"ipakcb": 44}, [("DATA(BINARY)", 44, "m.cbc")]),
        (
            {"budget": True},
            {"ipakcb": 44, "idptcon": 33, "filenames": [None, "x.dcb", "x.dim"]},
            [("DATA(BINARY)", 44, "x.dcb"), ("DATA(BINARY)", 33, "x.dim")],
        ),
        (
            {"lpf_ipakcb": 53, "budget": True},
            {"ipakcb": 44},
            [("DATA(BINARY)", 53, "m.cbc"), ("DATA(BINARY)", 44, "m.DPT.cbc")],
        ),
        # the unit of another package: one entry, the one it already has
        (
            {"bct": {"ipakcb": 50}, "budget": True},
            {"ipakcb": 50},
            [("DATA(BINARY)", 50, "m.cbc")],
        ),
        (
            {"lpf_ipakcb": 53, "budget": True},
            {"ipakcb": 53},
            [("DATA(BINARY)", 53, "m.cbc")],
        ),
    ],
    ids=["idptcon", "idptcb", "filenames", "idptcb_after_flow", "bct50", "lpf53"],
)
def test_dpt_units_built_name_file(function_tmpdir, model_kw, dpt_kw, expected):
    ml = _model(function_tmpdir, **model_kw)
    MfUsgDpt(ml, unitnumber=158, **DPT, **dpt_kw)
    _write(ml)
    entries = _nam_entries(function_tmpdir / "m.nam")
    units = [u for _, u, _ in entries]
    assert len(units) == len(set(units))
    for entry in expected:
        assert entry in entries


DPT_TEXT = {
    # case: (dpt kwargs, DPT text by hand, extra name-file entries)
    "zero": ({}, _hand_dpt(0, 0), []),
    "negative": ({"ipakcb": -1, "idptcon": -1}, _hand_dpt(-1, -1), []),
    "idptcon": ({"idptcon": 33}, _hand_dpt(0, 33), [("DATA(BINARY)", 33, "m.cim")]),
    "both": (
        {"ipakcb": 44, "idptcon": 33},
        _hand_dpt(44, 33),
        [("DATA(BINARY)", 44, "m.cbc"), ("DATA(BINARY)", 33, "m.cim")],
    ),
}


def _dpt_values(text):
    """Item 1 integers and the CONSTANT values of a DPT file."""
    lines = text.splitlines()
    head = [int(lines[0][i : i + 10]) for i in range(0, 70, 10)]
    vals = [float(ln.split()[1]) for ln in lines[1:]]
    return head, vals


@pytest.mark.parametrize("case", list(DPT_TEXT))
def test_dpt_units_dpt_file_and_name_file(function_tmpdir, case):
    """The DPT file is the same as before (item 1 in 10 columns, the same
    values); only the name file gains the output entries."""
    kw, hand, extra = DPT_TEXT[case]
    ml = _model(function_tmpdir, budget=True)
    MfUsgDpt(ml, unitnumber=158, **DPT, **kw)
    _write(ml)
    text = (function_tmpdir / "m.dpt").read_text()
    assert text.splitlines()[0] == hand.splitlines()[0]
    assert _dpt_values(text) == _dpt_values(hand)
    assert _data_entries(function_tmpdir / "m.nam") == NAM_OUT + extra


@pytest.mark.parametrize(
    "binflag, cspcfm", [(False, "(10G13.5)"), (True, None)], ids=["text", "binary"]
)
def test_dpt_units_idptcon_registered_before_kept(function_tmpdir, binflag, cspcfm):
    """An IDPTCON output registered before the package is built keeps its
    file name and file type (text is what USG-T writes with CONC SAVE
    FORMAT)."""
    ml = _model(function_tmpdir, cspcfm=cspcfm)
    ml.add_output_file(33, fname="mine.out", binflag=binflag, package="DPT")
    MfUsgDpt(ml, unitnumber=158, idptcon=33, **DPT)
    _write(ml)
    ftype = "DATA(BINARY)" if binflag else "DATA"
    data = _data_entries(function_tmpdir / "m.nam")
    assert [e for e in data if e[1] == 33] == [(ftype, 33, "mine.out")]


def test_dpt_units_rejected_build_registers_nothing(function_tmpdir):
    """A construction that is rejected leaves no output registered."""
    ml = _model(function_tmpdir, bct={"imcomp": 1, "imconc": 2.0}, budget=True)
    with pytest.raises(NotImplementedError):
        MfUsgDpt(ml, unitnumber=158, idptcon=33, ipakcb=44, **DPT, **DPT_AW)
    assert 33 not in ml.output_units
    assert 44 not in ml.output_units


@pytest.mark.parametrize("free", [True, False], ids=["free", "fixed"])
def test_dpt_units_free_and_fixed(function_tmpdir, free):
    """Item 1 cites the units of the name file; no unit is used twice, also
    with an array written to an external file on its own unit."""
    ml = _model(function_tmpdir, budget=True, free=free, external="ext")
    ml.get_package("LPF").hk[0].how = "external"
    MfUsgDpt(ml, unitnumber=158, ipakcb=44, idptcon=33, **DPT)
    _write(ml)
    entries = _nam_entries(function_tmpdir / "m.nam")
    assert any(n.startswith("ext") for _, _, n in entries)
    units = [u for _, u, _ in entries]
    assert len(units) == len(set(units))
    first = (function_tmpdir / "m.dpt").read_text().splitlines()[0]
    head = [int(first[i : i + 10]) for i in range(0, 70, 10)]
    data = {u: n for t, u, n in entries if t.startswith("DATA")}
    assert data.get(head[0]) == "m.cbc"
    assert data.get(head[1]) == "m.cim"


def test_dpt_units_idptcon_package_unit_multifile(function_tmpdir):
    """With MULTIFILE IDPTCON is only a flag: a value equal to the unit of a
    package does not add a second entry with that unit."""
    ml = _model(function_tmpdir, bct=MULTI)
    MfUsgDpt(ml, unitnumber=158, idptcon=13, **{**DPT, "concim": [0.0, 0.0]})
    _write(ml)
    entries = _nam_entries(function_tmpdir / "m.nam")
    assert [e for e in entries if e[1] == 13] == [("BAS6", 13, "m.bas")]


def _dpt_before_oc(ws, bct=None):
    """DPT with IDPTCON = 14 built before the OC package, which has unit 14."""
    ml = _model(ws, bct=bct)
    ml.remove_package("OC")
    concim = [0.0, 0.0] if bct else 0.0
    dpt = MfUsgDpt(ml, unitnumber=158, idptcon=14, **{**DPT, "concim": concim})
    MfUsgOc(ml, stress_period_data={(0, 1): ["save head", "save concentration"]})
    return ml, dpt


@pytest.mark.parametrize("order", ["dpt_after_oc", "dpt_before_oc"])
def test_dpt_units_idptcon_package_unit_rejected(function_tmpdir, order):
    """Without MULTIFILE, IDPTCON = 14 (the OC unit) makes USG-T write on
    the OC file (both engines did not end normally): rejected when written,
    whatever the order the packages are built in, and the name file (written
    after the packages) is not written."""
    if order == "dpt_after_oc":
        ml = _model(function_tmpdir)
        dpt = MfUsgDpt(ml, unitnumber=158, idptcon=14, **DPT)
    else:
        ml, dpt = _dpt_before_oc(function_tmpdir)
    with pytest.raises(ValueError, match="IDPTCON unit 14 is the unit of the OC"):
        _write(ml)
    assert not (function_tmpdir / "m.nam").exists()
    _assert_rejected_untouched(dpt, ValueError, "IDPTCON unit 14")


def test_dpt_units_idptcon_package_unit_before_package_multifile(function_tmpdir):
    """MULTIFILE, DPT with IDPTCON = 14 built before the OC package: the
    name file has each unit once, and unit 14 is the OC file."""
    ml, _ = _dpt_before_oc(function_tmpdir, bct=MULTI)
    _write(ml)
    entries = _nam_entries(function_tmpdir / "m.nam")
    units = [u for _, u, _ in entries]
    assert len(units) == len(set(units))
    assert [e for e in entries if e[1] == 14] == [("OC", 14, "m.oc")]


@pytest.mark.parametrize("idptcon", [44, 55], ids=["idptcb", "mobile_con"])
def test_dpt_units_idptcon_output_unit_not_rejected(function_tmpdir, idptcon):
    """IDPTCON equal to IPAKCB or to the unit of the mobile concentration
    file (outputs, not package units): written, with one entry."""
    ml = _model(function_tmpdir, budget=True)
    MfUsgDpt(ml, unitnumber=158, ipakcb=44, idptcon=idptcon, **DPT)
    _write(ml)
    units = [u for _, u, _ in _nam_entries(function_tmpdir / "m.nam")]
    assert units.count(idptcon) == 1


@pytest.mark.parametrize(
    "idptcon, owner",
    [(15, "LPF"), (11, "DISU"), (2, "LIST")],
    ids=["lpf", "disu", "list"],
)
def test_dpt_units_idptcon_other_unit_rejected(function_tmpdir, idptcon, owner):
    """Without MULTIFILE, IDPTCON equal to the unit of a package other than
    the OC, or of the listing file: not registered, rejected when written,
    and the name file is not written."""
    ml = _model(function_tmpdir)
    dpt = MfUsgDpt(ml, unitnumber=158, idptcon=idptcon, **DPT)
    assert idptcon not in ml.output_units
    with pytest.raises(ValueError, match=f"unit {idptcon} is the unit of the {owner}"):
        _write(ml)
    assert not (function_tmpdir / "m.nam").exists()


def test_dpt_units_idptcon_package_unit_conc_never_saved_rejected(function_tmpdir):
    """IDPTCON = 15 (the LPF unit) and an OC that never saves the
    concentration: USG-T writes nothing on the unit and runs, but the check
    does not look at the OC, so the value is rejected, and the message says
    when the engine writes on the unit."""
    ml = _model(function_tmpdir)
    ml.remove_package("OC")
    MfUsgOc(ml, stress_period_data={(0, 1): ["save head"]})
    dpt = MfUsgDpt(ml, unitnumber=158, idptcon=15, **DPT)
    match = "IDPTCON unit 15 is the unit of the LPF.*when the OC saves the"
    _assert_rejected_untouched(dpt, ValueError, match)


# ------------------------------------------------------- loaded and rewritten


@pytest.mark.parametrize("before_dpt", [True, False], ids=["before", "after"])
@pytest.mark.parametrize(
    "extra, ipakcb, idptcon, expected, cspcfm",
    [
        (
            [("DATA(BINARY)", 33, "m.cim"), ("DATA(BINARY)", 44, "m.dcb")],
            44,
            33,
            {33: ("m.cim", True), 44: ("m.dcb", True)},
            None,
        ),
        # a text IDPTCON file needs CONC SAVE FORMAT in the OC
        ([("DATA", 33, "m.cim")], 0, 33, {33: ("m.cim", False)}, "(10G13.5)"),
    ],
    ids=["binary", "text"],
)
def test_dpt_units_reload_hand_files(
    function_tmpdir, extra, ipakcb, idptcon, expected, cspcfm, before_dpt
):
    """Hand-written name file and DPT file, loaded and written in another
    folder: the entries keep their type, carry no path and are outputs."""
    src, new = function_tmpdir / "src", function_tmpdir / "new"
    kw = {"budget": True, "cspcfm": cspcfm}
    _hand_files(src, ipakcb, idptcon, extra, before_dpt, kw)
    ml = _load(src)
    for unit, (fname, binflag) in expected.items():
        assert unit in ml.output_units
        idx = ml.output_units.index(unit)
        assert ml.output_fnames[idx] == fname
        assert ml.output_binflag[idx] is binflag
        assert unit not in ml.external_units
    ml.change_model_ws(str(new))
    _write(ml)
    data = _data_entries(new / "m.nam")
    for unit, (fname, binflag) in expected.items():
        ftype = "DATA(BINARY)" if binflag else "DATA"
        assert [e for e in data if e[1] == unit] == [(ftype, unit, fname)]


@pytest.mark.parametrize("cspcfm", [None, "(10G13.5)"], ids=["no_format", "format"])
def test_dpt_units_reload_idptcon_without_entry(function_tmpdir, cspcfm):
    """IDPTCON = 33 and no name-file entry for it (USG-T writes fort.33):
    loaded and written in another folder as it was, with no entry 33 and
    no format error."""
    src, new = function_tmpdir / "src", function_tmpdir / "new"
    _hand_files(src, 0, 33, [], model_kw={"cspcfm": cspcfm})
    ml = _load(src)
    assert 33 not in ml.output_units
    ml.change_model_ws(str(new))
    _write(ml)
    assert 33 not in [u for _, u, _ in _nam_entries(new / "m.nam")]
    assert _dpt_values((new / "m.dpt").read_text())[0][1] == 33


def test_dpt_units_reload_idptcon_without_entry_oc_output(function_tmpdir):
    """IDPTCON = 55, the unit of the mobile concentration file, with no
    name-file entry: the OC, loaded before DPT, registered it as its output,
    and DPT leaves that output as it is."""
    src = function_tmpdir / "src"
    _hand_files(src, 0, 55, [])
    rows = list(NAM_PACKAGES) + [NAM_DPT, NAM_OUT[0]]
    (src / "m.nam").write_text("".join(f"{t:<14s}{u:>5d}  {n}\n" for t, u, n in rows))
    ml = _load(src)
    assert 55 in ml.output_units


def test_dpt_units_reload_idptcb_without_entry(function_tmpdir):
    """IDPTCB = 44 and no name-file entry for it: registered as m.cbc on
    load (USG-T writes the budget as binary), and written again."""
    src, new = function_tmpdir / "src", function_tmpdir / "new"
    _hand_files(src, 44, 0, [], model_kw={"budget": True})
    ml = _load(src)
    ml.change_model_ws(str(new))
    _write(ml)
    data = _data_entries(new / "m.nam")
    assert [e for e in data if e[1] == 44] == [("DATA(BINARY)", 44, "m.cbc")]


def test_dpt_units_reload_negative_leaves_foreign_entry(function_tmpdir):
    """IDPTCON = -33 writes nothing: a DATA entry 33 of the name file is not
    taken as the DPT output."""
    src = function_tmpdir / "src"
    _hand_files(src, 0, -33, [("DATA(BINARY)", 33, "other.bin")])
    (src / "other.bin").write_bytes(b"")
    ml = _load(src)
    assert 33 not in ml.output_units
    assert 33 in ml.external_units


def test_dpt_units_reload_idptcon_package_unit_multifile(function_tmpdir):
    """MULTIFILE, IDPTCON = 13 (the BAS6 unit): loaded and written again,
    the name file keeps one entry with unit 13."""
    src, new = function_tmpdir / "src", function_tmpdir / "new"
    ml = _model(src, bct=MULTI)
    MfUsgDpt(ml, unitnumber=158, **{**DPT, "concim": [0.0, 0.0]})
    _write(ml)
    # item 1 by hand (7I10) with IDPTCON = 13; the arrays as written
    lines = (src / "m.dpt").read_text().splitlines(keepends=True)
    head = "".join(f"{v:10d}" for v in (0, 13, 1, 0, 0, 0, 0)) + "\n"
    (src / "m.dpt").write_text(head + "".join(lines[1:]))
    (src / "m.nam").write_text(_hand_nam([], True))
    ml = _load(src)
    ml.change_model_ws(str(new))
    _write(ml)
    entries = _nam_entries(new / "m.nam")
    assert [e for e in entries if e[1] == 13] == [("BAS6", 13, "m.bas")]


def test_dpt_units_reload_idptcon_unit_of_later_package(function_tmpdir):
    """MULTIFILE, IDPTCON = 14 (the OC unit), DPT before OC in the name
    file: OC is loaded after DPT, and the name file keeps only its entry."""
    src, new = function_tmpdir / "src", function_tmpdir / "new"
    ml = _model(src, bct=MULTI)
    MfUsgDpt(ml, unitnumber=158, **{**DPT, "concim": [0.0, 0.0]})
    _write(ml)
    lines = (src / "m.dpt").read_text().splitlines(keepends=True)
    head = "".join(f"{v:10d}" for v in (0, 14, 1, 0, 0, 0, 0)) + "\n"
    (src / "m.dpt").write_text(head + "".join(lines[1:]))
    rows = NAM_PACKAGES[:-1] + [NAM_DPT, NAM_PACKAGES[-1]] + NAM_OUT
    (src / "m.nam").write_text("".join(f"{t:<14s}{u:>5d}  {n}\n" for t, u, n in rows))
    ml = _load(src)
    ml.change_model_ws(str(new))
    _write(ml)
    entries = _nam_entries(new / "m.nam")
    assert [e for e in entries if e[1] == 14] == [("OC", 14, "m.oc")]


@pytest.mark.parametrize("before_dpt", [True, False], ids=["before", "after"])
@pytest.mark.parametrize("ftype", ["DATA(BINARY)", "DATA"], ids=["binary", "text"])
def test_dpt_units_reload_multifile_idptcon_entry_kept(
    function_tmpdir, ftype, before_dpt
):
    """MULTIFILE, IDPTCON = 33 with a DATA entry in the name file (USG-T
    only reads it as a flag): loaded and written in another folder, the
    entry is kept with its name and file type, once."""
    src, new = function_tmpdir / "src", function_tmpdir / "new"
    ml = _model(src, bct=MULTI)
    MfUsgDpt(ml, unitnumber=158, **{**DPT, "concim": [0.0, 0.0]})
    _write(ml)
    lines = (src / "m.dpt").read_text().splitlines(keepends=True)
    head = "".join(f"{v:10d}" for v in (0, 33, 1, 0, 0, 0, 0)) + "\n"
    (src / "m.dpt").write_text(head + "".join(lines[1:]))
    (src / "m.nam").write_text(_hand_nam([(ftype, 33, "v.cim")], before_dpt))
    ml = _load(src)
    idx = ml.output_units.index(33)
    assert ml.output_fnames[idx] == "v.cim"
    assert ml.output_binflag[idx] is (ftype == "DATA(BINARY)")
    ml.change_model_ws(str(new))
    _write(ml)
    entries = _nam_entries(new / "m.nam")
    assert [e for e in entries if e[1] == 33] == [(ftype, 33, "v.cim")]


@pytest.mark.parametrize("stage", ["built", "reload"])
def test_dpt_units_shared_flow_cbc(function_tmpdir, stage):
    """IDPTCB = the cell-by-cell unit of LPF: one entry, owned by LPF."""
    src = function_tmpdir / "src"
    ml = _model(src, lpf_ipakcb=53, budget=True)
    MfUsgDpt(ml, unitnumber=158, ipakcb=53, **DPT)
    _write(ml)
    if stage == "reload":
        ml = _load(src)
        ml.change_model_ws(str(function_tmpdir / "new"))
        _write(ml)
    ws = Path(ml.model_ws)
    assert [e for e in _data_entries(ws / "m.nam") if e[1] == 53] == [
        ("DATA(BINARY)", 53, "m.cbc")
    ]


# -------------------------------------------------- format of the IDPTCON file


@pytest.mark.parametrize(
    "bas, cspcfm, binflag, ok",
    [
        (None, None, True, True),
        (None, None, False, False),
        (None, "(10G13.5)", False, True),
        (None, "(10G13.5)", True, False),
        ("double_out", "(10G13.5)", True, True),
        ("double_out", "(10G13.5)", False, False),
        ("double_io", "(10G13.5)", True, True),
        ("double_io", None, False, False),
    ],
    ids=[
        "binary",
        "text_without_format",
        "text_with_format",
        "binary_with_format",
        "dpout_binary",
        "dpout_text",
        "dpio_binary",
        "dpio_text",
    ],
)
def test_dpt_units_idptcon_format(function_tmpdir, bas, cspcfm, binflag, ok):
    """The IDPTCON entry must have the type the engine writes; otherwise
    the run stops, so the write is rejected before the file is opened."""
    ml = _model(function_tmpdir, cspcfm=cspcfm)
    if bas is not None:
        setattr(ml.get_package("BAS6"), bas, True)
    dpt = MfUsgDpt(ml, unitnumber=158, idptcon=77, **DPT)
    ml.add_output_file(77, fname="m.cim", binflag=binflag, package="DPT")
    if ok:
        dpt.write_file()
        assert (function_tmpdir / "m.dpt").exists()
    else:
        _assert_rejected_untouched(dpt, ValueError, "IDPTCON|idptcon")


@pytest.mark.parametrize("binflag", [True, False], ids=["binary", "text"])
@pytest.mark.parametrize(
    "bas_cls, oc_cls",
    [
        (ModflowBas, MfUsgOc),
        (MfUsgBas, ModflowOc),
        (ModflowBas, ModflowOc),
        (ModflowBas, None),
        (MfUsgBas, None),
    ],
    ids=["modflow_bas", "modflow_oc", "modflow_bas_oc", "modflow_bas_no_oc", "no_oc"],
)
def test_dpt_units_idptcon_format_other_bas_oc(
    function_tmpdir, bas_cls, oc_cls, binflag
):
    """flopy.modflow.ModflowBas has no DPOUT or DPIO, ModflowOc no CONC SAVE
    FORMAT, and without OC there is none: USG-T writes the IDPTCON file as
    binary, so a binary entry is written and a text entry is rejected."""
    ml = _model(function_tmpdir)
    if bas_cls is not MfUsgBas:
        ml.remove_package("BAS6")
        bas_cls(ml, ibound=1, strt=9.5)
    ml.remove_package("OC")
    if oc_cls is not None:
        oc_cls(ml, stress_period_data={(0, 1): ["save head"]})
    dpt = MfUsgDpt(ml, unitnumber=158, idptcon=77, **DPT)
    ml.add_output_file(77, fname="m.cim", binflag=binflag, package="DPT")
    if binflag:
        dpt.write_file()
        assert (function_tmpdir / "m.dpt").exists()
    else:
        _assert_rejected_untouched(dpt, ValueError, "IDPTCON|idptcon")


@pytest.mark.parametrize("binflag", [True, False], ids=["binary", "text"])
def test_dpt_units_idptcon_format_modflow_bas_conc_format(function_tmpdir, binflag):
    """flopy.modflow.ModflowBas (no DPOUT or DPIO) and an OC with CONC SAVE
    FORMAT: USG-T writes the IDPTCON file as text, so a text entry is
    written and a binary entry is rejected."""
    ml = _model(function_tmpdir, cspcfm="(10G13.5)")
    ml.remove_package("BAS6")
    ModflowBas(ml, ibound=1, strt=9.5)
    dpt = MfUsgDpt(ml, unitnumber=158, idptcon=77, **DPT)
    ml.add_output_file(77, fname="m.cim", binflag=binflag, package="DPT")
    if not binflag:
        dpt.write_file()
        assert (function_tmpdir / "m.dpt").exists()
    else:
        _assert_rejected_untouched(dpt, ValueError, "IDPTCON|idptcon")


def test_dpt_units_idptcon_format_conc_never_saved_rejected(function_tmpdir):
    """CONC SAVE FORMAT and an OC that never saves the concentration: USG-T
    writes nothing on the IDPTCON unit (it runs with a binary entry), but
    the check does not look at the OC records, so the binary entry is
    rejected."""
    ml = _model(function_tmpdir)
    ml.remove_package("OC")
    MfUsgOc(ml, stress_period_data={(0, 1): ["save head"]}, cspcfm="(10G13.5)")
    dpt = MfUsgDpt(ml, unitnumber=158, idptcon=77, **DPT)
    assert ml.output_binflag[ml.output_units.index(77)]
    _assert_rejected_untouched(dpt, ValueError, "IDPTCON|idptcon")


def test_dpt_units_idptcon_format_multifile_not_checked(function_tmpdir):
    """With MULTIFILE the IDPTCON unit is not written: no format check."""
    ml = _model(function_tmpdir, bct=MULTI, cspcfm="(10G13.5)")
    dpt = MfUsgDpt(ml, unitnumber=158, idptcon=77, **{**DPT, "concim": [0.0, 0.0]})
    ml.add_output_file(77, fname="m.cim", binflag=True, package="DPT")
    dpt.write_file()
    assert (function_tmpdir / "m.dpt").exists()


# ------------------------------------------- A-W in DPT, BCT without A-W


def _aw_model(ws):
    ml = _model(ws, bct=BCT_AW)
    return ml, MfUsgDpt(ml, unitnumber=158, **DPT, **DPT_AW)


def _plain_bct(ml):
    MfUsgBct(ml, **BCT)


def test_dpt_aw_without_bct_aw_build_accepted(function_tmpdir):
    """Construction is not checked against BCT (the BCT can change later)."""
    ml = _model(function_tmpdir)
    MfUsgDpt(ml, unitnumber=158, **DPT, **DPT_AW)


def test_dpt_aw_without_bct_aw_load_accepted(function_tmpdir):
    """A hand file pair (BCT without A-W, DPT with A-W) loads, so it can be
    corrected in FloPy; writing it as it is, is rejected."""
    src = function_tmpdir / "src"
    ml, _ = _aw_model(src)
    _write(ml)
    _plain_bct(ml)
    ml.get_package("BCT").write_file()
    loaded = _load(src)
    assert loaded.get_package("DPT").aw_adsorbim
    _assert_rejected_untouched(loaded.get_package("DPT"), NotImplementedError, "A-W")


@pytest.mark.parametrize("how", ["bct_replaced", "bct_built_plain"])
def test_dpt_aw_without_bct_aw_write_rejected(function_tmpdir, how):
    """USG-T reads the A-W area and IKAWI of the mobile domain, which only
    A-W_ADSORB in BCT allocates (both engines stop with SIGSEGV)."""
    if how == "bct_replaced":
        ml, dpt = _aw_model(function_tmpdir)
        _plain_bct(ml)
    else:
        ml = _model(function_tmpdir)
        dpt = MfUsgDpt(ml, unitnumber=158, **DPT, **DPT_AW)
    _assert_rejected_untouched(dpt, NotImplementedError, "A-W")


def test_dpt_aw_with_bct_aw_written(function_tmpdir):
    ml, dpt = _aw_model(function_tmpdir)
    dpt.write_file()
    assert "A-W_ADSORBIM" in (function_tmpdir / "m.dpt").read_text()


# --------------------------------- decay option 4, rates read and not applied
# Option 4 reads the water, soil and air-water rates whatever IADSORBIM is
# (473-504, 554-585); USG-T 2.8.1 applies the water rate only with options 1
# and 3 (1386, 1405) and the soil rate only with adsorption (1335, 1354).


def _decay4(ws, flag, ads, **rates):
    """BCT and DPT with A-W, IZODIM or IFODIM = 4, one species; the rates of
    that option are 0 unless given, the air-water rate is not 0."""
    p = "zodr" if flag == "izodim" else "fodr"
    kw = {flag: 4, "iadsorbim": ads, p + "wim": 0.0, p + "sim": 0.0}
    kw[p + "awim"] = 0.002
    if ads:
        kw["adsorbim"] = 0.3
    kw.update(rates)
    ml = _model(ws, bct=BCT_AW)
    return ml, MfUsgDpt(ml, unitnumber=158, **DPT, **DPT_AW, **kw)


UNAPPLIED = {
    "z4_water_ads0": ("izodim", 0, "zodrwim"),
    "z4_soil_ads0": ("izodim", 0, "zodrsim"),
    "z4_water_ads1": ("izodim", 1, "zodrwim"),
    "f4_water_ads0": ("ifodim", 0, "fodrwim"),
    "f4_soil_ads0": ("ifodim", 0, "fodrsim"),
    "f4_water_ads1": ("ifodim", 1, "fodrwim"),
}


@pytest.mark.parametrize("case", list(UNAPPLIED))
def test_dpt_decay4_unapplied_rate_write_rejected(function_tmpdir, case):
    flag, ads, name = UNAPPLIED[case]
    _, dpt = _decay4(function_tmpdir, flag, ads, **{name: 0.5})
    _assert_rejected_untouched(dpt, NotImplementedError, name.upper())


@pytest.mark.parametrize("name", ["zodrwim", "fodrsim"])
def test_dpt_decay4_unapplied_rate_one_cell_rejected(function_tmpdir, name):
    """One cell not 0 is enough."""
    flag = "izodim" if name.startswith("z") else "ifodim"
    ml, dpt = _decay4(function_tmpdir, flag, 0)
    old = getattr(dpt, name)[0]
    arr = np.array(old.array, dtype=np.float32)
    arr.flat[-1] = 0.5
    getattr(dpt, name)[0] = Util3d(ml, old.shape, np.float32, arr, name=name)
    assert np.count_nonzero(getattr(dpt, name)[0].array) == 1
    _assert_rejected_untouched(dpt, NotImplementedError, name.upper())


@pytest.mark.parametrize(
    "flag, ads, rates",
    [
        ("izodim", 0, {}),
        ("izodim", 1, {"zodrsim": 0.02}),
        ("ifodim", 0, {}),
        ("ifodim", 1, {"fodrsim": 0.02}),
    ],
    ids=["z4_ads0", "z4_ads1_soil", "f4_ads0", "f4_ads1_soil"],
)
def test_dpt_decay4_applied_rates_written(function_tmpdir, flag, ads, rates):
    """The unapplied rates at 0 and the applied ones (air-water; soil with
    adsorption) not 0: written without an error."""
    _, dpt = _decay4(function_tmpdir, flag, ads, **rates)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        dpt.write_file()
    assert "A-W_ADSORBIM" in (function_tmpdir / "m.dpt").read_text()


def test_dpt_decay_option1_water_rates_written(function_tmpdir):
    """Option 1 applies the water rate (1386, 1405): not checked."""
    ml = _model(function_tmpdir, bct=BCT_AW)
    kw = {"izodim": 1, "ifodim": 1, "zodrwim": 0.5, "fodrwim": 0.6}
    dpt = MfUsgDpt(ml, unitnumber=158, **DPT, **DPT_AW, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        dpt.write_file()
    assert "A-W_ADSORBIM" in (function_tmpdir / "m.dpt").read_text()


def test_dpt_decay4_write_order_all_rates(function_tmpdir, monkeypatch):
    """With the option-4 check switched off, every rate of two species not 0
    and different: per species, zero-order water, soil and air-water, then
    first-order water, soil and air-water (gwt2dptu1.f 2.8.1, loop over the
    components, 427-504 and 508-585), checked on the written text and by
    loading it back."""
    monkeypatch.setattr(MfUsgDpt, "_check_unapplied_decay", lambda self: None)
    names = ["zodrwim", "zodrsim", "zodrawim", "fodrwim", "fodrsim", "fodrawim"]
    rates = {n: [0.11 + 0.1 * i, 0.12 + 0.1 * i] for i, n in enumerate(names)}
    kw = {"izodim": 4, "ifodim": 4, "iadsorbim": 1, "adsorbim": [0.71, 0.72]}
    ml = _model(function_tmpdir, bct={**BCT_AW, "mcomp": 2, "conc": [10.0, 20.0]})
    dpt = MfUsgDpt(
        ml, unitnumber=158, **{**DPT, "concim": [0.0, 0.0]}, **DPT_AW, **kw, **rates
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        dpt.write_file()
    expected = [round(rates[n][c], 6) for c in (0, 1) for n in names]
    lines = (function_tmpdir / "m.dpt").read_text().splitlines()
    consts = [
        round(float(ln.split()[1]), 6) for ln in lines if ln.startswith("CONSTANT")
    ]
    assert [v for v in consts if v in expected] == expected
    loaded = MfUsgDpt.load(function_tmpdir / "m.dpt", ml)
    for n in names:
        for c in (0, 1):
            np.testing.assert_allclose(
                getattr(loaded, n)[c].array, rates[n][c], rtol=1e-6
            )


@pytest.mark.parametrize(
    "flag, ads, name, offset",
    [("izodim", 1, "zodrwim", 2), ("ifodim", 0, "fodrsim", 1)],
    ids=["z4_water_ads1", "f4_soil_ads0"],
)
def test_dpt_decay4_load_hand_file_keeps_rates(
    function_tmpdir, flag, ads, name, offset
):
    """A DPT file with an unapplied rate not 0 loads with its values (so it
    can be corrected in FloPy); writing it as it is, is rejected."""
    src, alt = function_tmpdir / "src", function_tmpdir / "alt"
    p = "zodrawim" if flag == "izodim" else "fodrawim"
    ml, _ = _decay4(src, flag, ads)
    _write(ml)
    ml2, _ = _decay4(alt, flag, ads, **{p: 0.003})
    _write(ml2)
    # the air-water line is the one that differs; the water and soil lines
    # of the same option come just before it (read order 473-504, 554-585)
    a = (src / "m.dpt").read_text().splitlines(keepends=True)
    b = (alt / "m.dpt").read_text().splitlines(keepends=True)
    (i,) = [k for k, (x, y) in enumerate(zip(a, b)) if x != y]
    a[i - offset] = a[i]
    (src / "m.dpt").write_text("".join(a))
    dpt = _load(src).get_package("DPT")
    np.testing.assert_allclose(getattr(dpt, name)[0].array, 0.002, rtol=1e-6)
    _assert_rejected_untouched(dpt, NotImplementedError, name.upper())


# ------------------------------------------------------------- with the engine


def _run(ws, nam="m.nam"):
    ok, buff = run_model(USGT_EXE, nam, model_ws=str(ws), silent=True, report=True)
    assert ok and any("normal termination" in b.lower() for b in buff), buff[-5:]


def _no_fort(ws):
    assert not [p.name for p in Path(ws).iterdir() if p.name.startswith("fort.")]


@requires_usgt
def test_usgt_exe_dpt_units_ex4_rewrite(function_tmpdir):
    """Ex4 without the shipped DualDomain.CIM, run as it is (control), and
    loaded, written in another folder and run: the CIM is written in the new
    folder, equal to the control, and the source folder is not touched."""
    skip = shutil.ignore_patterns("DualDomain.CIM")
    ref, src, new = (function_tmpdir / d for d in ("ref", "src", "new"))
    shutil.copytree(EX4, ref, ignore=skip)
    shutil.copytree(EX4, src, ignore=skip)
    _run(ref, "DualDomain.nam")
    ml = MfUsg.load("DualDomain.nam", model_ws=str(src), exe_name=USGT_EXE, check=False)
    ml.change_model_ws(str(new))
    _write(ml)
    before = _snap(src)
    _run(new, "DualDomain.nam")
    assert _snap(src) == before
    assert (new / "DualDomain.CIM").read_bytes() == (
        ref / "DualDomain.CIM"
    ).read_bytes()
    _no_fort(new)


@requires_usgt
def test_usgt_exe_dpt_units_built_equals_hand(function_tmpdir):
    """Built in memory with IDPTCON=33 and IDPTCB=44: the CIM and the budget
    file are those of the run with the name file and DPT file by hand; a
    different CONCIM changes the CIM."""
    out = {}
    for name, concim in (("api", 0.0), ("api2", 3.0)):
        ws = function_tmpdir / name
        ml = _model(ws, budget=True)
        MfUsgDpt(ml, unitnumber=158, ipakcb=44, idptcon=33, **{**DPT, "concim": concim})
        _write(ml)
        _run(ws)
        _no_fort(ws)
        out[name] = {f: (ws / f).read_bytes() for f in ("m.cim", "m.cbc")}
    hand = function_tmpdir / "hand"
    extra = [("DATA(BINARY)", 44, "m.cbc"), ("DATA(BINARY)", 33, "m.cim")]
    _hand_files(hand, 44, 33, extra, model_kw={"budget": True})
    _run(hand)
    assert out["api"]["m.cim"] == (hand / "m.cim").read_bytes()
    assert out["api"]["m.cbc"] == (hand / "m.cbc").read_bytes()
    assert out["api2"]["m.cim"] != out["api"]["m.cim"]


@requires_usgt
def test_usgt_exe_dpt_units_reload(function_tmpdir):
    """Hand files with IDPTCB=44 and IDPTCON=33, loaded and written in
    another folder: the run writes both files there, equal to the source
    run, and nothing in the source folder."""
    src, new = function_tmpdir / "src", function_tmpdir / "new"
    extra = [("DATA(BINARY)", 33, "m.cim"), ("DATA(BINARY)", 44, "m.dcb")]
    _hand_files(src, 44, 33, extra, model_kw={"budget": True})
    _run(src)
    control = {f: (src / f).read_bytes() for f in ("m.cim", "m.dcb")}
    ml = _load(src)
    ml.change_model_ws(str(new))
    _write(ml)
    # a run that wrote into the source folder would overwrite these
    for f in control:
        (src / f).write_text(SENTINEL)
    before = _snap(src)
    _run(new)
    assert _snap(src) == before
    for f, data in control.items():
        assert (new / f).read_bytes() == data
    _no_fort(new)


@requires_usgt
def test_usgt_exe_dpt_units_reload_idptcb_without_entry(function_tmpdir):
    """IDPTCB = 44 and no name-file entry: the source run writes fort.44;
    loaded and written in another folder, the run writes m.cbc there and
    no fort file."""
    src, new = function_tmpdir / "src", function_tmpdir / "new"
    _hand_files(src, 44, 0, [], model_kw={"budget": True})
    _run(src)
    assert (src / "fort.44").stat().st_size > 0
    ml = _load(src)
    ml.change_model_ws(str(new))
    _write(ml)
    _run(new)
    assert (new / "m.cbc").stat().st_size > 0
    _no_fort(new)


@requires_usgt
def test_usgt_exe_dpt_units_negative_writes_nothing(function_tmpdir):
    ml = _model(function_tmpdir, budget=True)
    MfUsgDpt(ml, unitnumber=158, ipakcb=-1, idptcon=-1, **DPT)
    _write(ml)
    before = {p.name for p in function_tmpdir.iterdir()}
    _run(function_tmpdir)
    new = {p.name for p in function_tmpdir.iterdir()} - before
    assert new == {"m.list", "m.hds", "m.con"}


@requires_usgt
def test_usgt_exe_dpt_units_multifile_two_species(function_tmpdir):
    """Two species, MULTIFILE and IDPTCON=33: the files per species are
    written where the model runs, also after writing it in another folder;
    the IDPTCON unit is only a flag and has no name-file entry."""
    src, new = function_tmpdir / "src", function_tmpdir / "new"
    ml = _model(src, bct=MULTI)
    MfUsgDpt(ml, unitnumber=158, idptcon=33, **{**DPT, "concim": [0.0, 0.0]})
    _write(ml)
    assert 33 not in [u for _, u, _ in _nam_entries(src / "m.nam")]
    _run(src)
    per_species = sorted(p.name for p in src.iterdir() if p.name.endswith("_DPT.CON"))
    assert len(per_species) == 2
    assert all((src / f).stat().st_size > 0 for f in per_species)
    ml = _load(src)
    ml.change_model_ws(str(new))
    _write(ml)
    before = _snap(src)
    _run(new)
    assert _snap(src) == before
    assert 33 not in [u for _, u, _ in _nam_entries(new / "m.nam")]
    for f in per_species:
        assert (new / f).read_bytes() == (src / f).read_bytes()
    assert not (new / "m.cim").exists()
    _no_fort(new)


@requires_usgt
def test_usgt_exe_dpt_units_shared_flow_cbc(function_tmpdir):
    """IDPTCB = the LPF unit: both write in m.cbc, also after rewriting."""
    src, new = function_tmpdir / "src", function_tmpdir / "new"
    ml = _model(src, lpf_ipakcb=53, budget=True)
    MfUsgDpt(ml, unitnumber=158, ipakcb=53, **DPT)
    _write(ml)
    _run(src)
    ml = _load(src)
    ml.change_model_ws(str(new))
    _write(ml)
    _run(new)
    assert (new / "m.cbc").read_bytes() == (src / "m.cbc").read_bytes()
    _no_fort(new)
