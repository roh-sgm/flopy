"""MfUsgFhb: the STAIRCASE option of the USG-T FHB package (gwf2fhb7u1.f).

GWF2FHB7U1AR reads record 1 with URWORD (NBDTIM NFLW NHED IFHBSS IFHBCB NFHBX1
NFHBX2, :46-54), then scans the same line word by word from column 1 while
LLOC < 200 (:61-72); a word STAIRCASE (upper-cased by URWORD, quotes, blanks,
commas and tabs as in utl7u1.f) sets ISFHBOPT = 1. With it, GWF2FHB7AD sets the
interpolation factors to 0 (:471, :488, :535, :556, :583): the value of the
interval that ends at BDTIM(L) is the one at BDTIM(L-1), the last value is never
used, the flow of a step that crosses a time comes from the trapezoids of
:499-515 on the held values (not a time average), and the head is the value of
the interval that holds the end of the step (:545-562). With all periods steady
(ITRSS = 0) and IFHBSS = 0, or NBDTIM = 1, the time-0 values are used and
GWF2FHB7AD returns at :449 (:427). Under ATS the step is cut at the next time
(TIMFHB, glo2basu1.f:3450-3456), which is set only at :591-600; with NFLW = 0
(IB4 = 0, :455) or after the return at :449 TIMFHB stays 0 and the engine stops
after the first step with a negative DELT while reporting a normal termination
(both 2.8.1 and 2.7.0).

The hand files below are written from the Fortran, not by FloPy: a 5-cell
line (DIS 1 x 1 x 5 or DISU 5 nodes), LPF confined, SMS, FHB head at cell 1
and flow at cell 5, times 0 10 20, flows 100 200 300, heads 10 12 14.
"""

import builtins
import hashlib
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

import flopy
import flopy.modflow.mffhb as mffhb_module
from autotest.usgt_exe import USGT_EXE, requires_usgt
from flopy.mbase import run_model
from flopy.mfusg import MfUsg, MfUsgBct, MfUsgDis, MfUsgDisU, MfUsgOc
from flopy.modflow import ModflowFhb
from flopy.utils import HeadFile, HeadUFile
from flopy.utils.mfreadnam import parsenamefile

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "data"


def _cls():
    """The class under test, looked up at run time (absent in the base)."""
    return getattr(flopy.mfusg, "MfUsgFhb")


# ------------------------------------------------------------ hand files

_REC1 = "{nb} {nflw} {nhed} {ifhbss} 0 0 0"


def _fhb_text(
    opt="",
    nb=3,
    times=("0.0", "10.0", "20.0"),
    flows=("100.0", "200.0", "300.0"),
    heads=("10.0", "12.0", "14.0"),
    ifhbss=0,
    node=False,
    rec1=None,
    pre="",
):
    """FHB written from gwf2fhb7u1.f: lines `pre` (comments), record 1 (+ opt
    appended as is), 4a/4b, 5a/5b (flow at cell 5) and 7a/7b (head at cell 1),
    all on unit 50."""
    if rec1 is None:
        rec1 = _REC1.format(
            nb=nb, nflw=int(bool(flows)), nhed=int(bool(heads)), ifhbss=ifhbss
        )
    text = pre + rec1 + opt + "\n50 1.0 0\n" + " ".join(times) + "\n"
    if flows:
        loc = "5 0" if node else "1 1 5 0"
        text += f"50 1.0 0\n{loc} " + " ".join(flows) + "\n"
    if heads:
        loc = "1 0" if node else "1 1 1 0"
        text += f"50 1.0 0\n{loc} " + " ".join(heads) + "\n"
    return text


def _filler(end):
    """Record 1 followed by a word XYZ that ends at column `end`."""
    rec1 = _REC1.format(nb=3, nflw=1, nhed=1, ifhbss=0)
    return rec1 + " " * (end - 3 - len(rec1)) + "XYZ"


_TR = [(30.0, 6, "TR")]
# BCT with ITRNSP = 0: record 1 and the two arrays of the file of verifier
# probe E4 (o13_c_verif_h1_20261224, both engines), without end-of-line notes
_BCT = (
    "# BCT\n"
    "   0   0   1   1   1   0   0  -9.990000e+02   1.000000e-06   0   0"
    "   0.000000e+00   0   0   0   0   0   0   0\n"
    "CONSTANT    2.000000E-01\n"
    "CONSTANT    0.000000E+00\n"
)
_SS3 = [(10.0, 1, "SS")] * 3
_LPF = (
    "# LPF\n 0 -1E+30 0 0\n 0\n 0\n 1.0\n 0\n 0\n"
    "CONSTANT 1.0\nCONSTANT 1.0\nCONSTANT 1.0E-3\n"
)
_SMS = (
    "# SMS\n  1.00e-09  1.00e-11       100       100         2         1"
    "         1\n  7.00e-01  1.00e-01  2.00e-01  1.00e-03        20  1.00e+04"
    "  2.00e-01  1.00e+02\n         2         0         7         2         0"
    "  0.00e+00         0  1.00e-03\n"
)


def _hand_model(ws, fhb, grid="dis", periods=_TR, ats=None, fixed_bas=False, bct=False):
    """Write the hand model (no FloPy) in ws and return ws; bct: add the BCT
    file `_BCT` (ITRNSP = 0) on unit 150."""
    ws = Path(ws)
    ws.mkdir(parents=True, exist_ok=False)
    nper = len(periods)
    per = "".join(f" {p[0]} {p[1]} 1.0 {p[2]}\n" for p in periods)
    files = {"t.lpf": _LPF, "t.sms": _SMS, "t.fhb": fhb}
    if grid == "dis":
        files["t.dis"] = (
            f"# DIS\n 1 1 5 {nper} 4 2\n 0\nCONSTANT 100.0\nCONSTANT 100.0\n"
            f"CONSTANT 10.0\nCONSTANT 0.0\n{per}"
        )
        files["t.bas"] = (
            "# BAS6\n\nCONSTANT 1\n   -999.99\nCONSTANT 10.0\n"
            if fixed_bas
            else "# BAS6\nFREE\nCONSTANT 1\n -999.99\nCONSTANT 10.0\n"
        )
    else:
        files["t.disu"] = (
            f"# DISU\n5 1 13 0 {nper} 4 2 0\n 0\nCONSTANT 5\nCONSTANT 10.0\n"
            "CONSTANT 0.0\nCONSTANT 1.0E4\nINTERNAL 1 (FREE) -1\n 2 3 3 3 2\n"
            "INTERNAL 1 (FREE) -1\n 1 2 2 1 3 3 2 4 4 3 5 5 4\n"
            f"CONSTANT 50.0\nCONSTANT 1000.0\n{per}"
        )
        files["t.bas"] = (
            "# BAS6\nUNSTRUCTURED FREE\nCONSTANT 1\n -999.99\nCONSTANT 10.0\n"
        )
    oc = "# OC\n" + (ats + "\n" if ats else "") + "HEAD SAVE UNIT 51\n"
    for k, p in enumerate(periods):
        for s in range(1 if ats else p[1]):
            oc += f"period {k + 1} step {s + 1}\n  save head\n  print budget\n"
    files["t.oc"] = oc
    files["t.nam"] = (
        "LIST 2 t.list\n"
        + ("DIS 11 t.dis\n" if grid == "dis" else "DISU 11 t.disu\n")
        + "BAS6 13 t.bas\nLPF 15 t.lpf\nSMS 32 t.sms\nOC 14 t.oc\n"
        "FHB 50 t.fhb\nDATA(BINARY) 51 t.hds\n" + ("BCT 150 t.bct\n" if bct else "")
    )
    if bct:
        files["t.bct"] = _BCT
    for name, text in files.items():
        (ws / name).write_text(text, encoding="ascii")
    return ws


def _load(ws):
    return MfUsg.load("t.nam", model_ws=str(ws), check=False, verbose=False)


def _rewrite(src, dst):
    """Load the hand model in src with FloPy and write ONLY its FHB into dst,
    next to copies of the other hand files. Returns the loaded model."""
    m = _load(src)
    dst = Path(dst)
    dst.mkdir()
    for f in Path(src).iterdir():
        if f.name != "t.fhb":
            shutil.copy(f, dst / f.name)
    m.change_model_ws(str(dst))
    m.get_package("FHB").write_file()
    return m


def _run(ws):
    """Run the engine in ws; per budget (time, SPECIFIED FLOWS IN rate), per
    saved head (time, head of cell 1), and whether STAIRCASE was echoed."""
    ok, buff = run_model(USGT_EXE, "t.nam", model_ws=str(ws), silent=True, report=True)
    lst = (Path(ws) / "t.list").read_text()
    assert ok and any("normal termination" in b.lower() for b in buff), str(ws)
    bud = []
    for block in lst.split("VOLUMETRIC BUDGET FOR ENTIRE MODEL")[1:]:
        q = re.findall(r"SPECIFIED FLOWS =\s+\S+\s+SPECIFIED FLOWS =\s+(\S+)", block)
        t = re.search(r"^\s+TOTAL TIME(?:\s+\S+){3}\s+(\S+)", block, re.M)
        bud.append((float(t.group(1)), float(q[0]) if q else None))
    cls = HeadUFile if (Path(ws) / "t.disu").exists() else HeadFile
    with cls(str(Path(ws) / "t.hds")) as hf:
        hds = [
            (float(tt), float(np.asarray(hf.get_data(idx=i), float).ravel()[0]))
            for i, tt in enumerate(hf.get_times())
        ]
    return bud, hds, "STAIRCASING WILL BE USED" in lst


# ------------------------------------------------------------ load and write

_LOAD_CASES = {
    # id: (text appended to record 1 or full record 1, staircase read by USG-T)
    "upper": (" STAIRCASE", True),
    "lower": (" staircase", True),
    "after_comment": (" # note STAIRCASE", True),
    "absent": ("", False),
    "quoted": (" 'STAIRCASE'", True),
    "quoted_mixed_case": (" 'StairCase'", True),
    "tab": ("\tSTAIRCASE", True),
    "glued": (" NOTESTAIRCASE", False),
    "quoted_space": (" 'STAIRCASE X'", False),
    "quoted_trailing_blanks": (" 'STAIRCASE  '", True),
    "quoted_unclosed": (" 'STAIRCASE", True),
    "quoted_leading_blank": (" ' STAIRCASE'", False),
    "quoted_unclosed_text": (" 'STAIRCASE X", False),
    "quoted_tab": (" 'STAIRCASE\t'", False),
    "col197_read": ("@197", True),
    "col198_not_read": ("@198", False),
}


def _case_fhb(key):
    opt, flag = _LOAD_CASES[key]
    if opt.startswith("@"):
        return _fhb_text(rec1=_filler(int(opt[1:])) + " STAIRCASE"), flag
    return _fhb_text(opt), flag


@pytest.mark.parametrize("key", list(_LOAD_CASES))
def test_fhb_staircase_load(function_tmpdir, key):
    """MfUsg.load gives MfUsgFhb with staircase as USG-T reads record 1
    (probes s01, s04, s05, s02, s25, s30, s27, s28, s29, s22, s23 and Gate 4
    R1-R5: every True case echoes STAIRCASING in both engines, every False one
    does not; a Fortran comparison ignores trailing blanks, and a quoted word
    with no closing quote runs to the end of the line)."""
    fhb, flag = _case_fhb(key)
    ws = _hand_model(function_tmpdir / "hand", fhb)
    pkg = _load(ws).get_package("FHB")
    assert isinstance(pkg, _cls())
    assert pkg.staircase is flag


_S01_FLOPY = (
    "3 1 1 0 0 0 0{opt}\n50 1.0 0\n0.0 10.0 20.0 \n50 1.0 0\n"
    "1 1 5 0 100.0 200.0 300.0 \n50 1.0 0\n1 1 1 0 10.0 12.0 14.0 \n"
)


@pytest.mark.parametrize("key", ["upper", "lower", "after_comment", "absent"])
def test_fhb_staircase_rewrite(function_tmpdir, key):
    """Load and write: record 1 ends with ' STAIRCASE' when the option was
    read, and the file is otherwise the base ModflowFhb text (fixed here)."""
    fhb, flag = _case_fhb(key)
    src = _hand_model(function_tmpdir / "hand", fhb)
    _rewrite(src, function_tmpdir / "fp")
    expected = _S01_FLOPY.format(opt=" STAIRCASE" if flag else "")
    assert (function_tmpdir / "fp" / "t.fhb").read_text() == expected


def _base_writes_crlf(monkeypatch):
    """Make the base ModflowFhb write text with CRLF, as it does on Windows
    (mffhb.py opens the file in text mode)."""

    def crlf_open(file, mode="r", *args, **kwargs):
        if "w" in mode and "b" not in mode:
            kwargs["newline"] = "\r\n"
        return builtins.open(file, mode, *args, **kwargs)

    monkeypatch.setattr(mffhb_module, "open", crlf_open, raising=False)


@pytest.mark.parametrize("key", ["upper", "absent"])
def test_fhb_staircase_rewrite_crlf(function_tmpdir, monkeypatch, key):
    """When the base writes CRLF, ' STAIRCASE' goes before the CR of record 1
    and every line keeps its CRLF (probe E1)."""
    fhb, flag = _case_fhb(key)
    src = _hand_model(function_tmpdir / "hand", fhb)
    _base_writes_crlf(monkeypatch)
    _rewrite(src, function_tmpdir / "fp")
    expected = _S01_FLOPY.format(opt=" STAIRCASE" if flag else "")
    data = (function_tmpdir / "fp" / "t.fhb").read_bytes()
    assert data == expected.replace("\n", "\r\n").encode("ascii")


@pytest.mark.parametrize(
    "pre, opt, flag",
    [
        ("# first comment\n# second comment\n", " STAIRCASE", True),
        ("# STAIRCASE in a comment\n# second comment\n", "", False),
    ],
    ids=["word_in_record", "word_in_comment"],
)
def test_fhb_staircase_load_comments(function_tmpdir, pre, opt, flag):
    """Lines that start with '#' before record 1 are skipped (URDCOM,
    utl7u1.f:335-338): only the word on record 1 counts (probe E2, both
    engines)."""
    ws = _hand_model(function_tmpdir / "hand", _fhb_text(opt, pre=pre))
    pkg = _load(ws).get_package("FHB")
    assert pkg.staircase is flag


# FHB text written by the base (f88cc5a8) for the API models below
_API_TEXT = {
    "dis": "3 1 1 0 0 0 0{opt}\n40 1.0 0\n0.0 10.0 20.0 \n40 1.0 0\n"
    "1 1 5 0 100.0 200.0 300.0 \n40 1.0 0\n1 1 1 0 10.0 12.0 14.0 \n",
    "disu": "3 1 1 0 0 0 0{opt}\n40 1.0 0\n0.0 10.0 20.0 \n40 1.0 0\n"
    "5 0 100.0 200.0 300.0 \n40 1.0 0\n1 0 10.0 12.0 14.0 \n",
}


def _api_model(ws, grid, modelname="t"):
    m = MfUsg(modelname=modelname, model_ws=str(ws), structured=grid == "dis")
    if grid == "dis":
        MfUsgDis(m, nlay=1, nrow=1, ncol=5, nper=1, perlen=30.0, nstp=6)
        ds5 = [[0, 0, 4, 0, 100.0, 200.0, 300.0]]
        ds7 = [[0, 0, 0, 0, 10.0, 12.0, 14.0]]
    else:
        MfUsgDisU(
            m,
            nodes=5,
            nlay=1,
            njag=13,
            iac=np.array([2, 3, 3, 3, 2]),
            ja=np.array([0, 1, 1, 0, 2, 2, 1, 3, 3, 2, 4, 4, 3]),
            cl12=50.0,
            fahl=1000.0,
            area=1.0e4,
            top=10.0,
            bot=0.0,
            nper=1,
            perlen=30.0,
            nstp=6,
        )
        ds5 = [[4, 0, 100.0, 200.0, 300.0]]
        ds7 = [[0, 0, 10.0, 12.0, 14.0]]
    kw = {
        "nbdtim": 3,
        "nflw": 1,
        "nhed": 1,
        "bdtime": [0.0, 10.0, 20.0],
        "ds5": ds5,
        "ds7": ds7,
    }
    return m, kw


@pytest.mark.parametrize("grid", ["dis", "disu"])
def test_fhb_base_bytes_fixed(function_tmpdir, grid):
    """Fixation (green in the base): ModflowFhb on MfUsg writes this text."""
    m, kw = _api_model(function_tmpdir, grid)
    ModflowFhb(m, **kw).write_file()
    assert (function_tmpdir / "t.fhb").read_text() == _API_TEXT[grid].format(opt="")


@pytest.mark.parametrize("grid", ["dis", "disu"])
@pytest.mark.parametrize("staircase", [False, True], ids=["off", "on"])
def test_fhb_staircase_api(function_tmpdir, grid, staircase):
    """MfUsgFhb by API: without the option, the base text byte for byte; with
    it, the same text with ' STAIRCASE' at the end of record 1."""
    m, kw = _api_model(function_tmpdir, grid)
    pkg = _cls()(m, **kw, staircase=staircase)
    assert pkg.staircase is staircase
    pkg.write_file()
    opt = " STAIRCASE" if staircase else ""
    assert (function_tmpdir / "t.fhb").read_text() == _API_TEXT[grid].format(opt=opt)


@pytest.mark.parametrize(
    "value", ["yes", 1, None, 0.0], ids=["str", "int", "none", "float"]
)
def test_fhb_staircase_invalid(function_tmpdir, value):
    """A staircase that is not a bool raises ValueError in the constructor:
    no package is added and no file is written."""
    m, kw = _api_model(function_tmpdir, "dis")
    with pytest.raises(ValueError, match="staircase"):
        _cls()(m, **kw, staircase=value)
    assert m.get_package("FHB") is None
    assert not (function_tmpdir / "t.fhb").exists()


@pytest.mark.parametrize(
    "value",
    ["False", 1, None, np.True_],
    ids=["str", "int", "none", "numpy_bool"],
)
def test_fhb_staircase_invalid_on_write(function_tmpdir, value):
    """A staircase set to a value that is not a bool after construction
    raises ValueError in write_file, before the file is opened."""
    m, kw = _api_model(function_tmpdir, "dis")
    pkg = _cls()(m, **kw)
    pkg.staircase = value
    with pytest.raises(ValueError, match="staircase"):
        pkg.write_file()
    assert not (function_tmpdir / "t.fhb").exists()


@pytest.mark.parametrize("n", [185, 186], ids=["word_read", "word_not_read"])
def test_fhb_staircase_column_limit(function_tmpdir, n):
    """Condition C1: before opening the file, write_file checks that USG-T
    reads the word (the previous word must end at column 197 or before,
    :72 and utl7u1.f:83; probes s22/s23). An IFHBSS of n digits makes NFHBX2
    end at column n + 12."""
    m, kw = _api_model(function_tmpdir, "dis")
    pkg = _cls()(m, **kw, staircase=True)
    pkg.ifhbss = int("1" * n)
    if n + 12 <= 197:
        pkg.write_file()
        line1 = (function_tmpdir / "t.fhb").read_text().splitlines()[0]
        assert line1.endswith(" 0 STAIRCASE") and line1.index(" 0 STAIRCASE") == n + 10
    else:
        with pytest.raises(ValueError, match="column"):
            pkg.write_file()
        assert not (function_tmpdir / "t.fhb").exists()


def test_fhb_registry(function_tmpdir):
    """MfUsg registers MfUsgFhb (a ModflowFhb subclass); Ex8 loads with it and
    the isinstance check of test_usg_load_Ex8_Lake still holds."""
    cls = _cls()
    assert issubclass(cls, ModflowFhb)
    assert MfUsg(model_ws=str(function_tmpdir)).mfnam_packages["fhb"] is cls
    ex8 = EXAMPLES / "mfusg_transport" / "Ex8_Lake"
    m = MfUsg.load(
        "lak_usg_01.nam",
        model_ws=str(ex8),
        check=False,
        verbose=False,
        load_only=["DISU", "BAS6", "FHB"],
    )
    assert type(m.fhb) is cls and isinstance(m.fhb, ModflowFhb)
    assert m.fhb.staircase is False


def test_fhb_ex8_rewrite_bytes(function_tmpdir):
    """Fixation (green in the base): Ex8 (DISU, 320 heads) loads and writes the
    FHB with the base sha256, taken with LF line ends (the base writes in text
    mode, so the line ends follow the platform)."""
    ex8 = EXAMPLES / "mfusg_transport" / "Ex8_Lake"
    m = MfUsg.load(
        "lak_usg_01.nam",
        model_ws=str(ex8),
        check=False,
        verbose=False,
        load_only=["DISU", "BAS6", "FHB"],
    )
    m.change_model_ws(str(function_tmpdir))
    m.get_package("FHB").write_file()
    data = (function_tmpdir / "lak_usg_01.fhb").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(data).hexdigest() == (
        "38089499134aa68607ca15ca1c33cdea2969a4015b46929325373c81bf69bd0b"
    )


# ------------------------------------------------------------ R-001

_R001 = {
    "fhb": ("mf2005_test", "fhb.nam", True),
    "l1a2k": ("mf2005_test", "l1a2k.nam", True),
    "l1b2k": ("mf2005_test", "l1b2k.nam", True),
    "l1b2k_bath": ("mf2005_test", "l1b2k_bath.nam", True),
    "lakeex3": ("mf2005_test", "lakeex3.nam", True),
    "lkt": ("mt3d_test/mfnwt_mt3dusgs/lkt", "lkt_mf.nam", True),
    "ex8": ("mfusg_transport/Ex8_Lake", "lak_usg_01.nam", False),
}
_ATTRS = (
    "nbdtim nflw nhed ifhbss ipakcb nfhbx1 nfhbx2 ifhbpt bdtimecnstm cnstm5 "
    "cnstm7 unit_number"
).split()


def _load_with(cls, namfile, ws, structured):
    """Load the FHB of namfile with cls through ext_unit_dict, as MfUsg.load
    does; all handles opened by parsenamefile are closed afterwards."""
    ext = parsenamefile(namfile, {"fhb": cls}, verbose=False)
    try:
        item = next(v for v in ext.values() if v.filetype == "FHB")
        m = MfUsg(modelname="r", model_ws=str(ws), structured=structured)
        pkg = cls.load(item.filehandle, m, ext_unit_dict=ext)
        assert not item.filehandle.closed
    finally:
        for v in ext.values():
            if v.filehandle is not None:
                v.filehandle.close()
    return m, pkg


@pytest.mark.parametrize("key", list(_R001))
def test_fhb_r001_same_as_base(function_tmpdir, key):
    """R-001: MfUsgFhb loads every FHB that ModflowFhb loads (structured and
    DISU) to the same attributes and writes the same bytes. ModflowFhb here is
    the upstream class (flopy/modflow/mffhb.py equals 996687f3)."""
    folder, nam, structured = _R001[key]
    namfile = EXAMPLES / folder / nam
    out = {}
    for label, cls in (("base", ModflowFhb), ("fork", _cls())):
        ws = function_tmpdir / label
        ws.mkdir()
        m, pkg = _load_with(cls, namfile, ws, structured)
        assert type(pkg) is cls
        pkg.write_file()
        out[label] = (pkg, Path(pkg.fn_path).read_bytes())
    (b, bbytes), (f, fbytes) = out["base"], out["fork"]
    assert f.staircase is False
    for name in _ATTRS:
        assert getattr(f, name) == getattr(b, name), name
    np.testing.assert_array_equal(f.bdtime, b.bdtime)
    for name in ("ds5", "ds7"):
        bv, fv = getattr(b, name), getattr(f, name)
        assert (bv is None) == (fv is None)
        if bv is not None:
            assert fv.dtype == bv.dtype
            np.testing.assert_array_equal(fv, bv)
    assert fbytes == bbytes


def test_fhb_load_handle_kept_on_failure(function_tmpdir):
    """Condition C3: a DISU FHB with NFLW > 0 fails in the upstream loader
    (dataset 5b, separate item); MfUsgFhb.load raises the same error, does not
    close the caller's handle and leaves it at the position it had."""
    ws = _hand_model(
        function_tmpdir / "hand", _fhb_text(" STAIRCASE", node=True), grid="disu"
    )
    msgs = {}
    for cls in (ModflowFhb, _cls()):
        ext = parsenamefile(ws / "t.nam", {"fhb": cls}, verbose=False)
        try:
            item = next(v for v in ext.values() if v.filetype == "FHB")
            m = MfUsg(modelname="r", model_ws=str(function_tmpdir), structured=False)
            pos = item.filehandle.tell()
            with pytest.raises(ValueError) as e:
                cls.load(item.filehandle, m, ext_unit_dict=ext)
            msgs[cls] = str(e.value)
            assert not item.filehandle.closed
            if cls is not ModflowFhb:
                assert item.filehandle.tell() == pos
        finally:
            for v in ext.values():
                if v.filehandle is not None:
                    v.filehandle.close()
    assert len(set(msgs.values())) == 1


# ------------------------------------------------------------ ATS guard


def _ats_model(
    ws,
    nflw=1,
    staircase=True,
    ats=True,
    nbdtim=3,
    steady=(False,),
    ifhbss=0,
    grid="dis",
    bct=None,
):
    """MfUsg with MfUsgDis or MfUsgDisU (one period per entry of `steady`;
    grid None: no DIS or DISU), MfUsgBct with ITRNSP = `bct` unless bct is
    None, MfUsgOc with or without ATS and MfUsgFhb."""
    m = MfUsg(modelname="t", model_ws=str(ws), structured=grid != "disu")
    nper = len(steady)
    if grid == "dis":
        MfUsgDis(
            m,
            nlay=1,
            nrow=1,
            ncol=5,
            nper=nper,
            perlen=10.0,
            nstp=1,
            steady=list(steady),
        )
    elif grid == "disu":
        MfUsgDisU(
            m,
            nodes=5,
            nlay=1,
            njag=13,
            iac=np.array([2, 3, 3, 3, 2]),
            ja=np.array([0, 1, 1, 0, 2, 2, 1, 3, 3, 2, 4, 4, 3]),
            cl12=50.0,
            fahl=1000.0,
            area=1.0e4,
            top=10.0,
            bot=0.0,
            nper=nper,
            perlen=10.0,
            nstp=1,
            steady=list(steady),
        )
    if bct is not None:
        MfUsgBct(m, itrnsp=bct)
    MfUsgOc(m, atsa=1 if ats else 0)
    loc5, loc7 = ([4, 0], [0, 0]) if grid == "disu" else ([0, 0, 4, 0], [0, 0, 0, 0])
    kw = {
        "nbdtim": nbdtim,
        "nflw": nflw,
        "nhed": 1,
        "ifhbss": ifhbss,
        "bdtime": [0.0, 10.0, 20.0][:nbdtim],
        "ds5": [loc5 + [100.0, 200.0, 300.0][:nbdtim]] if nflw else None,
        "ds7": [loc7 + [10.0, 12.0, 14.0][:nbdtim]],
    }
    pkg = _cls()(m, **kw, staircase=staircase)
    return m, pkg


def test_fhb_staircase_ats_noflow_guard(function_tmpdir):
    """D-3 guard: STAIRCASE with NFLW = 0 and an MfUsgOc with ATS raises
    NotImplementedError before the file is opened (engine probe s14: one step,
    'NEGATIVE TIME STEP', normal termination, both engines)."""
    m, pkg = _ats_model(function_tmpdir, nflw=0, staircase=True)
    with pytest.raises(NotImplementedError, match="ATS"):
        pkg.write_file()
    assert not (function_tmpdir / "t.fhb").exists()


_ATS_GUARD = {
    # id: _ats_model arguments of a case where TIMFHB is never set (NFLW = 0,
    # or the return at :449) and the engine computes a negative step (Gate 4
    # probes P1-P4, verifier probes A1-A7 and S4, both engines)
    "nbdtim1": {"nbdtim": 1},
    "all_ss_ifhbss0": {"steady": (True, True)},
    "noflow_two_ss": {"nflw": 0, "steady": (True, True)},
    "nbdtim1_two_ss": {"nbdtim": 1, "steady": (True, True)},
    "all_ss_ifhbss0_disu": {"steady": (True, True), "grid": "disu"},
    # a single steady-state period with BCT in the model: up to 1000000 steps
    # under ATS (glo2basu1.f:1158-1164) and a negative second step (verifier
    # probe H1, runs 1 and 2, both engines, DIS and DISU, ITRNSP 1 and 0)
    "noflow_one_period_ss_bct": {"nflw": 0, "steady": (True,), "bct": 1},
    "nbdtim1_one_period_ss_bct": {"nbdtim": 1, "steady": (True,), "bct": 1},
    "all_ss_ifhbss0_one_period_bct": {"steady": (True,), "bct": 1},
    "noflow_one_period_ss_bct_disu": {
        "nflw": 0,
        "steady": (True,),
        "bct": 1,
        "grid": "disu",
    },
    "nbdtim1_one_period_ss_bct_disu": {
        "nbdtim": 1,
        "steady": (True,),
        "bct": 1,
        "grid": "disu",
    },
    "all_ss_ifhbss0_one_period_bct_disu": {
        "steady": (True,),
        "bct": 1,
        "grid": "disu",
    },
    "all_ss_ifhbss0_one_period_bct0": {"steady": (True,), "bct": 0},
}


@pytest.mark.parametrize("key", list(_ATS_GUARD))
def test_fhb_staircase_ats_guard(function_tmpdir, key):
    """The guard also fires with NFLW > 0 when NBDTIM = 1, and when all
    periods are steady state with IFHBSS = 0 (ITRSS = 0, glo2basu1.f:858-866),
    with MfUsgDis and MfUsgDisU; with two steady-state periods it fires in
    each of the three cases, and so it does with a single steady-state period
    when the model holds a BCT package."""
    m, pkg = _ats_model(function_tmpdir, **_ATS_GUARD[key])
    with pytest.raises(NotImplementedError, match="ATS"):
        pkg.write_file()
    assert not (function_tmpdir / "t.fhb").exists()


_ATS_CONTROLS = {
    # id: _ats_model arguments of a case the engine runs right
    "with_flow": {},
    "no_staircase": {"nflw": 0, "staircase": False},
    "no_ats": {"nflw": 0, "ats": False},
    "mixed_ifhbss0": {"steady": (True, False)},
    "mixed_ifhbss1": {"steady": (True, False), "ifhbss": 1},
    "all_ss_ifhbss1": {"steady": (True, True), "ifhbss": 1},
    "nbdtim1_no_ats": {"nbdtim": 1, "ats": False},
    "all_ss_ifhbss0_no_ats": {"steady": (True, True), "ats": False},
    "nbdtim1_no_staircase": {"nbdtim": 1, "staircase": False},
    "all_ss_ifhbss0_no_staircase": {"steady": (True, True), "staircase": False},
    # a single steady-state period without BCT: one step, no negative step,
    # same result with and without STAIRCASE (verifier probes S1-S3 and H1,
    # both engines)
    "all_ss_ifhbss0_one_period": {"steady": (True,)},
    "nbdtim1_one_period_ss": {"nbdtim": 1, "steady": (True,)},
    "noflow_one_period_ss": {"nflw": 0, "steady": (True,)},
    "all_ss_ifhbss0_one_period_disu": {"steady": (True,), "grid": "disu"},
    "nbdtim2": {"nbdtim": 2},
    "mixed_ifhbss0_disu": {"steady": (True, False), "grid": "disu"},
    "noflow_one_period_ss_disu": {"nflw": 0, "steady": (True,), "grid": "disu"},
    "nbdtim1_one_period_ss_disu": {"nbdtim": 1, "steady": (True,), "grid": "disu"},
    # a single steady-state period with BCT and no STAIRCASE (verifier probe
    # H1: 3 steps to PERLEN, both engines)
    "noflow_one_period_ss_bct_no_staircase": {
        "nflw": 0,
        "steady": (True,),
        "bct": 1,
        "staircase": False,
    },
    "nbdtim1_one_period_ss_bct_no_staircase": {
        "nbdtim": 1,
        "steady": (True,),
        "bct": 1,
        "staircase": False,
    },
    "all_ss_ifhbss0_one_period_bct_no_staircase": {
        "steady": (True,),
        "bct": 1,
        "staircase": False,
    },
    "noflow_one_period_ss_bct_no_staircase_disu": {
        "nflw": 0,
        "steady": (True,),
        "bct": 1,
        "staircase": False,
        "grid": "disu",
    },
    "nbdtim1_one_period_ss_bct_no_staircase_disu": {
        "nbdtim": 1,
        "steady": (True,),
        "bct": 1,
        "staircase": False,
        "grid": "disu",
    },
    "all_ss_ifhbss0_one_period_bct_no_staircase_disu": {
        "steady": (True,),
        "bct": 1,
        "staircase": False,
        "grid": "disu",
    },
}


@pytest.mark.parametrize("key", list(_ATS_CONTROLS))
def test_fhb_staircase_ats_guard_controls(function_tmpdir, key):
    """The guard does not fire for the cases the engine runs right (probes
    s13, s19, s18, Gate 4 G1a, G1b, C1-C7, verifier probes B3, S1-S3 and
    H1). The models are transient unless `steady` says otherwise."""
    m, pkg = _ats_model(function_tmpdir, **_ATS_CONTROLS[key])
    pkg.write_file()
    assert (function_tmpdir / "t.fhb").exists()


@pytest.mark.parametrize(
    "kwargs, fires",
    [({}, False), ({"nbdtim": 1}, True), ({"nflw": 0}, True)],
    ids=["ifhbss0", "nbdtim1", "noflow"],
)
def test_fhb_staircase_ats_guard_no_dis(function_tmpdir, kwargs, fires):
    """Without DIS or DISU the guard checks only NFLW = 0 and NBDTIM = 1
    (nothing is known of the periods) and raises nothing else."""
    m, pkg = _ats_model(function_tmpdir, grid=None, steady=(), **kwargs)
    if fires:
        with pytest.raises(NotImplementedError, match="ATS"):
            pkg.write_file()
        assert not (function_tmpdir / "t.fhb").exists()
    else:
        pkg.write_file()
        assert (function_tmpdir / "t.fhb").exists()


def test_fhb_staircase_ats_noflow_loaded(function_tmpdir):
    """The hand file of probe s14 loads (no guard on load: the limit is
    declared) and writing it back raises the guard."""
    fhb = _fhb_text(" STAIRCASE", times=("0.0", "7.0", "20.0"), flows=())
    src = _hand_model(
        function_tmpdir / "hand", fhb, periods=[(30.0, 1, "TR")], ats="ATSA NPSTPS 1"
    )
    m = _load(src)
    pkg = m.get_package("FHB")
    assert pkg.staircase is True and pkg.nflw == 0
    m.change_model_ws(str(function_tmpdir / "out"))
    with pytest.raises(NotImplementedError, match="ATS"):
        pkg.write_file()


# ------------------------------------------------------------ engine

# (time, SPECIFIED FLOWS IN) per step and (time, head of cell 1) per step,
# from GWF2FHB7AD (see the module docstring); measured in probes s01/s02,
# s06/s07/s08 and s09 with 2.8.1 and 2.7.0
_STAIR_TR = (
    [(5, 100), (10, 100), (15, 200), (20, 200), (25, 200), (30, 200)],
    [(5, 10), (10, 10), (15, 12), (20, 12), (25, 12), (30, 12)],
)
_INTERP_TR = (
    [(5, 125), (10, 175), (15, 225), (20, 275), (25, 325), (30, 375)],
    [(5, 11), (10, 12), (15, 13), (20, 14), (25, 15), (30, 16)],
)

_ENGINE = {
    # id: (hand FHB, grid, periods, ats, fixed BAS, staircase read, expected)
    "tr": (_fhb_text(" STAIRCASE"), "dis", _TR, None, False, True, _STAIR_TR),
    "tr_interp": (_fhb_text(), "dis", _TR, None, False, False, _INTERP_TR),
    "ss_ifhbss1": (
        _fhb_text(" STAIRCASE", ifhbss=1),
        "dis",
        _SS3,
        None,
        False,
        True,
        ([(10, 100), (20, 200), (30, 200)], [(10, 10), (20, 12), (30, 12)]),
    ),
    "ss_ifhbss0": (
        _fhb_text(" STAIRCASE"),
        "dis",
        _SS3,
        None,
        False,
        True,
        ([(10, 100), (20, 100), (30, 100)], [(10, 10), (20, 10), (30, 10)]),
    ),
    "nbdtim1": (
        _fhb_text(
            " STAIRCASE", nb=1, times=("0.0",), flows=("100.0",), heads=("10.0",)
        ),
        "dis",
        _TR,
        None,
        False,
        True,
        (
            [(t, 100) for t in (5, 10, 15, 20, 25, 30)],
            [(t, 10) for t in (5, 10, 15, 20, 25, 30)],
        ),
    ),
    "mixed": (
        _fhb_text(" STAIRCASE"),
        "dis",
        [(10.0, 1, "SS"), (20.0, 4, "TR")],
        None,
        False,
        True,
        None,
    ),
    "disu": (
        _fhb_text(" STAIRCASE", node=True),
        "disu",
        _TR,
        None,
        False,
        True,
        _STAIR_TR,
    ),
    "disu_heads": (
        _fhb_text(" STAIRCASE", node=True, flows=()),
        "disu",
        _TR,
        None,
        False,
        True,
        None,
    ),
    "col197": (_case_fhb("col197_read")[0], "dis", _TR, None, False, True, _STAIR_TR),
    "col198": (
        _case_fhb("col198_not_read")[0],
        "dis",
        _TR,
        None,
        False,
        False,
        _INTERP_TR,
    ),
    "fixed_bas": (_fhb_text(" STAIRCASE"), "dis", _TR, None, True, True, _STAIR_TR),
    "ats_flow": (
        _fhb_text(" STAIRCASE", times=("0.0", "7.0", "20.0")),
        "dis",
        [(30.0, 1, "TR")],
        "ATSA NPSTPS 1",
        False,
        True,
        None,
    ),
    "heads_only": (
        _fhb_text(" STAIRCASE", times=("0.0", "7.0", "20.0"), flows=()),
        "dis",
        _TR,
        None,
        False,
        True,
        None,
    ),
    "ats_interp_heads_only": (
        _fhb_text(times=("0.0", "7.0", "20.0"), flows=()),
        "dis",
        [(30.0, 1, "TR")],
        "ATSA NPSTPS 1",
        False,
        False,
        None,
    ),
    "flows_only": (
        _fhb_text(" STAIRCASE", heads=()),
        "dis",
        _TR,
        None,
        False,
        True,
        (_STAIR_TR[0], None),
    ),
    "quoted_trailing_blanks": (
        _case_fhb("quoted_trailing_blanks")[0],
        "dis",
        _TR,
        None,
        False,
        True,
        _STAIR_TR,
    ),
    "quoted_unclosed": (
        _case_fhb("quoted_unclosed")[0],
        "dis",
        _TR,
        None,
        False,
        True,
        _STAIR_TR,
    ),
    "comments_before": (
        _fhb_text(" STAIRCASE", pre="# first comment\n# second comment\n"),
        "dis",
        _TR,
        None,
        False,
        True,
        _STAIR_TR,
    ),
}


def _engine_hand(ws, key):
    fhb, grid, periods, ats, fixed_bas, _, _ = _ENGINE[key]
    return _hand_model(
        ws, fhb, grid=grid, periods=periods, ats=ats, fixed_bas=fixed_bas
    )


@requires_usgt
@pytest.mark.parametrize("key", list(_ENGINE))
def test_fhb_staircase_engine(function_tmpdir, key):
    """The hand model and the same model with the FHB loaded and written back
    by FloPy give the same budgets and heads; where given, both equal the
    values of the contract. DISU with NFLW > 0 cannot be loaded (upstream
    item): 'disu' runs the hand file against MfUsgFhb built by API."""
    _, grid, _, _, _, flag, expected = _ENGINE[key]
    src = _engine_hand(function_tmpdir / "hand", key)
    bud, hds, echo = _run(src)
    assert echo is flag
    if expected is not None:
        assert bud == [(float(t), float(q)) for t, q in expected[0]]
    if expected is not None and expected[1] is not None:
        assert [t for t, _ in hds] == [float(t) for t, _ in expected[1]]
        assert [h for _, h in hds] == pytest.approx([float(h) for _, h in expected[1]])
    dst = function_tmpdir / "fp"
    if key == "disu":
        dst.mkdir()
        for f in src.iterdir():
            if f.name != "t.fhb":
                shutil.copy(f, dst / f.name)
        m, kw = _api_model(dst, "disu")
        _cls()(m, **kw, staircase=True, unitnumber=50, filenames="t.fhb").write_file()
    else:
        _rewrite(src, dst)
    assert _run(dst) == (bud, hds, echo)


@requires_usgt
@pytest.mark.parametrize("grid", ["dis", "disu"])
def test_fhb_staircase_engine_api(function_tmpdir, grid):
    """The FHB built by API with staircase=True runs as the hand file."""
    node = grid == "disu"
    src = _hand_model(
        function_tmpdir / "hand", _fhb_text(" STAIRCASE", node=node), grid=grid
    )
    dst = function_tmpdir / "api"
    dst.mkdir()
    for f in src.iterdir():
        if f.name != "t.fhb":
            shutil.copy(f, dst / f.name)
    m, kw = _api_model(dst, grid)
    _cls()(m, **kw, staircase=True, unitnumber=50, filenames="t.fhb").write_file()
    assert _run(dst) == _run(src)


@requires_usgt
def test_fhb_staircase_sensitivity(function_tmpdir):
    """With and without STAIRCASE the engine gives different results, in the
    sense of the Fortran (steps instead of interpolation), and FloPy keeps
    each one through load and write."""
    res = {}
    for label, opt in (("on", " STAIRCASE"), ("off", "")):
        src = _hand_model(function_tmpdir / label, _fhb_text(opt))
        _rewrite(src, function_tmpdir / f"{label}_fp")
        res[label] = (_run(src), _run(function_tmpdir / f"{label}_fp"))
    assert res["on"][0] == res["on"][1]
    assert res["off"][0] == res["off"][1]
    assert res["on"][0][0] != res["off"][0][0]
    assert res["on"][0][0] == [(float(t), float(q)) for t, q in _STAIR_TR[0]]
    assert res["off"][0][0] == [(float(t), float(q)) for t, q in _INTERP_TR[0]]


@requires_usgt
def test_fhb_ats_noflow_engine_defect(function_tmpdir):
    """Probe for the D-3 guard (R-005): the hand file with ATS, STAIRCASE and
    NFLW = 0 stops after one step with a negative DELT and still reports a
    normal termination."""
    fhb = _fhb_text(" STAIRCASE", times=("0.0", "7.0", "20.0"), flows=())
    ws = _hand_model(
        function_tmpdir / "hand", fhb, periods=[(30.0, 1, "TR")], ats="ATSA NPSTPS 1"
    )
    ok, buff = run_model(USGT_EXE, "t.nam", model_ws=str(ws), silent=True, report=True)
    lst = (ws / "t.list").read_text()
    assert ok and any("normal termination" in b.lower() for b in buff)
    assert "NEGATIVE TIME STEP" in lst
    assert lst.count("VOLUMETRIC BUDGET FOR ENTIRE MODEL") == 1


_NB1 = {"nb": 1, "times": ("0.0",), "flows": ("100.0",), "heads": ("10.0",)}
_ATS_DEFECT = {
    # id: (hand FHB, periods) with STAIRCASE, ATS and NFLW > 0
    "nbdtim1": (_fhb_text(" STAIRCASE", **_NB1), [(30.0, 1, "TR")]),
    "nbdtim1_flows_only": (
        _fhb_text(" STAIRCASE", **{**_NB1, "heads": ()}),
        [(30.0, 1, "TR")],
    ),
    "all_ss_ifhbss0": (
        _fhb_text(" STAIRCASE", times=("0.0", "7.0", "20.0")),
        [(10.0, 1, "SS"), (10.0, 1, "SS")],
    ),
}


@requires_usgt
@pytest.mark.parametrize("key", list(_ATS_DEFECT))
def test_fhb_ats_engine_defect(function_tmpdir, key):
    """Probes for the widened guard (R-005, Gate 4 P2-P4): with NBDTIM = 1, or
    all periods steady with IFHBSS = 0, GWF2FHB7AD returns at :449 before it
    sets TIMFHB, and the engine stops after one step with a negative DELT and
    a normal termination; FloPy loads the file and refuses to write it."""
    fhb, periods = _ATS_DEFECT[key]
    ws = _hand_model(
        function_tmpdir / "hand", fhb, periods=periods, ats="ATSA NPSTPS 1"
    )
    ok, buff = run_model(USGT_EXE, "t.nam", model_ws=str(ws), silent=True, report=True)
    lst = (ws / "t.list").read_text()
    assert ok and any("normal termination" in b.lower() for b in buff)
    assert "NEGATIVE TIME STEP" in lst
    assert lst.count("VOLUMETRIC BUDGET FOR ENTIRE MODEL") == 1
    m = _load(ws)
    m.change_model_ws(str(function_tmpdir / "out"))
    with pytest.raises(NotImplementedError, match="ATS"):
        m.get_package("FHB").write_file()


_MIXED = [(10.0, 1, "SS"), (20.0, 4, "TR")]


@requires_usgt
@pytest.mark.parametrize("ifhbss", [0, 1], ids=["ifhbss0", "ifhbss1"])
def test_fhb_ats_mixed_engine(function_tmpdir, ifhbss):
    """Control G1 (Gate 4): a steady-state plus transient model (ITRSS = -1)
    with STAIRCASE, ATS, NFLW > 0 and NBDTIM > 1 runs right in the engine
    (no negative step, cuts at the times 7 and 20, same end time as without
    STAIRCASE), and FloPy writes it without the guard, both when loaded and
    when built by API, with the same results."""
    times = ("0.0", "7.0", "20.0")
    ats = "ATSA NPSTPS 1"
    src = _hand_model(
        function_tmpdir / "hand",
        _fhb_text(" STAIRCASE", times=times, ifhbss=ifhbss),
        periods=_MIXED,
        ats=ats,
    )
    ref = _hand_model(
        function_tmpdir / "interp",
        _fhb_text(times=times, ifhbss=ifhbss),
        periods=_MIXED,
        ats=ats,
    )
    bud, hds, echo = _run(src)
    assert echo is True
    assert "NEGATIVE TIME STEP" not in (src / "t.list").read_text()
    times_run = [t for t, _ in bud]
    assert 7.0 in times_run and 20.0 in times_run
    assert times_run[-1] == _run(ref)[0][-1][0]
    _rewrite(src, function_tmpdir / "fp")
    assert _run(function_tmpdir / "fp") == (bud, hds, echo)
    dst = function_tmpdir / "api"
    dst.mkdir()
    for f in src.iterdir():
        if f.name != "t.fhb":
            shutil.copy(f, dst / f.name)
    m = MfUsg(modelname="t", model_ws=str(dst))
    MfUsgDis(
        m,
        nlay=1,
        nrow=1,
        ncol=5,
        nper=2,
        perlen=[10.0, 20.0],
        nstp=[1, 4],
        steady=[True, False],
    )
    MfUsgOc(m, atsa=1, npsteps=1)
    _cls()(
        m,
        nbdtim=3,
        nflw=1,
        nhed=1,
        ifhbss=ifhbss,
        bdtime=[0.0, 7.0, 20.0],
        ds5=[[0, 0, 4, 0, 100.0, 200.0, 300.0]],
        ds7=[[0, 0, 0, 0, 10.0, 12.0, 14.0]],
        staircase=True,
        unitnumber=50,
        filenames="t.fhb",
    ).write_file()
    assert _run(dst) == (bud, hds, echo)


_SINGLE_SS = {
    # id: hand FHB with STAIRCASE, one per branch of the guard
    "noflow": {"flows": ()},
    "nbdtim1": _NB1,
    "ifhbss0": {},
}


@requires_usgt
@pytest.mark.parametrize("key", list(_SINGLE_SS))
def test_fhb_ats_single_ss_engine(function_tmpdir, key):
    """Control for the guard (R-005, Gate 4b): with one steady-state period,
    ATS and no BCT the engine takes one step with no negative step, and the result
    is the same without STAIRCASE; FloPy writes the file and it runs the same
    (verifier probes S1-S3)."""
    kw = {"times": ("0.0", "7.0", "20.0"), **_SINGLE_SS[key]}
    periods = [(30.0, 1, "SS")]
    ats = "ATSA NPSTPS 1"
    src = _hand_model(
        function_tmpdir / "hand",
        _fhb_text(" STAIRCASE", **kw),
        periods=periods,
        ats=ats,
    )
    ref = _hand_model(
        function_tmpdir / "nostair", _fhb_text(**kw), periods=periods, ats=ats
    )
    bud, hds, echo = _run(src)
    assert echo is True
    assert "NEGATIVE TIME STEP" not in (src / "t.list").read_text()
    assert _run(ref)[:2] == (bud, hds)
    _rewrite(src, function_tmpdir / "fp")
    assert _run(function_tmpdir / "fp") == (bud, hds, echo)


@requires_usgt
@pytest.mark.parametrize("key", list(_SINGLE_SS))
def test_fhb_ats_single_ss_bct_engine_defect(function_tmpdir, key):
    """Probe for the guard with BCT (R-005, Gate 4c): with one steady-state
    period, BCT in the name file (ITRNSP = 0), ATS with the default first
    step of 1.0 (below PERLEN) and STAIRCASE, the engine stops after one step
    with a negative DELT and a normal termination; FloPy loads the file and
    refuses to write it (verifier probe H1, E2 and E4)."""
    kw = {"times": ("0.0", "7.0", "20.0"), **_SINGLE_SS[key]}
    ws = _hand_model(
        function_tmpdir / "hand",
        _fhb_text(" STAIRCASE", **kw),
        periods=[(30.0, 1, "SS")],
        ats="ATSA NPSTPS 1",
        bct=True,
    )
    ok, buff = run_model(USGT_EXE, "t.nam", model_ws=str(ws), silent=True, report=True)
    lst = (ws / "t.list").read_text()
    assert ok and any("normal termination" in b.lower() for b in buff)
    assert "NEGATIVE TIME STEP" in lst
    assert lst.count("VOLUMETRIC BUDGET FOR ENTIRE MODEL") == 1
    m = _load(ws)
    m.change_model_ws(str(function_tmpdir / "out"))
    with pytest.raises(NotImplementedError, match="ATS"):
        m.get_package("FHB").write_file()


@requires_usgt
def test_fhb_staircase_engine_crlf(function_tmpdir, monkeypatch):
    """A hand FHB with CRLF line ends runs as the LF one, and the FHB that
    FloPy writes back with CRLF (as on Windows) runs the same (probe E1)."""
    lf = _hand_model(function_tmpdir / "lf", _fhb_text(" STAIRCASE"))
    crlf = _hand_model(function_tmpdir / "crlf", _fhb_text(" STAIRCASE"))
    data = (crlf / "t.fhb").read_bytes().replace(b"\r\n", b"\n")
    (crlf / "t.fhb").write_bytes(data.replace(b"\n", b"\r\n"))
    res = _run(lf)
    assert res[0] == [(float(t), float(q)) for t, q in _STAIR_TR[0]]
    assert _run(crlf) == res
    _base_writes_crlf(monkeypatch)
    _rewrite(crlf, function_tmpdir / "fp")
    assert (function_tmpdir / "fp" / "t.fhb").read_bytes().count(b"\r\n") == 7
    assert _run(function_tmpdir / "fp") == res
