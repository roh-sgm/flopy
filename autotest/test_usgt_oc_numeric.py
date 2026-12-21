"""MfUsgOc, numeric output control with ATS records (ATS1RP) loaded as words.

Checked against USG-T 2.8.1: glo2basu1.f ATS1RP (4197-4271: fields 6 to 9
NPTIMES NPSTPS IBOOT IBOOTSCALE, defaults, DELTAT capped by TIMOT, DELTAT =
PERLEN in steady-state periods), GWF2BAS7OC (3580-3614: one ATS record and
one set of flags per stress period when IATS > 0, mfusg.f 158-165; ICBCFL =
2 sets IBDOPT = 2; INCODE < 0 reuses IOFLG), SGWF2BAS7N (4900-4913:
BOOTSTRAP and BOOTSTRAPSCALE words).

The OC files are hand-written as USG-T reads them; nothing here is written
by FloPy except the rewritten OC that is compared with the hand-written one.
Model: 3-node DISU line, 1 layer, flow only (no transport, so the known
2.8.1 defect of structured multi-layer dispersive models does not apply).
The engine runs need USGT_EXE.
"""

import re
import shutil
import struct
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from autotest.usgt_exe import USGT_EXE, requires_usgt
from flopy.mfusg import MfUsg, MfUsgOc

_DISU = """# DISU
3 1 7 0 {nper} 4 2 0
  0
INTERNAL               1     (1I10) -1 #nodelay
         3
INTERNAL               1   (3E15.6) -1 #top layer 1
   3.000000E+01   3.000000E+01   3.000000E+01
INTERNAL               1   (3E15.6) -1 #bot layer 1
   0.000000E+00   0.000000E+00   0.000000E+00
CONSTANT    1.000000E+02                           #area layer 1
INTERNAL               1     (3I10) -1 #iac
         2         3         2
INTERNAL               1     (7I10) -1 #ja
         1         2         2         1         3         3         2
CONSTANT    5.000000E+00                           #cl12
CONSTANT    1.000000E+01                           #fahl
"""
_TR = "     10.000000             1  1.000000  TR\n"
_SS = "      1.000000             1  1.000000  SS\n"
_FILES = {
    "t.bas": "# BAS6\nUNSTRUCTURED FREE\nCONSTANT          1   #ibound layer 1\n"
    "   -999.99\nCONSTANT    1.000000E+01   #strt layer 1\n",
    "t.lpf": "# LPF\n        50    -1E+30         0         0\n         0\n         0\n"
    "   1.000000E+00\n         0\n         0\nCONSTANT    1.000000E+00   #hk\n"
    "CONSTANT    1.000000E+00   #vka\nCONSTANT    1.000000E-03   #ss\n",
    "t.sms": "# SMS\n  1.00e-09  1.00e-11       100       100         2         1"
    "         1\n  7.00e-01  1.00e-01  2.00e-01  1.00e-03        20  1.00e+04"
    "  2.00e-01  1.00e+02\n         2         0         7         2         0"
    "  0.00e+00         0  1.00e-03\n",
    "t.chd": "# CHD\n         1\n 1    Stress Period 1\n 1   10.000000  10.000000\n"
    " -1\n -1\n",
    "t.wel": "# WEL\n         1        50\n         1         0\n         3     -0.50\n"
    "        -1         0\n        -1         0\n",
}
# two layers of 3 nodes (IVSD = 1, IVC read), for IOFLG by layer
_DISU2 = """# DISU two layers
6 2 20 1 {nper} 4 2 0
  0 0
INTERNAL 1 (FREE) -1 #nodelay
 3 3
CONSTANT 30.0 #top layer 1
CONSTANT 15.0 #top layer 2
CONSTANT 15.0 #bot layer 1
CONSTANT 0.0 #bot layer 2
CONSTANT 100.0 #area layer 1
CONSTANT 100.0 #area layer 2
INTERNAL 1 (FREE) -1 #iac
 3 4 3 3 4 3
INTERNAL 1 (FREE) -1 #ja
 1 2 4  2 1 3 5  3 2 6  4 5 1  5 4 6 2  6 5 3
INTERNAL 1 (FREE) -1 #ivc
 0 0 1  0 0 0 1  0 0 1  0 0 1  0 0 0 1  0 0 1
INTERNAL 1 (FREE) -1 #cl12
 0 5 7.5  0 5 5 7.5  0 5 7.5  0 5 7.5  0 5 5 7.5  0 5 7.5
INTERNAL 1 (FREE) -1 #fahl
 0 150 100  0 150 150 100  0 150 100  0 150 100  0 150 150 100  0 150 100
"""
_FILES2 = {
    "t.bas": "# BAS6\nUNSTRUCTURED FREE\nCONSTANT 1 #ibound layer 1\n"
    "CONSTANT 1 #ibound layer 2\n   -999.99\nCONSTANT 10.0 #strt layer 1\n"
    "CONSTANT 10.0 #strt layer 2\n",
    "t.lpf": "# LPF\n 50 -1E+30 0 0\n 0 0\n 0 0\n 1.0 1.0\n 0 0\n 0 0\n"
    + "CONSTANT 1.0 #hk\nCONSTANT 1.0 #vka\nCONSTANT 1.0E-3 #ss\n" * 2,
    "t.wel": "# WEL\n         1        50\n         1         0\n         6     -0.50\n"
    "        -1         0\n        -1         0\n",
}
_NAM = (
    "LIST 2 t.list\nDISU 11 t.disu\nBAS6 13 t.bas\nLPF 15 t.lpf\nSMS 32 t.sms\n"
    "CHD 24 t.chd\nWEL 20 t.wel\nOC 14 t.oc\nDATA(BINARY) 51 t.hds\n"
    "DATA(BINARY) 50 t.cbc\n"
)
_BOOT_NAM = "DATA(BINARY) 60 boot.hds\n"

ATS = "1.0 1.0E-5 4.0 1.5 2.0"  # DELTAT TMINAT TMAXAT TADJAT TCUTAT
FLAGS = "0 1 1 1\n0 0 1 0\n"  # INCODE IHDDFL IBUDFL ICBCFL / Hdpr Ddpr Hdsv Ddsv
TIMOT3 = "2.0 13.0 25.0\n"
STD = ["PRINT BUDGET", "SAVE BUDGET", "SAVE HEAD"]
_ATS_NAMES = ("DELTAT", "TMINAT", "TMAXAT", "TADJAT", "TCUTAT")


def num(opts="", timot="", recs=None, flags=None):
    """Hand-written numeric OC: first line, TIMOT, then per stress period
    one ATS record and its flags (GWF2BAS7OC once per period with ATS)."""
    recs = recs or [f"{ATS} 0 2 0 0"] * 3
    flags = flags or [FLAGS] * len(recs)
    text = f"# OC numeric (hand)\n 0 0 51 0 ATS{opts}\n{timot}"
    for rec, fl in zip(recs, flags):
        text += f" {rec}\n{fl}"
    return text


def _model(ws, oc_text, periods=_TR * 3, boot=None, nlay=1):
    """Write the hand-written model (1 or 2 layers) with oc_text into ws."""
    ws = Path(ws)
    ws.mkdir(parents=True, exist_ok=True)
    nper = len(periods.splitlines())
    disu = _DISU if nlay == 1 else _DISU2
    (ws / "t.disu").write_text(disu.format(nper=nper) + periods)
    files = dict(_FILES) if nlay == 1 else {**_FILES, **_FILES2}
    for name, text in files.items():
        (ws / name).write_text(text)
    (ws / "t.oc").write_text(oc_text)
    nam = _NAM
    if boot is not None:
        shutil.copyfile(boot, ws / "boot.hds")
        nam += _BOOT_NAM
    (ws / "t.nam").write_text(nam)
    return ws


def _load(ws, oc_text, periods=_TR * 3, fixed=False, nlay=1):
    ws = _model(ws, oc_text, periods, nlay=nlay)
    ml = MfUsg.load("t.nam", model_ws=str(ws), check=False, load_only=["DISU"])
    if fixed:
        ml.free_format_input = False
    return MfUsgOc.load(str(ws / "t.oc"), ml)


def _split(actions):
    """({ATS name: REAL value}, sorted other actions) of one period."""
    ats, other = {}, []
    for a in actions:
        words = a.split()
        if words[0].upper() in _ATS_NAMES:
            ats[words[0].upper()] = float(np.float32(float(words[1])))
        else:
            other.append(a.upper())
    return ats, sorted(other)


def _ats(deltat=1.0, tmaxat=4.0):
    return {
        "DELTAT": float(np.float32(deltat)),
        "TMINAT": float(np.float32(1.0e-5)),
        "TMAXAT": float(np.float32(tmaxat)),
        "TADJAT": float(np.float32(1.5)),
        "TCUTAT": float(np.float32(2.0)),
    }


def _spd(oc):
    return {k[0]: _split(v) for k, v in oc.stress_period_data.items()}


# id: (hand-written numeric OC, stress periods, expected attributes,
#      {period: (ATS values or None, other actions)})
CASES = {
    "control": (num(), _TR * 3, {"nptimes": 0, "npsteps": 2}, {}),
    "control_nptimes3": (
        num(" NPTIMES 3", TIMOT3, [f"{ATS} 3 2 0 0"] * 3),
        _TR * 3,
        {"nptimes": 3, "timot": [2.0, 13.0, 25.0], "npsteps": 2},
        {},
    ),
    "nptimes_rec0": (
        num(" NPTIMES 3", TIMOT3, [f"{ATS} 0 2 0 0"] * 3),
        _TR * 3,
        {"nptimes": 0, "timot": None, "npsteps": 2},
        {},
    ),
    "nptimes_differs": (
        num(
            " NPTIMES 3",
            TIMOT3,
            [f"{ATS} 2 2 0 0", f"{ATS} 1 2 0 0", f"{ATS} 5 2 0 0"],
        ),
        _TR * 3,
        {"nptimes": 3, "timot": [2.0, 13.0, 25.0], "npsteps": 2},
        {},
    ),
    "npstps_neg": (
        num(recs=[f"{ATS} 0 -2 0 0"] * 3),
        _TR * 3,
        {"nptimes": 0, "npsteps": 2},
        {},
    ),
    "iboot_inert": (
        num(recs=[f"{ATS} 0 2 1 1"] * 3),
        _TR * 3,
        {"npsteps": 2},
        {0: (None, sorted(STD + ["BOOTSTRAP", "BOOTSTRAPSCALE"]))},
    ),
    "iboot_change": (
        num(recs=[f"{ATS} 0 2 1 0", f"{ATS} 0 2 0 0", f"{ATS} 0 2 2 7"]),
        _TR * 3,
        {"npsteps": 2},
        {
            0: (None, sorted(STD + ["BOOTSTRAP"])),
            1: (None, sorted(STD + ["NOBOOTSTRAP"])),
            2: (None, sorted(STD + ["BOOTSTRAPSCALE"])),
        },
    ),
    "incode_reuse": (
        num(flags=[FLAGS, "-1 1 1 0\n", "-1 1 0 1\n"]),
        _TR * 3,
        {},
        {
            1: (None, ["PRINT BUDGET", "SAVE HEAD"]),
            2: (None, ["SAVE BUDGET", "SAVE HEAD"]),
        },
    ),
    "incode_reuse_layers": (
        num(flags=["1 1 1 1\n0 0 1 0\n", "-1 1 1 1\n", FLAGS]),
        _TR * 3,
        {},
        {
            0: (None, ["PRINT BUDGET", "SAVE BUDGET", "SAVE HEAD 1"]),
            1: (None, ["PRINT BUDGET", "SAVE BUDGET", "SAVE HEAD 1"]),
        },
    ),
    # two layers, IOFLG by layer (save head in layer 1, print head in layer
    # 2), reused by INCODE -1: the words must keep the layers
    "incode_reuse_two_layers": (
        num(flags=["1 1 1 1\n0 0 1 0\n1 0 0 0\n", "-1 1 1 1\n", FLAGS]),
        _TR * 3,
        {},
        {
            0: (None, ["PRINT BUDGET", "PRINT HEAD 2", "SAVE BUDGET", "SAVE HEAD 1"]),
            1: (None, ["PRINT BUDGET", "PRINT HEAD 2", "SAVE BUDGET", "SAVE HEAD 1"]),
        },
    ),
    "icbcfl2_first": (
        num(flags=["0 1 1 2\n0 0 1 0\n"] * 3),
        _TR * 3,
        {"compact": True, "compact_aux": False},
        {},
    ),
    "icbcfl2_after_zero": (
        num(flags=["0 1 1 0\n0 0 1 0\n", "0 1 1 2\n0 0 1 0\n", FLAGS]),
        _TR * 3,
        {"compact": True, "compact_aux": False},
        {0: (None, ["PRINT BUDGET", "SAVE HEAD"])},
    ),
    "ihddfl0_reuse": (
        num(flags=["0 0 1 1\n0 0 1 0\n", "-1 1 1 1\n", FLAGS]),
        _TR * 3,
        {},
        {0: (None, ["PRINT BUDGET", "SAVE BUDGET"])},
    ),
    # INCODE -1 with IHDDFL 0: IOFLG is reused, but IHDDFLAT = IHDDFL = 0
    # gives no head output (mfusg.f 162, glo2basu1.f 3289-3291)
    "incode_reuse_ihddfl0": (
        num(flags=[FLAGS, "-1 0 1 1\n", "-1 1 1 1\n"]),
        _TR * 3,
        {},
        {1: (None, ["PRINT BUDGET", "SAVE BUDGET"])},
    ),
    # IOFLG by layer (INCODE > 0) with IHDDFL 0: no head output
    "ihddfl0_by_layer": (
        num(flags=["1 0 1 1\n0 0 1 0\n", FLAGS, FLAGS]),
        _TR * 3,
        {},
        {0: (None, ["PRINT BUDGET", "SAVE BUDGET"])},
    ),
    "deltat_cap_sp1": (
        num(
            " NPTIMES 3",
            "0.25 9.25 25.0\n",
            ["5.0 1.0E-5 40.0 1.5 2.0 3 2 0 0"]
            + ["1.0 1.0E-5 40.0 1.5 2.0 3 2 0 0"] * 2,
        ),
        _TR * 3,
        {"nptimes": 3, "timot": [0.25, 9.25, 25.0]},
        {
            0: (_ats(0.25, 40.0), STD),
            1: (_ats(1.0, 40.0), STD),
            2: (_ats(1.0, 40.0), STD),
        },
    ),
    "deltat_cap_later": (
        num(
            " NPTIMES 3",
            TIMOT3,
            [
                "1.0 1.0E-5 40.0 1.5 2.0 3 2 0 0",
                "20.0 1.0E-5 40.0 1.5 2.0 3 2 0 0",
                "1.0 1.0E-5 40.0 1.5 2.0 3 2 0 0",
            ],
        ),
        _TR * 3,
        {"nptimes": 3, "timot": [2.0, 13.0, 25.0]},
        {
            0: (_ats(1.0, 40.0), STD),
            1: (_ats(11.0, 40.0), STD),
            2: (_ats(1.0, 40.0), STD),
        },
    ),
    "flow_transport_columns": (
        num(flags=["0 1 1 1 1\n0 0 1 0 1 1\n"] * 3),
        _TR * 3,
        {"npsteps": 2},
        {},
    ),
    # by layer: USG-T reads 4 values per layer line in a flow model
    "flow_transport_columns_layers": (
        num(flags=["1 1 1 1 1\n0 0 1 0 1 1\n"] * 3),
        _TR * 3,
        {"npsteps": 2},
        {k: (None, ["PRINT BUDGET", "SAVE BUDGET", "SAVE HEAD 1"]) for k in range(3)},
    ),
    "ss_nptimes_off": (
        num(" NPTIMES 3", TIMOT3, [f"{ATS} 0 2 0 0"] * 3),
        _SS + _TR * 2,
        {"nptimes": 0, "timot": None},
        {},
    ),
}
_DEFAULT_SPD = (_ats(), STD)
_NLAY = {"incode_reuse_two_layers": 2}


@pytest.mark.parametrize("case", list(CASES))
def test_oc_numeric_ats_load(function_tmpdir, case):
    """The hand-written numeric file loads as the expected words and loads
    again the same after FloPy writes it."""
    text, periods, attrs, spd = CASES[case]
    oc = _load(function_tmpdir / "n", text, periods, nlay=_NLAY.get(case, 1))
    assert oc.atsa
    for name, value in attrs.items():
        if name == "timot" and value is None:
            assert not oc.timot, oc.timot
        else:
            assert getattr(oc, name) == value, name
    got = _spd(oc)
    assert sorted(got) == list(range(len(periods.splitlines())))
    for kper in got:
        ats, other = spd.get(kper, _DEFAULT_SPD)
        ats = dict(_ats() if ats is None else ats)
        if periods.splitlines()[kper].endswith("SS"):
            # DELTAT = PERLEN: test_oc_numeric_ats_ss_deltat_unchanged
            ats.pop("DELTAT")
            got[kper][0].pop("DELTAT")
        assert got[kper] == (ats, other), kper
    path = function_tmpdir / "n" / "out.oc"
    oc.fn_path = str(path)
    oc.write_file()
    ml = MfUsg.load(
        "t.nam", model_ws=str(function_tmpdir / "n"), check=False, load_only=["DISU"]
    )
    again = MfUsgOc.load(str(path), ml)
    assert again.stress_period_data == oc.stress_period_data
    for name in ("nptimes", "timot", "npsteps", "compact", "compact_aux"):
        assert getattr(again, name) == getattr(oc, name), name


def test_oc_numeric_ats_ss_deltat_unchanged(function_tmpdir):
    """A steady-state period keeps DELTAT = PERLEN (ATS1RP :4256) when the
    ATS records have NPTIMES 0, as when they have the first-line NPTIMES."""
    on = _load(
        function_tmpdir / "on",
        num(" NPTIMES 3", TIMOT3, [f"{ATS} 3 2 0 0"] * 3),
        _SS + _TR * 2,
    )
    off = _load(function_tmpdir / "off", CASES["ss_nptimes_off"][0], _SS + _TR * 2)
    assert on.stress_period_data[(0, 0)][0] == off.stress_period_data[(0, 0)][0]
    assert on.stress_period_data[(0, 0)][0].startswith("DELTAT ")


def test_oc_numeric_ats_bootstrapping_load(function_tmpdir):
    """BOOTSTRAPPING on the numeric first line with IBOOT and IBOOTSCALE."""
    oc = _load(
        function_tmpdir,
        num(" BOOTSTRAPPING 60", recs=[f"{ATS} 0 2 1 1"] * 3),
    )
    assert oc.bootstrapping and oc.iugboot == 60
    got = _spd(oc)
    assert got[0] == (_ats(), sorted(STD + ["BOOTSTRAP", "BOOTSTRAPSCALE"]))
    assert got[1] == got[2] == (_ats(), STD)


# id: (hand-written numeric OC, match, fixed format)
GUARDS = {
    "nptimes_mixed": (
        num(
            " NPTIMES 3", TIMOT3, [f"{ATS} 3 2 0 0", f"{ATS} 0 2 0 0", f"{ATS} 3 2 0 0"]
        ),
        "(?s)NPTIMES.*word form",
        False,
    ),
    "nptimes_without_timot": (
        num(recs=[f"{ATS} 2 2 0 0"] * 3),
        "(?s)NPTIMES.*TIMOT",
        False,
    ),
    "npstps_varies": (
        num(recs=[f"{ATS} 0 2 0 0", f"{ATS} 0 3 0 0", f"{ATS} 0 2 0 0"]),
        "(?s)NPSTPS.*word form",
        False,
    ),
    "deltat_cap_not_real": (
        num(
            " NPTIMES 3",
            "0.3 9.3 25.0\n",
            ["5.0 1.0E-5 40.0 1.5 2.0 3 2 0 0"]
            + ["1.0 1.0E-5 40.0 1.5 2.0 3 2 0 0"] * 2,
        ),
        "(?s)TIMOT.*word form",
        False,
    ),
    "beyond_nptimes": (
        num(" NPTIMES 1", "2.0\n", [f"{ATS} 1 2 0 0"] * 3),
        "beyond NPTIMES",
        False,
    ),
    "incode_sp1": (
        num(flags=["-1 1 1 1\n", FLAGS, FLAGS]),
        "(?s)INCODE < 0.*IOFLG",
        False,
    ),
    "icbcfl_before_2": (
        num(flags=[FLAGS, "0 1 1 2\n0 0 1 0\n", FLAGS]),
        "(?s)ICBCFL.*word form",
        False,
    ),
    "fixed": (num(), "fixed format", True),
    "fastforward": (num(" FASTFORWARD 2 0 70"), "FASTFORWARD", False),
}


@pytest.mark.parametrize("case", list(GUARDS))
def test_oc_numeric_ats_guard(function_tmpdir, case):
    """Cases the word form cannot represent (USG-T reads them) and cases
    where USG-T itself fails are rejected on load, with the reason."""
    text, match, fixed = GUARDS[case]
    with pytest.raises(NotImplementedError, match=match):
        _load(function_tmpdir, text, fixed=fixed)


def test_oc_numeric_ats_timot_checked(function_tmpdir):
    """With all ATS records at NPTIMES 0, TIMOT is still read and must
    increase (PTIMES1RP stops otherwise)."""
    with pytest.raises(ValueError, match="TIMOT"):
        _load(
            function_tmpdir,
            num(" NPTIMES 3", "13.0 2.0 25.0\n", [f"{ATS} 0 2 0 0"] * 3),
        )


_WORDS_OC = (
    "# OC words (hand)\nATSA NPSTPS 2 BOOTSTRAPPING 60\nHEAD SAVE UNIT 51\n"
    "COMPACT BUDGET\n"
    + "".join(
        f"PERIOD {k}\n  DELTAT 1.0\n  TMINAT 1.0E-5\n  TMAXAT 4.0\n  TADJAT 1.5\n"
        "  TCUTAT 2.0\n  BOOTSTRAP\n  NOBOOTSTRAPSCALE\n  SAVE HEAD\n"
        "  PRINT BUDGET\n  SAVE BUDGET\n"
        for k in (1, 2, 3)
    )
)


_PERIOD_WORDS = [
    "  DELTAT 1.0",
    "  TMINAT 1.0E-5",
    "  TMAXAT 4.0",
    "  TADJAT 1.5",
    "  TCUTAT 2.0",
    "  BOOTSTRAP",
    "  NOBOOTSTRAPSCALE",
    "  SAVE HEAD",
    "  PRINT BUDGET",
    "  SAVE BUDGET",
]
# written by the base 6260007c for _WORDS_OC (lines after the first)
_WORDS_EXPECTED = [
    "ATSA NPSTPS 2  BOOTSTRAPPING 60",
    "HEAD PRINT FORMAT   0",
    "HEAD SAVE UNIT    51",
    "DRAWDOWN PRINT FORMAT   0",
    "COMPACT BUDGET",
] + [line for k in (1, 2, 3) for line in [f"period {k} "] + _PERIOD_WORDS]


def test_oc_words_bytes_unchanged(function_tmpdir):
    """Control: an OC file by words is written as before (bytes of the base
    6260007c, except the first line, which names the FloPy version)."""
    oc = _load(function_tmpdir, _WORDS_OC)
    path = function_tmpdir / "out.oc"
    oc.fn_path = str(path)
    oc.write_file()
    assert path.read_text().splitlines()[1:] == _WORDS_EXPECTED


_STEP = re.compile(r"TIME SUMMARY AT END OF TIME STEP\s+\d+\s+IN STRESS PERIOD\s+(\d+)")


def _compact(cbc):
    """True when the first budget record is compact (USG-T writes NLAY < 0
    in the header of a compact record: kstp kper text ncol nrow nlay)."""
    return struct.unpack("<i", cbc[32:36])[0] < 0


def _run(ws):
    from flopy.mbase import run_model

    success, buff = run_model(
        USGT_EXE, "t.nam", model_ws=str(ws), silent=True, report=True
    )
    lst = (ws / "t.list").read_text(errors="replace")
    return {
        "normal": success and any("normal termination" in b.lower() for b in buff),
        "steps": sorted(Counter(_STEP.findall(lst)).items()),
        "hds": (ws / "t.hds").read_bytes() if (ws / "t.hds").exists() else b"",
        "cbc": (ws / "t.cbc").read_bytes() if (ws / "t.cbc").exists() else b"",
        "boot": lst.count("...BOOTSTRAPPING..."),
        "scaling": lst.count("LARGEST SCALING"),
    }


def _pair(ws, text, periods=_TR * 3, boot=None, nlay=1):
    """Run the hand-written numeric file and the OC FloPy writes after
    loading it (all other files the same)."""
    hand = _model(ws / "hand", text, periods, boot, nlay)
    oc = MfUsgOc.load(
        str(hand / "t.oc"),
        MfUsg.load("t.nam", model_ws=str(hand), check=False, load_only=["DISU"]),
    )
    flopy_ws = _model(ws / "flopy", text, periods, boot, nlay)
    oc.fn_path = str(flopy_ws / "t.oc")
    oc.write_file()
    a, b = _run(hand), _run(flopy_ws)
    assert a["normal"] and b["normal"]
    # every case saves heads and budget: absent files must not compare equal
    for out in (a, b):
        assert out["hds"] and out["cbc"] and out["steps"]
    for key in ("steps", "hds", "cbc", "boot", "scaling"):
        assert a[key] == b[key], key
    return a


@requires_usgt
@pytest.mark.parametrize("case", list(CASES))
def test_oc_numeric_ats_engine(function_tmpdir, case):
    """USG-T gives the same heads, budget file and time steps per period for
    the hand-written numeric file and for the words FloPy writes."""
    text, periods, _, _ = CASES[case]
    _pair(function_tmpdir, text, periods, nlay=_NLAY.get(case, 1))


_SENSITIVITY = {
    "nptimes": (CASES["nptimes_rec0"][0], CASES["control_nptimes3"][0], "steps"),
    "incode": (
        CASES["incode_reuse"][0],
        num(flags=[FLAGS, "0 1 1 0\n0 0 0 0\n", "0 1 0 1\n0 0 0 0\n"]),
        "hds",
    ),
    "icbcfl": (CASES["icbcfl2_first"][0], CASES["control"][0], "cbc"),
    "deltat_cap": (
        CASES["deltat_cap_later"][0],
        CASES["deltat_cap_later"][0].replace(" 20.0 1.0E-5", " 5.0 1.0E-5"),
        "steps",
    ),
}


@requires_usgt
@pytest.mark.parametrize("case", list(_SENSITIVITY))
def test_oc_numeric_ats_sensitivity(function_tmpdir, case):
    """Changing the field changes what USG-T does, and FloPy follows."""
    a_text, b_text, key = _SENSITIVITY[case]
    assert a_text != b_text
    a = _pair(function_tmpdir / "a", a_text)
    b = _pair(function_tmpdir / "b", b_text)
    assert a[key] != b[key]
    if case == "icbcfl":
        # the difference is compact (ICBCFL = 2) against non-compact
        assert _compact(a["cbc"]) and not _compact(b["cbc"])


@requires_usgt
def test_oc_numeric_ats_bootstrapping_engine(function_tmpdir):
    """BOOTSTRAPPING with IBOOT and IBOOTSCALE: the boot file comes from an
    earlier run of the same model (heads every step). IBOOT 1 and
    IBOOTSCALE 1 change the solver report of the listing; FloPy follows."""
    src = _model(
        function_tmpdir / "src",
        num(recs=[f"{ATS} 0 1 0 0"] * 3),
    )
    assert _run(src)["normal"]
    boot = src / "t.hds"
    off = _pair(
        function_tmpdir / "off",
        num(" BOOTSTRAPPING 60", recs=[f"{ATS} 0 2 0 0"] * 3),
        boot=boot,
    )
    on = _pair(
        function_tmpdir / "on",
        num(" BOOTSTRAPPING 60", recs=[f"{ATS} 0 2 1 1"] * 3),
        boot=boot,
    )
    assert off["boot"] == 0 and off["scaling"] == 0
    assert on["boot"] > 0 and on["scaling"] > 0
