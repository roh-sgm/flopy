"""MfUsgOc: numeric output control without ATS, FASTFORWARD and FASTFORWARDC,
and the first numeric line with a BCT file in the name file.

Checked against USG-T 2.8.1 (glo2basu1.f = F, mfusg.f = M):
- GWF2BAS7OC (F 3580-3614): 4 flags and 4 IOFLG values per record without
  transport (ITRNSP = 0), 5 flags and 6 IOFLG values with it; INCODE < 0
  reuses IOFLG (F 3610-3614), which has no value before it is first read
  (F 976); ICBCFL = 2 sets IBDOPT = 2 for the rest of the run (F 3606) and
  IAUXSV is never set by numeric output control (F 998, 1460 only);
  IHDDFL = 0 writes no head or drawdown (F 4341); ISPCFL = 0 writes no
  concentration (glo2btnu1.f 4406).
- First record (SGWF2BAS7I, F 1066-1144): FASTFORWARD ISPFAST ITSFAST
  IUGFAST [IUCFAST with CLN] (IUDFAST is never read: IDPF is 0 there, F 60,
  1095); FASTFORWARDC ISPFASTC ITSFASTC IUGFASTC [IUCFASTC with CLN]
  [IUDFASTC with DPT, IUNIT(30)] (IUMFASTC is commented out, F 1121-1125);
  a missing field is 0 and a field that is not an integer stops USG-T
  (utl7u1.f URWORD). FASTFORWARD(C) or ATSA as the first word make the
  file one by words (F 1183-1184); on a later line they are skipped
  (F 1497-1502). With a BCT file in the name file (ITRUNIT, F 1190-1216)
  the first numeric line has 6 integers.
- Without ATS, the time steps up to the fast-forward step do not read
  output control (M 279-290 against M 503); with ATS it is read at the
  start of every stress period (M 158-159).

The OC files are hand-written as USG-T reads them; the engine tests compare
them with the OC FloPy writes after loading them, under the same engine.
Model: 3-node DISU line, 1 layer (2 layers for IOFLG by layer), free format,
3 transient stress periods of 2 time steps, no dispersion (the transport
BCT has IDISP 0). The fast-forward files come from an earlier run of the
same model in the same test. The helpers are copied from
test_usgt_oc_numeric.py (with the budget pattern that matches what USG-T
prints). The engine runs need USGT_EXE.
"""

import re
import shutil
import struct
import warnings
from pathlib import Path

import pytest

from autotest.usgt_exe import USGT_EXE, requires_usgt
from flopy.mfusg import MfUsg, MfUsgBct, MfUsgCln, MfUsgDpt, MfUsgOc

_DISU = """# DISU
3 1 7 0 3 4 2 0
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
# two layers of 3 nodes (IVSD = 1, IVC read), for IOFLG by layer
_DISU2 = """# DISU two layers
6 2 20 1 3 4 2 0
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
# 3 transient stress periods, NSTP 2, TSMULT 1
_PERIODS = "     10.000000             2  1.000000  TR\n" * 3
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
# BCT with ITRNSP = 0 (no transport): 6 integers on the first numeric line
_BCT_H5 = (
    "# BCT (hand) ITRNSP IPAKCB MCOMP ICBNDFLG ITVD IADSORB ICT CINACT CICLOSE"
    " IDISP IXDISP DIFFNC IZOD IFOD IFMBC IHEAT IMCOMP IDISPCLN NSEQITR\n"
    " 0 0 1 1 1 0 0 -999.0 1.0E-6 0 0 0.0 0 0 0 0 0 0 0\n"
    "CONSTANT 0.2 #prsity\nCONSTANT 0.0 #conc comp 1\n"
)
# BCT with ITRNSP = 1, MCOMP 1, IDISP 0 (no dispersion arrays):
# concentrations saved on unit 52
_BCT_TR = (
    "# BCT (hand) ITRNSP = 1, IDISP = 0\n"
    " 1 0 1 1 1 0 0 -999.0 1.0e-6 0 0 0.0 0 0 0 0 0 0 0\n"
    "CONSTANT 0.2 #prsity\nCONSTANT 10.0 #conc comp 1\n"
)
_BCT_NAM = {"h5": "BCT 150 t.bct\n", "tr": "BCT 150 t.bct\nDATA(BINARY) 52 t.con\n"}
_BCT_TEXT = {"h5": _BCT_H5, "tr": _BCT_TR}

NUM = "# OC numeric (hand)\n"
WORDS = "# OC words (hand)\n"
I0 = " 0 1 1 1\n 0 0 1 0\n"  # INCODE 0, IOFLG: save head
STD = ["PRINT BUDGET", "SAVE BUDGET", "SAVE HEAD"]
ALL6 = [(p, s) for p in (1, 2, 3) for s in (1, 2)]
AFTER = [(2, 2), (3, 1), (3, 2)]  # the time steps after FASTFORWARD 2 1
_ATS_WORDS = "  DELTAT 1.0\n  TMINAT 1.0E-5\n  TMAXAT 4.0\n  TADJAT 1.5\n  TCUTAT 2.0\n"


def _steps(steps, acts=("SAVE HEAD", "PRINT BUDGET", "SAVE BUDGET")):
    """Word blocks PERIOD p STEP s with the actions acts."""
    return "".join(
        f"PERIOD {p} STEP {s}\n" + "".join(f"  {a}\n" for a in acts) for p, s in steps
    )


_PER_ATS = "".join(
    f"PERIOD {p}\n" + _ATS_WORDS + "  SAVE HEAD\n  PRINT BUDGET\n  SAVE BUDGET\n"
    for p in (1, 2, 3)
)


def _model(ws, oc_text, nlay=1, bct=None, extra=()):
    """Write the hand-written model with oc_text into ws. bct: None, "h5"
    (ITRNSP 0) or "tr" (ITRNSP 1). extra: (name-file line, file to copy to
    the name of that line, or None) pairs."""
    ws = Path(ws)
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "t.disu").write_text((_DISU if nlay == 1 else _DISU2) + _PERIODS)
    files = dict(_FILES) if nlay == 1 else {**_FILES, **_FILES2}
    for name, text in files.items():
        (ws / name).write_text(text)
    (ws / "t.oc").write_text(oc_text)
    nam = _NAM
    if bct is not None:
        (ws / "t.bct").write_text(_BCT_TEXT[bct])
        nam += _BCT_NAM[bct]
    for line, src in extra:
        nam += line + "\n"
        if src is not None:
            shutil.copyfile(src, ws / line.split()[-1])
    (ws / "t.nam").write_text(nam)
    return ws


def _ml(ws, oc_text, nlay=1, bct=None, extra=(), icln=0):
    """Model of _model loaded with DISU only (a BCT file is always loaded);
    icln sets the CLN flag of the model (only the flag, no CLN package)."""
    ws = _model(ws, oc_text, nlay, bct, extra)
    ml = MfUsg.load("t.nam", model_ws=str(ws), check=False, load_only=["DISU"])
    ml.icln = icln
    return ml


def _load(ws, oc_text, nlay=1, bct=None, extra=(), icln=0):
    ml = _ml(ws, oc_text, nlay, bct, extra, icln)
    return MfUsgOc.load(str(Path(ws) / "t.oc"), ml)


def _written(oc, path):
    """Lines FloPy writes, without the heading (it names the FloPy version)."""
    oc.fn_path = str(path)
    oc.write_file()
    return Path(path).read_text().splitlines()[1:]


# ---------------------------------------------------------------- T1
# numeric files without ATS: (text, layers, BCT, expected stress_period_data,
# compact, compact_aux); actions as written by hand from GWF2BAS7OC
_TR_TEXT = (
    NUM + " 0 0 51 0 0 52\n"
    " 0 1 1 1 1\n 0 0 1 0 0 1\n -1 1 1 1 0\n"
    " 0 1 1 1 1\n 0 0 1 0 0 1\n -1 1 1 1 1\n"
    " 0 1 1 1 1\n 0 0 1 0 0 1\n -1 0 1 1 1\n"
)
_HC = STD + ["SAVE CONC"]
_TWO = ["PRINT BUDGET", "SAVE BUDGET", "PRINT HEAD 2", "SAVE HEAD 1"]
NUMERIC = {
    # INCODE -1 in the second time step reuses IOFLG (save head)
    "incode_reuse": (
        NUM + " 0 0 51 0\n" + (I0 + " -1 1 1 1\n") * 3,
        1,
        None,
        {(k, s): STD for k in range(3) for s in range(2)},
        False,
        True,
    ),
    # INCODE -1 with IHDDFL 0: IOFLG is reused but no head is written
    "incode_reuse_ihddfl0": (
        NUM + " 0 0 51 0\n" + (I0 + " -1 0 1 1\n") * 3,
        1,
        None,
        {(k, s): STD if s == 0 else STD[:2] for k in range(3) for s in range(2)},
        False,
        True,
    ),
    # IHDDFL 0 with IOFLG save head in the first time step
    "ihddfl0": (
        NUM + " 0 0 51 0\n 0 0 1 1\n 0 0 1 0\n" + I0 * 5,
        1,
        None,
        {(k, s): STD[:2] if k == s == 0 else STD for k in range(3) for s in range(2)},
        False,
        True,
    ),
    # ICBCFL 2 in every record: compact budget without AUX
    "icbcfl2": (
        NUM + " 0 0 51 0\n" + " 0 1 1 2\n 0 0 1 0\n" * 6,
        1,
        None,
        {(k, s): STD for k in range(3) for s in range(2)},
        True,
        False,
    ),
    # two layers, INCODE 1 (layer 1 save head, layer 2 print head), then
    # INCODE -1
    "incode_reuse_two_layers": (
        NUM + " 0 0 51 0\n" + " 1 1 1 1\n 0 0 1 0\n 1 0 0 0\n -1 1 1 1\n" * 3,
        2,
        None,
        {(k, s): _TWO for k in range(3) for s in range(2)},
        False,
        True,
    ),
    # transport (ITRNSP 1): ISPCFL 0 drops the concentration actions of the
    # reused IOFLG, ISPCFL 1 keeps them; IHDDFL 0 drops the head actions
    "transport_ispcfl": (
        _TR_TEXT,
        1,
        "tr",
        {
            (0, 0): _HC,
            (0, 1): STD,
            (1, 0): _HC,
            (1, 1): _HC,
            (2, 0): _HC,
            (2, 1): STD[:2] + ["SAVE CONC"],
        },
        False,
        True,
    ),
    # INCODE -1 in the first record with IHDDFL 0: no IOFLG value is used,
    # USG-T writes the budget only
    "incode_first_record_ihddfl0": (
        NUM + " 0 0 51 0\n -1 0 1 1\n" + I0 * 5,
        1,
        None,
        {(k, s): STD[:2] if k == s == 0 else STD for k in range(3) for s in range(2)},
        False,
        True,
    ),
    # the same after FASTFORWARD 2 1 (first record read in period 2 step 2)
    "incode_first_record_ihddfl0_after_fastforward": (
        NUM + " 0 0 51 0 FASTFORWARD 2 1 60\n -1 0 1 1\n" + I0 * 2,
        1,
        None,
        {(1, 1): STD[:2], (2, 0): STD, (2, 1): STD},
        False,
        True,
    ),
    # IOFLG read with IHDDFL 0 is kept whole: a later INCODE -1 with IHDDFL 1
    # writes its head actions
    "ioflg_kept_unfiltered": (
        NUM + " 0 0 51 0\n 0 0 1 0\n 0 0 1 0\n -1 1 1 0\n" + " 0 1 1 0\n 0 0 1 0\n" * 4,
        1,
        None,
        {
            (k, s): ["PRINT BUDGET"] if k == s == 0 else ["PRINT BUDGET", "SAVE HEAD"]
            for k in range(3)
            for s in range(2)
        },
        False,
        True,
    ),
    # ICBCFL 0, 2, 1, 2, -1, 0: after the first 2 every budget is compact,
    # so the later 1, 2 and -1 are not ICBCFL before it
    "icbcfl_2_1_2": (
        NUM
        + " 0 0 51 0\n"
        + "".join(f" 0 1 1 {c}\n 0 0 1 0\n" for c in (0, 2, 1, 2, -1, 0)),
        1,
        None,
        {
            (k, s): ["PRINT BUDGET", "SAVE HEAD"] if (k, s) in ((0, 0), (2, 1)) else STD
            for k in range(3)
            for s in range(2)
        },
        True,
        False,
    ),
    # the first ICBCFL 2 in a record with INCODE -1 also makes the budget
    # compact
    "icbcfl2_incode_reuse": (
        NUM + " 0 0 51 0\n 0 1 1 0\n 0 0 1 0\n -1 1 1 2\n" + I0 * 4,
        1,
        None,
        {
            (k, s): ["PRINT BUDGET", "SAVE HEAD"] if k == s == 0 else STD
            for k in range(3)
            for s in range(2)
        },
        True,
        False,
    ),
    # FASTFORWARDC 1 2 before FASTFORWARD 2 1: the step of FASTFORWARDC
    # decides, so four records are read
    "fastforwardc_earlier": (
        NUM + " 0 0 51 0 FASTFORWARD 2 1 60 FASTFORWARDC 1 2 61\n" + I0 * 4,
        1,
        None,
        {(k, s): STD for k in (1, 2) for s in range(2)},
        False,
        True,
    ),
    # a repeated FASTFORWARD keeps the last one (USG-T reads each in turn)
    "fastforward_repeated": (
        NUM + " 0 0 51 0 FASTFORWARD 2 1 60 FASTFORWARD 3 1 61\n" + I0,
        1,
        None,
        {(2, 1): STD},
        False,
        True,
    ),
    # flow (ITRNSP 0): USG-T reads 4 flags and 4 IOFLG values; the transport
    # columns are not read
    "flow_transport_columns": (
        NUM + " 0 0 51 0\n" + " 0 1 1 1 1\n 0 0 1 0 1 1\n" * 6,
        1,
        None,
        {(k, s): STD for k in range(3) for s in range(2)},
        False,
        True,
    ),
}


@pytest.mark.parametrize("case", list(NUMERIC))
def test_oc_noats_numeric_load(function_tmpdir, case):
    """Numeric output control without ATS loads as the actions USG-T takes:
    INCODE < 0 reuses IOFLG, IHDDFL = 0 drops the head actions, ISPCFL = 0
    the concentration actions, ICBCFL = 2 gives COMPACT BUDGET without AUX."""
    text, nlay, bct, spd, compact, aux = NUMERIC[case]
    oc = _load(function_tmpdir, text, nlay=nlay, bct=bct)
    assert not oc.atsa
    assert oc.stress_period_data == spd
    assert oc.compact == compact
    assert oc.compact_aux == aux
    if bct == "tr":
        assert oc.iuspc == 52


# ---------------------------------------------------------------- T2
def _compact(cbc):
    """True when the first budget record is compact (NLAY < 0 in its
    header: kstp kper text ncol nrow nlay)."""
    return struct.unpack("<i", cbc[32:36])[0] < 0


# USG-T writes "...AT END OF TIME STEP k IN STRESS PERIOD p"
_BUDGET = re.compile(
    r"VOLUMETRIC BUDGET FOR ENTIRE MODEL AT END OF TIME STEP\s+(\d+),?\s+"
    r"(?:IN\s+)?STRESS PERIOD\s+(\d+)"
)
_SAVED = re.compile(
    r"HEAD WILL BE SAVED ON UNIT\s+\d+\s+AT END OF TIME STEP\s+(\d+),?\s+"
    r"STRESS PERIOD\s+(\d+)"
)
_CSAVED = re.compile(
    r"CONC WILL BE SAVED ON UNIT\s+\d+\s+AT END OF TIME STEP\s+(\d+),?\s+"
    r"STRESS PERIOD\s+(\d+)"
)
# the solver report of each flow time step (the time summary is printed
# only with the budget)
_STEP = re.compile(
    r"CALLS TO SPARSE MATRIX SOLVER PACKAGE\s+IN FLOW TIME STEP\s+(\d+)\s+"
    r"STRESS PERIOD\s+(\d+)"
)


def _pairs(rx, text):
    """(time step, stress period) of each match, as integers."""
    return [(int(a), int(b)) for a, b in rx.findall(text)]


def _run(ws):
    from flopy.mbase import run_model

    success, buff = run_model(
        USGT_EXE, "t.nam", model_ws=str(ws), silent=True, report=True
    )
    lst = (ws / "t.list").read_text(errors="replace")

    def read(name):
        return (ws / name).read_bytes() if (ws / name).exists() else b""

    return {
        "normal": success and any("normal termination" in b.lower() for b in buff),
        # last line the engine printed; when USG-T writes the error only to
        # the listing this is the run start line
        "tail": next((b.strip() for b in reversed(buff) if b.strip()), ""),
        # time steps simulated, once each
        "steps": list(dict.fromkeys(_pairs(_STEP, lst))),
        "hds": read("t.hds"),
        "cbc": read("t.cbc"),
        "con": read("t.con"),
        "budgets": _pairs(_BUDGET, lst),
        "saved": _pairs(_SAVED, lst),
        "csaved": _pairs(_CSAVED, lst),
    }


_KEYS = ("steps", "hds", "cbc", "con", "budgets", "saved", "csaved")


def _pair(ws, text, expect, nlay=1, bct=None, extra=()):
    """Run the hand-written file and the OC FloPy writes after loading it
    (all other files the same). expect: {key: expected list} for steps,
    budgets, saved (and csaved), checked on the hand-written run."""
    hand = _model(ws / "hand", text, nlay, bct, extra)
    oc = MfUsgOc.load(
        str(hand / "t.oc"),
        MfUsg.load("t.nam", model_ws=str(hand), check=False, load_only=["DISU"]),
    )
    flopy_ws = _model(ws / "flopy", "", nlay, bct, extra)
    oc.fn_path = str(flopy_ws / "t.oc")
    oc.write_file()
    a, b = _run(hand), _run(flopy_ws)
    assert a["normal"], f"the hand-written file did not end normally: {a['tail']!r}"
    assert b["normal"], f"the OC FloPy writes did not end normally: {b['tail']!r}"
    assert a["hds"] and a["cbc"]
    # expected lists, so also their length: no list compared is empty
    for key, value in expect.items():
        assert len(a[key]) == len(value), key
        assert a[key] == value, key
    for key in _KEYS:
        assert a[key] == b[key], key
    return a


def _all(*steps):
    return [(s, p) for p, s in steps]


_SIX = _all(*ALL6)
ENGINE = {
    "incode_reuse": (
        "incode_reuse",
        {"steps": _SIX, "budgets": _SIX, "saved": _SIX},
    ),
    "incode_reuse_ihddfl0": (
        "incode_reuse_ihddfl0",
        {"steps": _SIX, "budgets": _SIX, "saved": _all((1, 1), (2, 1), (3, 1))},
    ),
    "ihddfl0": (
        "ihddfl0",
        {"steps": _SIX, "budgets": _SIX, "saved": _SIX[1:]},
    ),
    "icbcfl2": ("icbcfl2", {"steps": _SIX, "budgets": _SIX, "saved": _SIX}),
    "incode_reuse_two_layers": (
        "incode_reuse_two_layers",
        {"steps": _SIX, "budgets": _SIX, "saved": _SIX},
    ),
    "transport_ispcfl": (
        "transport_ispcfl",
        {
            "steps": _SIX,
            "budgets": _SIX,
            "saved": _SIX[:5],
            "csaved": _all((1, 1), (2, 1), (2, 2), (3, 1), (3, 2)),
        },
    ),
}


@requires_usgt
@pytest.mark.parametrize("case", list(ENGINE))
def test_oc_noats_numeric_engine(function_tmpdir, case):
    """USG-T gives the same heads, budget file, concentrations, time steps,
    printed budgets and saved heads for the hand-written numeric file and
    for the words FloPy writes."""
    key, expect = ENGINE[case]
    text, nlay, bct, _, compact, _ = NUMERIC[key]
    a = _pair(function_tmpdir, text, expect, nlay=nlay, bct=bct)
    assert _compact(a["cbc"]) == compact
    if bct == "tr":
        assert a["con"]


@requires_usgt
def test_oc_noats_numeric_engine_sensitivity(function_tmpdir):
    """Changing the INCODE -1 record (IHDDFL 1 to 0) changes the heads USG-T
    saves, and FloPy follows."""
    a_text, b_text = NUMERIC["incode_reuse"][0], NUMERIC["incode_reuse_ihddfl0"][0]
    assert a_text.replace(" -1 1 1 1", " -1 0 1 1") == b_text
    a = _pair(function_tmpdir / "a", a_text, {"saved": _SIX})
    b = _pair(function_tmpdir / "b", b_text, {"saved": _all((1, 1), (2, 1), (3, 1))})
    assert a["hds"] != b["hds"]


# ---------------------------------------------------------------- T3
GUARDS = {
    "incode_first_record": (
        NUM + " 0 0 51 0\n -1 1 1 1\n" + I0 * 5,
        "(?s)INCODE < 0.*IOFLG",
    ),
    "incode_first_record_after_fastforward": (
        NUM + " 0 0 51 0 FASTFORWARD 2 1 60\n -1 1 1 1\n" + I0 * 2,
        "(?s)INCODE < 0.*IOFLG",
    ),
    "icbcfl_before_2": (
        NUM + " 0 0 51 0\n" + I0 + " 0 1 1 2\n 0 0 1 0\n" * 5,
        "(?s)ICBCFL.*word form",
    ),
}


@pytest.mark.parametrize("case", list(GUARDS))
def test_oc_noats_guard_load(function_tmpdir, case):
    """Numeric files the word form cannot represent, or where USG-T gives
    undefined output, raise NotImplementedError and no OC is built."""
    text, match = GUARDS[case]
    ml = _ml(function_tmpdir, text)
    with pytest.raises(NotImplementedError, match=match) as err:
        MfUsgOc.load(str(function_tmpdir / "t.oc"), ml)
    assert err.type is NotImplementedError
    assert ml.get_package("OC") is None


def _structured_dpt(ws):
    """Structured (DIS) model with BCT and DPT packages."""
    from flopy.modflow import ModflowDis

    ml = MfUsg(modelname="t", model_ws=str(ws), structured=True)
    ModflowDis(ml, nlay=1, nrow=1, ncol=3, nper=3, nstp=2)
    MfUsgBct(ml)
    MfUsgDpt(ml)
    return ml


@pytest.mark.parametrize("iudfastc", [0, 62])
def test_oc_noats_guard_fastforwardc_dpt_structured(function_tmpdir, iudfastc):
    """FASTFORWARDC with DPT on a structured grid and IUDFASTC > 0: USG-T
    reads the immobile concentrations into an array it allocates only for
    unstructured grids (glo2basu1.f 2380-2385, 2421; USG-T 2.8.1 and 2.7.0
    end with a segmentation fault, so no engine test runs this case).
    write_file raises NotImplementedError before the file is opened; with
    IUDFASTC 0 the file is written."""
    ml = _structured_dpt(function_tmpdir)
    oc = MfUsgOc(
        ml,
        stress_period_data={(1, 1): ["SAVE HEAD"]},
        fastforwardc=1,
        ispfastc=2,
        itsfastc=1,
        iugfastc=61,
        iudfastc=iudfastc,
    )
    path = function_tmpdir / "out.oc"
    path.write_text("previous\n")
    oc.fn_path = str(path)
    if iudfastc:
        with pytest.raises(NotImplementedError, match="IUDFASTC") as err:
            oc.write_file()
        assert err.type is NotImplementedError
        assert path.read_text() == "previous\n"
    else:
        oc.write_file()
        assert path.read_text().splitlines()[1] == "FASTFORWARDC 2 1 61 0"


# ---------------------------------------------------------------- T4
_HEAD_WORDS = "HEAD SAVE UNIT 51\n"
# id: (first record, ATS, CLN, expected attributes, expected first record
#      written by FloPy)
WORDS_FF = {
    "atsa_line": (
        "ATSA FASTFORWARD 2 1 60",
        True,
        0,
        {"fastforward": 1, "ispfast": 2, "itsfast": 1, "iugfast": 60},
        "ATSA FASTFORWARD 2 1 60",
    ),
    "first_word": (
        "FASTFORWARD 2 1 60",
        False,
        0,
        {"fastforward": 1, "ispfast": 2, "itsfast": 1, "iugfast": 60},
        "FASTFORWARD 2 1 60",
    ),
    "atsa_npstps_bootstrapping": (
        "ATSA NPSTPS 2 FASTFORWARD 2 1 60 BOOTSTRAPPING 70",
        True,
        0,
        {"fastforward": 1, "iugfast": 60, "npsteps": 2, "iugboot": 70},
        "ATSA NPSTPS 2 FASTFORWARD 2 1 60 BOOTSTRAPPING 70",
    ),
    "first_word_bootstrapping": (
        "FASTFORWARD 2 1 60 BOOTSTRAPPING 70",
        False,
        0,
        {"fastforward": 1, "iugfast": 60, "iugboot": 70},
        "FASTFORWARD 2 1 60 BOOTSTRAPPING 70",
    ),
    # without CLN the fourth integer is not read (the option scan goes on)
    "cln_field_without_cln": (
        "FASTFORWARD 2 1 60 61",
        False,
        0,
        {"fastforward": 1, "iugfast": 60, "iucfast": 0},
        "FASTFORWARD 2 1 60",
    ),
    "cln": (
        "FASTFORWARD 2 1 60 61",
        False,
        1,
        {"fastforward": 1, "iugfast": 60, "iucfast": 61},
        "FASTFORWARD 2 1 60 61",
    ),
    # missing fields are 0 (URWORD reads a blank word as 0)
    "missing_fields": (
        "FASTFORWARD 2",
        False,
        0,
        {"fastforward": 1, "ispfast": 2, "itsfast": 0, "iugfast": 0},
        "FASTFORWARD 2 0 0",
    ),
    # FASTFORWARDC before FASTFORWARD on the line; FloPy writes FASTFORWARD
    # first
    "both_cln_bootstrapping": (
        "ATSA FASTFORWARDC 2 1 62 63 FASTFORWARD 2 1 60 61 BOOTSTRAPPING 70 71",
        True,
        1,
        {
            "fastforward": 1,
            "iucfast": 61,
            "fastforwardc": 1,
            "ispfastc": 2,
            "itsfastc": 1,
            "iugfastc": 62,
            "iucfastc": 63,
            "iugboot": 70,
            "iucboot": 71,
        },
        "ATSA FASTFORWARD 2 1 60 61 FASTFORWARDC 2 1 62 63 BOOTSTRAPPING 70 71",
    ),
}


@pytest.mark.parametrize("case", list(WORDS_FF))
def test_oc_fastforward_words_load_write(function_tmpdir, case):
    """FASTFORWARD(C) by words loads with the fields USG-T reads and is
    written on the first record (on the ATSA line, or as the first word),
    not on a line of its own (which USG-T skips)."""
    first, ats, icln, attrs, expected = WORDS_FF[case]
    body = _PER_ATS if ats else _steps(AFTER)
    oc = _load(function_tmpdir, WORDS + first + "\n" + _HEAD_WORDS + body, icln=icln)
    for name, value in attrs.items():
        assert getattr(oc, name) == value, name
    lines = _written(oc, function_tmpdir / "out.oc")
    assert lines[0] == expected
    assert not any(line.startswith("FASTFORWARD") for line in lines[1:])
    # loads again the same
    again = _load(function_tmpdir / "again", "\n".join(["#"] + lines) + "\n", icln=icln)
    for name, value in attrs.items():
        assert getattr(again, name) == value, name
    assert again.stress_period_data == oc.stress_period_data


@pytest.mark.parametrize(
    "first",
    ["FASTFORWARD 2 X 60", "FASTFORWARD 2 BOOTSTRAPPING 60", "FASTFORWARDC 2.5"],
)
def test_oc_fastforward_not_integer(function_tmpdir, first):
    """A FASTFORWARD(C) field that is not an integer stops USG-T (URWORD):
    ValueError on load."""
    with pytest.raises(ValueError, match="FASTFORWARD"):
        _load(function_tmpdir, WORDS + first + "\n" + _HEAD_WORDS + _steps(AFTER))


# ---------------------------------------------------------------- T5
_DPT_NAM = "DPT 160 t.dpt"


def _dpt_model(ws, first, icln=0):
    """Model with a DPT entry in the name file (skipped by load_only; the
    file is not read)."""
    ws = Path(ws)
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "t.dpt").write_text("# not read\n")
    return _ml(
        ws,
        WORDS + first + "\n" + _HEAD_WORDS + _steps(AFTER),
        extra=[(_DPT_NAM, None)],
        icln=icln,
    )


# id: (CLN, DPT, expected iucfastc, iudfastc, first record written)
FFC_FIELDS = {
    "none": (0, False, 0, 0, "FASTFORWARDC 2 1 61"),
    "cln": (1, False, 62, 0, "FASTFORWARDC 2 1 61 62"),
    "dpt": (0, True, 0, 62, "FASTFORWARDC 2 1 61 62"),
    "cln_dpt": (1, True, 62, 63, "FASTFORWARDC 2 1 61 62 63"),
}


@pytest.mark.parametrize("case", list(FFC_FIELDS))
def test_oc_fastforwardc_fields(function_tmpdir, case):
    """FASTFORWARDC loads (no AttributeError) with IUCFASTC when the model
    has CLN and IUDFASTC when the name file has DPT; IUMFASTC is not read."""
    icln, dpt, iuc, iud, expected = FFC_FIELDS[case]
    first = "FASTFORWARDC 2 1 61 62 63 64"
    if dpt:
        ml = _dpt_model(function_tmpdir, first, icln=icln)
    else:
        ml = _ml(
            function_tmpdir,
            WORDS + first + "\n" + _HEAD_WORDS + _steps(AFTER),
            icln=icln,
        )
    oc = MfUsgOc.load(str(function_tmpdir / "t.oc"), ml)
    assert (oc.fastforwardc, oc.ispfastc, oc.itsfastc, oc.iugfastc) == (1, 2, 1, 61)
    assert (oc.iucfastc, oc.iudfastc, oc.iumfastc) == (iuc, iud, 0)
    assert _written(oc, function_tmpdir / "out.oc")[0] == expected


def test_oc_fastforwardc_dpt_with_name_file(function_tmpdir):
    """Loaded with the model (OC before DPT in the name file), FASTFORWARDC
    reads IUDFASTC."""
    _dpt_model(function_tmpdir, "FASTFORWARDC 2 1 61 62")
    ml = MfUsg.load(
        "t.nam", model_ws=str(function_tmpdir), check=False, load_only=["DISU", "OC"]
    )
    oc = ml.get_package("OC")
    assert (oc.fastforwardc, oc.iugfastc, oc.iudfastc) == (1, 61, 62)


# ---------------------------------------------------------------- T6, T7, T7b, T9
def _ff_source(ws, bct=None):
    """Run the model with words that save heads (and concentrations) at
    every time step; return the head and concentration files."""
    acts = ("SAVE HEAD", "PRINT BUDGET", "SAVE BUDGET")
    head = WORDS + _HEAD_WORDS
    if bct == "tr":
        acts += ("SAVE CONC",)
        head += "CONC SAVE UNIT 52\n"
    src = _model(ws, head + _steps(ALL6, acts), bct=bct)
    out = _run(src)
    assert out["normal"], out["tail"]
    assert out["saved"] == _SIX
    if bct == "tr":
        assert out["csaved"] == _SIX
    return src / "t.hds", src / "t.con"


def _ffx(hds):
    return [("DATA(BINARY) 60 ff.hds", hds)]


_AFTER = _all(*AFTER)
_ATS_STEPS = [(k, 2) for k in (2, 3, 4, 5)] + [(k, 3) for k in (1, 2, 3, 4, 5)]


@requires_usgt
def test_oc_fastforward_words_engine(function_tmpdir):
    """FASTFORWARD by words, without ATS (blocks only for the time steps
    after the fast-forward step) and with ATS on the ATSA line: USG-T gives
    the same results for the hand-written file and for the OC FloPy writes.
    ITSFAST 2 instead of 1 changes the time steps and saved heads."""
    hds, _ = _ff_source(function_tmpdir / "src")
    noats = WORDS + "FASTFORWARD 2 1 60\n" + _HEAD_WORDS + _steps(AFTER)
    a = _pair(
        function_tmpdir / "noats",
        noats,
        {"steps": _AFTER, "budgets": _AFTER, "saved": _AFTER},
        extra=_ffx(hds),
    )
    # the block of time step 2 2 is applied in step 3 1, the one of 3 1 in 3 2
    b = _pair(
        function_tmpdir / "its2",
        noats.replace("FASTFORWARD 2 1 60", "FASTFORWARD 2 2 60"),
        {"steps": _AFTER[1:], "budgets": _AFTER[1:], "saved": _AFTER[1:]},
        extra=_ffx(hds),
    )
    assert a["saved"] != b["saved"] and a["hds"] != b["hds"]
    _pair(
        function_tmpdir / "ats",
        WORDS + "ATSA FASTFORWARD 2 1 60\n" + _HEAD_WORDS + _PER_ATS,
        {"steps": _ATS_STEPS, "budgets": _ATS_STEPS, "saved": [(5, 2), (5, 3)]},
        extra=_ffx(hds),
    )


# records that differ in IHDDFL IBUDFL ICBCFL; the INCODE -1 record reuses
# IOFLG (save head) of the record before, the last one gives no output
_FF_RECORDS = [" 0 1 1 1\n 0 0 1 0\n", " -1 1 0 1\n", " 0 0 0 0\n 0 0 0 0\n"]
_FF_UNREAD = [" 0 1 1 1\n 1 0 1 0\n"] * 3
_FF_SPD = {(1, 1): STD, (2, 0): ["SAVE BUDGET", "SAVE HEAD"], (2, 1): []}


@pytest.mark.parametrize("unread", [False, True], ids=["three_records", "six_records"])
def test_oc_fastforward_numeric_load(function_tmpdir, unread):
    """Numeric file without ATS and FASTFORWARD 2 1: the records go, in
    order, to the time steps after the fast-forward step; the records after
    the last time step are not read (as USG-T)."""
    records = _FF_RECORDS + (_FF_UNREAD if unread else [])
    oc = _load(
        function_tmpdir, NUM + " 0 0 51 0 FASTFORWARD 2 1 60\n" + "".join(records)
    )
    assert (oc.fastforward, oc.ispfast, oc.itsfast, oc.iugfast) == (1, 2, 1, 60)
    assert oc.stress_period_data == _FF_SPD
    assert _written(oc, function_tmpdir / "out.oc")[0] == "FASTFORWARD 2 1 60"


@requires_usgt
@pytest.mark.parametrize("unread", [False, True], ids=["three_records", "six_records"])
def test_oc_fastforward_numeric_engine(function_tmpdir, unread):
    """Numeric file without ATS and FASTFORWARD, with six and with three records:
    USG-T gives the same results for the hand-written file and for the OC
    FloPy writes."""
    hds, _ = _ff_source(function_tmpdir / "src")
    records = _FF_RECORDS + (_FF_UNREAD if unread else [])
    _pair(
        function_tmpdir / "pair",
        NUM + " 0 0 51 0 FASTFORWARD 2 1 60\n" + "".join(records),
        {
            "steps": _AFTER,
            "budgets": _all((2, 2), (3, 2)),
            "saved": _all((2, 2), (3, 1)),
        },
        extra=_ffx(hds),
    )


_ATS_NUM = (
    NUM
    + " 0 0 51 0 ATS FASTFORWARD 2 1 60\n"
    + " 1.0 1.0E-5 4.0 1.5 2.0 0 2 0 0\n 0 1 1 1\n 0 0 1 0\n" * 3
)


def test_oc_fastforward_numeric_ats_load(function_tmpdir):
    """Numeric file with ATS records and FASTFORWARD without NPTIMES loads
    (USG-T reads one record per stress period, also in the periods it
    skips) and is written on the ATSA line."""
    oc = _load(function_tmpdir, _ATS_NUM)
    assert oc.atsa and oc.npsteps == 2
    assert (oc.fastforward, oc.ispfast, oc.itsfast, oc.iugfast) == (1, 2, 1, 60)
    assert sorted(oc.stress_period_data) == [(0, 0), (1, 0), (2, 0)]
    lines = _written(oc, function_tmpdir / "out.oc")
    assert lines[0] == "ATSA NPSTPS 2 FASTFORWARD 2 1 60"


@requires_usgt
def test_oc_fastforward_numeric_ats_engine(function_tmpdir):
    """Numeric file with ATS records and FASTFORWARD without NPTIMES:
    USG-T gives the same results for the hand-written file and
    for the words FloPy writes."""
    hds, _ = _ff_source(function_tmpdir / "src")
    saved = [(2, 2), (4, 2), (5, 2), (2, 3), (4, 3), (5, 3)]
    _pair(
        function_tmpdir / "pair",
        _ATS_NUM,
        {"steps": _ATS_STEPS, "budgets": _ATS_STEPS, "saved": saved},
        extra=_ffx(hds),
    )


@requires_usgt
def test_oc_fastforward_fastforwardc_transport_engine(function_tmpdir):
    """FASTFORWARD and FASTFORWARDC by words with transport (BCT ITRNSP 1,
    MCOMP 1): USG-T gives the same heads, concentrations and budget
    file for the hand-written file and for the OC FloPy writes."""
    hds, con = _ff_source(function_tmpdir / "src", bct="tr")
    text = (
        WORDS
        + "FASTFORWARD 2 1 60 FASTFORWARDC 2 1 61\n"
        + _HEAD_WORDS
        + "CONC SAVE UNIT 52\n"
        + _steps(AFTER, ("SAVE HEAD", "SAVE CONC", "PRINT BUDGET", "SAVE BUDGET"))
    )
    a = _pair(
        function_tmpdir / "pair",
        text,
        {"steps": _AFTER, "budgets": _AFTER, "saved": _AFTER, "csaved": _AFTER},
        bct="tr",
        extra=_ffx(hds) + [("DATA(BINARY) 61 ffc.con", con)],
    )
    assert a["con"]


# FASTFORWARD 1 2 and FASTFORWARDC 2 1 without ATS, with transport (5 flags,
# 6 IOFLG values: save head and save concentration). USG-T decides by
# FASTFORWARDC: the records go to 2 2, 3 1 and 3 2 (with FASTFORWARD 1 2
# alone they would go to 2 1, 2 2 and 3 1); the last three are not read.
# Flags (IHDDFL IBUDFL ICBCFL ISPCFL): 1100, 0011, 1000, 0100, 0010, 0001.
_FF_DIFF = (
    NUM
    + " 0 0 51 0 0 52 FASTFORWARD 1 2 60 FASTFORWARDC 2 1 61\n"
    + "".join(
        f" 0 {flags}\n 0 0 1 0 0 1\n"
        for flags in ("1 1 0 0", "0 0 1 1", "1 0 0 0", "0 1 0 0", "0 0 1 0", "0 0 0 1")
    )
)


def test_oc_fastforward_destinations_differ_load(function_tmpdir):
    """Numeric file without ATS, FASTFORWARD and FASTFORWARDC to different
    time steps: the records go, in order, to the time steps after the step
    of FASTFORWARDC (as USG-T); the ones left over are not read."""
    oc = _load(function_tmpdir, _FF_DIFF, bct="tr")
    assert (oc.ispfast, oc.itsfast, oc.ispfastc, oc.itsfastc) == (1, 2, 2, 1)
    spd = {
        (1, 1): ["PRINT BUDGET", "SAVE HEAD"],
        (2, 0): ["SAVE BUDGET", "SAVE CONC"],
        (2, 1): ["SAVE HEAD"],
    }
    assert len(oc.stress_period_data) == 3
    assert oc.stress_period_data == spd
    lines = _written(oc, function_tmpdir / "out.oc")
    assert lines[0] == "FASTFORWARD 1 2 60 FASTFORWARDC 2 1 61"


def test_oc_fastforward_destinations_differ_later_fastforwardc_load(
    function_tmpdir,
):
    """FASTFORWARD 2 1 and FASTFORWARDC 3 1 (the case measured with USG-T,
    where only time step 2 of stress period 3 is solved): the first record
    goes to that step and the other five are not read. Not run with USG-T
    here only because of the flags chosen: with ICBCFL 0 in the record read
    USG-T writes no budget file to compare."""
    text = (
        NUM
        + " 0 0 51 0 0 52 FASTFORWARD 2 1 60 FASTFORWARDC 3 1 61\n"
        + "".join(
            f" 0 {flags}\n 0 0 1 0 0 1\n"
            for flags in (
                "1 0 0 0",
                "0 1 0 0",
                "0 0 1 0",
                "0 0 0 1",
                "1 1 0 0",
                "0 0 1 1",
            )
        )
    )
    oc = _load(function_tmpdir, text, bct="tr")
    assert (oc.ispfast, oc.itsfast, oc.ispfastc, oc.itsfastc) == (2, 1, 3, 1)
    assert len(oc.stress_period_data) == 1
    assert oc.stress_period_data == {(2, 1): ["SAVE HEAD"]}
    lines = _written(oc, function_tmpdir / "out.oc")
    assert lines[0] == "FASTFORWARD 2 1 60 FASTFORWARDC 3 1 61"


@requires_usgt
def test_oc_fastforward_destinations_differ_engine(function_tmpdir):
    """Numeric file without ATS, FASTFORWARD and FASTFORWARDC to different
    time steps: USG-T solves only the steps after the step of FASTFORWARDC
    and gives the same results for the hand-written file and for the OC
    FloPy writes. USG-T prints the budget at the end of every stress
    period."""
    hds, con = _ff_source(function_tmpdir / "src", bct="tr")
    a = _pair(
        function_tmpdir / "pair",
        _FF_DIFF,
        {
            "steps": _AFTER,
            "budgets": _all((2, 2), (3, 2)),
            "saved": _all((2, 2), (3, 2)),
            "csaved": _all((3, 1)),
        },
        bct="tr",
        extra=_ffx(hds) + [("DATA(BINARY) 61 ffc.con", con)],
    )
    assert a["con"]


# ---------------------------------------------------------------- T8
# id: (BCT, first numeric line, expected ispcfm, ispcun or None for
#      ValueError, fastforward)
H5 = {
    # 4 integers and an option: USG-T reads ISPCFM from the option word
    "bct_option": ("h5", " 0 0 51 0 FASTFORWARD 2 1 60", None, 0),
    "bct_four": ("h5", " 0 0 51 0", (0, 0), 0),
    "bct_six": ("h5", " 0 0 51 0 3 0", (3, 0), 0),
    "bct_six_option": ("h5", " 0 0 51 0 3 0 FASTFORWARD 2 1 60", (3, 0), 1),
    # without BCT the fifth and sixth integers are not read
    "no_bct_option": (None, " 0 0 51 0 FASTFORWARD 2 1 60", (0, 0), 1),
    "no_bct_six": (None, " 0 0 51 0 3 0", (0, 0), 0),
}


@pytest.mark.parametrize("case", list(H5))
def test_oc_numeric_first_line_bct(function_tmpdir, case):
    """The first numeric line has ISPCFM and ISPCUN only with a BCT file in
    the name file; with it, a word in their place stops USG-T (ValueError)."""
    bct, first, expected, ff = H5[case]
    text = NUM + first + "\n" + (I0 * 3 if ff else I0 * 6)
    if expected is None:
        with pytest.raises(ValueError, match="ISPCFM"):
            _load(function_tmpdir, text, bct=bct)
        return
    oc = _load(function_tmpdir, text, bct=bct)
    assert oc.ispcfm == expected[0]
    assert oc.iuspc == expected[1]
    assert oc.fastforward == ff


@pytest.mark.parametrize("ispcun", ["X", "5.5"])
def test_oc_numeric_first_line_bct_ispcun_not_integer(function_tmpdir, ispcun):
    """With a BCT file, an ISPCUN that is not an integer stops USG-T:
    ValueError on load."""
    with pytest.raises(ValueError, match="ISPCUN"):
        _load(function_tmpdir, NUM + f" 0 0 51 0 3 {ispcun}\n" + I0 * 6, bct="h5")


# ---------------------------------------------------------------- T10
@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"fastforward": 1, "iugfast": 60, "iudfast": 65}, "IUDFAST"),
        ({"fastforwardc": 1, "iugfastc": 61, "iumfastc": 66}, "IUMFASTC"),
    ],
    ids=["iudfast", "iumfastc"],
)
def test_oc_fastforward_unread_field_warns(function_tmpdir, kwargs, match):
    """IUDFAST and IUMFASTC are not read by USG-T: write_file warns before
    the file is opened (an existing file stays as it was) and does not
    write them."""
    ml = _ml(function_tmpdir, "")
    kwargs = {"ispfast": 2, "itsfast": 1, "ispfastc": 2, "itsfastc": 1, **kwargs}
    oc = MfUsgOc(ml, stress_period_data={(1, 1): ["SAVE HEAD"]}, **kwargs)
    path = function_tmpdir / "out.oc"
    path.write_text("previous\n")
    oc.fn_path = str(path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning, match=match):
            oc.write_file()
    assert path.read_text() == "previous\n"
    with pytest.warns(UserWarning, match=match):
        oc.write_file()
    first = path.read_text().splitlines()[1]
    assert first in ("FASTFORWARD 2 1 60", "FASTFORWARDC 2 1 61"), first


# ---------------------------------------------------------------- T11
_BLOCK = ["  SAVE HEAD", "  PRINT BUDGET", "  SAVE BUDGET"]
_HEADER = ["HEAD PRINT FORMAT   0", "HEAD SAVE UNIT    51", "DRAWDOWN PRINT FORMAT   0"]
_STEP_LINES = [
    line
    for p in (1, 2, 3)
    for s in (1, 2)
    for line in [f"period {p} step {s} "] + _BLOCK
]
_PERIOD_LINES = [line for p in (1, 2, 3) for line in [f"period {p} "] + _BLOCK]
_ATS_SPD = {(k, 0): ["SAVE HEAD", "PRINT BUDGET", "SAVE BUDGET"] for k in range(3)}
_STEP_SPD = {
    (k, s): ["SAVE HEAD", "PRINT BUDGET", "SAVE BUDGET"]
    for k in range(3)
    for s in range(2)
}
# id: (MfUsgOc keywords, lines FloPy wrote, after the first, before
#      FASTFORWARD(C) went on the first record)
BYTES = {
    "atsa_nptimes_bootstrapping": (
        {"atsa": 1, "nptimes": 2, "timot": [2.0, 13.0], "iugboot": 60},
        ["ATSA NPTIMES 2  BOOTSTRAPPING 60", "2.0 13.0"]
        + _HEADER
        + ["COMPACT BUDGET AUX"]
        + _PERIOD_LINES,
    ),
    "atsa": (
        {"atsa": 1},
        ["ATSA "] + _HEADER + ["COMPACT BUDGET AUX"] + _PERIOD_LINES,
    ),
    "bootstrapping": (
        {"iugboot": 60},
        ["BOOTSTRAPPING 60"] + _HEADER + ["COMPACT BUDGET AUX"] + _STEP_LINES,
    ),
    "simple": ({}, _HEADER + ["COMPACT BUDGET AUX"] + _STEP_LINES),
}


@pytest.mark.parametrize("case", list(BYTES))
def test_oc_first_record_bytes_unchanged(function_tmpdir, case):
    """Control: without FASTFORWARD(C) the file is written as FloPy wrote
    it before FASTFORWARD(C) went on the first record (except the first
    line, which names the FloPy version)."""
    kwargs, expected = BYTES[case]
    ml = _ml(function_tmpdir, "")
    spd = _ATS_SPD if kwargs.get("atsa") else _STEP_SPD
    oc = MfUsgOc(ml, stress_period_data=spd, **kwargs)
    assert _written(oc, function_tmpdir / "out.oc") == expected


# ---------------------------------------------------------------- CLN in memory
# lines the earlier FloPy wrote for the same keywords (one line each)
_EARLIER_FF = "FASTFORWARD   2   1  60  61   0"
_EARLIER_FFC = "FASTFORWARDC   2   1  62  63   0   0"


def test_oc_fastforward_cln_in_memory_write(function_tmpdir):
    """A model with a CLN package built in memory (not loaded, so its CLN
    flag is 0) writes IUCFAST and IUCFASTC, which USG-T reads with CLN, as
    FloPy did before and as the loaded model with CLN does."""
    kwargs = {
        "fastforward": 1,
        "ispfast": 2,
        "itsfast": 1,
        "iugfast": 60,
        "iucfast": 61,
        "fastforwardc": 1,
        "ispfastc": 2,
        "itsfastc": 1,
        "iugfastc": 62,
        "iucfastc": 63,
    }
    spd = {(1, 1): ["SAVE HEAD"]}
    ml = _ml(function_tmpdir / "mem", "")
    assert ml.icln == 0
    MfUsgCln(
        ml,
        ncln=1,
        iclnnds=-1,
        nndcln=2,
        nclngwc=2,
        node_prop=[
            [1, 1, 0, 10.0, -110.0, 1.57, 0, 0],
            [2, 1, 0, 10.0, -130.0, 1.57, 0, 0],
        ],
        cln_gwc=[[1, 1, 1, 1, 0, 0, 10.0, 1.0, 0], [2, 2, 1, 1, 0, 0, 10.0, 1.0, 0]],
        cln_circ=[[1, 0.5, 3.23e10]],
    )
    assert ml.icln == 0
    mem = _written(
        MfUsgOc(ml, stress_period_data=spd, **kwargs), function_tmpdir / "m.oc"
    )
    assert mem[0] == "FASTFORWARD 2 1 60 61 FASTFORWARDC 2 1 62 63"
    assert mem[0].split()[:5] == _EARLIER_FF.split()[:5]
    assert mem[0].split()[5:] == _EARLIER_FFC.split()[:5]
    loaded = _ml(function_tmpdir / "loaded", "", icln=1)
    lines = _written(
        MfUsgOc(loaded, stress_period_data=spd, **kwargs), function_tmpdir / "l.oc"
    )
    assert mem == lines


# ---------------------------------------------------------------- unreached steps
# FASTFORWARD(C) to a time step the model does not have (3 periods of 2 steps)
UNREACHED = {
    "zero": ("FASTFORWARD 0 0 60", False),
    "step_above_nstp": ("FASTFORWARD 2 3 60", False),
    "period_above_nper": ("FASTFORWARD 4 1 60", False),
    "fastforwardc_step_above_nstp": ("FASTFORWARDC 2 3 61", False),
    "ats_period_zero": ("ATSA FASTFORWARD 0 1 60", True),
}


@pytest.mark.parametrize("case", list(UNREACHED))
def test_oc_fastforward_unreached_warns(function_tmpdir, case):
    """A FASTFORWARD(C) time step that is not one of the model's gives a
    UserWarning on load and on write: USG-T does not reach it."""
    first, ats = UNREACHED[case]
    body = _PER_ATS if ats else _steps(AFTER)
    with pytest.warns(UserWarning, match="not a time step"):
        oc = _load(function_tmpdir, WORDS + first + "\n" + _HEAD_WORDS + body)
    with pytest.warns(UserWarning, match="not a time step"):
        _written(oc, function_tmpdir / "out.oc")


@pytest.mark.parametrize(
    "first, ats",
    [("FASTFORWARD 3 2 60", False), ("ATSA FASTFORWARD 2 3 60", True)],
    ids=["last_step", "ats_step_above_nstp"],
)
def test_oc_fastforward_reached_no_warning(function_tmpdir, first, ats):
    """Control: the last time step, and with ATS a step above NSTP (ATS
    steps are not NSTP), give no warning."""
    body = _PER_ATS if ats else _steps(AFTER)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        oc = _load(function_tmpdir, WORDS + first + "\n" + _HEAD_WORDS + body)
        _written(oc, function_tmpdir / "out.oc")
