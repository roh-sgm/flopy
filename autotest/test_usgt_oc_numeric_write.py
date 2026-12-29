"""MfUsgOc, numeric output control with ATS records loaded as words: transport
(ISPCFL and the concentration columns), CLN and DPF models, fixed format and
FASTFORWARD(C) with NPTIMES.

Checked against USG-T 2.8.1 glo2basu1.f:

- ATS1RP (4197-4273): one record per stress period; fixed format reads
  (5F10.3,4I10) straight into the DOUBLE variables (4219-4221), free format
  reads REAL values (4223-4237); limits and defaults (4242-4246); DELTAT
  capped by TIMOT when the record NPTIMES > 0 (4247-4254); DELTAT = PERLEN
  in steady-state periods (4256). The record NPTIMES replaces the NPTIMES of
  the first line.
- GWF2BAS7OC (3578-3700): with transport 5 flags (ISPCFL) and 6 IOFLG
  values; fixed format (5I10) for the flags, (6I10) for INCODE = 0 and
  (5I10) per layer for INCODE > 0, so 6 values take two lines (format
  reversion).
- The value of the record NPTIMES bounds the TIMOT loops of GWF2READHEADS
  (2124-2140, ITRNSP 2 and 4), GWF2FASTFORWARD (2766-2774) and
  GWT2FASTFORWARD (2971-2979).
- BOOTSTRAPPING (1126-1141) reads IUCBOOT with CLN and IUDBOOT with DPT.

The OC files are hand-written as USG-T reads them; nothing here is written
by FloPy except the rewritten OC that is compared with the hand-written one.
Model: 3-node DISU line, one layer; transport without dispersion (IDISP 0),
so the known defect of structured multi-layer dispersive models does not
apply. The engine runs need USGT_EXE.
"""

import re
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
_SS10 = "     10.000000             1  1.000000  SS\n"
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
_NAM = (
    "LIST 2 t.list\nDISU 11 t.disu\nBAS6 13 t.bas\nLPF 15 t.lpf\nSMS 32 t.sms\n"
    "CHD 24 t.chd\nWEL 20 t.wel\nOC 14 t.oc\nDATA(BINARY) 51 t.hds\n"
    "DATA(BINARY) 50 t.cbc\n"
)
# BCT: ITRNSP {itrnsp}, MCOMP 1, IDISP 0; a front of concentration 10 at
# node 1; free format, or fixed (7I10,2F10.3,2I10,F10.3,7I10, glo2btnu1.f
# 146-149, 174)
_BCT_ITEMS = ("1", "0", "1", "1", "1", "0", "0", "-999.0", "1.0E-6", "0", "0", "0.0")
_BCT_ITEMS += ("0",) * 7
_BCT_ARRAYS = (
    "CONSTANT 0.2 #prsity\nINTERNAL 1.0 (FREE) -1 #conc comp 1\n 10.0 0.0 0.0\n"
)
_BCT_NAM = "BCT 150 t.bct\nDATA(BINARY) 52 t.con\n"
# CLN: one node connected to groundwater node 3, CLN heads on unit 72
_CLN = (
    "# CLN (hand) NCLN ICLNNDS ICLNCB ICLNHD ICLNDD ICLNIB NCLNGWC NCONDUITYP\n"
    "1 1 0 72 0 0 1 1\n"
    "INTERNAL 1 (FREE) -1 #nndcln\n1\n"
    "1\n"
    "1 1 0 10.0 0.5 1.57 0 0\n"
    "1 3 0 0.0 10.0 1.0 0\n"
    "1 0.5 1000.0\n"
    "CONSTANT 1 #ibound cln\n"
    "CONSTANT 10.0 #strt cln\n"
)
_CLN_NAM = "CLN 71 t.cln\nDATA(BINARY) 72 t.clnhd\n"
# DPF: immobile heads on unit 61
_DPF = (
    "# DPF (hand) IDPFCB IDPFHD IDPFDD\n 0 61 0\n"
    "CONSTANT 1 #iboundim\nCONSTANT 10.0 #hnewim\nCONSTANT 0.2 #phif\n"
    "CONSTANT 0.01 #ddftr\nCONSTANT 1.0E-4 #sc1im\n"
)
_DPF_NAM = "DPF 60 t.dpf\nDATA(BINARY) 61 t.dpfhd\n"
# DPT (gwt2dptu1.f): item 1 (7I10, 60-76), then PHIF (262-271), PRSITYIM
# (273-279), DDTTR (300-307) and CONCIM (603-618); one component, no
# sorption, no decay
_DPT = (
    "".join(f"{v:10d}" for v in (0, 0, 1, 0, 0, 0, 0))
    + "\n"
    + "".join(f"CONSTANT {v}\n" for v in (0.4, 0.2, 0.05, 0.0))
)
_DPT_NAM = "DPT 158 t.dpt\n"

ATS = "1.0 1.0E-5 4.0 1.5 2.0"  # DELTAT TMINAT TMAXAT TADJAT TCUTAT
_ATS_NAMES = ("DELTAT", "TMINAT", "TMAXAT", "TADJAT", "TCUTAT")
STD = ["PRINT BUDGET", "SAVE BUDGET", "SAVE HEAD"]


def _f(*values):
    """One fixed-format line, every value right-justified in 10 columns."""
    return "".join(f"{v:>10}" for v in values) + "\n"


def _fl(*values):
    """One fixed-format line of integers left-justified in 10 columns."""
    return "".join(f"{v:<10}" for v in values) + "\n"


def _fz(*values):
    """One fixed-format line of integers filling the 10 columns."""
    return "".join(f"{v:010d}" for v in values) + "\n"


def _bct(itrnsp=1, fixed=False):
    items = (str(itrnsp),) + _BCT_ITEMS[1:]
    if fixed:
        return "# BCT (hand)\n" + _f(*items) + _BCT_ARRAYS
    return "# BCT (hand)\n " + " ".join(items) + "\n" + _BCT_ARRAYS


def _first(kind, opts=""):
    """First numeric line: 6 integers with BCT in the name file."""
    bct = kind in ("transport", "dpt") or kind.startswith("itrnsp")
    return (" 0 0 51 0 0 52" if bct else " 0 0 51 0") + f" ATS{opts}\n"


def _model(ws, oc_text, kind="flow", periods=_TR * 3, fixed=False, extra=None):
    """Write the hand-written model with oc_text into ws. kind: flow,
    transport (BCT ITRNSP 1), itrnsp2 or itrnsp4 (BCT ITRNSP 2 or 4), cln,
    dpf or dpt (BCT ITRNSP 1 and DPT). fixed: BAS, CHD and BCT in fixed
    format. extra: {file name: (bytes, name-file line or None)}."""
    ws = Path(ws)
    ws.mkdir(parents=True, exist_ok=True)
    nper = len(periods.splitlines())
    (ws / "t.disu").write_text(_DISU.format(nper=nper) + periods)
    files = dict(_FILES)
    files["t.wel"] += "        -1         0\n" * max(0, nper - 3)
    files["t.chd"] += " -1\n" * max(0, nper - 3)
    if fixed:
        files["t.bas"] = files["t.bas"].replace("UNSTRUCTURED FREE", "UNSTRUCTURED")
        files["t.chd"] = "# CHD\n" + _f(1) + _f(1) + _f(1, "10.0", "10.0")
        files["t.chd"] += _f(-1) * (nper - 1)
    if kind == "cln":
        # with CLN, WEL reads ITMPCLN after ITMP NP (gwf2wel7u1.f)
        wel = files["t.wel"].replace(
            "         1         0\n", "         1         0         0\n"
        )
        files["t.wel"] = wel.replace(
            "        -1         0\n", "        -1         0        -1\n"
        )
    for name, text in files.items():
        (ws / name).write_text(text)
    (ws / "t.oc").write_text(oc_text)
    nam = _NAM
    if kind in ("transport", "dpt", "itrnsp2", "itrnsp4"):
        itrnsp = {"itrnsp2": 2, "itrnsp4": 4}.get(kind, 1)
        (ws / "t.bct").write_text(_bct(itrnsp, fixed))
        nam += _BCT_NAM
    if kind == "dpt":
        (ws / "t.dpt").write_text(_DPT)
        nam += _DPT_NAM
    if kind == "cln":
        (ws / "t.cln").write_text(_CLN)
        nam += _CLN_NAM
    if kind == "dpf":
        (ws / "t.dpf").write_text(_DPF)
        nam += _DPF_NAM
    for name, (data, line) in (extra or {}).items():
        (ws / name).write_bytes(data)
        if line:
            nam += line
    (ws / "t.nam").write_text(nam)
    return ws


def _ml(ws, kind):
    """The model of the name file in ws, loaded with DISU (and BCT)."""
    only = ["DISU", "BCT"] if (ws / "t.bct").exists() else ["DISU"]
    return MfUsg.load("t.nam", model_ws=str(ws), check=False, load_only=only)


def _load(ws, oc_text, kind="flow", periods=_TR * 3, fixed=False, extra=None):
    ws = _model(ws, oc_text, kind, periods, fixed, extra)
    ml = _ml(ws, kind)
    if fixed:
        # BAS is not loaded: USG-T takes the format of the OC file from it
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
            other.append(" ".join(words).upper())
    return ats, sorted(other)


def _ats(deltat=1.0, tminat=1.0e-5, tmaxat=4.0, tadjat=1.5, tcutat=2.0):
    values = (deltat, tminat, tmaxat, tadjat, tcutat)
    return {n: float(np.float32(v)) for n, v in zip(_ATS_NAMES, values)}


def _written(oc, path):
    """Lines FloPy writes, without the heading (it names the FloPy version)."""
    oc.fn_path = str(path)
    oc.write_file()
    return Path(path).read_text().splitlines()[1:]


# ---------------------------------------------------------------- transport
# P1 INCODE 0 saves heads and concentrations; P2 ISPCFL 0 with the
# concentration columns on (no concentration written); P3 INCODE -1 with
# ISPCFL 1 reuses the IOFLG of P2 (concentrations written)
_T_REUSE = (
    "# OC numeric with ATS, transport (hand)\n"
    + _first("transport")
    + f" {ATS} 0 1 0 0\n 0 1 1 1 1\n 0 0 1 0 0 1\n"
    f" {ATS} 0 1 0 0\n 0 1 1 1 0\n 0 0 1 0 0 1\n"
    f" {ATS} 0 1 0 0\n -1 1 1 1 1\n"
)
# columns 5 and 6 apart: P1 save concentration, P2 print concentration,
# P3 neither (ISPCFL 1 in all)
_T_COLUMNS = (
    "# OC numeric with ATS, transport, IOFLG columns 5 and 6 (hand)\n"
    + _first("transport")
    + f" {ATS} 0 1 0 0\n 0 1 1 1 1\n 0 0 1 0 0 1\n"
    f" {ATS} 0 1 0 0\n 0 1 1 1 1\n 0 0 1 0 1 0\n"
    f" {ATS} 0 1 0 0\n 0 1 1 1 1\n 0 0 1 0 0 0\n"
)
# INCODE 1: one line of 6 values per layer
_T_INCODE1 = (
    "# OC numeric with ATS, transport, INCODE 1 (hand)\n"
    + _first("transport")
    + "".join(f" {ATS} 0 1 0 0\n 1 1 1 1 1\n 0 0 1 0 0 1\n" for _ in "123")
)
# steady-state period 1 with BCT (one time step of length PERLEN); its
# record NPSTPS 3 does not act
_T_SS = (
    "# OC numeric with ATS, steady-state period with BCT (hand)\n"
    + _first("transport")
    + f" {ATS} 0 3 0 0\n 0 1 1 1 1\n 0 0 1 0 0 1\n"
    + f" {ATS} 0 1 0 0\n 0 1 1 1 1\n 0 0 1 0 0 1\n" * 2
)
_CONC = ["SAVE CONC"]

# ---------------------------------------------------------------- CLN, DPF
# the records are the flow ones (4 flags, 4 IOFLG values)
_FLOW = (
    "# OC numeric with ATS (hand)\n"
    + _first("flow")
    + f" {ATS} 0 1 0 0\n 0 1 1 1\n 0 0 1 0\n" * 3
)

# ---------------------------------------------------------------- fixed format
# REAL values only (a value that is not a REAL is rejected, see GUARDS);
# TMINAT 0.00390625 = 2**-8
_TM8 = "0.00390625"


def _fixed_oc(rec, flags, kind="flow"):
    """Fixed-format numeric file: the record fields and the flag lines of
    each of the 3 stress periods."""
    bct = kind == "transport"
    first = _f(0, 0, 51, 0, 0, 52) if bct else _f(0, 0, 51, 0)
    text = "# OC numeric with ATS, fixed format (hand)\n" + first[:-1] + " ATS\n"
    return text + (rec + flags) * 3


_FIXED_FLAGS = _f(0, 1, 1, 1) + _f(0, 0, 1, 0)
# 6 IOFLG values under (5I10): 5 on the first line, the sixth on the next
_FIXED_T_FLAGS = _f(1, 1, 1, 1, 1) + _f(0, 0, 1, 0, 0) + _f(1)

# id: (kind, hand-written numeric OC, stress periods, fixed format,
#      expected attributes, {period: (ATS values, other actions)})
CASES = {
    "transport_reuse": (
        "transport",
        _T_REUSE,
        _TR * 3,
        False,
        {"npsteps": 1},
        {
            0: (_ats(), sorted(STD + _CONC)),
            1: (_ats(), STD),
            2: (_ats(), sorted(STD + _CONC)),
        },
    ),
    "transport_columns": (
        "transport",
        _T_COLUMNS,
        _TR * 3,
        False,
        {"npsteps": 1},
        {
            0: (_ats(), sorted(STD + _CONC)),
            1: (_ats(), sorted(STD + ["PRINT CONC"])),
            2: (_ats(), STD),
        },
    ),
    "transport_incode1": (
        "transport",
        _T_INCODE1,
        _TR * 3,
        False,
        {"npsteps": 1},
        {
            k: (_ats(), sorted(STD[:2] + ["SAVE HEAD 1", "SAVE CONC 1"]))
            for k in range(3)
        },
    ),
    "transport_steady_state": (
        "transport",
        _T_SS,
        _SS10 + _TR * 2,
        False,
        {"npsteps": 1},
        {k: (None, sorted(STD + _CONC)) for k in range(3)},
    ),
    "cln": (
        "cln",
        _FLOW,
        _TR * 3,
        False,
        {"npsteps": 1},
        {k: (_ats(), STD) for k in range(3)},
    ),
    "dpf": (
        "dpf",
        _FLOW,
        _TR * 3,
        False,
        {"npsteps": 1},
        {k: (_ats(), STD) for k in range(3)},
    ),
    # DELTAT 1000 without a point under F10.3: 1.000 (implied decimals)
    "fixed_implied_decimals": (
        "flow",
        _fixed_oc(_f("1000", _TM8, "4.0", "1.5", "2.0", 0, 1, 0, 0), _FIXED_FLAGS),
        _TR * 3,
        True,
        {"npsteps": 1},
        {k: (_ats(tminat=2.0**-8), STD) for k in range(3)},
    ),
    # exponents: 1.0E0 = 1.0; 1500E0 without a point is 1.500 (implied
    # decimals in the mantissa); 20E0 is 0.020, below 1, so TCUTAT = 5.0
    "fixed_exponent": (
        "flow",
        _fixed_oc(
            _f("1.0E0", _TM8, "0.4E1", "1500E0", "20E0", 0, 1, 0, 0), _FIXED_FLAGS
        ),
        _TR * 3,
        True,
        {"npsteps": 1},
        {k: (_ats(tminat=2.0**-8, tcutat=5.0), STD) for k in range(3)},
    ),
    # blank TMINAT and TCUTAT fields and a line ending after NPSTPS: 0,
    # then the defaults 1.0E-10 and 5.0; IBOOT and IBOOTSCALE 0
    "fixed_blank": (
        "flow",
        _fixed_oc(_f("1.0", "", "4.0", "1.5", "", 0, 1).rstrip() + "\n", _FIXED_FLAGS),
        _TR * 3,
        True,
        {"npsteps": 1},
        {k: (_ats(tminat=1.0e-10, tcutat=5.0), STD) for k in range(3)},
    ),
    # transport, INCODE 1: 6 IOFLG values under (5I10) take two lines
    "fixed_transport_incode1": (
        "transport",
        _fixed_oc(
            _f("1.0", _TM8, "4.0", "1.5", "2.0", 0, 1, 0, 0),
            _FIXED_T_FLAGS,
            "transport",
        ),
        _TR * 3,
        True,
        {"npsteps": 1},
        {
            k: (_ats(tminat=2.0**-8), sorted(STD[:2] + ["SAVE HEAD 1", "SAVE CONC 1"]))
            for k in range(3)
        },
    ),
    # transport, free format: values separated by commas, with or without
    # blanks (list-directed READ); USG-T gives the same as with blanks
    "transport_commas": (
        "transport",
        "# OC numeric with ATS, transport, commas (hand)\n"
        + _first("transport")
        + f" {ATS} 0 1 0 0\n0,1,1,1,1\n0,0,1,0,0,1\n"
        + f" {ATS} 0 1 0 0\n0, 1 ,1, 1,1\n0 ,0,1, 0,0 ,1\n"
        + f" {ATS} 0 1 0 0\n 0,1 1,1 1\n 0 0,1 0,0 1\n",
        _TR * 3,
        False,
        {"npsteps": 1},
        {k: (_ats(), sorted(STD + _CONC)) for k in range(3)},
    ),
    # transport, fixed format: a flag line of 4 fields in P1 (ISPCFL blank,
    # read as 0: no concentration written in P1)
    "fixed_transport_short_flags": (
        "transport",
        "# OC numeric with ATS, fixed format, short flag line (hand)\n"
        + _f(0, 0, 51, 0, 0, 52)[:-1]
        + " ATS\n"
        + _f("1.0", _TM8, "4.0", "1.5", "2.0", 0, 1, 0, 0)
        + _f(0, 1, 1, 1)
        + _f(0, 0, 1, 0, 0, 1)
        + (
            _f("1.0", _TM8, "4.0", "1.5", "2.0", 0, 1, 0, 0)
            + _f(0, 1, 1, 1, 1)
            + _f(0, 0, 1, 0, 0, 1)
        )
        * 2,
        _TR * 3,
        True,
        {"npsteps": 1},
        {
            0: (_ats(tminat=2.0**-8), STD),
            1: (_ats(tminat=2.0**-8), sorted(STD + _CONC)),
            2: (_ats(tminat=2.0**-8), sorted(STD + _CONC)),
        },
    ),
    # integers left-justified in their fields (blanks ignored): record
    # NPSTPS 2, IBOOT 0, IBOOTSCALE 0, then the flag and IOFLG lines
    "fixed_ints_left": (
        "flow",
        _fixed_oc(
            _f("1.0", _TM8, "4.0", "1.5", "2.0")[:-1] + _fl(0, 2, 0, 0),
            _fl(0, 1, 1, 1) + _fl(0, 0, 1, 0),
        ),
        _TR * 3,
        True,
        {"npsteps": 2},
        {k: (_ats(tminat=2.0**-8), STD) for k in range(3)},
    ),
    # integers that fill the 10 columns of their fields (leading zeros)
    "fixed_ints_full": (
        "flow",
        _fixed_oc(
            _f("1.0", _TM8, "4.0", "1.5", "2.0")[:-1] + _fz(0, 2, 0, 0),
            _fz(0, 1, 1, 1) + _fz(0, 0, 1, 0),
        ),
        _TR * 3,
        True,
        {"npsteps": 2},
        {k: (_ats(tminat=2.0**-8), STD) for k in range(3)},
    ),
    # a negative record NPSTPS acts as its absolute value (MOD(KSTP,NPSTPS)
    # is 0 for both, glo2basu1.f 3266); measured the same with the engine
    "npstps_negative": (
        "flow",
        "# OC numeric with ATS, negative NPSTPS (hand)\n"
        + _first("flow")
        + f" {ATS} 0 -3 0 0\n 0 1 1 1\n 0 0 1 0\n" * 3,
        _TR * 3,
        False,
        {"npsteps": 3},
        {k: (_ats(), STD) for k in range(3)},
    ),
    # with every period steady state the words take the record NPSTPS
    "npstps_negative_steady": (
        "flow",
        "# OC numeric with ATS, negative NPSTPS (hand)\n"
        + _first("flow")
        + f" {ATS} 0 -3 0 0\n 0 1 1 1\n 0 0 1 0\n" * 3,
        _SS10 * 3,
        False,
        {"npsteps": 3},
        dict.fromkeys(range(3), (None, STD)),
    ),
}


@pytest.mark.parametrize("case", list(CASES))
def test_oc_numeric_ats_write_load(function_tmpdir, case):
    """The hand-written numeric file loads as the words USG-T acts on and
    loads again the same after FloPy writes it."""
    kind, text, periods, fixed, attrs, spd = CASES[case]
    oc = _load(function_tmpdir, text, kind, periods, fixed)
    assert oc.atsa
    for name, value in attrs.items():
        assert getattr(oc, name) == value, name
    got = {k[0]: _split(v) for k, v in oc.stress_period_data.items()}
    assert sorted(got) == list(range(len(periods.splitlines())))
    for kper, (ats, other) in spd.items():
        if ats is not None:
            assert got[kper][0] == ats, kper
        assert got[kper][1] == other, kper
    path = function_tmpdir / "out.oc"
    _written(oc, path)
    again = MfUsgOc.load(str(path), _ml(Path(function_tmpdir), kind))
    assert again.stress_period_data == oc.stress_period_data
    for name in ("nptimes", "timot", "npsteps", "compact", "compact_aux"):
        assert getattr(again, name) == getattr(oc, name), name


@pytest.mark.parametrize("fixed", [False, True], ids=["free", "fixed"])
def test_oc_numeric_ats_write_conc_unit(function_tmpdir, fixed):
    """With transport, the words keep the concentration unit of the first
    line (CONC SAVE UNIT) and the file name the name file gives it."""
    if fixed:
        text = CASES["fixed_transport_incode1"][1]
    else:
        text = _T_REUSE
    ws = _model(function_tmpdir, text, "transport", fixed=fixed)
    # BAS gives the format of the OC file; the name file gives the unit names
    only = ["DISU", "BAS6", "BCT", "OC"]
    ml = MfUsg.load("t.nam", model_ws=str(ws), check=False, load_only=only)
    oc = ml.get_package("OC")
    assert ml.free_format_input is not fixed
    assert oc.iuspc == 52
    assert ml.output_fnames[ml.output_units.index(52)] == "t.con"
    lines = _written(oc, function_tmpdir / "out.oc")
    assert "CONC SAVE UNIT    52" in lines


def test_oc_numeric_ats_write_steady_state_deltat(function_tmpdir):
    """With BCT, the steady-state period keeps DELTAT = PERLEN (ATS1RP 4256):
    the word form does not set it, and with BCT a steady-state period with
    ATS takes many time steps otherwise (glo2basu1.f 1158-1164)."""
    oc = _load(function_tmpdir, _T_SS, "transport", _SS10 + _TR * 2)
    ats, _ = _split(oc.stress_period_data[(0, 0)])
    assert ats["DELTAT"] >= 10.0


# ---------------------------------------------------------------- FASTFORWARD
# FASTFORWARD 1 3 60 with NPTIMES 9: TIMOT spaced 0.5 from 1.5 (DELTAT
# capped to 0.5 from period 2 on); the record NPTIMES equals the first line
_FF_TIMOT = " 1.5 2.0 2.5 3.0 3.5 4.0 4.5 15.0 25.0\n"


def _ff(rec_nptimes, opts=" NPTIMES 9 FASTFORWARD 1 3 60", kind="flow", recs=None):
    flags = " 0 1 1 1\n 0 0 1 0\n" if kind == "flow" else " 0 1 1 1 1\n 0 0 1 0 0 1\n"
    recs = recs or [rec_nptimes] * 3
    return (
        "# OC numeric with ATS, FASTFORWARD and NPTIMES (hand)\n"
        + _first(kind, opts)
        + _FF_TIMOT
        + "".join(f" {ATS} {n} 1000 0 0\n" + flags for n in recs)
    )


_FFC_OPTS = " NPTIMES 9 FASTFORWARD 1 3 60 FASTFORWARDC 1 3 61"


def test_oc_numeric_ats_write_fastforward_nptimes_load(function_tmpdir):
    """FASTFORWARD with NPTIMES loads when every record has the NPTIMES of
    the first line (the TIMOT loops of GWF2FASTFORWARD use the record
    value)."""
    oc = _load(function_tmpdir, _ff(9))
    assert oc.atsa and oc.fastforward
    assert (oc.ispfast, oc.itsfast, oc.iugfast) == (1, 3, 60)
    assert oc.nptimes == 9 and oc.npsteps == 1000
    assert oc.timot == [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 15.0, 25.0]
    got = {k[0]: _split(v) for k, v in oc.stress_period_data.items()}
    assert got[0] == (_ats(), STD)
    assert got[1] == got[2] == (_ats(deltat=0.5), STD)


def test_oc_numeric_ats_write_fastforwardc_transport_load(function_tmpdir):
    """FASTFORWARD and FASTFORWARDC with NPTIMES and transport load when
    every record has the NPTIMES of the first line."""
    oc = _load(function_tmpdir, _ff(9, _FFC_OPTS, "transport"), "transport")
    assert oc.fastforward and oc.fastforwardc
    assert (oc.ispfastc, oc.itsfastc, oc.iugfastc) == (1, 3, 61)
    assert oc.nptimes == 9 and oc.iuspc == 52
    got = {k[0]: _split(v)[1] for k, v in oc.stress_period_data.items()}
    assert got == {k: sorted(STD + _CONC) for k in range(3)}


def test_oc_numeric_ats_write_fastforward_nptimes_off_load(function_tmpdir):
    """FASTFORWARD with NPTIMES and TIMOT on the first line and NPTIMES 0
    in every record loads as FASTFORWARD without NPTIMES (the record value
    replaces the one of the first line)."""
    oc = _load(function_tmpdir, _ff(0))
    assert oc.atsa and oc.fastforward
    assert (oc.ispfast, oc.itsfast, oc.iugfast) == (1, 3, 60)
    assert oc.nptimes == 0 and oc.timot is None and oc.npsteps == 1000
    got = {k[0]: _split(v) for k, v in oc.stress_period_data.items()}
    assert got == {k: (_ats(), STD) for k in range(3)}


# IBOOT of the record of period 2 with BOOTSTRAPPING 70: USG-T bootstraps
# only with IBOOT = 1 (IBOOT.EQ.1, glo2basu1.f 3167)
def _iboot(iboot):
    recs = [f" {ATS} 0 1 0 0\n", f" {ATS} 0 1 {iboot} 0\n", f" {ATS} 0 1 0 0\n"]
    return (
        "# OC numeric with ATS, IBOOT (hand)\n"
        + _first("flow", " BOOTSTRAPPING 70")
        + "".join(r + " 0 1 1 1\n 0 0 1 0\n" for r in recs)
    )


@pytest.mark.parametrize("iboot", [1, 2, -1])
def test_oc_numeric_ats_write_iboot_load(function_tmpdir, iboot):
    """Only IBOOT = 1 turns bootstrapping on (BOOTSTRAP in period 2 and
    NOBOOTSTRAP in period 3); IBOOT 2 and -1 act as 0."""
    oc = _load(function_tmpdir, _iboot(iboot))
    spd = {k[0]: v for k, v in oc.stress_period_data.items()}
    boot = [a for k in range(3) for a in spd[k] if "BOOTSTRAP" in a.upper()]
    assert boot == (["BOOTSTRAP", "NOBOOTSTRAP"] if iboot == 1 else [])


# ---------------------------------------------------------------- reuse
# P1 IHDDFL 0 with SAVE HEAD, SAVE DRAWDOWN and SAVE CONC in IOFLG (only
# the concentrations are written); P2 INCODE -1 with IHDDFL 1 and ISPCFL 0
# reuses IOFLG (heads and drawdowns); P3 INCODE -1 with IHDDFL 0 and
# ISPCFL 1 (concentrations). USG-T keeps the IOFLG it read, not the
# actions IHDDFL let it write
_REUSE = (
    "# OC numeric with ATS, IOFLG reused after IHDDFL 0 (hand)\n"
    " 0 0 51 53 0 52 ATS\n"
    f" {ATS} 0 1 0 0\n 0 0 1 1 1\n 0 0 1 1 0 1\n"
    f" {ATS} 0 1 0 0\n -1 1 1 1 0\n"
    f" {ATS} 0 1 0 0\n -1 0 1 1 1\n"
)
_DDN = {"t.ddn": (b"", "DATA(BINARY) 53 t.ddn\n")}


def test_oc_numeric_ats_write_reuse_after_ihddfl0_load(function_tmpdir):
    """INCODE < 0 after a period with IHDDFL 0 reuses the whole IOFLG of
    that period."""
    oc = _load(function_tmpdir, _REUSE, "transport", extra=_DDN)
    got = {k[0]: _split(v)[1] for k, v in oc.stress_period_data.items()}
    assert got == {
        0: sorted(STD[:2] + _CONC),
        1: sorted(STD + ["SAVE DRAWDOWN"]),
        2: sorted(STD[:2] + _CONC),
    }


# ---------------------------------------------------------------- guards
# ITRNSP 2 reads the heads of every time step from the OC head unit;
# TIMOT 1.0 1.25 1.5 1.75 25.0 with DELTAT capped to 0.25 from period 2 on
_D_TIMOT = " 1.0 1.25 1.5 1.75 25.0\n"


def _itrnsp(kind, rec_nptimes):
    return (
        "# OC numeric with ATS, heads read from the head unit (hand)\n"
        + _first(kind, " NPTIMES 5")
        + _D_TIMOT
        + f" {ATS} {rec_nptimes} 1000 0 0\n 0 1 1 0 1\n 0 0 0 0 0 1\n" * 3
    )


# ITRNSP 4 reads the heads in the first time step of the first period only
# (mfusg.f 316-321), where TOTIM = 0: the TIMOT loop of GWF2READHEADS does
# not move with any NPTIMES. TIMOT that no time step passes over
_E_TIMOT = " 1.0 2.5 4.75 25.0 30.0\n"
_NO_SAVE = " 0 1 1 0 1\n 0 0 0 0 0 1\n"


def _head_unit(kind, rec_nptimes, save=True):
    """Heads read from the head unit 51; P2 saves heads when save."""
    rec = f" {ATS} {rec_nptimes} 1000 0 0\n"
    p2 = " 0 1 1 0 1\n 0 0 1 0 0 1\n" if save else _NO_SAVE
    return (
        "# OC numeric with ATS, heads read from the head unit (hand)\n"
        + _first(kind, " NPTIMES 5")
        + _E_TIMOT
        + rec
        + _NO_SAVE
        + rec
        + p2
        + rec
        + _NO_SAVE
    )


def _boot(kind):
    return (
        "# OC numeric with ATS, BOOTSTRAPPING (hand)\n"
        + _first(kind, " BOOTSTRAPPING 70")
        + "".join(f" {ATS} 0 1 1 0\n" + fl for fl in [_bflags(kind)] * 3)
    )


def _bflags(kind):
    return " 0 1 1 1 1\n 0 0 1 0 0 1\n" if kind == "dpt" else " 0 1 1 1\n 0 0 1 0\n"


_BOOT_NAM = "DATA(BINARY) 70 boot.hds\n"


def _short(p1):
    """Transport file whose period 1 has the given flag and IOFLG lines."""
    return (
        "# OC numeric with ATS, transport, short line (hand)\n"
        + _first("transport")
        + f" {ATS} 0 1 0 0\n"
        + p1
        + f" {ATS} 0 1 0 0\n 0 1 1 1 1\n 0 0 1 0 0 1\n" * 2
    )


# id: (kind, hand-written numeric OC, stress periods, fixed format, match)
GUARDS = {
    # fixed format reads DOUBLE values; the word form gives REAL ones
    "fixed_deltat_not_real": (
        "flow",
        _fixed_oc(_f("0.1", _TM8, "4.0", "1.5", "2.0", 0, 1, 0, 0), _FIXED_FLAGS),
        _TR * 3,
        True,
        r"(?s)fixed format.*DELTAT.*REAL",
    ),
    "fixed_tadjat_not_real": (
        "flow",
        _fixed_oc(_f("1.0", _TM8, "4.0", "1.2", "2.0", 0, 1, 0, 0), _FIXED_FLAGS),
        _TR * 3,
        True,
        r"(?s)fixed format.*TADJAT.*REAL",
    ),
    "fixed_tminat_not_real": (
        "flow",
        _fixed_oc(_f("1.0", "1.0E-5", "4.0", "1.5", "2.0", 0, 1, 0, 0), _FIXED_FLAGS),
        _TR * 3,
        True,
        r"(?s)fixed format.*TMINAT.*REAL",
    ),
    # a record NPTIMES other than the one of the first line: USG-T reads
    # TIMOT with it in GWF2FASTFORWARD
    "fastforward_nptimes_smaller": (
        "flow",
        _ff(1),
        _TR * 3,
        False,
        r"(?s)FASTFORWARD.*record NPTIMES.*first line",
    ),
    "fastforward_nptimes_larger": (
        "flow",
        _ff(20),
        _TR * 3,
        False,
        r"(?s)FASTFORWARD.*record NPTIMES.*first line",
    ),
    "fastforward_nptimes_mixed": (
        "flow",
        _ff(None, recs=[9, 0, 9]),
        _TR * 3,
        False,
        r"(?s)FASTFORWARD.*NPTIMES",
    ),
    "fastforwardc_nptimes_smaller": (
        "transport",
        _ff(1, _FFC_OPTS, "transport"),
        _TR * 3,
        False,
        r"(?s)FASTFORWARD.*record NPTIMES.*first line",
    ),
    # ITRNSP 2: GWF2READHEADS reads TIMOT with the record NPTIMES
    "itrnsp2_nptimes_differs": (
        "itrnsp2",
        _head_unit("itrnsp2", 1),
        _TR * 3,
        False,
        r"(?s)ITRNSP 2.*record NPTIMES.*first line",
    ),
    # ITRNSP 2 or 4 without SAVE HEAD: the words lose the head unit
    "itrnsp2_no_head_save": (
        "itrnsp2",
        _head_unit("itrnsp2", 5, save=False),
        _TR * 3,
        False,
        r"(?s)ITRNSP 2 without SAVE HEAD.*head unit 51.*FloPy limit",
    ),
    "itrnsp4_no_head_save": (
        "itrnsp4",
        _head_unit("itrnsp4", 1, save=False),
        _TR * 3,
        False,
        r"(?s)ITRNSP 4 without SAVE HEAD.*head unit 51.*FloPy limit",
    ),
    # BOOTSTRAPPING: USG-T reads IUDBOOT with DPT; FloPy reads it with DPF
    "bootstrapping_dpf": (
        "dpf",
        _boot("dpf"),
        _TR * 3,
        False,
        r"(?s)BOOTSTRAPPING.*DPF",
    ),
    "bootstrapping_dpt": (
        "dpt",
        _boot("dpt"),
        _TR * 3,
        False,
        r"(?s)BOOTSTRAPPING.*DPT",
    ),
    # the guards of the flow models act also with transport, CLN and DPF
    "transport_npstps_varies": (
        "transport",
        "# OC numeric with ATS (hand)\n"
        + _first("transport")
        + f" {ATS} 0 1 0 0\n 0 1 1 1 1\n 0 0 1 0 0 1\n"
        + f" {ATS} 0 3 0 0\n 0 1 1 1 1\n 0 0 1 0 0 1\n" * 2,
        _TR * 3,
        False,
        r"different NPSTPS",
    ),
    "cln_icbcfl_before_2": (
        "cln",
        "# OC numeric with ATS (hand)\n"
        + _first("cln")
        + f" {ATS} 0 1 0 0\n 0 1 1 1\n 0 0 1 0\n"
        + f" {ATS} 0 1 0 0\n 0 1 1 2\n 0 0 1 0\n" * 2,
        _TR * 3,
        False,
        r"ICBCFL = 2 after ICBCFL = 1",
    ),
    # free format with transport: a line with fewer values than USG-T reads
    # (5 flags, 6 IOFLG); USG-T goes on reading on the next line and stops
    "transport_short_flags": (
        "transport",
        _short(" 0 1 1 1\n 0 0 1 0 0 1\n"),
        _TR * 3,
        False,
        r"(?s)transport.*4 of the 5.*next line",
    ),
    "transport_short_ioflg": (
        "transport",
        _short(" 0 1 1 1 1\n 0 0 1 0\n"),
        _TR * 3,
        False,
        r"(?s)transport.*4 of the 6.*next line",
    ),
    "transport_short_ioflg_incode1": (
        "transport",
        _short(" 1 1 1 1 1\n 0 0 1 0\n"),
        _TR * 3,
        False,
        r"(?s)transport.*4 of the 6.*next line",
    ),
    # words that are not integers do not count: a short line followed by a
    # comment (USG-T stops) or by '/' (USG-T keeps the earlier values)
    "transport_short_flags_comment": (
        "transport",
        _short(" 0 1 1 1 # comment\n 0 0 1 0 0 1\n"),
        _TR * 3,
        False,
        r"(?s)transport.*4 of the 5.*then '#'",
    ),
    "transport_short_ioflg_comment": (
        "transport",
        _short(" 0 1 1 1 1\n 0 0 1 0 # comment\n"),
        _TR * 3,
        False,
        r"(?s)transport.*4 of the 6.*then '#'",
    ),
    "transport_flags_slash": (
        "transport",
        _short(" 0 1 1 1 /\n 0 0 1 0 0 1\n"),
        _TR * 3,
        False,
        r"(?s)transport.*4 of the 5.*then '/'",
    ),
    # an integer after the comment is not read: USG-T stops
    "transport_short_flags_comment_int": (
        "transport",
        _short(" 0 1 1 1 # 1\n 0 0 1 0 0 1\n"),
        _TR * 3,
        False,
        r"(?s)transport.*4 of the 5.*then '#'",
    ),
    # an empty value between commas: USG-T keeps the earlier value (ISPCFL 1
    # of period 1, not 0)
    "transport_flags_empty": (
        "transport",
        "# OC numeric with ATS, transport, empty value (hand)\n"
        + _first("transport")
        + f" {ATS} 0 1 0 0\n 0 1 1 1 1\n 0 0 1 0 0 1\n"
        + f" {ATS} 0 1 0 0\n0,1,1,1,,\n 0 0 1 0 0 1\n"
        + f" {ATS} 0 1 0 0\n 0 1 1 1 1\n 0 0 1 0 0 1\n",
        _TR * 3,
        False,
        r"(?s)period 2.*4 of the 5.*then an empty value",
    ),
}


@pytest.mark.parametrize("case", list(GUARDS))
def test_oc_numeric_ats_write_guard(function_tmpdir, case):
    """Files USG-T reads that the word form cannot represent are rejected on
    load, with the reason."""
    kind, text, periods, fixed, match = GUARDS[case]
    with pytest.raises(NotImplementedError, match=match):
        _load(function_tmpdir, text, kind, periods, fixed)


# fields USG-T cannot read under (5F10.3,4I10) or (4I10); it stops
UNREADABLE = {
    "deltat_letters": _fixed_oc(
        _f("abc", _TM8, "4.0", "1.5", "2.0", 0, 1, 0, 0), _FIXED_FLAGS
    ),
    "deltat_two_points": _fixed_oc(
        _f("1.0.0", _TM8, "4.0", "1.5", "2.0", 0, 1, 0, 0), _FIXED_FLAGS
    ),
    "npstps_real": _fixed_oc(
        _f("1.0", _TM8, "4.0", "1.5", "2.0", 0, "1.5", 0, 0), _FIXED_FLAGS
    ),
    "flag_letters": _fixed_oc(
        _f("1.0", _TM8, "4.0", "1.5", "2.0", 0, 1, 0, 0),
        _f(0, "x", 1, 1) + _f(0, 0, 1, 0),
    ),
}


@requires_usgt
@pytest.mark.parametrize("case", [c for c in GUARDS if "_short_" in c])
def test_oc_numeric_ats_write_guard_short_engine(function_tmpdir, case):
    """USG-T reads the values a short line lacks on the next line and does
    not end normally (FloPy rejects the file, test_..._guard). How many time
    steps it writes before it stops depends on the build."""
    kind, text, periods, fixed, _ = GUARDS[case]
    out = _run(_model(function_tmpdir, text, kind, periods, fixed))
    assert not out["normal"]


@pytest.mark.parametrize("case", list(UNREADABLE))
def test_oc_numeric_ats_write_fixed_unreadable(function_tmpdir, case):
    """A fixed-format field USG-T cannot read gives ValueError on load (no
    output control is built, nothing is written)."""
    with pytest.raises(ValueError, match="MfUsgOc"):
        _load(function_tmpdir, UNREADABLE[case], fixed=True)
    assert sorted(
        p.name for p in Path(function_tmpdir).iterdir() if p.suffix == ".oc"
    ) == ["t.oc"]


# ---------------------------------------------------------------- bytes
# files the base already loads are written as the base 59f429af writes them
# (lines after the first, which names the FloPy version)
_BCT0 = (
    "# BCT (hand) ITRNSP 0\n"
    " 0 0 1 1 1 0 0 -999.0 1.0E-6 0 0 0.0 0 0 0 0 0 0 0\n"
    "CONSTANT 0.2 #prsity\nCONSTANT 0.0 #conc comp 1\n"
)
# numeric with ATS and a BCT file with ITRNSP 0 (no transport): 6 integers
# on the first line, flow records
_BYTES_TEXT = (
    "# OC numeric with ATS, BCT ITRNSP 0 (hand)\n 0 0 51 0 0 0 ATS\n"
    + f" {ATS} 0 2 0 0\n 0 1 1 1\n 0 0 1 0\n" * 3
)
_BYTES_EXPECTED = [
    "ATSA NPSTPS 2 ",
    "HEAD PRINT FORMAT   0",
    "HEAD SAVE UNIT    51",
    "DRAWDOWN PRINT FORMAT   0",
] + [
    line
    for k in (1, 2, 3)
    for line in [f"period {k} "]
    + [f"  {n} {v}" for n, v in zip(_ATS_NAMES, ATS.split())]
    + [f"  {a}" for a in STD]
]


def test_oc_numeric_ats_write_bytes_unchanged_bct_itrnsp0(function_tmpdir):
    """A numeric file with ATS and a BCT file with ITRNSP 0, which the base
    already loads, is written as the base wrote it."""
    ws = _model(function_tmpdir, _BYTES_TEXT)
    (ws / "t.bct").write_text(_BCT0)
    (ws / "t.nam").write_text(_NAM + "BCT 150 t.bct\n")
    ml = _ml(ws, "flow")
    assert ml.itrnsp == 0
    oc = MfUsgOc.load(str(ws / "t.oc"), ml)
    assert _written(oc, ws / "out.oc") == _BYTES_EXPECTED


# ---------------------------------------------------------------- engine
_STEP = re.compile(r"TIME SUMMARY AT END OF TIME STEP\s+\d+\s+IN STRESS PERIOD\s+(\d+)")
# volumetric and mass budgets of the listing file
_BUDGET = re.compile(
    r"(?:VOLUMETRIC|MASS) BUDGET FOR ENTIRE MODEL.*?PERCENT DISCREPANCY[^\n]*", re.S
)
_OUT = ("t.hds", "t.ddn", "t.con", "t.clnhd", "t.dpfhd", "t.cbc")


def _records(data):
    """(KSTP, KPER, PERTIM, TOTIM, TEXT) of each record of a binary head or
    concentration file (unstructured: NSTRT NEND ILAY, then the values)."""
    out, pos = [], 0
    while pos + 44 <= len(data):
        kstp, kper, pertim, totim = struct.unpack_from("<iiff", data, pos)
        text = data[pos + 16 : pos + 32].decode(errors="replace").strip()
        n1, n2, _ = struct.unpack_from("<iii", data, pos + 32)
        out.append((kstp, kper, pertim, totim, text))
        pos += 44 + 4 * (n2 - n1 + 1)
    assert pos == len(data), "the binary file does not end at a record end"
    return out


def _run(ws):
    from flopy.mbase import run_model

    success, buff = run_model(
        USGT_EXE, "t.nam", model_ws=str(ws), silent=True, report=True
    )
    lst = (ws / "t.list").read_text(errors="replace")
    out = {
        "normal": success and any("normal termination" in b.lower() for b in buff),
        "tail": next((b.strip() for b in reversed(buff) if b.strip()), ""),
        "steps": sorted(Counter(_STEP.findall(lst)).items()),
        # one mark per time step that bootstraps
        "boot": lst.count("...BOOTSTRAPPING..."),
        "budget": _BUDGET.findall(lst),
    }
    for name in _OUT:
        path = ws / name
        out[name] = path.read_bytes() if path.exists() else b""
    return out


def _pair(ws, kind, text, periods=_TR * 3, fixed=False, extra=None):
    """Run the hand-written numeric file and the OC FloPy writes after
    loading it (all other files the same); return both results."""
    hand = _model(ws / "hand", text, kind, periods, fixed, extra)
    ml = _ml(hand, kind)
    if fixed:
        ml.free_format_input = False
    oc = MfUsgOc.load(str(hand / "t.oc"), ml)
    flopy_ws = _model(ws / "flopy", text, kind, periods, fixed, extra)
    oc.fn_path = str(flopy_ws / "t.oc")
    oc.write_file()
    a, b = _run(hand), _run(flopy_ws)
    assert a["normal"], (
        f"the hand-written numeric file did not end normally: {a['tail']!r}"
    )
    assert b["normal"], f"the OC FloPy writes did not end normally: {b['tail']!r}"
    assert a["steps"] and a["budget"]
    for key in ("steps", "budget") + _OUT:
        assert a[key] == b[key], key
    return a, b


# outputs each engine case must have (absent files must not compare equal)
_ENGINE_OUT = {
    "transport_reuse": ("t.con",),
    "transport_columns": ("t.con",),
    "transport_incode1": ("t.con",),
    "transport_steady_state": ("t.con",),
    "cln": ("t.clnhd",),
    "dpf": ("t.dpfhd",),
    "fixed_transport_incode1": ("t.con",),
    "transport_commas": ("t.con",),
    "fixed_transport_short_flags": ("t.con",),
}


@requires_usgt
@pytest.mark.parametrize("case", list(CASES))
def test_oc_numeric_ats_write_engine(function_tmpdir, case):
    """USG-T gives the same heads, concentrations, CLN and DPF heads, budget
    file and time steps per period for the hand-written numeric file and for
    the words FloPy writes."""
    kind, text, periods, fixed, _, _ = CASES[case]
    a, _ = _pair(function_tmpdir, kind, text, periods, fixed)
    assert a["t.hds"] and a["t.cbc"]
    for name in _ENGINE_OUT.get(case, ()):
        assert _records(a[name]), name


def _source(ws, kind="flow", ats=ATS):
    """Heads (and concentrations) of every time step of the 3 periods."""
    flags = " 0 1 1 1\n 0 0 1 0\n" if kind == "flow" else " 0 1 1 1 1\n 0 0 1 0 0 1\n"
    text = (
        "# OC numeric with ATS (hand)\n"
        + _first(kind)
        + (f" {ats} 0 1 0 0\n" + flags) * 3
    )
    out = _run(_model(ws, text, kind))
    assert out["normal"], out["tail"]
    return out


@requires_usgt
def test_oc_numeric_ats_write_fastforward_engine(function_tmpdir):
    """FASTFORWARD with NPTIMES: the same results for the hand-written file
    and for the words FloPy writes."""
    src = _source(function_tmpdir / "src")
    extra = {"ff.hds": (src["t.hds"], "DATA(BINARY) 60 ff.hds\n")}
    a, _ = _pair(function_tmpdir, "flow", _ff(9), extra=extra)
    assert _records(a["t.hds"])


@requires_usgt
def test_oc_numeric_ats_write_fastforwardc_transport_engine(function_tmpdir):
    """FASTFORWARD and FASTFORWARDC with NPTIMES and transport: the same
    results for the hand-written file and for the words FloPy writes."""
    src = _source(function_tmpdir / "src", "transport")
    extra = {
        "ff.hds": (src["t.hds"], "DATA(BINARY) 60 ff.hds\n"),
        "ffc.con": (src["t.con"], "DATA(BINARY) 61 ffc.con\n"),
    }
    a, _ = _pair(
        function_tmpdir, "transport", _ff(9, _FFC_OPTS, "transport"), extra=extra
    )
    assert _records(a["t.con"])


@requires_usgt
def test_oc_numeric_ats_write_fastforward_nptimes_off_engine(function_tmpdir):
    """FASTFORWARD with NPTIMES on the first line and NPTIMES 0 in every
    record: the same results for the hand-written file and for the words
    FloPy writes."""
    src = _source(function_tmpdir / "src")
    extra = {"ff.hds": (src["t.hds"], "DATA(BINARY) 60 ff.hds\n")}
    a, _ = _pair(function_tmpdir, "flow", _ff(0), extra=extra)
    assert _records(a["t.hds"])


@requires_usgt
@pytest.mark.parametrize("iboot", [1, 2, -1])
def test_oc_numeric_ats_write_iboot_engine(function_tmpdir, iboot):
    """USG-T bootstraps the time steps of period 2 only with IBOOT = 1; the
    words FloPy writes bootstrap the same steps and give the same results."""
    src = _source(function_tmpdir / "src")
    extra = {"boot.hds": (src["t.hds"], _BOOT_NAM)}
    a, b = _pair(function_tmpdir, "flow", _iboot(iboot), extra=extra)
    assert a["boot"] == b["boot"]
    assert (a["boot"] > 0) == (iboot == 1)


@requires_usgt
def test_oc_numeric_ats_write_reuse_after_ihddfl0_engine(function_tmpdir):
    """INCODE < 0 after IHDDFL 0: the same heads, drawdowns and
    concentrations for the hand-written file and for the words FloPy
    writes."""
    a, _ = _pair(function_tmpdir, "transport", _REUSE, extra=_DDN)
    for name in ("t.hds", "t.ddn", "t.con"):
        assert _records(a[name]), name


# the concentration output depends on ISPCFL and on the concentration
# columns: changed in the hand-written file, t.con changes
_SENSITIVITY = {
    "ispcfl": _T_COLUMNS.replace(
        " 0 1 1 1 1\n 0 0 1 0 0 1\n", " 0 1 1 1 0\n 0 0 1 0 0 1\n", 1
    ),
    "save_column": _T_COLUMNS.replace(
        " 0 1 1 1 1\n 0 0 1 0 0 1\n", " 0 1 1 1 1\n 0 0 1 0 0 0\n", 1
    ),
}


@requires_usgt
@pytest.mark.parametrize("case", list(_SENSITIVITY))
def test_oc_numeric_ats_write_conc_sensitivity(function_tmpdir, case):
    """Turning off ISPCFL or the save-concentration column of period 1
    changes the concentration file (the comparison of the engine tests can
    see these fields)."""
    assert _SENSITIVITY[case] != _T_COLUMNS
    base = _run(_model(function_tmpdir / "base", _T_COLUMNS, "transport"))
    changed = _run(_model(function_tmpdir / "changed", _SENSITIVITY[case], "transport"))
    assert base["normal"] and changed["normal"]
    assert _records(base["t.con"])
    assert base["t.con"] != changed["t.con"]


def _words_fixed_control(deltat, tadjat):
    return "# OC words (hand)\nATSA NPSTPS 1\nHEAD SAVE UNIT 51\n" + "".join(
        f"PERIOD {k}\n  DELTAT {deltat}\n  TMINAT {_TM8}\n  TMAXAT 4.0\n"
        f"  TADJAT {tadjat}\n  TCUTAT 2.0\n  PRINT BUDGET\n  SAVE BUDGET\n  SAVE HEAD\n"
        for k in (1, 2, 3)
    )


@requires_usgt
@pytest.mark.parametrize("case", ["fixed_deltat_not_real", "fixed_tadjat_not_real"])
def test_oc_numeric_ats_write_guard_fixed_engine(function_tmpdir, case):
    """USG-T reads the fixed-format file with a value that is not a REAL,
    and its results differ from those of the same values as words (REAL)."""
    _, text, periods, _, _ = GUARDS[case]
    words = _words_fixed_control(
        "0.1" if "deltat" in case else "1.0", "1.2" if "tadjat" in case else "1.5"
    )
    a = _run(_model(function_tmpdir / "fixed", text, fixed=True))
    b = _run(_model(function_tmpdir / "words", words, fixed=True))
    assert a["normal"] and b["normal"]
    assert a["steps"] == b["steps"]
    assert _records(a["t.hds"])
    assert a["t.hds"] != b["t.hds"]


@requires_usgt
def test_oc_numeric_ats_write_guard_fastforward_engine(function_tmpdir):
    """USG-T reads a record NPTIMES other than the one of the first line with
    FASTFORWARD, and its results differ from those with the first-line
    value: with NPTIMES 1 the run takes no time step and writes no head.
    Compared on what the runs write (time steps, records), not on how they
    end."""
    src = _source(function_tmpdir / "src")
    extra = {"ff.hds": (src["t.hds"], "DATA(BINARY) 60 ff.hds\n")}
    same = _run(_model(function_tmpdir / "same", _ff(9), extra=extra))
    smaller = _run(
        _model(
            function_tmpdir / "smaller",
            GUARDS["fastforward_nptimes_smaller"][1],
            extra=extra,
        )
    )
    assert same["steps"] and _records(same["t.hds"])
    assert smaller["steps"] != same["steps"]


@requires_usgt
def test_oc_numeric_ats_write_guard_itrnsp2_engine(function_tmpdir):
    """USG-T reads heads from the head unit (ITRNSP 2) with a record NPTIMES
    other than the one of the first line, and its results differ from those
    with the first-line value (a time step passes over TIMOT values). The
    heads are those of a flow run with short time steps (TMAXAT 0.25).
    Compared on what the runs write (time steps, records), not on how they
    end."""
    kind = "itrnsp2"
    src = _source(function_tmpdir / "src", ats="0.1 1.0E-5 0.25 1.5 2.0")
    extra = {"t.hds": (src["t.hds"], None)}
    same = _run(_model(function_tmpdir / "same", _itrnsp(kind, 5), kind, extra=extra))
    other = _run(_model(function_tmpdir / "other", _itrnsp(kind, 1), kind, extra=extra))
    assert same["steps"] and _records(same["t.con"])
    assert (same["steps"], same["t.con"]) != (other["steps"], other["t.con"])


# ITRNSP 2 and 4 with P2 saving heads: the words keep the head unit of the
# first line (HEAD SAVE UNIT 51), and USG-T reads and writes that unit
_HEAD_UNIT = {
    "itrnsp2_same": ("itrnsp2", 5),
    "itrnsp4_smaller": ("itrnsp4", 1),
    "itrnsp4_larger": ("itrnsp4", 9),
}


@pytest.mark.parametrize("case", list(_HEAD_UNIT))
def test_oc_numeric_ats_write_head_unit_load(function_tmpdir, case):
    """ITRNSP 2 or 4 with a period that saves heads loads with the head unit
    of the first line; with ITRNSP 4 also a record NPTIMES other than the one
    of the first line (the NPTIMES and TIMOT of the first line are kept)."""
    kind, rec = _HEAD_UNIT[case]
    oc = _load(function_tmpdir, _head_unit(kind, rec), kind)
    assert oc.iuhead == 51 and oc.nptimes == 5 and oc.npsteps == 1000
    assert oc.timot == [1.0, 2.5, 4.75, 25.0, 30.0]
    got = {k[0]: _split(v) for k, v in oc.stress_period_data.items()}
    other = ["PRINT BUDGET", "SAVE CONC"]
    assert got == {
        0: (_ats(), other),
        1: (_ats(), sorted(other + ["SAVE HEAD"])),
        2: (_ats(), other),
    }
    assert "HEAD SAVE UNIT    51" in _written(oc, function_tmpdir / "out.oc")


@requires_usgt
@pytest.mark.parametrize("case", list(_HEAD_UNIT))
def test_oc_numeric_ats_write_head_unit_engine(function_tmpdir, case):
    """ITRNSP 2 or 4 with a period that saves heads: the same time steps,
    concentrations, heads and budget for the hand-written file and for the
    words FloPy writes."""
    kind, rec = _HEAD_UNIT[case]
    src = _source(function_tmpdir / "src", ats="0.1 1.0E-5 0.25 1.5 2.0")
    extra = {"t.hds": (src["t.hds"], None)}
    a, _ = _pair(function_tmpdir, kind, _head_unit(kind, rec), extra=extra)
    assert _records(a["t.con"])


# the words the guard keeps FloPy from writing: no HEAD SAVE UNIT
_HU_WORDS = (
    "# OC words (hand)\nATSA NPTIMES 5 NPSTPS 1000\n"
    + _E_TIMOT
    + "{unit}CONC SAVE UNIT 52\n"
    + "".join(
        f"PERIOD {k}\n  DELTAT 1.0\n  TMINAT 1.0E-5\n  TMAXAT 4.0\n"
        "  TADJAT 1.5\n  TCUTAT 2.0\n  PRINT BUDGET\n  SAVE CONC\n"
        for k in (1, 2, 3)
    )
)


@requires_usgt
@pytest.mark.parametrize("kind", ["itrnsp2", "itrnsp4"])
def test_oc_numeric_ats_write_guard_head_unit_engine(function_tmpdir, kind):
    """USG-T reads the numeric file with ITRNSP 2 or 4 and no SAVE HEAD; the
    words without HEAD SAVE UNIT do not give the results of the numeric file
    (how much USG-T writes then depends on the build), and with
    HEAD SAVE UNIT 51 they give the same results. Compared on what the runs
    write, not on how they end."""
    src = _source(function_tmpdir / "src", ats="0.1 1.0E-5 0.25 1.5 2.0")
    extra = {"t.hds": (src["t.hds"], None)}
    text = _head_unit(kind, 5, save=False)
    numeric = _run(_model(function_tmpdir / "numeric", text, kind, extra=extra))
    lost = _HU_WORDS.format(unit="")
    kept = _HU_WORDS.format(unit="HEAD SAVE UNIT 51\n")
    no_unit = _run(_model(function_tmpdir / "no_unit", lost, kind, extra=extra))
    unit = _run(_model(function_tmpdir / "unit", kept, kind, extra=extra))
    assert numeric["steps"] and _records(numeric["t.con"])
    assert (no_unit["steps"], no_unit["t.con"]) != (
        numeric["steps"],
        numeric["t.con"],
    )
    assert (unit["steps"], unit["t.con"]) == (numeric["steps"], numeric["t.con"])


# numeric output control without ATS, ITRNSP 4 and no SAVE HEAD: the base
# already wrote it without HEAD SAVE UNIT (USG-T does not run it); written
# as the base wrote it (a separate deviation, not changed here)
_NOATS_HU = (
    "# OC numeric without ATS (hand)\n 0 0 51 0 0 52\n"
    + " 0 1 1 0 1\n 0 0 0 0 0 1\n" * 3
)
_NOATS_HU_EXPECTED = [
    "HEAD PRINT FORMAT   0",
    "DRAWDOWN PRINT FORMAT   0",
    "CONC PRINT FORMAT   0",
    "CONC SAVE UNIT    52",
] + [
    f"{line}"
    for k in (1, 2, 3)
    for line in (f"period {k} step 1 ", "  PRINT BUDGET", "  SAVE CONC")
]


def test_oc_numeric_ats_write_no_ats_itrnsp4_bytes_unchanged(function_tmpdir):
    """Numeric output control without ATS with ITRNSP 4 and no SAVE HEAD is
    written as the base wrote it."""
    oc = _load(function_tmpdir, _NOATS_HU, "itrnsp4", periods=" 1.0 1 1.0 TR\n" * 3)
    assert _written(oc, function_tmpdir / "out.oc") == _NOATS_HU_EXPECTED


# a short free-format line outside the rejection loads as in the base:
# numeric without ATS with transport (the missing ISPCFL and concentration
# columns read as 0) and ATS without transport (IndexError)
_SHORT_NOATS = (
    "# OC numeric without ATS, transport, short line (hand)\n 0 0 51 0 0 52\n"
    " 0 1 1 1\n 0 0 1 0 0 1\n" + " 0 1 1 1 1\n 0 0 1 0 0 1\n" * 2
)
_SHORT_NOATS_EXPECTED = [
    "HEAD PRINT FORMAT   0",
    "HEAD SAVE UNIT    51",
    "DRAWDOWN PRINT FORMAT   0",
    "CONC PRINT FORMAT   0",
    "CONC SAVE UNIT    52",
    "period 1 step 1 ",
    "  PRINT BUDGET",
    "  SAVE BUDGET",
    "  SAVE HEAD",
] + [
    line
    for k in (2, 3)
    for line in (f"period {k} step 1 ", "  PRINT BUDGET", "  SAVE BUDGET")
    + ("  SAVE HEAD", "  SAVE CONC")
]


def test_oc_numeric_ats_write_short_line_noats_unchanged(function_tmpdir):
    """Numeric output control without ATS with transport and a short flag
    line is written as the base wrote it."""
    oc = _load(
        function_tmpdir, _SHORT_NOATS, "transport", periods=" 1.0 1 1.0 TR\n" * 3
    )
    assert _written(oc, function_tmpdir / "out.oc") == _SHORT_NOATS_EXPECTED


# commas outside numeric output control with ATS and transport: ValueError,
# as in the base
_COMMAS_OTHER = {
    "ats_flow": (
        "flow",
        "# OC numeric with ATS, commas (hand)\n"
        + _first("flow")
        + f" {ATS} 0 1 0 0\n0,1,1,1\n0,0,1,0\n" * 3,
        _TR * 3,
    ),
    "noats_transport": (
        "transport",
        "# OC numeric without ATS, transport, commas (hand)\n 0 0 51 0 0 52\n"
        + "0,1,1,1,1\n0,0,1,0,0,1\n" * 3,
        " 1.0 1 1.0 TR\n" * 3,
    ),
}


@pytest.mark.parametrize("case", list(_COMMAS_OTHER))
def test_oc_numeric_ats_write_commas_other_unchanged(function_tmpdir, case):
    """Values separated by commas load only in numeric output control with
    ATS records and transport; elsewhere ValueError, as in the base."""
    kind, text, periods = _COMMAS_OTHER[case]
    with pytest.raises(ValueError):
        _load(function_tmpdir, text, kind, periods)


@pytest.mark.parametrize("line", ["flags", "ioflg"])
def test_oc_numeric_ats_write_short_line_flow_unchanged(function_tmpdir, line):
    """With ATS and without transport a short flag or IOFLG line raises
    IndexError, as in the base."""
    flags = " 0 1 1\n 0 0 1 0\n" if line == "flags" else " 0 1 1 1\n 0 0 1\n"
    text = (
        "# OC numeric with ATS (hand)\n"
        + _first("flow")
        + (f" {ATS} 0 1 0 0\n" + flags) * 3
    )
    with pytest.raises(IndexError):
        _load(function_tmpdir, text)


# the same BOOTSTRAPPING header with DPF in output control by words or
# numeric without ATS loads as in the base (IndexError: FloPy reads IUDBOOT
# with DPF; a separate deviation, not changed here)
_BOOT_OTHER = {
    "words": "# OC words (hand)\nATSA BOOTSTRAPPING 70\nHEAD SAVE UNIT 51\n"
    "PERIOD 1\n  SAVE HEAD\n",
    "numeric_no_ats": "# OC numeric without ATS (hand)\n 0 0 51 0 BOOTSTRAPPING 70\n"
    + " 0 1 1 1\n 0 0 1 0\n" * 3,
}


@pytest.mark.parametrize("case", list(_BOOT_OTHER))
def test_oc_numeric_ats_write_bootstrapping_dpf_other_oc_unchanged(
    function_tmpdir, case
):
    """The rejection of BOOTSTRAPPING with DPF acts only on numeric output
    control with ATS records: the other forms behave as before."""
    with pytest.raises(IndexError):
        _load(function_tmpdir, _BOOT_OTHER[case], "dpf")


@requires_usgt
@pytest.mark.parametrize("kind", ["dpf", "dpt"])
def test_oc_numeric_ats_write_guard_bootstrapping_engine(function_tmpdir, kind):
    """USG-T reads the BOOTSTRAPPING file with DPF (no IUDBOOT field) and
    with DPT and ends normally; FloPy rejects both (test_..._guard)."""
    src = _source(function_tmpdir / "src")
    extra = {"boot.hds": (src["t.hds"], _BOOT_NAM)}
    out = _run(_model(function_tmpdir / "boot", _boot(kind), kind, extra=extra))
    assert out["normal"], out["tail"]
    assert out["steps"] and _records(out["t.hds"])
