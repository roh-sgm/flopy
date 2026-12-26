"""MfUsgOc, numeric output control with ATS records (ATS1RP) loaded as words.

Checked against USG-T 2.8.1: glo2basu1.f ATS1RP (4197-4271: fields 6 to 9
NPTIMES NPSTPS IBOOT IBOOTSCALE, defaults, DELTAT capped by TIMOT, DELTAT =
PERLEN in steady-state periods), GWF2BAS7OC (3580-3614: one ATS record and
one set of flags per stress period when IATS > 0, mfusg.f 158-165; ICBCFL =
2 sets IBDOPT = 2; INCODE < 0 reuses IOFLG), SGWF2BAS7N (4900-4913:
BOOTSTRAP and BOOTSTRAPSCALE words), ATS1AD (3264-3275: every step of a
steady-state period is output, MOD(KSTP,NPSTPS), TIMOT reached moves
ITIMOT by one per time step) and ATS1AJ (3422-3430 TMAXAT and the TIMOT
cap from the third time step; 3473 the period end). NPSTPS that differs
only in steady-state records, and NPTIMES on in some records and off in
others when no TIMOT can be pending or act in the periods with NPTIMES off
in any case, are loaded as words; the neighbouring cases and the doubtful
ones stay rejected.

The OC files are hand-written as USG-T reads them; nothing here is written
by FloPy except the rewritten OC that is compared with the hand-written one.
Model: 3-node DISU line, 1 layer, flow only (no transport, so the known
2.8.1 defect of structured multi-layer dispersive models does not apply).
The engine runs need USGT_EXE.
"""

import platform
import random
import re
import shutil
import struct
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from autotest.usgt_exe import USGT_EXE, requires_usgt
from flopy.mfusg import MfUsg, MfUsgOc
from flopy.mfusg.mfusgoc import _NumericAts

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
_SS10 = "     10.000000             1  1.000000  SS\n"


def _per(*periods):
    """Stress period lines of DISU: (PERLEN, steady-state) each, NSTP 1."""
    return "".join(f" {p!r} 1 1.0 {'SS' if ss else 'TR'}\n" for p, ss in periods)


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
# BCT in the name file with ITRNSP = 0 (no transport): USG-T then gives a
# steady-state period NSTP = 1000000 with ATS (glo2basu1.f 1158-1164) and
# reads 6 integers on the first numeric OC line (1203-1214)
_BCT = (
    "# BCT (hand) ITRNSP IPAKCB MCOMP ICBNDFLG ITVD IADSORB ICT CINACT CICLOSE"
    " IDISP IXDISP DIFFNC IZOD IFOD IFMBC IHEAT IMCOMP IDISPCLN NSEQITR\n"
    " 0 0 1 1 1 0 0 -999.0 1.0E-6 0 0 0.0 0 0 0 0 0 0 0\n"
    "CONSTANT 0.2 #prsity\nCONSTANT 0.0 #conc comp 1\n"
)
_BCT_NAM = "BCT 150 t.bct\n"

ATS = "1.0 1.0E-5 4.0 1.5 2.0"  # DELTAT TMINAT TMAXAT TADJAT TCUTAT
FLAGS = "0 1 1 1\n0 0 1 0\n"  # INCODE IHDDFL IBUDFL ICBCFL / Hdpr Ddpr Hdsv Ddsv
TIMOT3 = "2.0 13.0 25.0\n"
_TM5 = float(np.float32(1.0e-5))  # REAL TMINAT 1.0E-5
STD = ["PRINT BUDGET", "SAVE BUDGET", "SAVE HEAD"]
_ATS_NAMES = ("DELTAT", "TMINAT", "TMAXAT", "TADJAT", "TCUTAT")


def num(opts="", timot="", recs=None, flags=None, bct=False):
    """Hand-written numeric OC: first line, TIMOT, then per stress period
    one ATS record and its flags (GWF2BAS7OC once per period with ATS)."""
    recs = recs or [f"{ATS} 0 2 0 0"] * 3
    flags = flags or [FLAGS] * len(recs)
    first = " 0 0 51 0 0 0" if bct else " 0 0 51 0"
    text = f"# OC numeric (hand)\n{first} ATS{opts}\n{timot}"
    for rec, fl in zip(recs, flags):
        text += f" {rec}\n{fl}"
    return text


def _model(ws, oc_text, periods=_TR * 3, boot=None, nlay=1, bct=False):
    """Write the hand-written model (1 or 2 layers, optionally with a BCT
    file with ITRNSP = 0) with oc_text into ws."""
    ws = Path(ws)
    ws.mkdir(parents=True, exist_ok=True)
    nper = len(periods.splitlines())
    disu = _DISU if nlay == 1 else _DISU2
    (ws / "t.disu").write_text(disu.format(nper=nper) + periods)
    files = dict(_FILES) if nlay == 1 else {**_FILES, **_FILES2}
    # the WEL and CHD files give 3 stress periods; later ones reuse them
    files["t.wel"] += "        -1         0\n" * max(0, nper - 3)
    files["t.chd"] += " -1\n" * max(0, nper - 3)
    for name, text in files.items():
        (ws / name).write_text(text)
    (ws / "t.oc").write_text(oc_text)
    nam = _NAM
    if boot is not None:
        shutil.copyfile(boot, ws / "boot.hds")
        nam += _BOOT_NAM
    if bct:
        (ws / "t.bct").write_text(_BCT)
        nam += _BCT_NAM
    (ws / "t.nam").write_text(nam)
    return ws


def _load(ws, oc_text, periods=_TR * 3, fixed=False, nlay=1, bct=False):
    ws = _model(ws, oc_text, periods, nlay=nlay, bct=bct)
    only = ["DISU", "BCT"] if bct else ["DISU"]
    ml = MfUsg.load("t.nam", model_ws=str(ws), check=False, load_only=only)
    if bct:
        # the BCT of the file sets ITRNSP = 0 (the guard reads it)
        assert ml.get_package("BCT") is not None and ml.itrnsp == 0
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
    # NPSTPS that differs only in steady-state records: every step of a
    # steady-state period is output (ATS1AD 3264), so the record NPSTPS of
    # that period is not used; the words take the transient NPSTPS
    "npstps_ss_first": (
        num(recs=[f"{ATS} 0 3 0 0", f"{ATS} 0 2 0 0", f"{ATS} 0 2 0 0"]),
        _SS10 + _TR * 2,
        {"nptimes": 0, "npsteps": 2},
        {},
    ),
    "npstps_ss_middle": (
        num(recs=[f"{ATS} 0 2 0 0", f"{ATS} 0 5 0 0", f"{ATS} 0 2 0 0"]),
        _TR + _SS10 + _TR,
        {"nptimes": 0, "npsteps": 2},
        {},
    ),
    "npstps_ss_zero": (
        num(recs=[f"{ATS} 0 0 0 0", f"{ATS} 0 -2 0 0", f"{ATS} 0 2 0 0"]),
        _SS10 + _TR * 2,
        {"nptimes": 0, "npsteps": 2},
        {},
    ),
    # all steady-state: no transient NPSTPS, loaded as none
    "npstps_all_ss_mixed": (
        num(recs=[f"{ATS} 0 3 0 0", f"{ATS} 0 2 0 0", f"{ATS} 0 0 0 0"]),
        _SS10 * 3,
        {"nptimes": 0, "npsteps": 0},
        {},
    ),
    # a common NPSTPS of 0 in transient records (MOD(KSTP,0), arm64 only)
    "npstps_tr_zero": (
        num(recs=[f"{ATS} 0 0 0 0"] * 3),
        _TR * 3,
        {"nptimes": 0, "npsteps": 0},
        {},
    ),
    # NPTIMES on/off/on with no TIMOT that can act in period 2: the next
    # TIMOT minus TMINAT is not before the period end plus TMAXAT
    "nptimes_mixed_ok": (
        num(
            " NPTIMES 3",
            "2.0 5.0 25.0\n",
            [f"{ATS} 3 2 0 0", f"{ATS} 0 2 0 0", f"{ATS} 3 2 0 0"],
        ),
        _TR * 3,
        {"nptimes": 3, "timot": [2.0, 5.0, 25.0], "npsteps": 2},
        {},
    ),
    "nptimes_off_first": (
        num(" NPTIMES 2", "15.0 25.0\n", [f"{ATS} 0 2 0 0"] + [f"{ATS} 2 2 0 0"] * 2),
        _TR * 3,
        {"nptimes": 2, "timot": [15.0, 25.0], "npsteps": 2},
        {},
    ),
    "nptimes_off_last": (
        num(" NPTIMES 2", "3.0 13.0\n", [f"{ATS} 2 2 0 0"] * 2 + [f"{ATS} 0 2 0 0"]),
        _TR * 3,
        {"nptimes": 2, "timot": [3.0, 13.0], "npsteps": 2},
        {},
    ),
    # a steady-state period with NPTIMES on reaches one TIMOT in its single
    # time step (no TIMOT left behind), then NPTIMES off
    "nptimes_mixed_ss_one_timot": (
        num(
            " NPTIMES 2",
            "6.0 25.0\n",
            [f"{ATS} 2 2 0 0", f"{ATS} 0 2 0 0", f"{ATS} 2 2 0 0"],
        ),
        _SS10 + _TR * 2,
        {"nptimes": 2, "timot": [6.0, 25.0], "npsteps": 2},
        {},
    ),
    # a steady-state period with NPTIMES off and TIMOT 21 after its end plus
    # TMINAT: no TMAXAT limit (6C acts from the third time step only)
    "nptimes_off_steady": (
        num(
            " NPTIMES 3",
            "2.0 21.0 25.0\n",
            [f"{ATS} 3 2 0 0", f"{ATS} 0 2 0 0", f"{ATS} 3 2 0 0"],
        ),
        _TR + _SS10 + _TR,
        {"nptimes": 3, "timot": [2.0, 21.0, 25.0], "npsteps": 2},
        {},
    ),
    # NPTIMES off in the steady-state period 2: TIMOT minus TMINAT is its
    # end plus TMAXAT (no TMAXAT limit in a steady-state period)
    "nptimes_m03_killer": (
        num(
            " NPTIMES 3",
            "2.0 24.000009999999747 40.0\n",
            [
                "1.0 1.0E-5 4.0 1.5 2.0 3 1000 0 0",
                "1.0 1.0E-5 4.0 1.5 2.0 0 1000 0 0",
                "1.0 1.0E-5 4.0 1.5 2.0 3 1000 0 0",
            ],
        ),
        _TR + _SS10 + _TR,
        {"nptimes": 3, "timot": [2.0, 24.000009999999747, 40.0], "npsteps": 1000},
        {},
    ),
    # TMAXAT 4.1 (REAL 4.0999999046): TIMOT minus TMINAT is 5E-8 after the
    # end of period 2 plus the REAL TMAXAT, 4.5E-8 before it with 4.1
    "nptimes_m19_killer": (
        num(
            " NPTIMES 3",
            "2.0 24.100009954632316 40.0\n",
            [
                "1.0 1.0E-5 4.1 1.5 2.0 3 1000 0 0",
                "1.0 1.0E-5 4.1 1.5 2.0 0 1000 0 0",
                "1.0 1.0E-5 4.1 1.5 2.0 3 1000 0 0",
            ],
        ),
        _TR * 3,
        {"nptimes": 3, "timot": [2.0, 24.100009954632316, 40.0], "npsteps": 1000},
        {k: (_ats(tmaxat=4.1), STD) for k in range(3)},
    ),
    # NPTIMES off in period 1 only: the steady-state period 2 reaches TIMOT
    # 15 and 18 in one time step after it, as the words do (not checked)
    "nptimes_off_first_lag_after": (
        num(
            " NPTIMES 3",
            "15.0 18.0 35.0\n",
            [f"{ATS} 0 2 0 0", f"{ATS} 3 2 0 0", f"{ATS} 3 2 0 0"],
        ),
        _TR + _SS10 + _TR,
        {"nptimes": 3, "timot": [15.0, 18.0, 35.0], "npsteps": 2},
        {},
    ),
    # BCT in the name file with ITRNSP = 0: 6 integers on the first line;
    # the steady-state period still has one time step (DELTAT = PERLEN)
    "bct_itrnsp0_control": (
        num(bct=True),
        _TR * 3,
        {"nptimes": 0, "npsteps": 2},
        {},
    ),
    "npstps_ss_first_bct_itrnsp0": (
        num(
            recs=[f"{ATS} 0 3 0 0", f"{ATS} 0 2 0 0", f"{ATS} 0 2 0 0"],
            bct=True,
        ),
        _SS10 + _TR * 2,
        {"nptimes": 0, "npsteps": 2},
        {},
    ),
}
_DEFAULT_SPD = (_ats(), STD)
_NLAY = {"incode_reuse_two_layers": 2}
_WITH_BCT = {"bct_itrnsp0_control", "npstps_ss_first_bct_itrnsp0"}


@pytest.mark.parametrize("case", list(CASES))
def test_oc_numeric_ats_load(function_tmpdir, case):
    """The hand-written numeric file loads as the expected words and loads
    again the same after FloPy writes it."""
    text, periods, attrs, spd = CASES[case]
    oc = _load(
        function_tmpdir / "n",
        text,
        periods,
        nlay=_NLAY.get(case, 1),
        bct=case in _WITH_BCT,
    )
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
    # FASTFORWARD without NPTIMES loads (test_usgt_oc_noats.py); with TIMOT
    # it stays rejected
    "fastforward_nptimes": (
        num(" NPTIMES 3 FASTFORWARD 2 1 70", TIMOT3, [f"{ATS} 3 2 0 0"] * 3),
        "FASTFORWARD",
        False,
    ),
    # NPTIMES mixed that the words cannot represent. TIMOT 20.000001 is
    # pending in period 2 (NPTIMES off), within TMINAT of its end: USG-T
    # outputs it with the words and not with the numeric file (ATS1AD 3271)
    "nptimes_window_edge": (
        num(
            " NPTIMES 3",
            "2.0 20.000001 25.0\n",
            [f"{ATS} 3 2 0 0", f"{ATS} 0 2 0 0", f"{ATS} 3 2 0 0"],
        ),
        "(?s)NPTIMES.*period 2.*TMINAT.*word form",
        False,
    ),
    # TIMOT 21 is beyond the end of period 2 plus TMINAT, but within TMAXAT:
    # the words apply the TIMOT cap of ATS1AJ (3427) in period 2. USG-T
    # gives the same results without RTS, ETS, FHB or QRT time series
    # (test_oc_numeric_ats_rejected_engine), but those adjust the step after
    # that cap (3432-3465, not measured); this guard is wider than the defect
    "nptimes_tmaxat": (
        num(
            " NPTIMES 3",
            "2.0 5.0 21.0\n",
            [f"{ATS} 3 2 0 0", f"{ATS} 0 2 0 0", f"{ATS} 3 2 0 0"],
        ),
        "(?s)NPTIMES.*period 2.*TMAXAT.*word form",
        False,
    ),
    # TIMOT 24.00001 minus TMINAT is 24 = period end plus TMAXAT within
    # 1E-9 (rounding of TOTIM decides; rejected)
    "nptimes_rounding": (
        num(
            " NPTIMES 3",
            "2.0 5.0 24.00001\n",
            [f"{ATS} 3 2 0 0", f"{ATS} 0 2 0 0", f"{ATS} 3 2 0 0"],
        ),
        "(?s)NPTIMES.*period 2.*rounding.*word form",
        False,
    ),
    # the single time step of the steady-state period 1 reaches TIMOT 3 and
    # 6; ITIMOT moves by one per step (ATS1AD 3273), so TIMOT 6 is left
    # pending for period 2 (NPTIMES off)
    "nptimes_lag": (
        num(
            " NPTIMES 3",
            "3.0 6.0 25.0\n",
            [f"{ATS} 3 2 0 0", f"{ATS} 0 2 0 0", f"{ATS} 3 2 0 0"],
        ),
        "(?s)NPTIMES.*period 1.*one per time step.*word form",
        False,
    ),
    # the second time step is not cut at a TIMOT (ATS1AJ 6C acts after
    # KSTP > 1): DELTAT 6 then 9, cut by the period end to 4, reaches TIMOT
    # 7 and 8 and leaves 8 pending for period 2 (NPTIMES off)
    "nptimes_lag_second_step": (
        num(
            " NPTIMES 3",
            "7.0 8.0 25.0\n",
            [
                "6.0 1.0E-5 40.0 1.5 2.0 3 2 0 0",
                "1.0 1.0E-5 40.0 1.5 2.0 0 2 0 0",
                "1.0 1.0E-5 40.0 1.5 2.0 3 2 0 0",
            ],
        ),
        "(?s)NPTIMES.*period 1.*one per time step.*word form",
        False,
    ),
    # the last time step, cut at TIMOT 9.999995, is stretched to the period
    # end (ATS1AJ 3473) and reaches 10.000005 too, left pending for period 2
    "nptimes_lag_period_end": (
        num(
            " NPTIMES 4",
            "2.0 9.999995 10.000005 25.0\n",
            [f"{ATS} 4 2 0 0", f"{ATS} 0 2 0 0", f"{ATS} 0 2 0 0"],
        ),
        "(?s)NPTIMES.*period 1.*one per time step.*word form",
        False,
    ),
    # TIMOT 15 is pending in the steady-state period 2 (NPTIMES off): with
    # the words USG-T outputs it there, with the numeric file in period 3
    "nptimes_window_steady": (
        num(
            " NPTIMES 3",
            "2.0 15.0 25.0\n",
            [f"{ATS} 3 2 0 0", f"{ATS} 0 2 0 0", f"{ATS} 3 2 0 0"],
        ),
        "(?s)NPTIMES.*period 2.*TMINAT.*word form",
        False,
    ),
    # the first time step, DELTAT 9.999995, ends period 1 less than TMINAT
    # before PERLEN (ATS1AJ 7): TIMOT 10.000008 minus TMINAT is before the
    # period end but after the end of that step, so USG-T does not output
    # it in period 1 and the words output it in period 2 (NPTIMES off)
    "nptimes_rounding_first_step": (
        num(
            " NPTIMES 2",
            "10.000008 25.0\n",
            [
                "9.999995 1.0E-5 40.0 1.5 2.0 2 2 0 0",
                "1.0 1.0E-5 40.0 1.5 2.0 0 2 0 0",
                "1.0 1.0E-5 40.0 1.5 2.0 2 2 0 0",
            ],
        ),
        "(?s)NPTIMES.*period 2.*rounding.*word form",
        False,
    ),
    # the first time step of period 1 ends it 0.5 before PERLEN (ATS1AJ 7):
    # USG-T does not reach TIMOT 11 there; the single step of period 2
    # reaches 11 and 15 and leaves 15 pending for period 3 (NPTIMES off)
    "nptimes_drift_lag_ss": (
        num(
            " NPTIMES 3",
            "11.0 15.0 40.0\n",
            [
                "9.5 1.0 4.0 1.5 2.0 3 1000 0 0",
                "1.0 1.0 4.0 1.5 2.0 3 1000 0 0",
                "1.0 1.0 4.0 1.5 2.0 0 1000 0 0",
            ],
        ),
        "(?s)NPTIMES.*period 2.*one per time step.*word form",
        False,
    ),
    # TIMOT 10.4 instead of 11: USG-T reaches it in period 1, nothing is
    # pending (wider than the defect)
    "nptimes_drift_lag_ss_control": (
        num(
            " NPTIMES 3",
            "10.4 15.0 40.0\n",
            [
                "9.5 1.0 4.0 1.5 2.0 3 1000 0 0",
                "1.0 1.0 4.0 1.5 2.0 3 1000 0 0",
                "1.0 1.0 4.0 1.5 2.0 0 1000 0 0",
            ],
        ),
        "(?s)NPTIMES.*period 2.*one per time step.*word form",
        False,
    ),
    # TIMOT minus TMINAT is 4E-9 after the end of period 1: USG-T does not
    # reach it there; period 2 reaches it and 15 in its single step
    "nptimes_band_lag_ss": (
        num(
            " NPTIMES 3",
            f"{10.0 + _TM5 + 4e-9!r} 15.0 40.0\n",
            [
                "1.0 1.0E-5 4.0 1.5 2.0 3 1000 0 0",
                "1.0 1.0E-5 4.0 1.5 2.0 3 1000 0 0",
                "1.0 1.0E-5 4.0 1.5 2.0 0 1000 0 0",
            ],
        ),
        "(?s)NPTIMES.*period 2.*one per time step.*word form",
        False,
    ),
    # period 1 (TMINAT 1) reaches 9.5 and 10.9 and outputs 9.5; with TMINAT
    # 1.0E-5 period 2 ends at 10.5 and does not reach 10.9, left pending
    # for period 3 (NPTIMES off)
    "nptimes_lag_tminat_drop": (
        num(
            " NPTIMES 3",
            "9.5 10.9 40.0\n",
            [
                "1.0 1.0 4.0 1.5 2.0 3 1000 0 0",
                "0.05 1.0E-5 4.0 1.5 2.0 3 1000 0 0",
                "1.0 1.0E-5 4.0 1.5 2.0 0 1000 0 0",
            ],
        ),
        "(?s)NPTIMES.*period 1.*one per time step.*word form",
        False,
    ),
    # TIMOT 10.4 instead of 10.9: period 2 reaches it (wider than the defect)
    "nptimes_lag_tminat_drop_control": (
        num(
            " NPTIMES 3",
            "9.5 10.4 40.0\n",
            [
                "1.0 1.0 4.0 1.5 2.0 3 1000 0 0",
                "0.05 1.0E-5 4.0 1.5 2.0 3 1000 0 0",
                "1.0 1.0E-5 4.0 1.5 2.0 0 1000 0 0",
            ],
        ),
        "(?s)NPTIMES.*period 1.*one per time step.*word form",
        False,
    ),
    # period 2 (TMINAT 1) reaches seven TIMOT and outputs one; periods 3
    # and 4 output four more and leave 13.701001018 pending for period 5
    # (NPTIMES off), where the words output it
    "nptimes_lag_1313": (
        num(
            " NPTIMES 11",
            "0.088337771 8.142265227 13.298800012 13.300500012 13.301250012 "
            "13.650000006 13.700500018 13.701001018 66.201020018 66.289164295 "
            "66.500020018\n",
            [
                "0.08833776414394379 0.001 40.0 3.0 2.0 11 1000 0 0",
                "0.30000001192092896 1.0 4.0 3.0 2.0 11 1000 0 0",
                "0.3880000114440918 0.001 2.0 3.0 2.0 11 2 0 0",
                "0.0016999999061226845 0.001 4.0 1.5 2.0 11 1000 0 0",
                "0.30000001192092896 1e-05 40.0 1.2 2.0 0 1000 0 0",
            ],
        ),
        "(?s)NPTIMES.*period 2.*one per time step.*word form",
        False,
    ),
    # the steady-state period 1 reaches TIMOT 3 and 6 in one time step and
    # leaves 6 pending; the first time step of period 2 outputs it, so
    # nothing is pending in period 3 (wider than the defect)
    "nptimes_lag_cleared": (
        num(
            " NPTIMES 3",
            "3.0 6.0 35.0\n",
            [f"{ATS} 3 2 0 0", f"{ATS} 3 2 0 0", f"{ATS} 0 2 0 0"],
        ),
        "(?s)NPTIMES.*period 1.*one per time step.*word form",
        False,
    ),
    # TIMOT 19.5 is output before period 3 only if periods 1 and 2 (TMINAT
    # 1) together end less than 1.5 before PERLEN: the time they can leave
    # out is summed over the periods
    "nptimes_drift_two_periods": (
        num(
            " NPTIMES 2",
            "19.5 40.0\n",
            ["1.0 1.0 4.0 1.5 2.0 2 2 0 0"] * 2 + ["1.0 1.0 4.0 1.5 2.0 0 2 0 0"],
        ),
        "(?s)NPTIMES.*period 3.*may be pending.*word form",
        False,
    ),
    # the first two time steps of period 1 end by 2.5 plus less than 5
    # TMINAT (RTS, ETS, FHB and QRT, then the period end, each lengthen a
    # step by less than TMINAT): they can reach TIMOT 2 and 8.2 (TMINAT 1).
    # Without time series USG-T outputs 2 in the first step (wider than
    # the defect)
    "nptimes_first_steps_series": (
        num(
            " NPTIMES 3",
            "2.0 8.2 40.0\n",
            ["1.0 1.0 4.0 1.5 2.0 3 2 0 0"] * 2 + ["1.0 1.0 4.0 1.5 2.0 0 2 0 0"],
        ),
        "(?s)NPTIMES.*period 1.*one per time step.*word form",
        False,
    ),
    # TIMOT 5E-9 after the end of the steady-state period 2 plus TMINAT,
    # within the rounding band 1E-9 * TOTIM
    "nptimes_rounding_window": (
        num(
            " NPTIMES 3",
            f"2.0 {20.0 + _TM5 + 5e-9!r} 25.0\n",
            [f"{ATS} 3 2 0 0", f"{ATS} 0 2 0 0", f"{ATS} 3 2 0 0"],
        ),
        "(?s)NPTIMES.*period 2.*rounding.*word form",
        False,
    ),
}
_GUARD_PERIODS = {
    "nptimes_lag": _SS10 + _TR * 2,
    "nptimes_window_steady": _TR + _SS10 + _TR,
    "nptimes_rounding_first_step": _TR + _SS10 + _TR,
    "nptimes_drift_lag_ss": _TR + _SS10 + _TR,
    "nptimes_drift_lag_ss_control": _TR + _SS10 + _TR,
    "nptimes_band_lag_ss": _TR + _SS10 + _TR,
    "nptimes_lag_tminat_drop": _per((10.0, 0), (0.5, 0), (10.0, 0)),
    "nptimes_lag_tminat_drop_control": _per((10.0, 0), (0.5, 0), (10.0, 0)),
    "nptimes_lag_1313": _per((0.4, 0), (12.5, 0), (0.4, 1), (0.4, 0), (12.5, 0)),
    "nptimes_lag_cleared": _SS10 + _TR * 2,
    "nptimes_first_steps_series": _TR * 3,
    "nptimes_rounding_window": _TR + _SS10 + _TR,
}


@pytest.mark.parametrize("case", list(GUARDS))
def test_oc_numeric_ats_guard(function_tmpdir, case):
    """Cases the word form cannot represent (USG-T reads them) and cases
    where USG-T itself fails are rejected on load, with the reason."""
    text, match, fixed = GUARDS[case]
    with pytest.raises(NotImplementedError, match=match):
        _load(function_tmpdir, text, _GUARD_PERIODS.get(case, _TR * 3), fixed=fixed)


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


_NO_ATS_OC = (
    "# OC numeric without ATS (hand)\n 0 0 51 0\n 0 1 1 1\n 0 0 1 0\n"
    " -1 1 0 0\n 1 1 1 1\n 1 0 0 0\n"
)
# written for _NO_ATS_OC (lines after the first); INCODE < 0 in period 2
# reuses IOFLG (save head) with IHDDFL 1, IBUDFL 0 and ICBCFL 0
_NO_ATS_EXPECTED = [
    "HEAD PRINT FORMAT   0",
    "HEAD SAVE UNIT    51",
    "DRAWDOWN PRINT FORMAT   0",
    "period 1 step 1 ",
    "  PRINT BUDGET",
    "  SAVE BUDGET",
    "  SAVE HEAD",
    "period 2 step 1 ",
    "  SAVE HEAD",
    "period 3 step 1 ",
    "  PRINT BUDGET",
    "  SAVE BUDGET",
    "  PRINT HEAD 1",
]


def test_oc_numeric_no_ats_bytes_unchanged(function_tmpdir):
    """Numeric output control without ATS is written as an earlier FloPy
    wrote it (except the first line, which names the FloPy version), plus
    the time step with INCODE < 0, which reuses IOFLG."""
    oc = _load(function_tmpdir, _NO_ATS_OC)
    assert not oc.atsa
    path = function_tmpdir / "out.oc"
    oc.fn_path = str(path)
    oc.write_file()
    assert path.read_text().splitlines()[1:] == _NO_ATS_EXPECTED


def test_oc_words_bytes_unchanged(function_tmpdir):
    """Control: an OC file by words is written as before (bytes of the base
    6260007c, except the first line, which names the FloPy version)."""
    oc = _load(function_tmpdir, _WORDS_OC)
    path = function_tmpdir / "out.oc"
    oc.fn_path = str(path)
    oc.write_file()
    assert path.read_text().splitlines()[1:] == _WORDS_EXPECTED


# USG-T writes "...AT END OF TIME STEP k IN STRESS PERIOD p"
_BUDGET = re.compile(
    r"VOLUMETRIC BUDGET FOR ENTIRE MODEL AT END OF TIME STEP\s+(\d+),?\s+"
    r"(?:IN\s+)?STRESS PERIOD\s+(\d+)"
)
_SAVED = re.compile(
    r"HEAD WILL BE SAVED ON UNIT\s+\d+\s+AT END OF TIME STEP\s+(\d+),?\s+"
    r"STRESS PERIOD\s+(\d+)"
)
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
        # last line the engine printed; when USG-T writes the error only to
        # the listing this is the run start line
        "tail": next((b.strip() for b in reversed(buff) if b.strip()), ""),
        "steps": sorted(Counter(_STEP.findall(lst)).items()),
        "hds": (ws / "t.hds").read_bytes() if (ws / "t.hds").exists() else b"",
        "cbc": (ws / "t.cbc").read_bytes() if (ws / "t.cbc").exists() else b"",
        "boot": lst.count("...BOOTSTRAPPING..."),
        "scaling": lst.count("LARGEST SCALING"),
        # printed budgets and saved heads, by time step and period
        "budgets": _BUDGET.findall(lst),
        "saved": _SAVED.findall(lst),
    }


def _pair(ws, text, periods=_TR * 3, boot=None, nlay=1, bct=False):
    """Run the hand-written numeric file and the OC FloPy writes after
    loading it (all other files the same)."""
    hand = _model(ws / "hand", text, periods, boot, nlay, bct)
    oc = MfUsgOc.load(
        str(hand / "t.oc"),
        MfUsg.load("t.nam", model_ws=str(hand), check=False, load_only=["DISU"]),
    )
    flopy_ws = _model(ws / "flopy", text, periods, boot, nlay, bct)
    oc.fn_path = str(flopy_ws / "t.oc")
    oc.write_file()
    a, b = _run(hand), _run(flopy_ws)
    assert a["normal"], (
        f"the hand-written numeric file did not end normally: {a['tail']!r}"
    )
    assert b["normal"], f"the OC FloPy writes did not end normally: {b['tail']!r}"
    # every case saves heads and budget: absent files must not compare equal
    for out in (a, b):
        assert out["hds"] and out["cbc"] and out["steps"]
    # lists compared below must not be empty
    assert a["budgets"] and a["saved"]
    for key in ("steps", "hds", "cbc", "boot", "scaling", "budgets", "saved"):
        assert a[key] == b[key], key
    return a


@requires_usgt
@pytest.mark.parametrize("case", list(CASES))
def test_oc_numeric_ats_engine(function_tmpdir, case):
    """USG-T gives the same heads, budget file and time steps per period for
    the hand-written numeric file and for the words FloPy writes."""
    if case in _NPSTPS0_WORDS and not (
        sys.platform == "darwin" and platform.machine() == "arm64"
    ):
        pytest.skip(
            "the hand-written numeric file has NPSTPS 0: USG-T evaluates "
            "MOD(KSTP,0) in ATS1AD, measured only on macOS arm64 (did not end "
            "normally on Linux x86-64; Windows not measured); "
            "test_oc_numeric_ats_npstps0_words checks the "
            "words on every platform"
        )
    text, periods, _, _ = CASES[case]
    _pair(
        function_tmpdir,
        text,
        periods,
        nlay=_NLAY.get(case, 1),
        bct=case in _WITH_BCT,
    )


# id: (hand-written numeric OC, hand-written words a conversion would give,
#      stress periods, USG-T gives the same results)
_WORDS_HEAD = "# OC words (hand)\nATSA{opts}\n{timot}HEAD SAVE UNIT 51\n"


def _words(opts, timot, deltat, tmaxat="4.0"):
    """Hand-written word OC: one PERIOD block per DELTAT with the ATS words
    and the actions of FLAGS."""
    text = _WORDS_HEAD.format(opts=opts, timot=timot)
    for k, d in enumerate(deltat, 1):
        text += (
            f"PERIOD {k}\n  DELTAT {d}\n  TMINAT 1.0E-5\n  TMAXAT {tmaxat}\n"
            "  TADJAT 1.5\n  TCUTAT 2.0\n  SAVE HEAD\n  PRINT BUDGET\n"
            "  SAVE BUDGET\n"
        )
    return text


# id: hand-written words a conversion of the CASES file with NPSTPS 0 in a
#     record would give (no NPSTPS 0, so no MOD(KSTP,0) in ATS1AD)
_NPSTPS0_WORDS = {
    "npstps_ss_zero": _words(" NPSTPS 2", "", ["10.0", "1.0", "1.0"]),
    "npstps_all_ss_mixed": _words("", "", ["10.0"] * 3),
    "npstps_tr_zero": _words("", "", ["1.0"] * 3),
}


@requires_usgt
@pytest.mark.parametrize("case", list(_NPSTPS0_WORDS))
def test_oc_numeric_ats_npstps0_words(function_tmpdir, case):
    """The words FloPy writes for a numeric file with NPSTPS 0 in a record
    give in USG-T the same results as the hand-written word control. The
    numeric file itself is not run (MOD(KSTP,0), see
    test_oc_numeric_ats_engine), so this holds on every platform."""
    text, periods, _, _ = CASES[case]
    hand = _model(function_tmpdir / "num", text, periods)
    oc = MfUsgOc.load(
        str(hand / "t.oc"),
        MfUsg.load("t.nam", model_ws=str(hand), check=False, load_only=["DISU"]),
    )
    flopy_ws = _model(function_tmpdir / "flopy", "", periods)
    oc.fn_path = str(flopy_ws / "t.oc")
    oc.write_file()
    control = _model(function_tmpdir / "control", _NPSTPS0_WORDS[case], periods)
    a, b = _run(control), _run(flopy_ws)
    assert a["normal"] and b["normal"]
    assert a["hds"] and a["cbc"] and a["steps"]
    assert a["budgets"] and a["saved"]
    for key in ("steps", "hds", "cbc", "budgets", "saved"):
        assert a[key] == b[key], key


_REJECTED_ENGINE = {
    "npstps_varies": (
        GUARDS["npstps_varies"][0],
        _words(" NPSTPS 2", "", ["1.0"] * 3),
        _TR * 3,
        False,
    ),
    "nptimes_mixed": (
        GUARDS["nptimes_mixed"][0],
        _words(" NPTIMES 3 NPSTPS 2", TIMOT3, ["1.0"] * 3),
        _TR * 3,
        False,
    ),
    "nptimes_window_edge": (
        GUARDS["nptimes_window_edge"][0],
        _words(" NPTIMES 3 NPSTPS 2", "2.0 20.000001 25.0\n", ["1.0"] * 3),
        _TR * 3,
        False,
    ),
    "nptimes_lag": (
        GUARDS["nptimes_lag"][0],
        _words(" NPTIMES 3 NPSTPS 2", "3.0 6.0 25.0\n", ["10.0", "1.0", "1.0"]),
        _SS10 + _TR * 2,
        False,
    ),
    "nptimes_lag_second_step": (
        GUARDS["nptimes_lag_second_step"][0],
        _words(" NPTIMES 3 NPSTPS 2", "7.0 8.0 25.0\n", ["6.0", "1.0", "1.0"], "40.0"),
        _TR * 3,
        False,
    ),
    "nptimes_lag_period_end": (
        GUARDS["nptimes_lag_period_end"][0],
        _words(" NPTIMES 4 NPSTPS 2", "2.0 9.999995 10.000005 25.0\n", ["1.0"] * 3),
        _TR * 3,
        False,
    ),
    "nptimes_window_steady": (
        GUARDS["nptimes_window_steady"][0],
        _words(" NPTIMES 3 NPSTPS 2", "2.0 15.0 25.0\n", ["1.0", "10.0", "1.0"]),
        _TR + _SS10 + _TR,
        False,
    ),
    "nptimes_rounding_first_step": (
        GUARDS["nptimes_rounding_first_step"][0],
        _words(
            " NPTIMES 2 NPSTPS 2",
            "10.000008 25.0\n",
            ["9.999995", "10.0", "1.0"],
            "40.0",
        ),
        _TR + _SS10 + _TR,
        False,
    ),
    # wider than the defect: the same results without time series
    "nptimes_tmaxat": (
        GUARDS["nptimes_tmaxat"][0],
        _words(" NPTIMES 3 NPSTPS 2", "2.0 5.0 21.0\n", ["1.0"] * 3),
        _TR * 3,
        True,
    ),
}


@requires_usgt
@pytest.mark.parametrize("case", list(_REJECTED_ENGINE))
def test_oc_numeric_ats_rejected_engine(function_tmpdir, case):
    """Probe of the guards: the hand-written numeric file and the
    hand-written words that would replace it give different results in
    USG-T (heads or budget saved, time steps), except where the guard is
    wider than the defect (nptimes_tmaxat, no time series)."""
    num_text, words_text, periods, same = _REJECTED_ENGINE[case]
    a = _run(_model(function_tmpdir / "num", num_text, periods))
    b = _run(_model(function_tmpdir / "words", words_text, periods))
    assert a["normal"] and b["normal"]
    assert a["hds"] and b["hds"]
    # lists compared below must not be empty
    assert a["steps"] and b["steps"] and a["saved"] and b["saved"]
    differs = [k for k in ("steps", "hds", "cbc", "saved") if a[k] != b[k]]
    assert (not differs) == same, differs


# id: USG-T gives the same results for the hand-written numeric file and
#     the words FloPy writes when the NPTIMES off check is switched off
_GUARD_ENGINE = {
    "nptimes_drift_lag_ss": False,
    "nptimes_band_lag_ss": False,
    "nptimes_lag_tminat_drop": False,
    "nptimes_lag_1313": False,
    # wider than the defect
    "nptimes_drift_lag_ss_control": True,
    "nptimes_lag_tminat_drop_control": True,
    "nptimes_lag_cleared": True,
    "nptimes_first_steps_series": True,
}


def _unguarded(ws, text, periods, monkeypatch):
    """Run the hand-written numeric file and the words FloPy writes for it
    with _check_nptimes_off switched off."""
    hand = _model(ws / "hand", text, periods)
    ml = MfUsg.load("t.nam", model_ws=str(hand), check=False, load_only=["DISU"])
    with monkeypatch.context() as m:
        m.setattr(_NumericAts, "_check_nptimes_off", lambda self: None)
        oc = MfUsgOc.load(str(hand / "t.oc"), ml)
    words = _model(ws / "words", text, periods)
    oc.fn_path = str(words / "t.oc")
    oc.write_file()
    return _run(hand), _run(words)


@requires_usgt
@pytest.mark.parametrize("case", list(_GUARD_ENGINE))
def test_oc_numeric_ats_guard_engine(function_tmpdir, monkeypatch, case):
    """Probe of the NPTIMES off guards: without the check FloPy
    writes words that give different heads, budget or time steps, except
    where the guard is wider than the defect."""
    a, b = _unguarded(
        function_tmpdir, GUARDS[case][0], _GUARD_PERIODS[case], monkeypatch
    )
    assert a["normal"] and b["normal"]
    assert a["hds"] and b["hds"]
    # lists compared below must not be empty
    assert a["steps"] and b["steps"] and a["saved"] and b["saved"]
    differs = [k for k in ("steps", "hds", "cbc", "saved") if a[k] != b[k]]
    assert (not differs) == _GUARD_ENGINE[case], differs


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


def _gen_case(rng):
    """Random numeric OC with NPTIMES on in some records and off in others:
    ([(PERLEN, steady-state)], TIMOT, ATS records). TIMOT gather at the
    ends of the periods with NPTIMES on, where TMINAT and the time steps
    decide; most cases keep them away from the periods with NPTIMES off."""
    nper = rng.randint(2, 5)
    periods = [
        (rng.choice([0.5, 1.0, 3.0, 7.5, 10.0, 12.5]), rng.random() < 0.25)
        for _ in range(nper)
    ]
    on = [False]
    while all(on) or not any(on):
        on = [rng.random() < 0.6 for _ in range(nper)]
    ats = [
        (
            rng.choice([1.0e-5, 1.0e-3, 0.05, 1.0]),
            rng.choice([2.0, 4.0, 40.0]),
            rng.choice([1.2, 1.5, 3.0]),
        )
        for _ in range(nper)
    ]
    ends = np.cumsum([float(np.float32(p)) for p, _ in periods]).tolist()
    offsets = [-1.0, -0.3, -0.05, -1.0e-3, 0.0, 1.0e-5, 1.001e-3, 0.05, 0.3, 1.0]
    cand = set()
    for k in range(nper):
        if on[k]:
            for _ in range(rng.randint(1, 3)):
                cand.add(round(ends[k] + rng.choice(offsets), 9))
    if rng.random() < 0.7:
        # no TIMOT from the start of a period with NPTIMES off to its end
        # plus TMAXAT plus TMINAT
        for k in range(nper):
            if not on[k]:
                lo = ends[k - 1] if k else 0.0
                hi = ends[k] + ats[k][1] + ats[k][0]
                cand = {t for t in cand if not lo < t <= hi}
    timot = []
    for t in sorted(cand):
        if t > 0.01 and (not timot or t - timot[-1] > 1.0e-6):
            timot.append(t)
    while len(timot) < nper + 1:
        timot.append(round(ends[-1] + 50.0 * (len(timot) + 1), 3))
    recs = []
    for k, ((perlen, ss), (tminat, tmaxat, tadjat)) in enumerate(zip(periods, ats)):
        deltat = rng.choice([0.05, 0.3, 1.0, 5.0, 20.0, perlen - 0.01])
        if on[k] and not ss:
            # below the TIMOT cap of ATS1RP (a cap that is not a REAL is
            # rejected, test_oc_numeric_ats_guard)
            cap = timot[0] if k == 0 else timot[k] - timot[k - 1]
            deltat = min(deltat, float(np.float32(cap * (1 - 1.0e-6))))
        npstps = rng.choice([1, 2, 1000]) if ss else 1000
        recs.append(
            f"{deltat!r} {tminat!r} {tmaxat!r} {tadjat!r} 2.0 "
            f"{len(timot) if on[k] else 0} {npstps} 0 0"
        )
    return periods, timot, recs


@requires_usgt
def test_oc_numeric_ats_sweep(function_tmpdir):
    """Reduced random sweep (fixed seed; a longer sweep was run outside
    the test suite): every generated file FloPy loads gives with the words it
    writes the same heads, budget file and time steps in USG-T."""
    loaded = 0
    for seed in range(40):
        periods, timot, recs = _gen_case(random.Random(seed))
        text = num(f" NPTIMES {len(timot)}", " ".join(map(repr, timot)) + "\n", recs)
        try:
            _load(function_tmpdir / f"l{seed}", text, _per(*periods))
        except NotImplementedError:
            continue
        loaded += 1
        _pair(function_tmpdir / f"p{seed}", text, _per(*periods))
    # the sweep is not empty
    assert loaded >= 5, loaded


# recharge rate series of RCH (RTS): tstart tend factor rate, edges at 10.5,
# 13, 21.3, 24.6, 31 and 45
_RTS_TEXT = "".join(
    f"{a} {b} 1.0 {r}\n"
    for a, b, r in [
        (0.0, 10.5, 2e-3),
        (10.5, 13.0, 0.0),
        (13.0, 21.3, 4e-3),
        (21.3, 24.6, 1e-3),
        (24.6, 31.0, 6e-3),
        (31.0, 45.0, 2e-3),
        (45.0, 1.0e6, 3e-3),
    ]
)


def _rts_model(ws, oc_text, periods):
    """Structured DIS 3 x 6, LPF, WEL and RCH with an RTS series, written
    by FloPy; the name file, the RTS file and oc_text by hand."""
    from flopy.mfusg import MfUsgLpf, MfUsgRch, MfUsgSms, MfUsgWel
    from flopy.modflow import ModflowBas, ModflowDis

    ws = Path(ws)
    ws.mkdir(parents=True, exist_ok=True)
    nper = len(periods)
    ml = MfUsg(modelname="t", model_ws=str(ws), structured=True)
    ModflowDis(
        ml,
        nlay=1,
        nrow=3,
        ncol=6,
        delr=50.0,
        delc=40.0,
        top=20.0,
        botm=0.0,
        nper=nper,
        perlen=[p for p, _ in periods],
        nstp=1,
        steady=[ss for _, ss in periods],
    )
    ibound = np.ones((1, 3, 6), dtype=int)
    ibound[0, :, 0] = -1
    ModflowBas(ml, ibound=ibound, strt=15.0)
    MfUsgLpf(ml, laytyp=0, ipakcb=50, hk=5.0, ss=1e-4, sy=0.12)
    q = [-150.0, -60.0, -220.0, -10.0, -120.0, -80.0]
    spd = {k: [[0, 1, 5, q[k % 6]], [0, 2, 3, q[(k + 2) % 6] / 3]] for k in range(nper)}
    MfUsgWel(ml, ipakcb=50, stress_period_data=spd)
    MfUsgSms(ml, mxiter=30, hclose=1e-6)
    MfUsgRch(
        ml,
        nrchop=3,
        ipakcb=50,
        rech=1e-4,
        mxrtzones=1,
        iznrch={0: np.ones((3, 6), dtype=int)},
        iniznrch={0: 1},
    )
    for p in ml.packagelist:
        p.write_file()
    (ws / "t.nam").write_text(
        "LIST 7 t.list\nDIS 11 t.dis\nBAS6 13 t.bas\nLPF 15 t.lpf\n"
        "WEL 20 t.wel\nSMS 32 t.sms\nOC 14 t.oc\nRCH 19 t.rch\nRTS 66 t.rts\n"
        "DATA(BINARY) 51 t.hds\nDATA(BINARY) 50 t.cbc\n"
    )
    (ws / "t.rts").write_text(_RTS_TEXT)
    (ws / "t.oc").write_text(oc_text)
    return ws


@requires_usgt
def test_oc_numeric_ats_rts_tmaxat(function_tmpdir, monkeypatch):
    """With an RTS series the TMAXAT limit is needed: TIMOT 12.90075 minus
    TMINAT is beyond the end of period 1 (NPTIMES off) plus TMINAT but
    before the end plus TMAXAT, the only reason the check gives. Without
    the check the words cap a time step at it (ATS1AJ 6C), and RCH reads
    its RTS series a different number of times (6D)."""
    text = num(
        " NPTIMES 9",
        "12.900750006 12.901000025 14.80002 25.400750006 25.401000044 "
        "31.450000054 31.450050007 31.462500007 41.400750006\n",
        [
            "0.05000000074505806 1e-05 2.0 9.0 2.0 0 7 0 0",
            "0.3995000123977661 0.001 2.0 1.2 2.0 9 7 0 0",
            "1.0 0.001 4.0 1.2 2.0 9 7 0 0",
            "5.820000171661377 0.05 4.0 1.5 2.0 9 7 0 0",
            "20.0 0.001 40.0 1.2 2.0 9 2 0 0",
        ],
    )
    periods = [(12.5, False), (0.4, True), (12.5, False), (6.0, False), (10.0, True)]
    hand = _rts_model(function_tmpdir / "hand", text, periods)
    ml = MfUsg.load("t.nam", model_ws=str(hand), check=False, load_only=["DIS"])
    with pytest.raises(NotImplementedError, match=r"(?s)NPTIMES.*period 1.*TMAXAT"):
        MfUsgOc.load(str(hand / "t.oc"), ml)
    with monkeypatch.context() as m:
        m.setattr(_NumericAts, "_check_nptimes_off", lambda self: None)
        oc = MfUsgOc.load(str(hand / "t.oc"), ml)
    words = _rts_model(function_tmpdir / "words", "", periods)
    oc.fn_path = str(words / "t.oc")
    oc.write_file()
    a, b = _run(hand), _run(words)
    assert a["normal"] and b["normal"] and a["hds"] and b["hds"]
    reads = [(ws / "t.list").read_text().count("RTS read") for ws in (hand, words)]
    assert reads[0] != reads[1], reads
