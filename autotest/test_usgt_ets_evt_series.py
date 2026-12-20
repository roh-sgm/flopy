"""USG-T ETS package (MfUsgEts: NPETS > 0, NETSEG > 1) and the ETS option of
EVT (MfUsgEvt with an EVS time-series file, MfUsgEvs), and MfUsg.load of the
EVS and RTS files as packages.

EVT with ETS (gwf2evt8u1.f): 'ETS n' on the NEVTOP line (:72-96) needs ATS
(:80-85); 'INEVTZONES c' on the flags line of a period (:212-227): c >= 0,
or no keyword (c = 0, :213), reads IZNEVT and sets the number of zones
(:428-438); c < 0 reuses IZNEVT. Period 1 reads the first EVS record
(:440-450) and EVTR becomes value(zone) * area * factor (:452-457); ATS
reads the next records and updates EVTR(NN) for NN = 1..INIEVT
(glo2basu1.f :3366-3404).

ETS (gwf2ets8u1.f): with NETSEG > 1 the flags line has INSGDF; INSGDF < 0
reuses PXDP and PETM (:415), otherwise NETSEG-1 pairs PXDP, PETM are read
(:422-449).

Engine tests use DISU of one layer or DIS of one layer without transport,
and with transport one component and IDISP = 0. The hand-written variant of
each engine test runs first, so the base tree checks the hand files.
"""

import re
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

from autotest.test_usg_transport_exe import _b2x_con
from autotest.test_usgt_nam_series import _E_FILES, _fixed_format_model
from autotest.usgt_exe import USGT_EXE, requires_usgt
from flopy.mbase import run_model
from flopy.mfusg import (
    MfUsg,
    MfUsgBas,
    MfUsgBct,
    MfUsgDisU,
    MfUsgEts,
    MfUsgEvs,
    MfUsgEvt,
    MfUsgLpf,
    MfUsgOc,
    MfUsgRts,
    MfUsgSms,
)
from flopy.mfusg import mfusgevt as _evt_module
from flopy.modflow import ModflowChd, ModflowDis, ModflowOc
from flopy.utils import HeadFile, HeadUFile

# ------------------------------------------------------------ hand flow models

# 3-node DISU line (area 100), CHD h=10 at node 1, OC with ATS (_E_FILES)
_FLOW = {
    "disu": {k: _E_FILES[k] for k in ("t.disu", "t.bas", "t.lpf", "t.sms", "t.chd")},
    # the same as a structured 1 x 3 model of 10 x 10 cells, free format
    "dis": {
        "t.dis": "# DIS\n 1 1 3 1 4 2\n 0\nCONSTANT 10.0\nCONSTANT 10.0\n"
        "CONSTANT 30.0\nCONSTANT 0.0\n 10.0 1 1.0 TR\n",
        "t.bas": "# BAS6\nFREE\nCONSTANT 1\n -999.99\nCONSTANT 10.0\n",
        "t.lpf": _E_FILES["t.lpf"],
        "t.sms": _E_FILES["t.sms"],
        "t.chd": "# CHD\n 1\n 1 0\n 1 1 1 10.0 10.0\n",
    },
}
_OC = _E_FILES["t.oc"]
_UNITS = {"EVT": 17, "EVS": 41, "ETS": 19, "RCH": 18, "RTS": 40}
_FLOW_TYPES = ["DIS", "DISU", "BAS6", "LPF", "SMS", "CHD", "OC"]


def _hand(ws, grid, pkgs, nper=1):
    """Write a hand model: the flow files of grid ('dis'/'disu') with nper
    periods of 10 / nper days, and pkgs {ftype: text}, in a name file."""
    ws = Path(ws)
    ws.mkdir(parents=True, exist_ok=True)
    files = dict(_FLOW[grid])
    oc = _OC
    if nper == 2:
        key = "t.disu" if grid == "disu" else "t.dis"
        text = files[key]
        if grid == "disu":
            text = text.replace("3 1 7 0 1 4 2 0", "3 1 7 0 2 4 2 0").replace(
                "     10.000000             1  1.000000  TR\n",
                " 5.0 1 1.0 TR\n 5.0 1 1.0 TR\n",
            )
        else:
            text = text.replace(" 1 1 3 1 4 2", " 1 1 3 2 4 2").replace(
                " 10.0 1 1.0 TR\n", " 5.0 1 1.0 TR\n 5.0 1 1.0 TR\n"
            )
        files[key] = text
        files["t.chd"] += " -1 0\n"
        oc += "period 2 step 1\n  save head\n  print budget\n"
    files["t.oc"] = oc
    for name, text in files.items():
        (ws / name).write_text(text)
    nam = [
        "LIST 2 t.list",
        f"{'DISU' if grid == 'disu' else 'DIS'} 11 t.{grid}",
        "BAS6 13 t.bas",
        "LPF 15 t.lpf",
        "SMS 32 t.sms",
        "CHD 24 t.chd",
        "OC 14 t.oc",
        "DATA(BINARY) 51 t.hds",
    ]
    for ftype, text in pkgs.items():
        ext = ftype.lower()
        (ws / f"t.{ext}").write_text(text)
        nam.append(f"{ftype} {_UNITS[ftype]} t.{ext}")
    (ws / "t.nam").write_text("\n".join(nam) + "\n")
    return ws


def _flow_model(ws):
    """The flow packages of a hand model in ws, loaded by FloPy (the other
    entries of the name file are not loaded)."""
    grid = "DISU" if (Path(ws) / "t.disu").exists() else "DIS"
    only = [grid] + _FLOW_TYPES[2:]
    return MfUsg.load("t.nam", model_ws=str(ws), load_only=only, check=False)


def _go(ws, label="ET", grid="disu"):
    """Run the model in ws (normal termination) and return per budget the
    end time (days) and the rate of label (IN for RECHARGE, else OUT), and
    the heads."""
    ok, buff = run_model(USGT_EXE, "t.nam", model_ws=str(ws), silent=True, report=True)
    lst = (Path(ws) / "t.list").read_text()
    assert ok and any("normal termination" in b.lower() for b in buff), str(ws)
    steps = []
    for block in lst.split("VOLUMETRIC BUDGET FOR ENTIRE MODEL")[1:]:
        rates = re.findall(rf"^\s+{label} =\s+\S+\s+{label} =\s+(\S+)", block, re.M)
        time = re.search(r"^\s+TOTAL TIME(?:\s+\S+){3}\s+(\S+)", block, re.M)
        rate = rates[0] if label == "RECHARGE" else rates[-1]
        steps.append((float(time.group(1)), float(rate)))
    head_cls = HeadUFile if grid == "disu" else HeadFile
    with head_cls(str(Path(ws) / "t.hds")) as hf:
        heads = [
            np.asarray(hf.get_data(idx=i), float).ravel()
            for i in range(len(hf.get_times()))
        ]
    assert steps and steps[-1][0] == 10.0
    return {"steps": steps, "heads": heads}


def _same(a, b):
    assert a["steps"] == b["steps"]
    assert len(a["heads"]) == len(b["heads"])
    for x, y in zip(a["heads"], b["heads"]):
        np.testing.assert_array_equal(x, y)


def _rates(run, t0, t1):
    """Set of the OUT rates of the budgets that end in (t0, t1]."""
    return sorted({r for t, r in run["steps"] if t0 < t <= t1})


def _copy(src, dst):
    shutil.copytree(src, dst)
    return Path(dst)


def _flags(text, n):
    """Tokens of the flags line of stress period n (1-based) of an EVT file
    written by FloPy (the lines with the period comment)."""
    lines = [ln for ln in text.splitlines() if "stress period" in ln.lower()]
    return lines[n - 1].split("#")[0].split()


def _track_open(monkeypatch):
    """List of the files that MfUsgEvt.load opens (to check they are closed
    when the load fails)."""
    opened = []

    def tracked(*args, **kwargs):
        fh = open(*args, **kwargs)
        opened.append(fh)
        return fh

    monkeypatch.setattr(_evt_module, "open", tracked, raising=False)
    return opened


# ============================================================ Part A: ETS

# NETSEG 3 (two intersections) by hand, with a period 2 that reuses PXDP and
# PETM (INSGDF -1) or reads them again (A1)
_ETS_SEG = (
    "# ETS\n 1 0 0 3\n 0 0 0 -1 0\nCONSTANT 10.5\nCONSTANT 5.0e-4\n"
    "CONSTANT 2.0\nCONSTANT 0.2\nCONSTANT {p1}\nCONSTANT 0.6\nCONSTANT 0.2\n"
)
_ETS_SEG2_REUSE = " -1 -1 -1 -1 -1\n"


def _ets_seg2(pxdp, petm):
    """Period 2 that reads PXDP and PETM of the two intersections again."""
    return (
        " -1 -1 -1 -1 0\n"
        f"CONSTANT {pxdp[0]}\nCONSTANT {petm[0]}\n"
        f"CONSTANT {pxdp[1]}\nCONSTANT {petm[1]}\n"
    )


def _seg_model(ws, structured, ifrefm=True, nper=2):
    if structured:
        ml = MfUsg(modelname="t", model_ws=str(ws))
        ModflowDis(
            ml,
            nlay=1,
            nrow=1,
            ncol=3,
            nper=nper,
            perlen=10.0 / nper,
            nstp=1,
            steady=False,
            delr=10.0,
            delc=10.0,
            top=30.0,
            botm=0.0,
            itmuni=4,
        )
    else:
        ml = MfUsg(modelname="t", model_ws=str(ws), structured=False)
        MfUsgDisU(
            ml,
            nodes=3,
            nlay=1,
            njag=7,
            iac=np.array([2, 3, 2]),
            ja=np.array([0, 1, 1, 0, 2, 2, 1]),
            ivsd=0,
            cl12=5.0,
            fahl=10.0,
            top=30.0,
            bot=0.0,
            area=100.0,
            nper=nper,
            perlen=10.0 / nper,
            nstp=1,
            steady=False,
            itmuni=4,
        )
    MfUsgBas(ml, ibound=1, strt=10.0, ifrefm=ifrefm)
    return ml


# (a) PXDP changes in period 2, PETM only in period 1; (b) the reverse
_SEG_CASES = {
    "pxdp_only": (
        [{0: 0.2, 1: 0.3}, {0: 0.6}],
        [{0: 0.6}, {0: 0.2}],
        ([0.3, 0.6], [0.6, 0.2]),
    ),
    "petm_only": (
        [{0: 0.2}, {0: 0.6}],
        [{0: 0.6, 1: 0.9}, {0: 0.2}],
        ([0.2, 0.6], [0.9, 0.2]),
    ),
}


@pytest.mark.parametrize("fmt", ["free", "fixed"])
@pytest.mark.parametrize("case", list(_SEG_CASES))
def test_ets_segment_flags_written(function_tmpdir, case, fmt):
    """A1: INSGDF >= 0 in a period where any PXDP or PETM has data; the
    2*(NETSEG-1) arrays are written, the ones without data of their own with
    the current value (gwf2ets8u1.f :415-449). The file loads back with the
    values of period 2."""
    pxdp, petm, (px2, pm2) = _SEG_CASES[case]
    ml = _seg_model(function_tmpdir, structured=True, ifrefm=fmt == "free")
    ets = MfUsgEts(
        ml, netsop=1, netseg=3, surf=10.5, evtr=5e-4, exdp=2.0, pxdp=pxdp, petm=petm
    )
    ets.write_file()
    text = Path(ets.fn_path).read_text()
    flag_lines = [ln for ln in text.splitlines() if "stress period" in ln.lower()]
    assert [int(ln[40:50]) for ln in flag_lines] == [0, 0]
    ml2 = _seg_model(function_tmpdir / "re", structured=True, ifrefm=fmt == "free")
    re_ets = MfUsgEts.load(ets.fn_path, ml2)
    for i in range(2):
        assert re_ets.pxdp[i].array[1].ravel()[0] == pytest.approx(px2[i])
        assert re_ets.petm[i].array[1].ravel()[0] == pytest.approx(pm2[i])


def test_ets_segment_three_periods(function_tmpdir):
    """P-1: a period that reads PXDP and PETM writes, for an array without
    data of its own, the last array given before it: in period 3 the PXDP
    of period 2 (0.5), not the one of period 1 (0.2)."""
    ml = _seg_model(function_tmpdir, structured=True, nper=3)
    ets = MfUsgEts(
        ml,
        netsop=1,
        netseg=3,
        surf=10.5,
        evtr=5e-4,
        exdp=2.0,
        pxdp=[{0: 0.2, 1: 0.5}, {0: 0.6}],
        petm=[{0: 0.6}, {0: 0.2, 2: 0.1}],
    )
    ets.write_file()
    text = Path(ets.fn_path).read_text()
    flag_lines = [ln for ln in text.splitlines() if "stress period" in ln.lower()]
    assert [int(ln[40:50]) for ln in flag_lines] == [0, 0, 0]
    ml2 = _seg_model(function_tmpdir / "re", structured=True, nper=3)
    re_ets = MfUsgEts.load(ets.fn_path, ml2)
    got = [re_ets.pxdp[0].array[k].ravel()[0] for k in range(3)]
    assert got == pytest.approx([0.2, 0.5, 0.5])
    assert re_ets.petm[1].array[2].ravel()[0] == pytest.approx(0.1)


@requires_usgt
def test_ets_segment_flags_engine(function_tmpdir):
    """A1 with the engine: PXDP of intersection 1 changes in period 2 and
    PETM is given only in period 1. FloPy's file runs as the hand file that
    gives all four arrays of period 2; a period 2 that reuses the arrays
    gives another result (the change is seen)."""
    hand = _hand(
        function_tmpdir / "hand",
        "disu",
        {"ETS": _ETS_SEG.format(p1="0.6") + _ets_seg2([0.5, 0.6], [0.6, 0.2])},
        nper=2,
    )
    a = _go(hand, "ET SEGMENTS")
    reuse = _hand(
        function_tmpdir / "reuse",
        "disu",
        {"ETS": _ETS_SEG.format(p1="0.6") + _ETS_SEG2_REUSE},
        nper=2,
    )
    b = _go(reuse, "ET SEGMENTS")
    assert a["steps"] != b["steps"]
    work = _copy(hand, function_tmpdir / "flopy")
    ml = _flow_model(work)
    ets = MfUsgEts(
        ml,
        netsop=1,
        netseg=3,
        surf=10.5,
        evtr=5e-4,
        exdp=2.0,
        pxdp=[{0: 0.2, 1: 0.5}, {0: 0.6}],
        petm=[{0: 0.6}, {0: 0.2}],
    )
    ets.write_file()
    _same(a, _go(work, "ET SEGMENTS"))


@requires_usgt
@pytest.mark.parametrize("grid", ["disu", "dis"])
def test_ets_netseg_hand_vs_flopy_engine(function_tmpdir, grid):
    """NETSEG 3 (BND-X): the hand file, the file loaded and rewritten by
    FloPy and the file built by FloPy run the same; period 2 reuses PXDP and
    PETM (INSGDF -1)."""
    text = _ETS_SEG.format(p1="0.6") + _ETS_SEG2_REUSE
    hand = _hand(function_tmpdir / "hand", grid, {"ETS": text}, nper=2)
    a = _go(hand, "ET SEGMENTS", grid)
    re_ws = _copy(hand, function_tmpdir / "reload")
    ml = _flow_model(re_ws)
    MfUsgEts.load(str(re_ws / "t.ets"), ml).write_file()
    _same(a, _go(re_ws, "ET SEGMENTS", grid))
    new_ws = _copy(hand, function_tmpdir / "flopy")
    ml = _flow_model(new_ws)
    MfUsgEts(
        ml,
        netsop=1,
        netseg=3,
        surf=10.5,
        evtr=5e-4,
        exdp=2.0,
        pxdp=[0.2, 0.6],
        petm=[0.6, 0.2],
    ).write_file()
    _same(a, _go(new_ws, "ET SEGMENTS", grid))


@requires_usgt
def test_ets_netseg_sensitivity_engine(function_tmpdir):
    """NETSEG 3: another PETM of intersection 1 changes the heads (probes
    S2 / S2s); NETSEG 1 (linear) differs from both."""
    runs = {}
    for name, text in (
        ("s2", _ETS_SEG.format(p1="0.6")),
        ("s2s", _ETS_SEG.format(p1="0.9")),
        (
            "lin",
            "# ETS\n 1 0 0 1\n 0 0 0\nCONSTANT 10.5\nCONSTANT 5.0e-4\nCONSTANT 2.0\n",
        ),
    ):
        runs[name] = _go(
            _hand(function_tmpdir / name, "disu", {"ETS": text}), "ET SEGMENTS"
        )
    last = {k: v["heads"][-1] for k, v in runs.items()}
    assert not np.array_equal(last["s2"], last["s2s"])
    assert not np.array_equal(last["s2"], last["lin"])


# NPETS 1: ETSR as a parameter (static, or with instances) and the twin
# without parameters; two periods, period 2 reuses ETSR (INETSR -1)
_NPETS = {
    "static": "# ETS\n 1 0 1 1\nETSR1 ETS 5.0e-4 1\nNONE ALL\n"
    " 0 1 0\nCONSTANT 10.5\nETSR1\nCONSTANT 2.0\n -1 -1 -1\n",
    # instance names in lower case (upper case: test_upper_case_instances_*)
    "instances": "# ETS\n 1 0 1 1\nETSR1 ETS 5.0e-4 1 INSTANCES 2\nspring\n"
    "NONE ALL\nfall\nNONE ALL\n 0 1 0\nCONSTANT 10.5\nETSR1 spring\n"
    "CONSTANT 2.0\n -1 1 -1\nETSR1 fall\n",
}
_NPETS_TWIN = (
    "# ETS\n 1 0 0 1\n 0 0 0\nCONSTANT 10.5\nCONSTANT 5.0e-4\nCONSTANT 2.0\n -1 -1 -1\n"
)


@requires_usgt
@pytest.mark.parametrize("form", list(_NPETS))
def test_ets_npets_engine(function_tmpdir, form):
    """NPETS 1 (BND-X): the hand file with a parameter runs as the twin
    without parameters, and as the file loaded and rewritten by FloPy."""
    hand = _hand(function_tmpdir / "hand", "disu", {"ETS": _NPETS[form]}, nper=2)
    a = _go(hand, "ET SEGMENTS")
    twin = _hand(function_tmpdir / "twin", "disu", {"ETS": _NPETS_TWIN}, nper=2)
    _same(a, _go(twin, "ET SEGMENTS"))
    re_ws = _copy(hand, function_tmpdir / "reload")
    ml = _flow_model(re_ws)
    MfUsgEts.load(str(re_ws / "t.ets"), ml).write_file()
    _same(a, _go(re_ws, "ET SEGMENTS"))


# EVT (without ETS) with an EVTR parameter with two instances, two periods
_EVT_INST = (
    "# EVT\nPARAMETER 1\n 1 0\nEVTR1 EVT 2.0e-4 1 INSTANCES 2\nspring\nNONE ALL\n"
    "fall\nNONE ALL\n 0 1 0\nCONSTANT 5.0\nEVTR1 spring\nCONSTANT 1.0\n"
    " -1 1 -1\nEVTR1 fall\n"
)
# (file type, class, text with lower-case instances, EVTR / ETSR, label)
_UPPER = {
    "evt": ("EVT", MfUsgEvt, _EVT_INST, 2.0e-4, "ET"),
    "ets": ("ETS", MfUsgEts, _NPETS["instances"], 5.0e-4, "ET SEGMENTS"),
}


def _upper(text):
    return text.replace("spring", "SPRING").replace("fall", "FALL")


@pytest.mark.parametrize("pkg", list(_UPPER))
def test_upper_case_instances_load(function_tmpdir, pkg):
    """D-5: instance names in upper case load as in lower case (as
    ModflowEvt and MfUsgRch, the loader takes them in lower case) and the
    file is written again."""
    ftype, cls, text, rate, _ = _UPPER[pkg]
    f = function_tmpdir / f"hand.{ftype.lower()}"
    f.write_text(_upper(text))
    p = cls.load(str(f), _seg_model(function_tmpdir / "a", False, nper=2))
    for kper in (0, 1):
        np.testing.assert_allclose(p.evtr[kper].array, rate)
    p.write_file()
    p2 = cls.load(p.fn_path, _seg_model(function_tmpdir / "b", False, nper=2))
    np.testing.assert_allclose(p2.evtr[1].array, rate)


@requires_usgt
@pytest.mark.parametrize("pkg", list(_UPPER))
def test_upper_case_instances_engine(function_tmpdir, pkg):
    """D-5 with the engine: the hand file with upper-case instances runs as
    the one in lower case and as FloPy's rewrite of it."""
    ftype, cls, text, _, label = _UPPER[pkg]
    upper = _hand(function_tmpdir / "upper", "disu", {ftype: _upper(text)}, nper=2)
    a = _go(upper, label)
    lower = _hand(function_tmpdir / "lower", "disu", {ftype: text}, nper=2)
    _same(a, _go(lower, label))
    work = _copy(upper, function_tmpdir / "reload")
    cls.load(str(work / f"t.{ftype.lower()}"), _flow_model(work)).write_file()
    _same(a, _go(work, label))


# ============================================================ Part B: EVT ETS

_ZONES = "INTERNAL 1 (FREE) -1\n 0 1 1\n"
# EVT NEVTOP 1, ETS 1, SURF 5 (below the heads: ET at the maximum rate), EVTR
# 2e-4 (replaced by the series), zones 0 1 1; period 2 reuses everything
_EVT1 = (
    "# EVT\n 1 0 ETS 1\n 0 0 0 INEVTZONES 1\nCONSTANT 5.0\nCONSTANT 2.0e-4\n"
    "CONSTANT 1.0\n" + _ZONES
)
_EVT1_P2 = " -1 -1 -1 INEVTZONES -1\n"
# series changes at the period boundary (5) and inside period 2 (8): by
# hand nodes 2 and 3 (area 100): 0-5 5e-4*200 = 0.1, 5-8 0.02, 8-10 0.06
_EVS2 = "0.0 5.0 1.0 5.0e-4\n5.0 8.0 1.0 1.0e-4\n8.0 1.0e6 1.0 3.0e-4\n"
_EVS2_DATA = [
    [0.0, 5.0, 1.0, 5.0e-4],
    [5.0, 8.0, 1.0, 1.0e-4],
    [8.0, 1.0e6, 1.0, 3.0e-4],
]
_EVS2_RATES = ([0.1], [0.02], [0.06])


def _evs2_rates(run):
    return _rates(run, 0, 5), _rates(run, 5, 8), _rates(run, 8, 10)


def _flopy_evt(ml, nevtop=1, **kw):
    """MfUsgEvt of _EVT1 (period 1 only, so period 2 reuses)."""
    zones = np.array([[0, 1, 1]])
    return MfUsgEvt(
        ml,
        nevtop=nevtop,
        surf={0: 5.0},
        evtr={0: 2.0e-4},
        exdp={0: 1.0},
        mxetzones=1,
        iznevt={0: zones},
        **kw,
    )


def _struct(ws, ifrefm=True, nper=3, nlay=1):
    ml = MfUsg(modelname="t", model_ws=str(ws))
    ModflowDis(ml, nlay=nlay, nrow=2, ncol=2, nper=nper)
    MfUsgBas(ml, ibound=1, strt=10.0, ifrefm=ifrefm)
    return ml


@pytest.mark.parametrize("fmt", ["free", "fixed"])
def test_evt_ets_write_text(function_tmpdir, fmt):
    """B4: 'ETS n' after NEVTOP IEVTCB; every period writes 'INEVTZONES c'
    after the flags (c with zones, -1 without); the flag fields are I10 in
    fixed format; the file loads back with the zones and counts."""
    ml = _struct(function_tmpdir, ifrefm=fmt == "free")
    z1 = np.array([[1, 2], [0, 2]])
    z3 = np.array([[2, 2], [1, 0]])
    evt = MfUsgEvt(ml, nevtop=1, mxetzones=2, iznevt={0: z1, 2: z3})
    evt.write_file()
    text = Path(evt.fn_path).read_text()
    head = next(ln for ln in text.splitlines() if not ln.startswith("#"))
    assert head.split()[2:4] == ["ETS", "2"]
    for n, tail in (
        (1, ["INEVTZONES", "2"]),
        (2, ["INEVTZONES", "-1"]),
        (3, ["INEVTZONES", "2"]),
    ):
        assert _flags(text, n)[-2:] == tail
    if fmt == "fixed":
        line = next(ln for ln in text.splitlines() if "stress period 1" in ln.lower())
        assert [int(line[i : i + 10]) for i in (0, 10, 20)] == [1, 1, 1]
    ml2 = _struct(function_tmpdir / "re", ifrefm=fmt == "free")
    re_evt = MfUsgEvt.load(evt.fn_path, ml2)
    assert re_evt.mxetzones == 2
    np.testing.assert_array_equal(re_evt.iznevt[0].array, z1)
    np.testing.assert_array_equal(re_evt.iznevt[2].array, z3)
    assert 1 not in re_evt.iznevt.transient_2ds


# hand EVT with ETS 2 on a 2 x 2 structured grid (fixed format) or on the
# 3-node DISU (free); period 2 reuses the zones, period 3 reads them
_HAND_LOAD = {
    "fixed_dis": (
        "# EVT\n         1         0 ETS         2\n"
        "         0         0         0 INEVTZONES 2\nCONSTANT 5.0\nCONSTANT 2.0e-4\n"
        "CONSTANT 1.0\nINTERNAL 1 (FREE) -1\n 1 2\n 0 2\n"
        "        -1        -1        -1 INEVTZONES -1\n"
        "        -1        -1        -1 INEVTZONES 2\n"
        "INTERNAL 1 (FREE) -1\n 2 2\n 1 0\n",
        ([[1, 2], [0, 2]], [[2, 2], [1, 0]]),
    ),
    "free_disu": (
        "# EVT\n 1 0 ETS 2\n 0 0 0 INEVTZONES 2\nCONSTANT 5.0\nCONSTANT 2.0e-4\n"
        "CONSTANT 1.0\nINTERNAL 1 (FREE) -1\n 0 1 2\n -1 -1 -1 INEVTZONES -1\n"
        " -1 -1 -1 INEVTZONES 2\nINTERNAL 1 (FREE) -1\n 2 1 0\n",
        ([[0, 1, 2]], [[2, 1, 0]]),
    ),
}


def _load_model(ws, case, nper=3):
    if case == "fixed_dis":
        return _struct(ws, ifrefm=False, nper=nper)
    ml = _seg_model(ws, structured=False, nper=nper)
    return ml


@pytest.mark.parametrize("case", list(_HAND_LOAD))
def test_evt_ets_hand_load_rewrite(function_tmpdir, case):
    """B5: a hand EVT with ETS loads (mxetzones, iznevt of the periods that
    read zones); FloPy's rewrite loads back the same."""
    text, (z1, z3) = _HAND_LOAD[case]
    f = function_tmpdir / "hand.evt"
    f.write_text(text)
    evt = MfUsgEvt.load(str(f), _load_model(function_tmpdir / "a", case))
    assert evt.mxetzones == 2
    assert sorted(evt.iznevt.transient_2ds) == [0, 2]
    np.testing.assert_array_equal(evt.iznevt[0].array, z1)
    np.testing.assert_array_equal(evt.iznevt[2].array, z3)
    evt.write_file()
    text2 = Path(evt.fn_path).read_text()
    assert [_flags(text2, n)[-1] for n in (1, 2, 3)] == ["2", "-1", "2"]
    evt2 = MfUsgEvt.load(evt.fn_path, _load_model(function_tmpdir / "b", case))
    np.testing.assert_array_equal(evt2.iznevt[2].array, z3)


_EVT_NOKEY = (
    "# EVT\n 1 0 ETS 1\n 0 0 0\nCONSTANT 5.0\nCONSTANT 2.0e-4\nCONSTANT 1.0\n" + _ZONES
)


def test_evt_ets_no_keyword_load(function_tmpdir):
    """B5: with ETS and no INEVTZONES in period 1 the engine reads IZNEVT
    with 0 zones (gwf2evt8u1.f :213, :434; probe E4): FloPy loads the zones
    with count 0 and writes 'INEVTZONES 0'."""
    f = function_tmpdir / "hand.evt"
    f.write_text(_EVT_NOKEY)
    evt = MfUsgEvt.load(str(f), _seg_model(function_tmpdir / "a", False, nper=1))
    np.testing.assert_array_equal(evt.iznevt[0].array, [[0, 1, 1]])
    evt.write_file()
    assert _flags(Path(evt.fn_path).read_text(), 1)[-2:] == ["INEVTZONES", "0"]
    assert MfUsgEvs._model_nzones(evt.parent) == 0


@requires_usgt
def test_evt_ets_no_keyword_engine(function_tmpdir):
    """E4 with the engine: 0 zones, EVTR 2e-4 is kept (0.04 all the run);
    FloPy's rewrite runs the same."""
    hand = _hand(
        function_tmpdir / "hand",
        "disu",
        {"EVT": _EVT_NOKEY, "EVS": "0.0 6.0 1.0\n6.0 1.0e6 1.0\n"},
    )
    a = _go(hand)
    assert _rates(a, 0, 10) == [0.04]
    work = _copy(hand, function_tmpdir / "work")
    MfUsgEvt.load(str(work / "t.evt"), _flow_model(work)).write_file()
    _same(a, _go(work))


_EVT_NOETS_KEY = (
    "# EVT\n 1 0\n 0 0 0 INEVTZONES 1\nCONSTANT 5.0\nCONSTANT 2.0e-4\nCONSTANT 1.0\n"
)


def test_evt_inevtzones_without_ets_ignored(function_tmpdir):
    """B5: INEVTZONES in a file without the ETS option is not read by the
    engine (gwf2evt8u1.f :427); FloPy loads the file and the rewrite has no
    keyword."""
    f = function_tmpdir / "hand.evt"
    f.write_text(_EVT_NOETS_KEY)
    evt = MfUsgEvt.load(str(f), _seg_model(function_tmpdir / "a", False, nper=1))
    assert evt.mxetzones == 0
    evt.write_file()
    assert "INEVTZONES" not in Path(evt.fn_path).read_text()


@requires_usgt
def test_evt_inevtzones_without_ets_engine(function_tmpdir):
    """The hand file with the ignored keyword runs as FloPy's rewrite
    (EVTR 2e-4 on nodes 2 and 3: 0.04)."""
    hand = _hand(function_tmpdir / "hand", "disu", {"EVT": _EVT_NOETS_KEY})
    a = _go(hand)
    assert _rates(a, 0, 10) == [0.04]
    work = _copy(hand, function_tmpdir / "work")
    MfUsgEvt.load(str(work / "t.evt"), _flow_model(work)).write_file()
    _same(a, _go(work))


def test_evt_inevtzones_not_integer_without_ets(function_tmpdir, monkeypatch):
    """D-7: USG-T reads INEVTZONES on the flags line with or without ETS
    and stops on a value that is not an integer (gwf2evt8u1.f :215-218,
    URWORD; probe m26): load raises ValueError and closes the file."""
    f = function_tmpdir / "hand.evt"
    f.write_text(_EVT_NOETS_KEY.replace("INEVTZONES 1", "INEVTZONES x"))
    opened = _track_open(monkeypatch)
    with pytest.raises(ValueError, match="INEVTZONES"):
        MfUsgEvt.load(str(f), _seg_model(function_tmpdir / "a", False, nper=1))
    assert opened and all(fh.closed for fh in opened)


# keywords as the engine finds them (probes K1-K4c, both engines): URWORD
# does not treat '#' as a comment and upper-cases words; the flags line is
# read into 200 characters and URWORD blanks the last one, so a word must
# end by column 199 (gwf2evt8u1.f :195, :215-225; utl7u1.f URWORD)
_KEYWORD_LINE = {
    # (item 2 and flags lines, zone count USG-T uses)
    "ets_in_comment": (" 1 0 # ETS 1\n 0 0 0 INEVTZONES 1\n", 1),
    "inevtzones_in_comment": (" 1 0 ETS 1\n 0 0 0 # INEVTZONES 1\n", 1),
    "lower_case": (" 1 0 ets 1\n 0 0 0 inevtzones 1\n", 1),
    "keyword_ends_col200": (
        " 1 0 ETS 1\n" + " 0 0 0".ljust(188) + "INEVTZONES 1\n",
        0,
    ),
}


def _keyword_evt(case):
    lines, _ = _KEYWORD_LINE[case]
    return "# EVT\n" + lines + "CONSTANT 5.0\nCONSTANT 2.0e-4\nCONSTANT 1.0\n" + _ZONES


@pytest.mark.parametrize("case", list(_KEYWORD_LINE))
def test_evt_keyword_found_as_engine_load(function_tmpdir, case):
    """O9A-2: the loader finds ETS and INEVTZONES as the engine does: inside
    a comment, in lower case, and not past column 199 of the flags line."""
    f = function_tmpdir / "hand.evt"
    f.write_text(_keyword_evt(case))
    evt = MfUsgEvt.load(str(f), _seg_model(function_tmpdir / "a", False, nper=1))
    assert evt.mxetzones == 1
    assert MfUsgEvs._model_nzones(evt.parent) == _KEYWORD_LINE[case][1]


@requires_usgt
@pytest.mark.parametrize("case", list(_KEYWORD_LINE))
def test_evt_keyword_found_as_engine_engine(function_tmpdir, case):
    """The hand file runs with the series (0.1 / 0.02) or, with 0 zones,
    with EVTR (0.04), and FloPy's rewrite runs the same."""
    hand = _hand(
        function_tmpdir / "hand",
        "disu",
        {
            "EVT": _keyword_evt(case),
            "EVS": "0.0 6.0 1.0 5.0e-4\n6.0 1.0e6 1.0 1.0e-4\n",
        },
    )
    a = _go(hand)
    if _KEYWORD_LINE[case][1]:
        assert (_rates(a, 0, 6), _rates(a, 6, 10)) == ([0.1], [0.02])
    else:
        assert _rates(a, 0, 10) == [0.04]
    work = _copy(hand, function_tmpdir / "work")
    MfUsgEvt.load(str(work / "t.evt"), _flow_model(work)).write_file()
    _same(a, _go(work))


# item 2 (NEVTOP line): USG-T looks for ETS word by word while the next
# search starts before column 200 (LLOC < 200, gwf2evt8u1.f :74-96): after a
# word that ends at column e the search goes on from e + 2, so a word that
# ends at column 198 or later hides an ETS after it (probe v9_item2)
_ITEM2_COL = {197: 1, 198: 0, 199: 0}


def _item2_evt(end):
    """EVT with a word that ends at column end of item 2 and 'ETS 1' after
    it; zones only when USG-T sees the option."""
    word = " 1 0".ljust(end - 3) + "ABC"
    assert len(word) == end
    seen = _ITEM2_COL[end]
    flags = " 0 0 0 INEVTZONES 1\n" if seen else " 0 0 0\n"
    return (
        f"# EVT\n{word} ETS 1\n{flags}CONSTANT 5.0\nCONSTANT 2.0e-4\nCONSTANT 1.0\n"
        + (_ZONES if seen else "")
    )


@pytest.mark.parametrize("end", list(_ITEM2_COL))
def test_evt_ets_item2_column_load(function_tmpdir, end):
    """D-9: load sees the ETS word of item 2 only where USG-T sees it."""
    f = function_tmpdir / "hand.evt"
    f.write_text(_item2_evt(end))
    evt = MfUsgEvt.load(str(f), _seg_model(function_tmpdir / "a", False, nper=1))
    assert evt.mxetzones == _ITEM2_COL[end]


@requires_usgt
@pytest.mark.parametrize("end", list(_ITEM2_COL))
def test_evt_ets_item2_column_engine(function_tmpdir, end):
    """D-9 with the engine: the hand file runs with the series (0.1 / 0.02)
    when USG-T sees ETS, else with EVTR (0.04), and FloPy's rewrite runs
    the same."""
    hand = _hand(
        function_tmpdir / "hand",
        "disu",
        {
            "EVT": _item2_evt(end),
            "EVS": "0.0 6.0 1.0 5.0e-4\n6.0 1.0e6 1.0 1.0e-4\n",
        },
    )
    a = _go(hand)
    if _ITEM2_COL[end]:
        assert (_rates(a, 0, 6), _rates(a, 6, 10)) == ([0.1], [0.02])
    else:
        assert _rates(a, 0, 10) == [0.04]
    work = _copy(hand, function_tmpdir / "work")
    MfUsgEvt.load(str(work / "t.evt"), _flow_model(work)).write_file()
    _same(a, _go(work))


@pytest.mark.parametrize("ets", [True, False])
def test_evt_written_comments_have_no_keywords(function_tmpdir, ets):
    """O9A-2: the comments FloPy writes in EVT hold no ETS or INEVTZONES
    word (the engine would read it), and the keywords FloPy writes end by
    column 199."""
    ml = _struct(function_tmpdir, nper=2)
    kw = {"mxetzones": 2, "iznevt": {0: _Z}} if ets else {}
    evt = MfUsgEvt(ml, nevtop=1, **kw)
    evt.write_file()
    lines = Path(evt.fn_path).read_text().splitlines()
    for ln in lines:
        words = ln.partition("#")[2].upper().replace(",", " ").split()
        assert "ETS" not in words and "INEVTZONES" not in words, ln
    found = [w for ln in lines for w in ln[:199].upper().split()]
    assert found.count("ETS") == (1 if ets else 0)
    assert found.count("INEVTZONES") == (2 if ets else 0)


@requires_usgt
@pytest.mark.parametrize("grid", ["disu", "dis"])
def test_evt_ets_hand_vs_flopy_engine(function_tmpdir, grid):
    """BND-W: EVT ETS + EVS in two periods (period 2 reuses). The hand files
    give the rates by hand; the files built by FloPy (MfUsgEvt + MfUsgEvs)
    and the hand files loaded and rewritten run the same."""
    hand = _hand(
        function_tmpdir / "hand", grid, {"EVT": _EVT1 + _EVT1_P2, "EVS": _EVS2}, nper=2
    )
    a = _go(hand, grid=grid)
    assert _evs2_rates(a) == _EVS2_RATES
    new_ws = _copy(hand, function_tmpdir / "flopy")
    ml = _flow_model(new_ws)
    _flopy_evt(ml).write_file()
    MfUsgEvs(ml, data=_EVS2_DATA).write_file()
    _same(a, _go(new_ws, grid=grid))
    re_ws = _copy(hand, function_tmpdir / "reload")
    ml = _flow_model(re_ws)
    MfUsgEvt.load(str(re_ws / "t.evt"), ml).write_file()
    _same(a, _go(re_ws, grid=grid))


# D-1 (O9A-7): period 2 reads EVTR again (an array, or the record of an EVTR
# parameter); with INEVTZONES -1 USG-T keeps that EVTR in place of the
# series (gwf2evt8u1.f :273-300, :428-433), with the zones written again it
# applies the current record (:434-457). Series of one record, 5e-4 on nodes
# 2 and 3 (area 100): 0.1; EVTR 9e-4 there: 0.18.
_O9A7 = {
    # (period 1, period 2 with INEVTZONES -1, period 2 with the zones)
    "arrays": (
        _EVT1.replace("2.0e-4", "9.0e-4"),
        " -1 0 -1 INEVTZONES -1\nCONSTANT 9.0e-4\n",
        " -1 0 -1 INEVTZONES 1\nCONSTANT 9.0e-4\n" + _ZONES,
    ),
    "parameter": (
        "# EVT\nPARAMETER 1\n 1 0 ETS 1\nEVTR1 EVT 9.0e-4 1\nNONE ALL\n"
        " 0 1 0 INEVTZONES 1\nCONSTANT 5.0\nEVTR1\nCONSTANT 1.0\n" + _ZONES,
        " -1 1 -1 INEVTZONES -1\nEVTR1\n",
        " -1 1 -1 INEVTZONES 1\nEVTR1\n" + _ZONES,
    ),
}
_O9A7_PARAMS = {"EVTR1": {"parval": 9.0e-4, "clusters": [("NONE", "ALL", [])]}}


def _o9a7_kw(form, kper):
    """EVTR read in stress periods 1..kper+1: arrays or parameter records."""
    if form == "arrays":
        return {"evtr": dict.fromkeys(range(kper + 1), 9.0e-4)}
    recs = {k: [("EVTR1", None)] for k in range(kper + 1)}
    return {"parameters": _O9A7_PARAMS, "evtr_parm": recs}


@pytest.mark.parametrize("form", list(_O9A7))
def test_evt_ets_evtr_period_writes_zones(function_tmpdir, form):
    """D-1: with ETS a stress period after the first that reads EVTR and
    has no iznevt writes 'INEVTZONES c' and the current zones; a period
    that does not read EVTR writes -1. The file loads back without a
    warning, with the zones in period 2."""
    ml = _struct(function_tmpdir, nper=3)
    evt = MfUsgEvt(ml, nevtop=1, mxetzones=2, iznevt={0: _Z}, **_o9a7_kw(form, 1))
    evt.write_file()
    text = Path(evt.fn_path).read_text()
    assert [_flags(text, n)[-2:] for n in (1, 2, 3)] == [
        ["INEVTZONES", "2"],
        ["INEVTZONES", "2"],
        ["INEVTZONES", "-1"],
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        re_evt = MfUsgEvt.load(evt.fn_path, _struct(function_tmpdir / "re", nper=3))
    np.testing.assert_array_equal(re_evt.iznevt[1].array, _Z)
    assert 2 not in re_evt.iznevt.transient_2ds


@pytest.mark.parametrize("form", list(_O9A7))
def test_evt_ets_evtr_period_load_warns(function_tmpdir, form):
    """D-1 (addendum A1): a hand file whose period 2 reads EVTR with
    INEVTZONES -1 loads with a UserWarning that names the period and says
    write_file rejects it; the value is kept and write_file raises
    ValueError before the file is opened. With the value left out of
    inznevt the rewrite writes the zones there."""
    first, reuse, _ = _O9A7[form]
    f = function_tmpdir / "hand.evt"
    f.write_text(first + reuse)
    ml = _seg_model(function_tmpdir / "a", False, nper=2)
    with pytest.warns(UserWarning, match=r"(?s)stress period 2.*write_file"):
        evt = MfUsgEvt.load(str(f), ml)
    assert evt.inznevt[1] == -1
    with pytest.raises(ValueError, match=r"(?s)stress period 2.*inznevt"):
        evt.write_file()
    assert not Path(evt.fn_path).exists()
    del evt.inznevt[1]
    evt.write_file()
    text = Path(evt.fn_path).read_text()
    assert _flags(text, 2)[-2:] == ["INEVTZONES", "1"]
    np.testing.assert_array_equal(
        MfUsgEvt.load(evt.fn_path, _seg_model(function_tmpdir / "b", False, nper=2))
        .iznevt[1]
        .array,
        [[0, 1, 1]],
    )


def test_evt_ets_evtr_period_reuse_rejected_at_write(function_tmpdir):
    """D-1 (addendum A1): INEVTZONES < 0 given for a period that reads EVTR
    is kept by the constructor, as B3; write_file raises ValueError before
    the file is opened, naming the period and what to do."""
    ml = _struct(function_tmpdir, nper=2)
    evt = MfUsgEvt(ml, nevtop=1, **_REJECT["evtr_period_reuse"])
    with pytest.raises(ValueError, match=r"(?s)stress period 2.*inznevt.*iznevt"):
        evt.write_file()
    assert not (function_tmpdir / "t.evt").exists()


# DISU NEVTOP 2: period 2 reads EVTR and an ievt of 2 nodes with INEVTZONES
# -1; the zones of period 1 have 3 positions
_O9A7_SHAPE = (
    "# EVT\n 2 0 ETS 1\n 3\n 0 0 0 3 INEVTZONES 1\nCONSTANT 5.0\n"
    "CONSTANT 2.0e-4\nCONSTANT 1.0\nINTERNAL 1 (FREE) -1\n 1 2 3\n" + _ZONES + ""
    " -1 0 -1 2 INEVTZONES -1\nCONSTANT 9.0e-4\nINTERNAL 1 (FREE) -1\n 2 3\n"
)


def test_evt_ets_evtr_period_zone_shape(function_tmpdir):
    """D-1 (addenda A1, A2): on DISU with NEVTOP 2 a period that reads EVTR
    with an ievt of another size cannot take the current zones: the hand
    file loads with the warning of D-1, and with the -1 left out write_file
    raises ValueError, which asks for iznevt of that period."""
    f = function_tmpdir / "hand.evt"
    f.write_text(_O9A7_SHAPE)
    ml = _seg_model(function_tmpdir / "a", structured=False, nper=2)
    with pytest.warns(UserWarning, match="stress period 2"):
        evt = MfUsgEvt.load(str(f), ml)
    del evt.inznevt[1]
    with pytest.raises(ValueError, match="give iznevt for stress period 2"):
        evt.write_file()
    assert not Path(evt.fn_path).exists()


# A2: DISU NEVTOP 2, ievt of 2 nodes and zones of 2 positions in period 1;
# period 2 reads an ievt of 3 nodes, no EVTR, INEVTZONES -1: USG-T looks up
# the zone of node 3 at a position of IZNEVT never read (gwf2evt8u1.f :105,
# :438, glo2basu1.f :3392-3396)
_A2_GROWS = (
    "# EVT\n 2 0 ETS 1\n 3\n 0 0 0 2 INEVTZONES 1\nCONSTANT 5.0\n"
    "CONSTANT 2.0e-4\nCONSTANT 1.0\nINTERNAL 1 (FREE) -1\n 1 2\n"
    "INTERNAL 1 (FREE) -1\n 1 1\n"
    " -1 -1 -1 3 INEVTZONES -1\nINTERNAL 1 (FREE) -1\n 1 2 3\n"
)


def test_evt_ets_ievt_grows_without_zones(function_tmpdir):
    """A2 (Gate 5, N-2): a period whose ievt has more nodes than the
    current zones, without iznevt: the hand file loads, write_file raises
    ValueError before the file is opened, and says that FloPy cannot write
    an ievt that grows (Transient2d keeps the first shape) instead of
    asking for iznevt."""
    f = function_tmpdir / "hand.evt"
    f.write_text(_A2_GROWS)
    ml = _seg_model(function_tmpdir / "a", structured=False, nper=2)
    evt = MfUsgEvt.load(str(f), ml)
    with pytest.raises(ValueError, match=r"(?s)stress period 2.*FloPy cannot write"):
        evt.write_file()
    assert not Path(evt.fn_path).exists()


# Gate 5, N-1: DISU NEVTOP 2, NIEVT 3, zones by node 1 2 0 (node 1 is CHD).
# Period 2 rereads IEVT in another order (2 3 1 -> 1 3 2), no EVTR: with
# INEVTZONES -1 USG-T keeps each series rate at its old position
# (gwf2evt8u1.f :452-457 run only when zones are read). One long record,
# 1e-4 and 2e-4 for zones 1 and 2 (area 100), EVTR 3e-4 for zone 0:
# period 1 node 2 0.02 + node 3 0.03; period 2 with -1 node 3 0.03 + node 2
# with the zone 1 rate of position 3 (0.01), with the zones 0.05.
_N1_P1 = (
    "# EVT\n 2 0 ETS 2\n 3\n 0 0 0 3 INEVTZONES 2\nCONSTANT 5.0\n"
    "CONSTANT 3.0e-4\nCONSTANT 1.0\nINTERNAL 1 (FREE) -1\n 2 3 1\n"
    "INTERNAL 1 (FREE) -1\n 1 2 0\n"
)
_N1_REUSE = " -1 -1 -1 3 INEVTZONES -1\nINTERNAL 1 (FREE) -1\n 1 3 2\n"
_N1_ZONES = (
    " -1 -1 -1 3 INEVTZONES 2\nINTERNAL 1 (FREE) -1\n 1 3 2\n"
    "INTERNAL 1 (FREE) -1\n 1 2 0\n"
)
_N1_EVS = "0.0 1.0e6 1.0 1.0e-4 2.0e-4\n"
_N1_IEVT = {"reordered": [[0, 2, 1]], "same": [[1, 2, 0]]}


def _n1_evt(ml, p2):
    return MfUsgEvt(
        ml,
        nevtop=2,
        surf={0: 5.0},
        evtr={0: 3.0e-4},
        exdp={0: 1.0},
        ievt={0: np.array([[1, 2, 0]]), 1: np.array(_N1_IEVT[p2])},
        mxetzones=2,
        iznevt={0: np.array([[1, 2, 0]])},
    )


@pytest.mark.parametrize("p2", list(_N1_IEVT))
def test_evt_ets_ievt_reread_writes_zones(function_tmpdir, p2):
    """N-1: on DISU with NEVTOP 2 a period after the first that reads an
    ievt of the same size with other nodes, without EVTR and iznevt,
    writes 'INEVTZONES c' and the current zones; an ievt equal to the
    current one writes -1."""
    ml = _seg_model(function_tmpdir, structured=False, nper=2)
    evt = _n1_evt(ml, p2)
    evt.write_file()
    text = Path(evt.fn_path).read_text()
    want = ["INEVTZONES", "2"] if p2 == "reordered" else ["INEVTZONES", "-1"]
    assert _flags(text, 2)[-2:] == want
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        re_evt = MfUsgEvt.load(
            evt.fn_path, _seg_model(function_tmpdir / "re", False, nper=2)
        )
    if p2 == "reordered":
        np.testing.assert_array_equal(re_evt.iznevt[1].array, [[1, 2, 0]])


def test_evt_ets_ievt_reread_load_warns(function_tmpdir):
    """N-1: the hand file with INEVTZONES -1 in that period loads with a
    UserWarning that names the period, keeps the value, and write_file
    raises ValueError before the file is opened; with the value left out
    the zones are written there."""
    f = function_tmpdir / "hand.evt"
    f.write_text(_N1_P1 + _N1_REUSE)
    ml = _seg_model(function_tmpdir / "a", False, nper=2)
    with pytest.warns(UserWarning, match=r"(?s)stress period 2.*IEVT.*write_file"):
        evt = MfUsgEvt.load(str(f), ml)
    assert evt.inznevt[1] == -1
    with pytest.raises(ValueError, match=r"(?s)stress period 2.*inznevt"):
        evt.write_file()
    assert not Path(evt.fn_path).exists()
    del evt.inznevt[1]
    evt.write_file()
    assert _flags(Path(evt.fn_path).read_text(), 2)[-2:] == ["INEVTZONES", "2"]


@requires_usgt
def test_evt_ets_ievt_reread_engine(function_tmpdir):
    """N-1 with the engine: the hand file with INEVTZONES -1 gives 0.04 in
    period 2, the twin with the zones written again 0.05; the file built
    by FloPy and the hand file loaded and rewritten (without the -1) run
    as the twin."""
    pkgs = {"EVS": _N1_EVS}
    a = _go(
        _hand(
            function_tmpdir / "reuse",
            "disu",
            {**pkgs, "EVT": _N1_P1 + _N1_REUSE},
            nper=2,
        )
    )
    assert (_rates(a, 0, 5), _rates(a, 5, 10)) == ([0.05], [0.04])
    twin = _hand(
        function_tmpdir / "twin", "disu", {**pkgs, "EVT": _N1_P1 + _N1_ZONES}, nper=2
    )
    b = _go(twin)
    assert (_rates(b, 0, 5), _rates(b, 5, 10)) == ([0.05], [0.05])
    work = _copy(function_tmpdir / "reuse", function_tmpdir / "reload")
    with pytest.warns(UserWarning, match="stress period 2"):
        evt = MfUsgEvt.load(str(work / "t.evt"), _flow_model(work))
    del evt.inznevt[1]
    evt.write_file()
    _same(b, _go(work))
    new = _copy(twin, function_tmpdir / "flopy")
    _n1_evt(_flow_model(new), "reordered").write_file()
    _same(b, _go(new))


_N1_SAME = " -1 -1 -1 3 INEVTZONES -1\nINTERNAL 1 (FREE) -1\n 2 3 1\n"


def test_evt_ets_ievt_same_reuse_given(function_tmpdir):
    """N-1 (addendum 1): an ievt equal to the current one with INEVTZONES
    -1 given is accepted and written as -1, without the zones."""
    ml = _seg_model(function_tmpdir, structured=False, nper=2)
    evt = _n1_evt(ml, "same")
    evt.inznevt = {1: -1}
    evt.write_file()
    assert _flags(Path(evt.fn_path).read_text(), 2)[-2:] == ["INEVTZONES", "-1"]


@requires_usgt
def test_evt_ets_ievt_same_reuse_hand_engine(function_tmpdir):
    """N-1 (addendum 1): the hand file that rereads the same IEVT with
    INEVTZONES -1 (as B3 asks) loads without a warning, keeps -1, is
    written again with -1 and runs as the hand file."""
    hand = _hand(
        function_tmpdir / "hand",
        "disu",
        {"EVS": _N1_EVS, "EVT": _N1_P1 + _N1_SAME},
        nper=2,
    )
    a = _go(hand)
    work = _copy(hand, function_tmpdir / "work")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        evt = MfUsgEvt.load(str(work / "t.evt"), _flow_model(work))
        evt.write_file()
    assert evt.inznevt[1] == -1
    assert _flags((work / "t.evt").read_text(), 2)[-2:] == ["INEVTZONES", "-1"]
    _same(a, _go(work))


def test_evt_ets_iznevt_load_error_closes_file(function_tmpdir, monkeypatch):
    """N-3: when the iznevt array of the file cannot be read, load raises
    and the file is closed."""
    f = function_tmpdir / "hand.evt"
    f.write_text(
        "# EVT\n 1 0 ETS 1\n 0 0 0 INEVTZONES 1\n"
        "CONSTANT 5.0\nCONSTANT 2.0e-4\nCONSTANT 1.0\nINTERNAL 1 (FREE) -1\n 0 x 1\n"
    )
    opened = _track_open(monkeypatch)
    with pytest.raises(ValueError, match="'x'"):
        MfUsgEvt.load(str(f), _seg_model(function_tmpdir / "a", False, nper=1))
    assert opened and all(fh.closed for fh in opened)


@requires_usgt
@pytest.mark.parametrize("form", list(_O9A7))
def test_evt_ets_evtr_period_engine(function_tmpdir, form):
    """D-1 with the engine: the hand file with INEVTZONES -1 in period 2
    gives the EVTR rate there (0.18), the twin with the zones written again
    gives the series (0.1); the file built by FloPy runs as the twin, and
    so does the hand file loaded and rewritten once the -1 is left out of
    inznevt (write_file rejects it while it is there, addendum A1)."""
    first, reuse, zones = _O9A7[form]
    evs = "0.0 1.0e6 1.0 5.0e-4\n"
    a = _go(
        _hand(
            function_tmpdir / "reuse",
            "disu",
            {"EVT": first + reuse, "EVS": evs},
            nper=2,
        )
    )
    assert (_rates(a, 0, 5), _rates(a, 5, 10)) == ([0.1], [0.18])
    twin = _hand(
        function_tmpdir / "twin", "disu", {"EVT": first + zones, "EVS": evs}, nper=2
    )
    b = _go(twin)
    assert (_rates(b, 0, 5), _rates(b, 5, 10)) == ([0.1], [0.1])
    work = _copy(function_tmpdir / "reuse", function_tmpdir / "reload")
    with pytest.warns(UserWarning, match="stress period 2"):
        evt = MfUsgEvt.load(str(work / "t.evt"), _flow_model(work))
    with pytest.raises(ValueError, match="stress period 2"):
        evt.write_file()
    del evt.inznevt[1]
    evt.write_file()
    _same(b, _go(work))
    new = _copy(twin, function_tmpdir / "flopy")
    MfUsgEvt(
        _flow_model(new),
        nevtop=1,
        surf={0: 5.0},
        exdp={0: 1.0},
        mxetzones=1,
        iznevt={0: np.array([[0, 1, 1]])},
        **_o9a7_kw(form, 1),
    ).write_file()
    _same(b, _go(new))


# D-2 (O9A-8): the ETS word without a number, or with 0, sets the option in
# USG-T (gwf2evt8u1.f :78-94); the number of zones is INEVTZONES (:434)
_ETS_WORD = {"ETS": " 1 0 ETS\n", "ETS 0": " 1 0 ETS 0\n"}


def _ets_word_evt(word, nper, flags=" 0 0 0 INEVTZONES 1\n"):
    text = (
        "# EVT\n"
        + _ETS_WORD[word]
        + flags
        + "CONSTANT 5.0\nCONSTANT 2.0e-4\nCONSTANT 1.0\n"
        + _ZONES
    )
    return text + _EVT1_P2 * (nper - 1)


@pytest.mark.parametrize("nper", [1, 2])
@pytest.mark.parametrize("word", list(_ETS_WORD))
def test_evt_ets_word_without_count_load(function_tmpdir, word, nper):
    """D-2: load takes the option from the word and mxetzones from
    INEVTZONES of stress period 1; the rewrite writes 'ETS 1'."""
    f = function_tmpdir / "hand.evt"
    f.write_text(_ets_word_evt(word, nper))
    evt = MfUsgEvt.load(str(f), _seg_model(function_tmpdir / "a", False, nper=nper))
    assert evt.mxetzones == 1
    np.testing.assert_array_equal(evt.iznevt[0].array, [[0, 1, 1]])
    evt.write_file()
    text = Path(evt.fn_path).read_text()
    head = next(ln for ln in text.splitlines() if not ln.startswith("#"))
    assert head.split()[2:4] == ["ETS", "1"]
    assert _flags(text, 1)[-2:] == ["INEVTZONES", "1"]


def test_evt_ets_word_without_count_takes_count(function_tmpdir):
    """D-2: 'ETS 0' with INEVTZONES 2 in stress period 1 loads with
    mxetzones 2 and is written again with 'ETS 2'."""
    f = function_tmpdir / "hand.evt"
    f.write_text(_ets_word_evt("ETS 0", 1, " 0 0 0 INEVTZONES 2\n"))
    evt = MfUsgEvt.load(str(f), _seg_model(function_tmpdir / "a", False, nper=1))
    assert evt.mxetzones == 2
    evt.write_file()
    text = Path(evt.fn_path).read_text()
    head = next(ln for ln in text.splitlines() if not ln.startswith("#"))
    assert head.split()[2:4] == ["ETS", "2"]


_NO_COUNT = {"missing": " 0 0 0\n", "zero": " 0 0 0 INEVTZONES 0\n"}


@pytest.mark.parametrize("flags", list(_NO_COUNT))
def test_evt_ets_word_without_count_defaults_one(function_tmpdir, monkeypatch, flags):
    """D-2 (addendum A3): the word alone and no INEVTZONES > 0 in stress
    period 1: USG-T runs (it only prints the number), so load sets
    mxetzones to 1 and keeps INEVTZONES 0; the file is closed and the
    rewrite writes 'ETS 1'."""
    f = function_tmpdir / "hand.evt"
    f.write_text(_ets_word_evt("ETS", 1, _NO_COUNT[flags]))
    opened = _track_open(monkeypatch)
    evt = MfUsgEvt.load(str(f), _seg_model(function_tmpdir / "a", False, nper=1))
    assert opened and all(fh.closed for fh in opened)
    assert evt.mxetzones == 1
    evt.write_file()
    text = Path(evt.fn_path).read_text()
    head = next(ln for ln in text.splitlines() if not ln.startswith("#"))
    assert head.split()[2:4] == ["ETS", "1"]
    assert _flags(text, 1)[-2:] == ["INEVTZONES", "0"]


@requires_usgt
@pytest.mark.parametrize("flags", list(_NO_COUNT))
def test_evt_ets_word_without_count_defaults_one_engine(function_tmpdir, flags):
    """D-2 (addendum A3) with the engine: the hand file runs and as FloPy's
    rewrite of it."""
    evt = _ets_word_evt("ETS", 2, _NO_COUNT[flags])
    hand = _hand(function_tmpdir / "hand", "disu", {"EVT": evt, "EVS": _EVS2}, nper=2)
    a = _go(hand)
    work = _copy(hand, function_tmpdir / "work")
    MfUsgEvt.load(str(work / "t.evt"), _flow_model(work)).write_file()
    _same(a, _go(work))


@requires_usgt
@pytest.mark.parametrize("word", list(_ETS_WORD))
def test_evt_ets_word_without_count_engine(function_tmpdir, word):
    """D-2 with the engine: the hand file runs with the series (rates by
    hand) and as FloPy's rewrite of it."""
    hand = _hand(
        function_tmpdir / "hand",
        "disu",
        {"EVT": _ets_word_evt(word, 2), "EVS": _EVS2},
        nper=2,
    )
    a = _go(hand)
    assert _evs2_rates(a) == _EVS2_RATES
    work = _copy(hand, function_tmpdir / "work")
    MfUsgEvt.load(str(work / "t.evt"), _flow_model(work)).write_file()
    _same(a, _go(work))


# 4-node DISU with two separate pairs (1-2, 3-4), CHD at nodes 1 and 3
_DISU4 = (
    "# DISU\n4 1 8 0 1 4 2 0\n  0\nCONSTANT 4\nCONSTANT 30.0\nCONSTANT 0.0\n"
    "CONSTANT 100.0\nINTERNAL 1 (FREE) -1\n 2 2 2 2\n"
    "INTERNAL 1 (FREE) -1\n 1 2 2 1 3 4 4 3\nCONSTANT 5.0\nCONSTANT 10.0\n"
    " 10.0 1 1.0 TR\n"
)


@requires_usgt
def test_evt_ets_series_sensitivity_engine(function_tmpdir):
    """Two zones (0 1 0 2) on two separate pairs of nodes: another value of
    zone 1 in the EVS file changes the head of node 2 and not of node 4."""
    hand = _hand(
        function_tmpdir / "hand",
        "disu",
        {
            "EVT": "# EVT\n 1 0 ETS 2\n 0 0 0 INEVTZONES 2\nCONSTANT 5.0\n"
            "CONSTANT 2.0e-4\nCONSTANT 1.0\nINTERNAL 1 (FREE) -1\n 0 1 0 2\n",
            "EVS": "0.0 1.0e6 1.0 5.0e-4 5.0e-4\n",
        },
    )
    (hand / "t.disu").write_text(_DISU4)
    (hand / "t.chd").write_text("# CHD\n 2\n 2 0\n 1 10.0 10.0\n 3 10.0 10.0\n")
    a = _go(hand)
    ml = _flow_model(hand)
    evt = MfUsgEvt(
        ml,
        nevtop=1,
        surf=5.0,
        evtr=2.0e-4,
        exdp=1.0,
        mxetzones=2,
        iznevt={0: np.array([[0, 1, 0, 2]])},
    )
    evs = MfUsgEvs(ml, data=[[0.0, 1.0e6, 1.0, 5.0e-4, 5.0e-4]])
    evt.write_file()
    evs.write_file()
    _same(a, _go(hand))
    evs.data[0, 3] = 1.0e-3
    evs.write_file()
    b = _go(hand)
    assert b["heads"][-1][1] != a["heads"][-1][1]
    assert b["heads"][-1][3] == a["heads"][-1][3]


@requires_usgt
def test_evt_ets_nevtop3_engine(function_tmpdir):
    """NEVTOP 3 with ETS (probe E6): FloPy's file runs as the hand file and
    gives the rates by hand."""
    text = (_EVT1 + _EVT1_P2).replace(" 1 0 ETS 1", " 3 0 ETS 1")
    hand = _hand(function_tmpdir / "hand", "disu", {"EVT": text, "EVS": _EVS2}, nper=2)
    a = _go(hand)
    assert _evs2_rates(a) == _EVS2_RATES
    work = _copy(hand, function_tmpdir / "flopy")
    _flopy_evt(_flow_model(work), nevtop=3).write_file()
    _same(a, _go(work))


# NEVTOP 2 with ETS: period 2 reads IEVT again with its full count (B3)
_EVT2 = {
    "dis": "# EVT\n 2 0 ETS 1\n 0 0 0 3 INEVTZONES 1\nCONSTANT 5.0\nCONSTANT 2.0e-4\n"
    "CONSTANT 1.0\nCONSTANT 1\n" + _ZONES + " -1 -1 -1 3 INEVTZONES -1\nCONSTANT 1\n",
    "disu": "# EVT\n 2 0 ETS 1\n 3\n 0 0 0 3 INEVTZONES 1\nCONSTANT 5.0\n"
    "CONSTANT 2.0e-4\nCONSTANT 1.0\nINTERNAL 1 (FREE) -1\n 1 2 3\n" + _ZONES + ""
    " -1 -1 -1 3 INEVTZONES -1\nINTERNAL 1 (FREE) -1\n 1 2 3\n",
}


@requires_usgt
@pytest.mark.parametrize("grid", ["dis", "disu"])
def test_evt_ets_nevtop2_engine(function_tmpdir, grid):
    """NEVTOP 2 with ETS (DIS layer 1, DISU nodes 1-3): ievt given for
    period 1 only; FloPy writes period 2 with IEVT and its full count, so
    ATS updates every EVT cell (glo2basu1.f :3392), and runs as the hand
    file with the rates by hand."""
    hand = _hand(
        function_tmpdir / "hand", grid, {"EVT": _EVT2[grid], "EVS": _EVS2}, nper=2
    )
    a = _go(hand, grid=grid)
    assert _evs2_rates(a) == _EVS2_RATES
    work = _copy(hand, function_tmpdir / "flopy")
    ml = _flow_model(work)
    # 0-based in FloPy: layer 1, nodes 1-3
    ievt = {0: 0} if grid == "dis" else {0: np.array([[0, 1, 2]])}
    evt = _flopy_evt(ml, nevtop=2, ievt=ievt)
    evt.write_file()
    assert _flags(Path(evt.fn_path).read_text(), 2)[3] == "3"
    _same(a, _go(work, grid=grid))


# B3 (option B, reject): with ETS and NEVTOP 2, ATS applies the next series
# records to IEVT positions 1..INIEVT only (glo2basu1.f :3392), so a short
# or negative INIEVT leaves the other EVT cells on the first record (probes
# X3, DIS 1 x 3 with CHD at column 3: INIEVT 1 gives 0.06 / 0.05 / 0.08
# where INIEVT 3 gives 0.02 / 0 / 0.06)
_X3_EVT = (
    "# EVT\n 2 0 ETS 1\n 0 0 0 {n} INEVTZONES 1\nCONSTANT 5.0\nCONSTANT 2.0e-4\n"
    "CONSTANT 1.0\nCONSTANT 1\nINTERNAL 1 (FREE) -1\n 1 1 1\n"
)
_X3_EVS = "0.0 2.0 1.0 5.0e-4\n2.0 4.0 1.0 1.0e-4\n5.0 1.0e6 1.0 3.0e-4\n"
_X3_CHD = "# CHD\n 1\n 1 0\n 1 1 3 10.0 10.0\n"
# (grid, nper, inievt, stress period named, value to set named)
_SHORT = {
    "dis_short": ("dis", 1, {0: 1}, 1, "3"),
    "dis_zero": ("dis", 1, {0: 0}, 1, "3"),
    "dis_reuse": ("dis", 2, {1: -1}, 2, "None"),
    "disu_reuse": ("disu", 2, {1: -1}, 2, "None"),
}


def _short_evt(ml, grid, **kw):
    ievt = {0: 0} if grid == "dis" else {0: np.array([[0, 1, 2]])}
    return MfUsgEvt(ml, nevtop=2, ievt=ievt, **kw)


@pytest.mark.parametrize("case", list(_SHORT))
def test_evt_ets_short_inievt_rejected(function_tmpdir, case):
    """B3: with ETS and NEVTOP 2 an INIEVT below NROW*NCOL, or < 0, raises
    ValueError before the file is opened, naming the stress period and the
    value to give inievt; without ETS the same inievt is written."""
    grid, nper, inievt, kper, value = _SHORT[case]
    ml = _seg_model(function_tmpdir, structured=grid == "dis", nper=nper)
    zones = {"mxetzones": 1, "iznevt": {0: np.array([[1, 1, 1]])}}
    evt = _short_evt(ml, grid, inievt=inievt, **zones)
    with pytest.raises(ValueError, match=f"stress period {kper}") as err:
        evt.write_file()
    assert "inievt" in str(err.value) and value in str(err.value)
    assert not (function_tmpdir / "t.evt").exists()
    ml.remove_package("EVT")
    _short_evt(ml, grid, inievt=inievt).write_file()
    assert (function_tmpdir / "t.evt").exists()


def test_evt_ets_short_inievt_message_without_ievt(function_tmpdir):
    """D-4: in a period without ievt data the B3 message names only None
    (a count >= 0 there needs ievt data)."""
    ml = _seg_model(function_tmpdir, structured=True, nper=2)
    evt = _short_evt(
        ml, "dis", inievt={1: 0}, mxetzones=1, iznevt={0: np.array([[1, 1, 1]])}
    )
    with pytest.raises(ValueError, match="stress period 2") as err:
        evt.write_file()
    assert "to None" in str(err.value) and "3 or None" not in str(err.value)


_SHORT_HAND = {
    "dis_inievt1": ("dis", _X3_EVT.format(n=1), 1),
    "dis_inievt0": ("dis", _X3_EVT.format(n=0), 1),
    "dis_sp1_reuse": (
        "dis",
        "# EVT\n 2 0 ETS 1\n 0 0 0 -1 INEVTZONES 1\nCONSTANT 5.0\n"
        "CONSTANT 2.0e-4\nCONSTANT 1.0\nINTERNAL 1 (FREE) -1\n 1 1 1\n",
        1,
    ),
    "disu_reuse": (
        "disu",
        _EVT2["disu"].split(" -1 -1 -1 3")[0] + " -1 -1 -1 -1 INEVTZONES -1\n",
        2,
    ),
}


@pytest.mark.parametrize("case", list(_SHORT_HAND))
def test_evt_ets_short_inievt_load_warns(function_tmpdir, case):
    """B3: a hand file with ETS, NEVTOP 2 and a short or negative INIEVT
    loads with a UserWarning that names the stress period; writing it
    raises ValueError."""
    grid, text, kper = _SHORT_HAND[case]
    f = function_tmpdir / "hand.evt"
    f.write_text(text)
    ws = function_tmpdir / "a"
    ml = _seg_model(ws, structured=grid == "dis", nper=kper)
    with pytest.warns(UserWarning, match=rf"(?s)stress period {kper}.*first"):
        evt = MfUsgEvt.load(str(f), ml)
    with pytest.raises(ValueError, match="inievt"):
        evt.write_file()
    assert not (ws / "t.evt").exists()


@requires_usgt
def test_evt_ets_short_inievt_hand_engine(function_tmpdir):
    """R-005 for B3: the hand file with INIEVT 1 runs and leaves cell 2 on
    the first record (0.06 / 0.05 / 0.08), the one with INIEVT 3 gives the
    rates by hand (0.02 / 0 / 0.06); FloPy loads the first with a warning,
    refuses to write it, and with inievt None writes a file that runs as
    the INIEVT 3 hand file."""
    runs = {}
    for n in (1, 3):
        ws = _hand(
            function_tmpdir / f"inievt{n}",
            "dis",
            {"EVT": _X3_EVT.format(n=n), "EVS": _X3_EVS},
        )
        (ws / "t.chd").write_text(_X3_CHD)
        runs[n] = _go(ws, grid="dis")
    pick = [(0, 2), (2, 4), (4, 5), (5, 10)]
    assert [_rates(runs[1], *p) for p in pick] == [[0.1], [0.06], [0.05], [0.08]]
    assert [_rates(runs[3], *p) for p in pick] == [[0.1], [0.02], [0.0], [0.06]]
    work = function_tmpdir / "inievt1"
    with pytest.warns(UserWarning, match="INIEVT"):
        evt = MfUsgEvt.load(str(work / "t.evt"), _flow_model(work))
    with pytest.raises(ValueError, match="inievt"):
        evt.write_file()
    evt.inievt = None
    evt.write_file()
    _same(runs[3], _go(work, grid="dis"))


_ETF_HAND = (
    "# EVT\n 1 0 1 ETS 1\n 1.0\n 0 0 0 INEVTZONES 1\nCONSTANT 9.0\n"
    "CONSTANT 2.0e-4\nCONSTANT 5.0\n" + "INTERNAL 1 (FREE) -1\n 0 1 1 1 1\n"
)


def _etf_model(ws, etfactor, hand=None):
    """5-node DISU line with BCT (one component, IDISP 0), EVT ETS on nodes
    2-5 with IETFACTOR 1, EVS, OC with ATS; hand replaces the EVT file
    (FloPy's EVT is then built without ETS and only gives the name-file
    entry)."""
    ml = MfUsg(modelname="t", model_ws=str(ws), structured=False, exe_name=USGT_EXE)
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
        nstp=1,
        steady=False,
        itmuni=4,
    )
    MfUsgBas(ml, ibound=1, strt=9.5)
    MfUsgLpf(ml, laytyp=0, hk=1.0, ss=1.0e-3)
    MfUsgSms(ml, linmeth=1)
    MfUsgBct(ml, itrnsp=1, mcomp=1, idisp=0, prsity=0.2, conc=10.0)
    ets = {} if hand else {"mxetzones": 1, "iznevt": {0: np.array([[0, 1, 1, 1, 1]])}}
    MfUsgEvt(
        ml,
        nevtop=1,
        surf=9.0,
        evtr=2.0e-4,
        exdp=5.0,
        ietfactor=1,
        etfactor=etfactor,
        **ets,
    )
    MfUsgEvs(ml, data=[[0.0, 6.0, 1.0, 5.0e-4], [6.0, 1.0e6, 1.0, 1.0e-4]])
    MfUsgOc(
        ml,
        atsa=1,
        npsteps=1,
        stress_period_data={(0, 0): ["save head", "save concentration"]},
    )
    ml.write_input()
    if hand is not None:
        Path(ml.get_package("EVT").fn_path).write_text(hand)
    ok, buff = ml.run_model(silent=True, report=True)
    assert ok and any("normal termination" in str(b).lower() for b in buff)
    return _b2x_con(Path(ws) / "t.con"), (Path(ws) / "t.hds").read_bytes()


@requires_usgt
def test_evt_ets_etfactor_engine(function_tmpdir):
    """ETS with IETFACTOR 1 and BCT: the EVT file of FloPy runs as the hand
    file (heads and concentrations); ETFACTOR 0 gives other concentrations
    (EVTF from the series feeds ETFACTOR, gwt2bndsu1.f :3177-3192)."""
    hand_run = _etf_model(function_tmpdir / "hand", 1.0, hand=_ETF_HAND)
    flopy_run = _etf_model(function_tmpdir / "flopy", 1.0)
    assert flopy_run[1] == hand_run[1]
    for x, y in zip(flopy_run[0], hand_run[0]):
        np.testing.assert_array_equal(x, y)
    zero = _etf_model(function_tmpdir / "zero", 0.0)
    assert not np.array_equal(zero[0][-1], flopy_run[0][-1])


# ------------------------------------------------------------ validation

_Z = np.array([[1, 1], [0, 1]])
_REJECT = {
    "sp1_no_zones": {"mxetzones": 2},
    "sp1_reuse": {"mxetzones": 2, "iznevt": {0: _Z}, "inznevt": {0: -1}},
    "count_changes": {
        "mxetzones": 2,
        "iznevt": {0: _Z, 1: _Z},
        "inznevt": {0: 2, 1: 3},
    },
    "zones_without_option": {"mxetzones": 0, "iznevt": {0: _Z}},
    "shape": {"mxetzones": 2, "iznevt": {0: np.array([[1, 1, 1]])}},
    "negative_zone": {"mxetzones": 2, "iznevt": {0: np.array([[1, -1], [0, 1]])}},
    "keyword_without_zones": {"mxetzones": 2, "iznevt": {0: _Z}, "inznevt": {1: 2}},
    # D-1: a period that reads EVTR cannot reuse the zones (INEVTZONES < 0)
    "evtr_period_reuse": {
        "mxetzones": 2,
        "iznevt": {0: _Z},
        "evtr": {0: 2.0e-4, 1: 9.0e-4},
        "inznevt": {1: -1},
    },
}


@pytest.mark.parametrize("case", list(_REJECT))
def test_evt_ets_rejected(function_tmpdir, case):
    """B1: ValueError before the file is opened (probe E3 for a period 1
    without zones: the engine runs with no ET and no message)."""
    ml = _struct(function_tmpdir, nper=2)
    with pytest.raises(ValueError):
        MfUsgEvt(ml, nevtop=1, **_REJECT[case]).write_file()
    assert not (function_tmpdir / "t.evt").exists()


_GUARD = {
    # DIS 2 layers, IEVT layer 2 (probe E5b: no ET in that cell)
    "dis_layer2": lambda ws: (
        _struct(ws, nper=1, nlay=2),
        {"ievt": 1, "iznevt": {0: np.ones((2, 2), int)}},  # 0-based layer 2
    ),
    # DISU, IEVT nodes {3, 2}: node 3 above NIEVT = 2 (probe E7)
    "disu_node_above": lambda ws: (
        _seg_model(ws, structured=False, nper=1),
        # 0-based nodes 3 and 2
        {"ievt": {0: np.array([[2, 1]])}, "iznevt": {0: np.array([[1, 1]])}},
    ),
}


@pytest.mark.parametrize("case", list(_GUARD))
def test_evt_ets_guard(function_tmpdir, case):
    """B2: NEVTOP 2 with ETS where the engine never applies the series to
    an IEVT cell raises NotImplementedError before the file is opened."""
    ml, kw = _GUARD[case](function_tmpdir)
    with pytest.raises(NotImplementedError, match=r"(?s)IEVT.*outside"):
        MfUsgEvt(ml, nevtop=2, mxetzones=1, **kw).write_file()
    assert not (function_tmpdir / "t.evt").exists()


_GUARD_HAND = {
    # DIS 2 x 1 x 3 (probe E5b): IEVT layer 2, zones 1 1 1, EVTR 0
    "dis_layer2": "# EVT\n 2 0 ETS 1\n 0 0 0 3 INEVTZONES 1\nCONSTANT 5.0\n"
    "CONSTANT 0.0\nCONSTANT 1.0\nCONSTANT 2\nINTERNAL 1 (FREE) -1\n 1 1 1\n",
    # DISU 3 nodes (probe E7): IEVT nodes 3 2, zones 1 1, EVTR 0
    "disu_node_above": "# EVT\n 2 0 ETS 1\n 2\n 0 0 0 2 INEVTZONES 1\n"
    "CONSTANT 5.0\nCONSTANT 0.0\nCONSTANT 1.0\nINTERNAL 1 (FREE) -1\n 3 2\n"
    "INTERNAL 1 (FREE) -1\n 1 1\n",
}
_DIS2 = (
    "# DIS\n 2 1 3 1 4 2\n 0 0\nCONSTANT 10.0\nCONSTANT 10.0\nCONSTANT 30.0\n"
    "CONSTANT 15.0\nCONSTANT 0.0\n 10.0 1 1.0 TR\n"
)
_LPF2 = (
    "# LPF\n 0 -1E+30 0 0\n 0 0\n 0 0\n 1.0 1.0\n 0 0\n 0 0\n"
    "CONSTANT 1.0\nCONSTANT 1.0\nCONSTANT 1.0E-3\n"
    "CONSTANT 1.0\nCONSTANT 1.0\nCONSTANT 1.0E-3\n"
)


@pytest.mark.parametrize("case", list(_GUARD_HAND))
def test_evt_ets_guard_hand_engine(function_tmpdir, case):
    """R-005: FloPy loads the hand file of each guard and refuses to write
    it. The engine is not run here (addendum A4): it reads the zone outside
    the IZNEVT array (gwf2evt8u1.f :453-455), so neither the rates nor the
    termination are certain on any build; the gfortran runs are probes in
    the evidence (E5b, E7). The name is kept from Gate 3."""
    grid = "dis" if case == "dis_layer2" else "disu"
    hand = _hand(
        function_tmpdir / "hand",
        grid,
        {"EVT": _GUARD_HAND[case], "EVS": "0.0 6.0 1.0 5.0e-4\n6.0 1.0e6 1.0 1.0e-4\n"},
    )
    if grid == "dis":
        (hand / "t.dis").write_text(_DIS2)
        (hand / "t.lpf").write_text(_LPF2)
        (hand / "t.bas").write_text(
            "# BAS6\nFREE\nCONSTANT 1\nCONSTANT 1\n -999.99\nCONSTANT 10.0\n"
            "CONSTANT 10.0\n"
        )
    ml = _flow_model(hand)
    evt = MfUsgEvt.load(str(hand / "t.evt"), ml)
    with pytest.raises(NotImplementedError, match=r"(?s)IEVT.*outside"):
        evt.write_file()


def test_evt_ets_check_warns_without_ats(function_tmpdir):
    """D3: check() warns when the model OC has no ATS (the engine stops,
    probe E2); writing the file is not refused."""
    ml = _seg_model(function_tmpdir, structured=False, nper=1)
    MfUsgOc(ml, stress_period_data={(0, 0): ["save head"]})
    evt = _flopy_evt(ml)
    with pytest.warns(UserWarning, match="ATS"):
        evt.check(verbose=False)
    evt.write_file()
    assert Path(evt.fn_path).exists()


@pytest.mark.parametrize("oc", ["none", "modflow"])
def test_evt_ets_check_warns_oc(function_tmpdir, oc):
    """D-3: check() with ETS also warns when the model has no OC package
    (the engine stops with a runtime error) or an OC that is not MfUsgOc,
    which cannot write ATS (the engine stops, probe v4_check); one message
    for each case."""
    ml = _seg_model(function_tmpdir, structured=False, nper=1)
    if oc == "modflow":
        ModflowOc(ml)
    evt = _flopy_evt(ml)
    match = "no OC package" if oc == "none" else "not MfUsgOc"
    with pytest.warns(UserWarning, match=match):
        evt.check(verbose=False)


def test_evt_ets_check_warns_zone_above_count(function_tmpdir):
    """D-6: check() warns about an ETS zone above INEVTZONES (the engine
    leaves that cell on EVTR, as zone 0: gwf2evt8u1.f :455, probe o9a9)."""
    ml = _seg_model(function_tmpdir, structured=False, nper=1)
    MfUsgOc(ml, atsa=1, npsteps=1, stress_period_data={(0, 0): ["save head"]})
    evt = MfUsgEvt(ml, nevtop=1, mxetzones=2, iznevt={0: np.array([[0, 1, 5]])})
    with pytest.warns(UserWarning, match=r"(?s)stress period 1.*zone 5"):
        evt.check(verbose=False)


def test_evs_nzones_from_evt(function_tmpdir):
    """B7: MfUsgEvs.load takes the count of period 1 of an EVT with ETS;
    check() warns when the series has another count."""
    ml = _seg_model(function_tmpdir, structured=False, nper=1)
    MfUsgOc(ml, atsa=1, npsteps=1, stress_period_data={(0, 0): ["save head"]})
    MfUsgEvt(ml, nevtop=1, mxetzones=2, iznevt={0: np.array([[0, 1, 2]])})
    f = function_tmpdir / "two.evs"
    f.write_text("0.0 1.0e6 1.0 5.0e-4 1.0e-4\n")
    evs = MfUsgEvs.load(str(f), ml, check=False)
    assert evs.nzones == 2
    one = MfUsgEvs(ml, data=[[0.0, 1.0e6, 1.0, 5.0e-4]])
    with pytest.warns(UserWarning, match="INEVTZONES"):
        one.check(verbose=False)


# ============================================================ D1: MfUsg.load

_TEXT = {
    "rts": "0.0 4.0 1.0 0.001 0.002\n4.0 10.0 1.0 0.003 0.001\n"
    "10.0 1000000.0 1.0 0.0 0.0\n",
    "evs": "0.0 6.0 1.0 0.0005\n6.0 10.0 1.0 0.0001\n10.0 1000000.0 1.0 0.0\n",
}
_SERIES = {
    "rts": ("RCH", "RTS", MfUsgRts, 40),
    "evs": ("EVT", "EVS", MfUsgEvs, 41),
}


def _series_hand(ws, kind, rch=None):
    owner, ftype = _SERIES[kind][:2]
    text = rch if rch is not None else _E_FILES[f"t.{owner.lower()}"]
    return _hand(ws, "disu", {owner: text, ftype: _TEXT[kind]})


@pytest.mark.parametrize("kind", list(_SERIES))
def test_mfusg_load_series_packages(function_tmpdir, kind):
    """D1: MfUsg.load loads the EVS / RTS entry as a package with the count
    of its owner (EVT with ETS / RCH with RTS), its unit and path."""
    owner, ftype, cls, unit = _SERIES[kind]
    ws = _series_hand(function_tmpdir, kind)
    ml = MfUsg.load("t.nam", model_ws=str(ws), check=False)
    pkg = ml.get_package(ftype)
    assert isinstance(pkg, cls)
    assert pkg.unit_number == [unit] and pkg.file_name == [f"t.{kind}"]
    assert pkg.nzones == (2 if kind == "rts" else 1)
    assert ftype not in [e["filetype"] for e in ml.preserved_nam_entries]


_OPAQUE = {
    # load_only selects the owner but not the series
    "not_selected": (["DISU", "BAS6", "LPF", "SMS", "CHD", "OC", "RCH"], None),
    # the owner is not loaded: the count is unknown
    "owner_not_loaded": (["DISU", "BAS6", "LPF", "SMS", "CHD", "OC", "RTS"], None),
    # the owner has no RTS option: the count is unknown
    "owner_without_option": (
        None,
        "# RCH\n 1 0\n 0\nCONSTANT 1.0e-3\n",
    ),
}


@pytest.mark.parametrize("case", list(_OPAQUE))
def test_mfusg_load_series_stays_opaque(function_tmpdir, case):
    """D1: the entry stays opaque when load_only leaves it out, its owner
    is not loaded or the count is not known; the model is written again with
    the file byte-identical."""
    load_only, rch = _OPAQUE[case]
    ws = _series_hand(function_tmpdir / "a", "rts", rch=rch)
    ml = MfUsg.load("t.nam", model_ws=str(ws), load_only=load_only, check=False)
    assert ml.get_package("RTS") is None
    assert [e["filetype"] for e in ml.preserved_nam_entries] == ["RTS"]
    ml.change_model_ws(str(function_tmpdir / "b"))
    ml.write_input()
    assert (function_tmpdir / "b" / "t.rts").read_bytes() == (ws / "t.rts").read_bytes()


def _orig_fixed(ws, kind):
    """FloPy-built structured model in fixed format with RCH RTS (and, for
    evs, EVT ETS + EVS), written."""
    ml = _fixed_format_model(ws)
    MfUsgRts(ml, data=[[0.0, 4.0, 1.0, 1e-3, 2e-3], [4.0, 1e6, 1.0, 3e-3, 1e-3]])
    if kind == "evs":
        MfUsgEvt(
            ml,
            nevtop=1,
            surf=5.0,
            evtr=2.0e-4,
            exdp=1.0,
            mxetzones=1,
            iznevt={0: np.array([[0, 1, 1]])},
        )
        MfUsgEvs(ml, data=[[0.0, 6.0, 1.0, 5.0e-4], [6.0, 1.0e6, 1.0, 1.0e-4]])
    ml.write_input()
    return Path(ml.model_ws)


@requires_usgt
@pytest.mark.parametrize("fmt", ["free", "fixed"])
@pytest.mark.parametrize("kind", list(_SERIES))
def test_mfusg_load_series_engine(function_tmpdir, kind, fmt):
    """D1: a model loaded with MfUsg.load (series as packages) and written
    in another folder runs as the original (free: hand files on DISU;
    fixed: a FloPy model in fixed format)."""
    owner, ftype, cls, _ = _SERIES[kind]
    grid = "disu" if fmt == "free" else "dis"
    if fmt == "free":
        src = _series_hand(function_tmpdir / "orig", kind)
    else:
        src = _orig_fixed(function_tmpdir / "orig", kind)
    label = "RECHARGE" if kind == "rts" else "ET"
    a = _go(src, label, grid)
    ml = MfUsg.load("t.nam", model_ws=str(src), check=False)
    assert isinstance(ml.get_package(ftype), cls)
    ml.change_model_ws(str(function_tmpdir / "new"))
    ml.write_input()
    _same(a, _go(function_tmpdir / "new", label, grid))


def test_mfusg_load_series_forgive(function_tmpdir):
    """D1: a series file that does not load raises with forgive=False; with
    forgive=True the entry stays opaque and the load is marked failed."""
    ws = _hand(
        function_tmpdir,
        "disu",
        {"RCH": _E_FILES["t.rch"], "RTS": "0.0 4.0 1.0 abc 2e-3\n"},
    )
    with pytest.raises(ValueError):
        MfUsg.load("t.nam", model_ws=str(ws), check=False)
    ml = MfUsg.load("t.nam", model_ws=str(ws), check=False, forgive=True)
    assert ml.get_package("RTS") is None
    assert [e["filetype"] for e in ml.preserved_nam_entries] == ["RTS"]
    assert ml.load_fail


def test_mfusg_load_series_missing_file(function_tmpdir):
    """D1 (O9A-3): a series file named in the name file that does not exist
    leaves the entry opaque with the warning of the base; the load does not
    fail."""
    ws = _hand(function_tmpdir, "disu", {"RCH": _E_FILES["t.rch"], "RTS": ""})
    (ws / "t.rts").rename(ws / "other.rts")
    with pytest.warns(UserWarning, match="does not exist"):
        ml = MfUsg.load("t.nam", model_ws=str(ws), check=False)
    assert ml.get_package("RTS") is None
    assert [e["filetype"] for e in ml.preserved_nam_entries] == ["RTS"]


# entries that a package line cannot carry: a quoted path with a blank, and
# the options that USG-T keeps (FLUSH, NO-ARCHIVE); (name-file text, file,
# options kept)
_ENTRY = {
    "spaces": ("'my series.rts'", "my series.rts", []),
    "flush": ("t.rts FLUSH", "t.rts", ["FLUSH"]),
    "no_archive": ("t.rts NO-ARCHIVE", "t.rts", ["NO-ARCHIVE"]),
}


@pytest.mark.parametrize("case", list(_ENTRY))
def test_mfusg_load_series_entry_stays_opaque(function_tmpdir, case):
    """P-2: an RTS entry with a blank in its quoted path or with an option
    stays opaque (no package, the entry and its option are kept)."""
    entry, name, options = _ENTRY[case]
    ws = _series_hand(function_tmpdir, "rts")
    if name != "t.rts":
        (ws / "t.rts").rename(ws / name)
    nam = ws / "t.nam"
    nam.write_text(nam.read_text().replace("RTS 40 t.rts", f"RTS 40 {entry}"))
    ml = MfUsg.load("t.nam", model_ws=str(ws), check=False)
    assert ml.get_package("RTS") is None
    kept = ml.preserved_nam_entries
    assert [e["filetype"] for e in kept] == ["RTS"]
    assert kept[0]["path"] == name
    assert kept[0]["options"] == options


def test_mfusg_load_series_oserror_forgive(function_tmpdir, monkeypatch):
    """P-2: an OSError while the series file loads raises with
    forgive=False; with forgive=True the entry stays opaque and the load is
    marked failed."""
    ws = _series_hand(function_tmpdir, "rts")

    def fail(*args, **kwargs):
        raise OSError("cannot read the series file")

    monkeypatch.setattr(MfUsgRts, "load", fail)
    with pytest.raises(OSError, match="series file"):
        MfUsg.load("t.nam", model_ws=str(ws), check=False)
    ml = MfUsg.load("t.nam", model_ws=str(ws), check=False, forgive=True)
    assert ml.get_package("RTS") is None
    assert [e["filetype"] for e in ml.preserved_nam_entries] == ["RTS"]
    assert ml.load_fail
