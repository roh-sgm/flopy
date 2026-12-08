"""Integer arrays read with a zero multiplier (USG-T 2.8.1).

U2DINT and U1DINT do not multiply the values when the multiplier is 0
(utl7u1.f :1017-1018, :1174): the array is used as read. IRCH, IEVT and IETS
are read with U2DINT on DIS and on DISU (gwf2rch8u1.f :347, :362;
gwf2evt8u1.f :370, :389; gwf2ets8u1.f :354, :374) and FloPy keeps them
zero-based. Hand-written files with these arrays read with a multiplier 0, in
every control record form, are loaded and written again; with the engine
(requires_usgt) the rewritten file gives the same heads and budgets as the
hand file, and changing the array changes the heads.
"""

from pathlib import Path

import numpy as np
import pytest

import autotest.test_usgt_cln_transient as cln_t
from autotest.usgt_exe import USGT_EXE, requires_usgt
from flopy.mbase import run_model
from flopy.mfusg import (
    MfUsg,
    MfUsgBas,
    MfUsgDisU,
    MfUsgEts,
    MfUsgEvt,
    MfUsgLpf,
    MfUsgOc,
    MfUsgRch,
    MfUsgSms,
)
from flopy.modflow import ModflowChd, ModflowDis
from flopy.utils import HeadFile, HeadUFile

NPER = 3
N = 6  # DISU: 6 nodes in a line, one layer
UNITS = {"rch": 37, "evt": 38, "ets": 39}
FTYPE = {"rch": "RCH", "evt": "EVT", "ets": "ETS"}
RATE = [2.0e-4, 1.0e-4, 3.0e-4, 1.5e-4, 2.5e-4, 0.5e-4]
SURF = [11.0, 11.5, 12.0, 11.5, 11.0, 12.5]
EVTR = [2.0e-3, 1.0e-3, 3.0e-3, 1.0e-3, 2.0e-3, 1.5e-3]
EXDP = [4.0, 4.5, 5.0, 4.5, 4.0, 5.5]
# layer (DIS: 2 layers x 1 row x 3 columns) or node (DISU) of each value, as
# in the file (1-based); OTHER is a different valid array (sensitivity)
INDEX = {"dis": [2, 1, 2], "disu": [2, 1, 4, 3, 6, 5]}
OTHER = {"dis": [1, 2, 1], "disu": [1, 2, 3, 4, 5, 6]}
FORMS = ["internal", "openclose", "external", "fixed", "binary", "constant"]
# RTS: 2 zones; with RTS FloPy accepts layer 1 only (DIS) and nodes up to
# the number of IRCH nodes (DISU)
RTS = (
    "0.0 6.0 1.0 2.0e-3 1.0e-3\n6.0 15.0 1.0 4.0e-3 0.5e-3\n"
    "15.0 1.0e6 1.0 1.0e-3 3.0e-3\n"
)
RTS_INDEX = {"dis": [1, 1, 1], "disu": INDEX["disu"]}
ZONES = {"dis": [2, 1, 2], "disu": [2, 1, 2, 1, 2, 1]}


def _model(ws, grid, rts=False):
    """Flow model of 6 cells written by FloPy: 3 transient periods, CHD in
    cell 1; the package under test is added by hand."""
    ws = Path(ws)
    ws.mkdir(parents=True, exist_ok=True)
    ml = MfUsg(modelname="p", model_ws=str(ws), structured=grid == "dis")
    times = {"nper": NPER, "perlen": [5.0, 8.0, 10.0], "nstp": 2, "steady": False}
    if grid == "dis":
        ModflowDis(
            ml,
            nlay=2,
            nrow=1,
            ncol=3,
            delr=10.0,
            delc=10.0,
            top=30.0,
            botm=[15.0, 0.0],
            **times,
        )
        chd = [[0, 0, 0, 10.0, 10.0]]
    else:
        iac, ja = [], []
        for i in range(N):
            nb = [j for j in (i - 1, i + 1) if 0 <= j < N]
            iac.append(1 + len(nb))
            ja += [i] + nb
        MfUsgDisU(
            ml,
            nodes=N,
            nlay=1,
            njag=len(ja),
            iac=np.array(iac),
            ja=np.array(ja),
            ivsd=0,
            nodelay=[N],
            cl12=5.0,
            fahl=10.0,
            top=30.0,
            bot=0.0,
            area=100.0,
            **times,
        )
        chd = [[0, 10.0, 10.0]]
    MfUsgBas(ml, ibound=1, strt=10.0)
    MfUsgLpf(ml, laytyp=0, hk=2.0, vka=2.0, ss=1.0e-4, ipakcb=50)
    MfUsgSms(ml, linmeth=1)
    ModflowChd(ml, stress_period_data={0: chd})
    act = ["save head", "save budget", "print budget"]
    if rts:
        MfUsgOc(ml, atsa=1, stress_period_data={(k, 0): act for k in range(NPER)})
    else:
        spd = {(k, s): act for k in range(NPER) for s in range(2)}
        MfUsgOc(ml, stress_period_data=spd)
    ml.write_input()
    return ws


def _line(values, fmt=str):
    return " " + " ".join(fmt(v) for v in values) + "\n"


def _real(values):
    return "INTERNAL 1.0 (FREE) -1\n" + _line(values, lambda v: f"{v:g}")


def _int_record(ws, unit, values, form):
    """The integer array with a multiplier 0 in the given form, and the
    name file entries it needs."""
    data = _line(values)
    if form == "internal":
        return "INTERNAL 0 (FREE) -1\n" + data, ""
    if form == "openclose":
        (ws / "index.txt").write_text(data)
        return "OPEN/CLOSE index.txt 0 (FREE) -1\n", ""
    if form == "external":
        (ws / "index.txt").write_text(data)
        return "EXTERNAL 61 0 (FREE) -1\n", "DATA 61 index.txt\n"
    if form == "fixed":
        # LOCAT is the unit of the package file: the data follow
        return f"{unit:10d}{0:10d}{'(FREE)':20s}{-1:10d}\n" + data, ""
    if form == "binary":
        (ws / "index.bin").write_bytes(np.array(values, np.int32).tobytes())
        return "EXTERNAL 62 0 (BINARY) -1\n", "DATA(BINARY) 62 index.bin\n"
    assert form == "constant" and len(set(values)) == 1
    return f"CONSTANT {values[0]}\n", ""


def _text(ws, p, grid, values, form, rts=False):
    n = len(values)
    rec, nam = _int_record(ws, UNITS[p], values, form)
    mxnd = f" {n}\n" if grid == "disu" else ""
    if p == "rch":
        text = f"# RCH\n 2 50{' RTS 2' if rts else ''}\n{mxnd}"
        text += f" 0 {n}{' INRCHZONES 2' if rts else ''}\n" + _real(RATE[:n]) + rec
        if rts:
            text += "INTERNAL 1 (FREE) -1\n" + _line(ZONES[grid])
        text += " -1 -1\n" * (NPER - 1)
    else:
        head = " 2 50\n" if p == "evt" else " 2 50 0 1\n"
        text = f"# {FTYPE[p]}\n{head}{mxnd} 0 0 0 {n}\n"
        text += _real(SURF[:n]) + _real(EVTR[:n]) + _real(EXDP[:n]) + rec
        text += " -1 -1 -1 -1\n" * (NPER - 1)
    return text, nam


def _case(ws, p, grid, values, form="internal", rts=False):
    """Model with the hand-written package file p.<p>."""
    ws = _model(ws, grid, rts)
    text, nam = _text(ws, p, grid, values, form, rts)
    (ws / f"p.{p}").write_text(text)
    nam += f"{FTYPE[p]} {UNITS[p]} p.{p}\n"
    if rts:
        (ws / "p.rts").write_text(RTS)
        nam += "RTS 36 p.rts\n"
    with open(ws / "p.nam", "a") as f:
        f.write(nam)
    return ws


def _load(ws, p, grid):
    dis = "DIS" if grid == "dis" else "DISU"
    ml = MfUsg.load("p.nam", model_ws=str(ws), check=False, load_only=[dis, FTYPE[p]])
    return ml.get_package(FTYPE[p])


def _index(pkg, p):
    """Zero-based IRCH, IEVT or IETS of period 1."""
    return (pkg.irch if p == "rch" else pkg.ievt)[0].array


def _rewrite(pkg, p):
    if p == "rch":
        pkg.write_file(check=False)
    else:
        pkg.write_file()


def _run(ws):
    """Run the engine in ws; heads of every saved time and budget rows."""
    ok, buff = run_model(USGT_EXE, "p.nam", model_ws=str(ws), silent=True, report=True)
    (Path(ws) / "engine_output.txt").write_text("\n".join(buff))
    assert ok and any("normal termination" in b.lower() for b in buff), buff[-5:]
    lst = (Path(ws) / "p.list").read_text()
    cls = HeadFile if (Path(ws) / "p.dis").exists() else HeadUFile
    with cls(str(Path(ws) / "p.hds")) as hf:
        heads = [
            np.asarray(hf.get_data(idx=i), float).ravel()
            for i in range(len(hf.get_times()))
        ]
    assert heads and all(np.all(np.isfinite(h)) for h in heads)
    budget = [ln for ln in lst.splitlines() if ln.count("=") == 2]
    assert budget
    return heads, budget


def _same(a, b):
    assert len(a[0]) == len(b[0])
    for x, y in zip(a[0], b[0]):
        np.testing.assert_array_equal(x, y)
    assert a[1] == b[1]


def _values(grid, form):
    return [2] * len(INDEX[grid]) if form == "constant" else INDEX[grid]


# ------------------------------------------------------------ no engine


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("grid", ["dis", "disu"])
@pytest.mark.parametrize("p", ["rch", "evt", "ets"])
def test_int_factor0_load_rewrite(function_tmpdir, p, grid, form):
    """IRCH, IEVT and IETS read with a multiplier 0 are the values as read;
    the rewritten file reads back to the same values."""
    values = _values(grid, form)
    ws = _case(function_tmpdir, p, grid, values, form)
    expected = [np.array(values) - 1]
    np.testing.assert_array_equal(_index(_load(ws, p, grid), p), expected)
    _rewrite(_load(ws, p, grid), p)
    np.testing.assert_array_equal(_index(_load(ws, p, grid), p), expected)


@pytest.mark.parametrize("grid", ["dis", "disu"])
def test_int_factor0_rch_rts_load_rewrite(function_tmpdir, grid):
    """RCH with RTS: the checks on IRCH (layer 1 on DIS, nodes up to the
    number of IRCH nodes on DISU) see the values as read."""
    values = RTS_INDEX[grid]
    ws = _case(function_tmpdir, "rch", grid, values, rts=True)
    expected = [np.array(values) - 1]
    np.testing.assert_array_equal(_index(_load(ws, "rch", grid), "rch"), expected)
    _rewrite(_load(ws, "rch", grid), "rch")
    np.testing.assert_array_equal(_index(_load(ws, "rch", grid), "rch"), expected)


# CLN IBOUND (U1DINT, cln2basu1.f :688) read with a multiplier 0 in the forms
# other than INTERNAL: all nodes active
CLN_FORMS = ["openclose", "external", "fixed"]


def _cln_ws(ws, form, exe=None):
    """CLN model of test_usgt_cln_transient with the hand-written CLN file:
    IBOUND 1 1 1 read with a multiplier 0, then the transient records."""
    ws = Path(ws)
    ml = cln_t._model(ws, exe=exe)
    cln_t._cln(ml, hd=exe is not None)
    if form == "openclose":
        (ws / "clnib.txt").write_text("1 1 1\n")
        rec = "OPEN/CLOSE clnib.txt 0 (FREE) -1\n"
    elif form == "external":
        (ws / "clnib.dat").write_text("1 1 1\n")
        ml.add_external("clnib.dat", 80, False)
        rec = "EXTERNAL 80 0 (FREE) -1\n"
    else:
        rec = f"{71:10d}{0:10d}{'(FREE)':20s}{-1:10d}\n1 1 1\n"
    flow = cln_t._flow_text(ws, hd=exe is not None)
    ib = [ln for ln in flow.splitlines(keepends=True) if "#ibound" in ln]
    assert len(ib) == 1
    return ml, flow.replace(ib[0], rec) + cln_t.IB_F0_RECORDS


@pytest.mark.parametrize("form", CLN_FORMS)
def test_cln_ibound_factor0_forms_load_rewrite(function_tmpdir, form):
    ml, text = _cln_ws(function_tmpdir, form)
    ml.write_input()
    (function_tmpdir / "m.cln").write_text(text)
    m2 = MfUsg.load("m.nam", model_ws=str(function_tmpdir), check=False)
    cln = m2.get_package("CLN")
    np.testing.assert_array_equal(np.ravel(cln.ibound.array), [1, 1, 1])
    expected = {0: {"ib1": [(2, None)]}, **cln_t._norm(cln_t.E1)}
    assert cln.transient_ibound == expected
    m2.change_model_ws(str(function_tmpdir / "re"))
    lines = cln_t._write(cln).splitlines()
    i = [n for n, ln in enumerate(lines) if "#ibound" in ln]
    assert len(i) == 1
    assert lines[i[0]].split()[:4] == ["INTERNAL", "0", "(FREE)", "-1"]
    assert [ln.strip() for ln in lines[i[0] + 1 : i[0] + 4]] == ["1", "1", "1"]
    again = cln_t._load(cln.fn_path, ws=function_tmpdir / "again")
    np.testing.assert_array_equal(np.ravel(again.ibound.array), [1, 1, 1])
    assert again.transient_ibound == expected


# ------------------------------------------------------ engine (requires_usgt)


# ETS with NETSOP 2 on DIS: 2.8.1 stops on any IETS, a valid CONSTANT 2
# included (gwf2ets8u1.f :354-362): no engine run on DIS for ETS
ENGINE_CASES = [("rch", "dis"), ("rch", "disu"), ("evt", "dis"), ("evt", "disu")]
ENGINE_CASES += [("ets", "disu")]
ENGINE_IDS = [f"{p}-{grid}" for p, grid in ENGINE_CASES]


@requires_usgt
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("p, grid", ENGINE_CASES, ids=ENGINE_IDS)
def test_usgt_exe_int_factor0_hand_equals_rewritten(function_tmpdir, p, grid, form):
    """The file FloPy loads and writes again gives the same heads and
    budgets as the hand-written file."""
    values = _values(grid, form)
    hand = _case(function_tmpdir / "hand", p, grid, values, form)
    ws = _case(function_tmpdir / "flopy", p, grid, values, form)
    _rewrite(_load(ws, p, grid), p)
    _same(_run(hand), _run(ws))


@requires_usgt
@pytest.mark.parametrize("p, grid", ENGINE_CASES, ids=ENGINE_IDS)
def test_usgt_exe_int_factor0_sensitivity(function_tmpdir, p, grid):
    """Another IRCH, IEVT or IETS (multiplier 0) gives other heads."""
    a = _run(_case(function_tmpdir / "a", p, grid, INDEX[grid]))
    b = _run(_case(function_tmpdir / "b", p, grid, OTHER[grid]))
    assert not np.allclose(a[0][-1], b[0][-1])


@requires_usgt
@pytest.mark.parametrize("grid", ["dis", "disu"])
def test_usgt_exe_int_factor0_rch_rts(function_tmpdir, grid):
    values = RTS_INDEX[grid]
    hand = _case(function_tmpdir / "hand", "rch", grid, values, rts=True)
    ws = _case(function_tmpdir / "flopy", "rch", grid, values, rts=True)
    _rewrite(_load(ws, "rch", grid), "rch")
    _same(_run(hand), _run(ws))


@requires_usgt
@pytest.mark.parametrize("form", CLN_FORMS)
def test_usgt_exe_cln_ibound_factor0_forms(function_tmpdir, form):
    """The hand-written CLN file and the file FloPy loads and writes again
    give the same CLN and groundwater heads."""
    ml, text = _cln_ws(function_tmpdir / "hand", form, exe=USGT_EXE)
    cln_h, gw_h = cln_t._run(ml, cln_text=text)
    m2 = MfUsg.load("m.nam", model_ws=str(function_tmpdir / "hand"), check=False)
    m2.change_model_ws(str(function_tmpdir / "load"))
    rewritten = cln_t._write(m2.get_package("CLN"))
    ml2 = cln_t._model(function_tmpdir / "flopy", exe=USGT_EXE)
    cln_t._cln(ml2, hd=True)
    cln, gw = cln_t._run(ml2, cln_text=rewritten)
    for a, b in zip(cln + gw, cln_h + gw_h):
        np.testing.assert_array_equal(a, b)
    assert cln[1][1] == pytest.approx(cln_t.HNOFLO)


# ------------------------------------------- integer arrays of other loaders
# Each model is written by FloPy with a non-uniform integer array; the control
# record of that array is then changed by hand to a multiplier 0 (the data
# lines are kept). The array loads as the values (U1DINT/U2DINT do not
# multiply by 0), and the rewritten model reads back the same values.


def _disu5(ws):
    """DISU of 5 nodes in 2 layers (3 + 2), with IVC (IVSD = 1)."""
    ml = MfUsg(modelname="m", model_ws=str(ws), structured=False)
    conn = {0: [1, 3], 1: [0, 2, 3], 2: [1, 4], 3: [4, 0, 1], 4: [3, 2]}
    ja, ivc, iac = [], [], []
    for n in range(5):
        iac.append(1 + len(conn[n]))
        ja += [n] + conn[n]
        ivc += [0] + [int((n < 3) != (m < 3)) for m in conn[n]]
    MfUsgDisU(
        ml,
        nodes=5,
        nlay=2,
        njag=len(ja),
        ivsd=1,
        nodelay=[3, 2],
        iac=np.array(iac),
        ja=np.array(ja),
        ivc=np.array(ivc),
        cl12=5.0,
        fahl=10.0,
        top=[[30.0] * 3, [15.0] * 2],
        bot=[[15.0] * 3, [0.0] * 2],
        area=100.0,
        nper=1,
        steady=True,
    )
    return ml


def _dis2(ws):
    ml = MfUsg(modelname="m", model_ws=str(ws), structured=True)
    ModflowDis(ml, nlay=2, nrow=1, ncol=3, nper=1, steady=True)
    return ml


def _cln_kw(**kw):
    """Three CLN nodes as in test_usgt_cln_transient."""
    base = {
        "iclnnds": -1,
        "nclngwc": 3,
        "node_prop": [[i, 1, 0, 10.0, 0.5, 1.57, 0, 0] for i in (1, 2, 3)],
        "cln_gwc": [[c, g, 0, 0.0, 10.0, 1.0, 0] for c, g in ((1, 2), (2, 4), (3, 6))],
        "cln_circ": [[1, 0.5, 3.23e10]],
        "strt": 5.0,
        "unitnumber": [71, 0, 0, 0, 0, 0, 0, 0],
    }
    return {**base, **kw}


def _build(loader, ws):
    """(model, package name, getter) of a loader."""
    from flopy.mfusg import MfUsgBcf, MfUsgBct, MfUsgCln, MfUsgDpf, MfUsgDpt

    if loader == "bas_ibound_dis":
        ml = _dis2(ws)
        MfUsgBas(ml, ibound=np.array([[[1, -1, 2]], [[1, 1, 0]]]))
        return ml, "BAS6", lambda p: p.ibound.array
    if loader == "bas_ibound_disu":
        ml = _disu5(ws)
        MfUsgBas(ml, ibound=[np.array([1, -1, 2]), np.array([1, 0])])
        return (
            ml,
            "BAS6",
            lambda p: np.concatenate([np.ravel(p.ibound[k].array) for k in range(2)]),
        )
    if loader.startswith("disu_"):
        ml = _disu5(ws)
        MfUsgBas(ml)
        name = loader[len("disu_") :]
        return ml, "DISU", lambda p: getattr(p, name).array
    if loader.startswith("cln_"):
        ml = cln_t._model(ws)
        if loader == "cln_nndcln":
            MfUsgCln(ml, ncln=2, nndcln=[2, 1], **_cln_kw())
            return ml, "CLN", lambda p: p.nndcln.array
        if loader in ("cln_iac_cln", "cln_ja_cln"):
            kw = _cln_kw(iclnnds=3, nja_cln=7)
            kw.update(iac_cln=[2, 3, 2], ja_cln=[1, 2, 2, 1, 3, 3, 2])
            MfUsgCln(ml, ncln=0, **kw)
            name = loader[len("cln_") :]
            return ml, "CLN", lambda p: getattr(p, name).array
        if loader == "cln_ib0":
            spd = {0: {"ib0": [2, 3]}}
            cln_t._cln(ml, transient=True, transient_ibound=spd)
            return ml, "CLN", lambda p: p.transient_ibound[0]["ib0"]
        MfUsgBct(ml, itrnsp=1, mcomp=1, icbndflg=0, idisp=0)
        kw = _cln_kw(icbund=[1, 0, 1], conc=[5.0])
        MfUsgCln(ml, ncln=1, nndcln=3, **kw)
        return ml, "CLN", lambda p: p.icbund.array
    if loader.startswith("bct_icbund"):
        if loader.endswith("_dis"):
            ml = _dis2(ws)
            icbund = np.array([[[1, 0, 1]], [[1, 1, -1]]])
        else:
            ml = _disu5(ws)
            icbund = [np.array([1, 0, 1]), np.array([1, -1])]
        MfUsgBas(ml)
        MfUsgBct(ml, icbndflg=0, icbund=icbund)
        return (
            ml,
            "BCT",
            lambda p: np.concatenate([np.ravel(p.icbund[k].array) for k in range(2)]),
        )
    if loader == "bct_jparent":
        from autotest.test_usgt_bct_b2 import CHAIN_KW

        ml = _dis2(ws)
        MfUsgBas(ml)
        MfUsgBct(ml, mcomp=3, **CHAIN_KW)
        return ml, "BCT", lambda p: p.jparent[2].array
    if loader == "bct_iawizonmap":
        from autotest.test_usgt_bct_b3 import _aw_kw
        from autotest.test_usgt_bct_b3 import _model as b3_model

        ml = b3_model(ws)
        MfUsgBct(ml, **_aw_kw(5, 1))
        return ml, "BCT", lambda p: p.iawizonmap.array
    if loader == "dpf_iboundim":
        from autotest.test_usgt_dpt import _model as dpt_model

        ml = dpt_model(ws, "m")
        MfUsgBcf(ml)
        MfUsgDpf(ml, iboundim=[np.array([1, 0, 1])])
        return ml, "DPF", lambda p: p.iboundim[0].array
    if loader in ("dpf_iuzontabim", "tabrich_iuzontab"):
        ml = MfUsg(modelname="m", model_ws=str(ws))
        ModflowDis(ml, nlay=2, nrow=1, ncol=1, nper=1, steady=False)
        MfUsgBas(ml, ibound=1, strt=1.0, richards=True)
        bcf_kw = {"laycon": [0, 5], "tabrich": True, "nuzones": 2, "nutabrows": 2}
        bcf_kw["retcrvs"] = [[[0.1, 1.0e-3, -1.0], [0.3, 1.0, 0.0]]] * 2
        bcf_kw["iuzontab"] = [1, 2] if loader == "tabrich_iuzontab" else [1, 1]
        MfUsgBcf(ml, tran=1.0, hy=1.0, kv=1.0, sf1=1.0e-5, sf2=0.15, **bcf_kw)
        if loader == "tabrich_iuzontab":
            return ml, "BCF6", lambda p: p.iuzontab.array
        MfUsgDpf(ml, iuzontabim=[7, 8], iboundim=1, phif=0.1)
        return ml, "DPF", lambda p: p.iuzontabim.array
    if loader == "dpt_icbundim":
        from autotest.test_usgt_dpt import BASE
        from autotest.test_usgt_dpt import _model as dpt_model

        ml = dpt_model(ws, "m", structured=True, dpf=True, bct={})
        MfUsgDpt(ml, icbndimflg=0, icbundim=np.array([[[1, 0, 1]]]), **BASE)
        return ml, "DPT", lambda p: p.icbundim[0].array
    if loader == "mdt_mdflag":
        from autotest.test_usgt_mdt import _kw
        from autotest.test_usgt_mdt import _model as mdt_model
        from flopy.mfusg import MfUsgMdt

        ml = mdt_model(ws, "m", bct={})
        MfUsgMdt(ml, **{**_kw(1), "mdflag": [1, 0, 1]})
        return ml, "MDT", lambda p: p.mdflag.array
    if loader == "lak_lakarr":
        from autotest.test_usg_transport import _lak_grids, _lak_model
        from flopy.mfusg import MfUsgLak

        ml = _lak_model(ws, "m")
        lakarr, bdlknc = _lak_grids()
        MfUsgLak(
            ml,
            nlakes=1,
            stages=100.0,
            lakarr=lakarr,
            bdlknc=bdlknc,
            flux_data={0: {0: [1.0, 2.0, 0.0, 0.0]}},
        )
        return ml, "LAK", lambda p: p.lakarr[0].array
    raise ValueError(loader)


LOADERS = [
    "bas_ibound_dis",
    "bas_ibound_disu",
    "disu_nodelay",
    "disu_iac",
    "disu_ja",
    "disu_ivc",
    "cln_nndcln",
    "cln_iac_cln",
    "cln_ja_cln",
    "cln_ib0",
    "cln_icbund",
    "bct_icbund_dis",
    "bct_icbund_disu",
    "bct_jparent",
    "bct_iawizonmap",
    "dpf_iboundim",
    "dpf_iuzontabim",
    "dpt_icbundim",
    "mdt_mdflag",
    "tabrich_iuzontab",
    "lak_lakarr",
]


def _zero_multiplier(path, name):
    """Change the INTERNAL record(s) of array `name` to a multiplier 0; the
    CLN inactive node list (no name) is the U1DINT record FloPy writes."""
    lines = Path(path).read_text().splitlines(keepends=True)
    found = 0
    for i, ln in enumerate(lines):
        words = ln.split()
        if not words or words[0].upper() != "INTERNAL":
            continue
        comment = ln.split("#", 1)[1].strip() if "#" in ln else ""
        if (name is None and not comment) or (
            name is not None and comment.split(" ")[0] == name
        ):
            assert words[1] == "1", ln
            lines[i] = ln.replace(" 1 ", " 0 ", 1)
            found += 1
    assert found, f"no INTERNAL record of {name} in {path}"
    Path(path).write_text("".join(lines))


ARRAY_NAMES = {
    "bas_ibound_dis": "ibound",
    "bas_ibound_disu": "ibound",
    "cln_ib0": None,
    "bct_icbund_dis": "icbund",
    "bct_icbund_disu": "icbund",
    "cln_icbund": "icbund",
    "lak_lakarr": "lakarr__period1",
}


@pytest.mark.parametrize("loader", LOADERS)
def test_int_factor0_loader_io(function_tmpdir, loader):
    ml, ftype, get = _build(loader, function_tmpdir)
    ml.write_input()
    expected = np.ravel(get(ml.get_package(ftype)))
    name = ARRAY_NAMES.get(loader, loader.split("_", 1)[1])
    _zero_multiplier(ml.get_package(ftype).fn_path, name)
    m2 = MfUsg.load(f"{ml.name}.nam", model_ws=str(function_tmpdir), check=False)
    np.testing.assert_array_equal(np.ravel(get(m2.get_package(ftype))), expected)
    m2.change_model_ws(str(function_tmpdir / "re"))
    m2.write_input()
    m3 = MfUsg.load(f"{ml.name}.nam", model_ws=str(function_tmpdir / "re"), check=False)
    np.testing.assert_array_equal(np.ravel(get(m3.get_package(ftype))), expected)


@pytest.mark.parametrize("grid", ["dis", "disu"])
def test_int_factor0_loader_io_rch_iznrch(function_tmpdir, grid):
    """IZNRCH (RTS zones) read with a multiplier 0 is kept as read."""
    ws = _case(function_tmpdir, "rch", grid, RTS_INDEX[grid], rts=True)
    path = ws / "p.rch"
    text = path.read_text()
    zone_rec = "INTERNAL 1 (FREE) -1\n" + _line(ZONES[grid])
    assert text.count(zone_rec) == 1
    path.write_text(
        text.replace(zone_rec, "INTERNAL 0" + zone_rec[len("INTERNAL 1") :])
    )
    pkg = _load(ws, "rch", grid)
    np.testing.assert_array_equal(np.ravel(pkg.iznrch[0].array), ZONES[grid])
    _rewrite(pkg, "rch")
    again = _load(ws, "rch", grid)
    np.testing.assert_array_equal(np.ravel(again.iznrch[0].array), ZONES[grid])
