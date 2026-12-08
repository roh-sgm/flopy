"""MfUsgRch, MfUsgEvt and MfUsgEts: data reused between stress periods, and
the IEVT / IETS count written on a structured grid.

USG-T 2.8.1 (2.7.0 runs the same files):
- RCH RP: INRECH < 0 reuses RECH without reading it (gwf2rch8u1.f :276-280);
  RECH read is multiplied by AREA (:390-397) and, with RTS, RECHSV = RECH and
  RECH = RECHSV + RTS rate (:429-442), so reading RECH again in a period
  that reused it changes the flow. RECH(MXNDRCH) is allocated without a
  value and a read sets positions 1..NIRCH only (:151, :318): on DISU, a
  period that reuses RECH takes each position from the last RECH that had
  it, and with more IRCH nodes than any RECH read so far uses positions
  never read.
- EVT RP: INIEVT is read only with NEVTOP=2 (gwf2evt8u1.f :228-246); INSURF,
  INEVTR, INEXDP and INIEVT < 0 reuse SURF, EVTR, EXDP and IEVT (:250-254,
  :273-277, :336-340, :361-365). On a structured grid the flow uses
  NIEVT = NROW*NCOL (:387) and INIEVT keeps the value read.
- ETS RP: the same with INETSS, INETSR, INETSX, INIETS (gwf2ets8u1.f
  :219-250, :253-256, :274-277, :325-328, :346-350) and INSGDF < 0 reuses
  PXDP and PETM (:413-418).
- Transport: IF(INIEVT.LE.0) RETURN and DO L=1,INIEVT (gwt2bndsu1.f :3177,
  :3181); ETS :3220, :3224; RCH :3508, :3521. A period that reuses IEVT or
  IETS has no EVT/ETS transport term, and a structured count below
  NROW*NCOL leaves the other cells without it.
- gwf2ets8u1.f :192-193 does not take NLAY from GLOBAL, so on a structured
  grid the IETS layer check (:357) uses an NLAY without a value; with
  NETSOP=2 it stopped the 2.8.1 and 2.7.0 builds tested: ETS on DIS runs
  here with NETSOP=1 only, NETSOP=2 on DIS is checked by input and output
  only.
"""

import re
import warnings
from pathlib import Path

import numpy as np
import pytest

from autotest.usgt_exe import USGT_EXE, requires_usgt
from flopy.mbase import run_model
from flopy.mfusg import (
    MfUsg,
    MfUsgBas,
    MfUsgBct,
    MfUsgDisU,
    MfUsgEts,
    MfUsgEvt,
    MfUsgLpf,
    MfUsgOc,
    MfUsgRch,
    MfUsgSms,
)
from flopy.modflow import ModflowChd, ModflowDis, ModflowEvt, ModflowRch
from flopy.utils.mfreadnam import parsenamefile

N = 5
NPER = 3
_RTS4 = (
    "0.0 4.0 1.0 1.0e-3 2.0e-3\n4.0 10.0 1.0 3.0e-3 1.0e-3\n"
    "10.0 14.0 1.0 2.0e-3 2.0e-3\n14.0 1.0e6 1.0 5.0e-3 4.0e-3\n"
)
_R1 = [1.0e-4, 2.0e-4, 3.0e-4, 4.0e-4, 5.0e-4]
_R2 = [5.0e-4, 4.0e-4, 3.0e-4, 2.0e-4, 1.0e-4]
_ZN = [1, 2, 1, 2, 1]
_SURF = [12.0, 12.5, 13.0, 12.5, 12.0]
_EVTR1 = [1.0e-3, 2.0e-3, 1.0e-3, 2.0e-3, 1.0e-3]
_EVTR2 = [3.0e-3, 1.0e-3, 3.0e-3, 1.0e-3, 3.0e-3]
_EXDP = [5.0, 5.0, 6.0, 6.0, 5.0]
_PX1 = [0.3, 0.4, 0.5, 0.4, 0.3]
_PM1 = [0.6, 0.7, 0.8, 0.7, 0.6]
_PX2 = [0.2, 0.2, 0.2, 0.2, 0.2]
_PM2 = [0.9, 0.9, 0.9, 0.9, 0.9]
_EVT_CITE = r"gwt2bndsu1\.f :3177-3181"
_ETS_CITE = r"gwt2bndsu1\.f :3220-3224"


def _blk(values):
    return "INTERNAL 1.0 (FREE) -1\n " + " ".join(str(v) for v in values) + "\n"


def _iblk(values):
    return "INTERNAL 1 (FREE) -1\n " + " ".join(str(v) for v in values) + "\n"


def _model(ws, grid, mcomp=0, nper=NPER, idisp=0, conc=1.0):
    """DIS 1 x 1 x 5 (one layer) or DISU of 5 nodes in a line, BCT with mcomp
    components when mcomp > 0."""
    ws = Path(ws)
    ws.mkdir(parents=True, exist_ok=True)
    ml = MfUsg(
        modelname="t", model_ws=str(ws), structured=grid == "dis", exe_name=USGT_EXE
    )
    if grid == "dis":
        ModflowDis(
            ml,
            nlay=1,
            nrow=1,
            ncol=N,
            nper=nper,
            perlen=10.0,
            nstp=2,
            steady=False,
            delr=10.0,
            delc=10.0,
            top=30.0,
            botm=0.0,
        )
    else:
        iac = [2] + [3] * (N - 2) + [2]
        ja = []
        for i in range(N):
            ja += [i] + [j for j in (i - 1, i + 1) if 0 <= j < N]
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
            nper=nper,
            perlen=10.0,
            nstp=2,
            steady=False,
        )
    if mcomp:
        MfUsgBct(
            ml,
            itrnsp=1,
            mcomp=mcomp,
            idisp=idisp,
            dl=0.0,
            dt=0.0,
            diffnc=0.0,
            prsity=0.2,
            conc=conc,
        )
    return ml


# ------------------------------------------------------------- hand files
# Each builder returns the text and the period records as written by hand.
def _rch(grid, rts, nrchop=2):
    """NRCHOP 2 (IRCH read in period 1, reused after) or 1/3; period 2
    reuses everything, period 3 reads RECH again (other values)."""
    irch = [1] * N if grid == "dis" else list(range(1, N + 1))
    head = f"# RCH\n {nrchop} 50" + (" CONC RTS 2" if rts else "") + "\n"
    if grid == "disu" and nrchop == 2:
        head += f" {N}\n"
    if rts:
        head += " 1\n"
    if nrchop == 2:
        recs = [f" 0 {N}", " -1 -1", " 0 -1"]
    else:
        recs = [" 0", " -1", " 0"]
    if rts:
        recs[0] += " INRCHZONES 2 INCONC"
    p1 = recs[0] + "\n" + _blk(_R1)
    if nrchop == 2:
        p1 += _iblk(irch)
    if rts:
        p1 += _iblk(_ZN) + _blk([2.0] * N)
    text = head + p1 + recs[1] + "\n" + recs[2] + "\n" + _blk(_R2)
    return text, recs


def _evt(grid, header="", nevtop=2):
    """Period 2 reuses everything, period 3 reads EVTR only."""
    ievt = [1] * N if grid == "dis" else list(range(1, N + 1))
    head = f"# EVT\n {nevtop} 50{header}\n"
    if grid == "disu" and nevtop == 2:
        head += f" {N}\n"
    if nevtop == 2:
        recs = [f" 0 0 0 {N}", " -1 -1 -1 -1", " -1 0 -1 -1"]
    else:
        recs = [" 0 0 0", " -1 -1 -1", " -1 0 -1"]
    p1 = recs[0] + "\n" + _blk(_SURF) + _blk(_EVTR1) + _blk(_EXDP)
    if nevtop == 2:
        p1 += _iblk(ievt)
    text = head + p1 + recs[1] + "\n" + recs[2] + "\n" + _blk(_EVTR2)
    return text, recs


def _ets(grid, netseg=2, factor="", netsop=2):
    """NETSEG 2: period 2 reuses everything (INSGDF -1), period 3 reads
    ETSR and PXDP/PETM. factor: the IESFACTOR field and ESFACTOR record."""
    iets = [1] * N if grid == "dis" else list(range(1, N + 1))
    head = f"# ETS\n {netsop} 50 0 {netseg}"
    if factor:
        head += " 1"
    head += "\n"
    if grid == "disu" and netsop == 2:
        head += f" {N}\n"
    if factor:
        head += f" {factor}\n"
    if netseg > 1:
        recs = [f" 0 0 0 {N} 0", " -1 -1 -1 -1 -1", " -1 0 -1 -1 0"]
    elif netsop == 2:
        recs = [f" 0 0 0 {N}", " -1 -1 -1 -1", " -1 0 -1 -1"]
    else:
        recs = [" 0 0 0", " -1 -1 -1", " -1 0 -1"]
    p1 = recs[0] + "\n" + _blk(_SURF) + _blk(_EVTR1) + _blk(_EXDP)
    if netsop == 2:
        p1 += _iblk(iets)
    p3 = recs[2] + "\n" + _blk(_EVTR2)
    if netseg > 1:
        p1 += _blk(_PX1) + _blk(_PM1)
        p3 += _blk(_PX2) + _blk(_PM2)
    return head + p1 + recs[1] + "\n" + p3, recs


_PKG = {
    "rch": (MfUsgRch, "t.rch", ["rech", "irch"]),
    "evt": (MfUsgEvt, "t.evt", ["surf", "evtr", "exdp", "ievt"]),
    "ets": (MfUsgEts, "t.ets", ["surf", "evtr", "exdp", "ievt"]),
}


def _load(cls, path, ml):
    if cls is MfUsgRch:
        return cls.load(str(path), ml, check=False)
    return cls.load(str(path), ml)


def _write(pkg, path):
    pkg.fn_path = str(path)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        if isinstance(pkg, MfUsgRch):
            pkg.write_file(check=False)
        else:
            pkg.write_file()
    return Path(path).read_text(), [str(x.message) for x in w]


def _written_records(text):
    """Period records (before '#') of a file written by FloPy."""
    return [
        ln.split("#")[0]
        for ln in text.splitlines()
        if "tress period" in ln or "dataset 5" in ln
    ]


def _norm(record, counter):
    """Flags as R (read, >= 0) or U (reuse, < 0); the count at index
    counter kept as is; words in upper case."""
    out = []
    for i, tok in enumerate(record.split()):
        if re.fullmatch(r"-?\d+", tok):
            v = int(tok)
            out.append(v if i == counter else ("R" if v >= 0 else "U"))
        else:
            out.append(tok.upper())
    return out


def _arrays(pkg, attrs):
    out = {}
    for a in attrs:
        t2d = getattr(pkg, a)
        out[a] = (sorted(t2d.transient_2ds), [t2d[k].array.copy() for k in range(NPER)])
    if isinstance(pkg, MfUsgEts):
        for i, (px, pm) in enumerate(zip(pkg.pxdp, pkg.petm)):
            for name, t2d in ((f"pxdp{i}", px), (f"petm{i}", pm)):
                out[name] = (
                    sorted(t2d.transient_2ds),
                    [t2d[k].array.copy() for k in range(NPER)],
                )
    return out


def _same_arrays(a, b):
    assert a.keys() == b.keys()
    for name in a:
        assert a[name][0] == b[name][0], name
        for x, y in zip(a[name][1], b[name][1]):
            np.testing.assert_array_equal(x, y, err_msg=name)


# ------------------------------------------------- N1: hand file round trip
_N1 = {
    "rch_rts": ("rch", lambda g: _rch(g, True), 1, 1),
    "rch_flow": ("rch", lambda g: _rch(g, False), 1, 0),
    "evt": ("evt", _evt, 3, 0),
    "ets": ("ets", _ets, 3, 0),
}


@pytest.mark.parametrize("grid", ["dis", "disu"])
@pytest.mark.parametrize("case", list(_N1))
def test_reuse_round_trip(function_tmpdir, case, grid):
    """A hand file that reuses data in period 2 (all of it) and period 3
    (part of it) is written with the same records: each flag reads or
    reuses as in the file and the counts are kept; the reloaded package has
    the same arrays, per period and in the same periods, as the loaded
    one."""
    p, build, counter, mcomp = _N1[case]
    cls, name, attrs = _PKG[p]
    text, recs = build(grid)
    ml = _model(function_tmpdir / "a", grid, mcomp=mcomp)
    path = function_tmpdir / "a" / name
    path.write_text(text)
    pkg = _load(cls, path, ml)
    out, _ = _write(pkg, function_tmpdir / "a" / ("w_" + name))
    expected = [_norm(r, counter) for r in recs]
    assert [_norm(r, counter) for r in _written_records(out)] == expected
    ml2 = _model(function_tmpdir / "b", grid, mcomp=mcomp)
    path2 = function_tmpdir / "b" / name
    path2.write_text(out)
    pkg2 = _load(cls, path2, ml2)
    _same_arrays(_arrays(pkg, attrs), _arrays(pkg2, attrs))
    # the arrays of each period are the ones of the hand file
    first = {"rch": "rech", "evt": "evtr", "ets": "evtr"}[p]
    t2d = getattr(pkg2, first)
    v1 = _R1 if p == "rch" else _EVTR1
    v2 = _R2 if p == "rch" else _EVTR2
    for k, v in enumerate([v1, v1, v2]):
        np.testing.assert_allclose(t2d[k].array.ravel(), v, rtol=1e-6)


# ------------------------------------- N2: IEVT / IETS count of a new model
def _new_pkg(ml, p, grid, nop):
    ievt = 0 if grid == "dis" else {0: np.arange(N).reshape(1, N)}
    if p == "evt":
        return MfUsgEvt(ml, nevtop=nop, surf=12.0, evtr=1.0e-3, exdp=5.0, ievt=ievt)
    return MfUsgEts(ml, netsop=nop, surf=12.0, evtr=1.0e-3, exdp=5.0, ievt=ievt)


@pytest.mark.parametrize("transport", ["flow", "bct"])
@pytest.mark.parametrize("nop", [1, 2, 3])
@pytest.mark.parametrize("grid", ["dis", "disu"])
@pytest.mark.parametrize("p", ["evt", "ets"])
def test_counter_new_model(function_tmpdir, p, grid, nop, transport):
    """NEVTOP / NETSOP 2: a period with ievt data writes NROW*NCOL on a
    structured grid (the array size on DISU); a later period without data
    writes -1 without transport and IEVT again with its full count with
    transport. Options 1 and 3 write no IEVT."""
    ml = _model(function_tmpdir, grid, mcomp=1 if transport == "bct" else 0)
    pkg = _new_pkg(ml, p, grid, nop)
    out, msgs = _write(pkg, function_tmpdir / f"w.{p}")
    recs = [_norm(r, 3) for r in _written_records(out)]
    assert not [m for m in msgs if "gwt2bndsu1" in m]
    if nop != 2:
        width = 3 if p == "ets" else 4
        assert [len(r) for r in recs] == [width] * NPER
        assert [r[:3] for r in recs] == [["R", "R", "R"]] + [["U", "U", "U"]] * 2
        return
    later = N if transport == "bct" else -1
    assert [r[:4] for r in recs] == [["R", "R", "R", N]] + [["U", "U", "U", later]] * 2
    blocks = out.count("INTERNAL") + out.count("CONSTANT")
    assert blocks == 4 + (2 if transport == "bct" else 0)


# -------------------------------- N3: the inievt / iniets keyword argument
def _ini(p):
    return "inievt" if p == "evt" else "iniets"


def _counts_text(p, n1, n3):
    """DIS, NEVTOP/NETSOP 2: count n1 in period 1, reuse in period 2, count
    n3 with IEVT read again in period 3."""
    if p == "evt":
        text = f"# EVT\n 2 50\n 0 0 0 {n1}\n"
    else:
        text = f"# ETS\n 2 50 0 1\n 0 0 0 {n1}\n"
    text += _blk(_SURF) + _blk(_EVTR1) + _blk(_EXDP) + _iblk([1] * N)
    text += " -1 -1 -1 -1\n" + f" -1 -1 -1 {n3}\n" + _iblk([1] * N)
    return text


@pytest.mark.parametrize("p", ["evt", "ets"])
def test_counter_kept_on_load(function_tmpdir, p):
    """A structured count read (1, 4) is kept per period, and so is the
    reuse; on DISU load keeps the reuse only."""
    cls, name, _ = _PKG[p]
    ml = _model(function_tmpdir, "dis")
    path = function_tmpdir / name
    path.write_text(_counts_text(p, 1, 4))
    pkg = _load(cls, path, ml)
    assert getattr(pkg, _ini(p)) == {0: 1, 1: -1, 2: 4}
    out, _ = _write(pkg, function_tmpdir / ("w_" + name))
    assert [_norm(r, 3)[3] for r in _written_records(out)] == [1, -1, 4]
    text, _ = (_evt if p == "evt" else _ets)("disu")
    ml = _model(function_tmpdir / "u", "disu")
    path = function_tmpdir / "u" / name
    path.write_text(text)
    pkg = _load(cls, path, ml)
    assert getattr(pkg, _ini(p)) == {1: -1, 2: -1}


_BAD_INI = {
    "disu_count": ("disu", {1: 3}, r"unstructured grid.*only takes values < 0"),
    "disu_zero": ("disu", {1: 0}, r"unstructured grid.*only takes values < 0"),
    "reuse_with_data": ("dis", {0: -1}, r"is given for stress period 1 but"),
    "count_without_data": ("dis", {1: 5}, r"in stress period 2 needs"),
    "period_out_of_range": ("dis", {3: -1}, r"stress period 3 not in 0\.\.2"),
    "not_int": ("dis", {1: 1.5}, r"is not an integer"),
}


@pytest.mark.parametrize("case", list(_BAD_INI))
@pytest.mark.parametrize("p", ["evt", "ets"])
def test_counter_rejected_before_writing(function_tmpdir, p, case):
    """ValueError before the file is opened (no file is left)."""
    grid, values, match = _BAD_INI[case]
    ml = _model(function_tmpdir, grid)
    pkg = _new_pkg(ml, p, grid, 2)
    setattr(pkg, _ini(p), values)
    path = function_tmpdir / f"w.{p}"
    pkg.fn_path = str(path)
    with pytest.raises(ValueError, match=match):
        pkg.write_file()
    assert not path.exists()


@pytest.mark.parametrize("transport", ["flow", "bct"])
@pytest.mark.parametrize("p", ["evt", "ets"])
def test_counter_above_ncpl(function_tmpdir, p, transport):
    """A structured count above NROW*NCOL: with transport ValueError before
    the file is opened (IEVT / IETS has NODLAY(1) positions and transport
    reads the first count, gwf2evt8u1.f :101, :137, gwf2ets8u1.f :98, :144,
    gwt2bndsu1.f :3177-3182, :3220-3225); without transport it is written
    as given (the flow reads NROW*NCOL cells whatever the count)."""
    ml = _model(function_tmpdir, "dis", mcomp=1 if transport == "bct" else 0)
    pkg = _new_pkg(ml, p, "dis", 2)
    setattr(pkg, _ini(p), {0: N + 2})
    path = function_tmpdir / f"w.{p}"
    if transport == "bct":
        pkg.fn_path = str(path)
        cite = "gwf2evt8u1.f :101, :137" if p == "evt" else "gwf2ets8u1.f :98, :144"
        with pytest.raises(ValueError, match=rf"above NROW\*NCOL = {N}.*{cite}"):
            pkg.write_file()
        assert not path.exists()
        return
    out, msgs = _write(pkg, path)
    recs = [_norm(r, 3) for r in _written_records(out)]
    assert [r[:4] for r in recs] == [["R", "R", "R", N + 2]] + [["U", "U", "U", -1]] * 2
    assert not [m for m in msgs if "gwt2bndsu1" in m]


@pytest.mark.parametrize("p", ["evt", "ets"])
def test_counter_argument_checked_when_built(function_tmpdir, p):
    cls = MfUsgEvt if p == "evt" else MfUsgEts
    opt = "nevtop" if p == "evt" else "netsop"
    ml = _model(function_tmpdir, "dis")
    with pytest.raises(ValueError, match=rf"{_ini(p)} needs {opt}=2"):
        cls(ml, **{opt: 1, _ini(p): {1: -1}})
    ml = _model(function_tmpdir / "u", "disu")
    with pytest.raises(ValueError, match=r"only takes values < 0"):
        cls(ml, **{opt: 2, _ini(p): {0: 5}})


# ------------------------------------------- N4: ETS DISU shape on reuse
def test_ets_disu_iets_reuse_shape(function_tmpdir):
    """DISU NETSOP 2 with NIETS = 3 (NODLAY = 5): a period that reuses IETS
    and reads ETSS reads NIETS values (gwf2ets8u1.f :250, :269)."""
    ml = _model(function_tmpdir, "disu")
    text = (
        "# ETS\n 2 50 0 1\n 3\n 0 0 0 3\n"
        + _blk([12.0, 13.0, 14.0])
        + _blk([1.0e-3] * 3)
        + _blk([5.0] * 3)
        + _iblk([2, 3, 4])
        + " 0 -1 -1 -1\n"
        + _blk([15.0, 16.0, 17.0])
        + " -1 -1 -1 -1\n"
    )
    (function_tmpdir / "t.ets").write_text(text)
    pkg = MfUsgEts.load(str(function_tmpdir / "t.ets"), ml)
    np.testing.assert_allclose(pkg.surf[1].array.ravel(), [15.0, 16.0, 17.0])
    np.testing.assert_array_equal(pkg.ievt[2].array.ravel(), [1, 2, 3])
    out, _ = _write(pkg, function_tmpdir / "w.ets")
    assert [_norm(r, 3)[:4] for r in _written_records(out)] == [
        ["R", "R", "R", 3],
        ["R", "U", "U", -1],
        ["U", "U", "U", -1],
    ]


# ----------------------------------------------- N5: transport warnings
@pytest.mark.parametrize("p", ["evt", "ets"])
def test_ievt_reuse_transport_warns(function_tmpdir, p):
    """With transport (the IETFACTOR / IESFACTOR field is written), a period
    that reuses IEVT / IETS, or a structured count below NROW*NCOL, gives a
    UserWarning with the periods; without transport it does not."""
    cls, name, _ = _PKG[p]
    cite = _EVT_CITE if p == "evt" else _ETS_CITE
    if p == "evt":
        text, _ = _evt("disu", header=" -1")
    else:
        text, _ = _ets("disu", netseg=1, factor="1.0")
    ml = _model(function_tmpdir / "u", "disu", mcomp=1)
    path = function_tmpdir / "u" / name
    path.write_text(text)
    pkg = _load(cls, path, ml)
    _, msgs = _write(pkg, function_tmpdir / "u" / ("w_" + name))
    hit = [m for m in msgs if re.search(cite, m)]
    assert len(hit) == 1 and re.search(r"stress period 2, 3\b", hit[0]), msgs
    # structured count 1 with transport
    ml = _model(function_tmpdir / "s", "dis", mcomp=1)
    head = " -1" if p == "evt" else " 0 1 1\n 1.0"
    text = _counts_text(p, 1, 5).replace(
        "# EVT\n 2 50\n" if p == "evt" else "# ETS\n 2 50 0 1\n",
        f"# EVT\n 2 50{head}\n" if p == "evt" else f"# ETS\n 2 50{head}\n",
    )
    path = function_tmpdir / "s" / name
    path.write_text(text)
    pkg = _load(cls, path, ml)
    _, msgs = _write(pkg, function_tmpdir / "s" / ("w_" + name))
    hit = [m for m in msgs if re.search(cite, m)]
    assert len(hit) == 1 and re.search(r"below NROW\*NCOL", hit[0]), msgs
    assert re.search(r"stress period 1\b", hit[0]) and "stress period 2" in hit[0]
    # flow only: no warning
    ml = _model(function_tmpdir / "f", "dis")
    path = function_tmpdir / "f" / name
    path.write_text(_counts_text(p, 1, 5))
    pkg = _load(cls, path, ml)
    _, msgs = _write(pkg, function_tmpdir / "f" / ("w_" + name))
    assert not [m for m in msgs if "gwt2bndsu1" in m]


# ------------------- N7 (D3): DISU, RECH reused while IRCH changes size
def _sg_text(n1, n2, read2=False):
    """DISU NRCHOP 2, flow only: period 1 reads RECH and IRCH of n1 nodes,
    period 2 reads IRCH of n2 nodes and reuses RECH (or reads RECH of n2
    values, read2), period 3 reuses both."""
    rech = [(k + 1) * 1.0e-3 for k in range(N)]
    p2 = f" 0 {n2}\n" + _blk(rech[::-1][:n2]) if read2 else f" -1 {n2}\n"
    return (
        f"# RCH\n 2 50\n {N}\n 0 {n1}\n"
        + _blk(rech[:n1])
        + _iblk(range(1, n1 + 1))
        + p2
        + _iblk(range(1, n2 + 1))
        + " -1 -1\n"
    )


def test_rch_disu_rech_reuse_irch_shrinks(function_tmpdir):
    """IRCH of 5 nodes then 3 with RECH reused: USG-T takes the first 3
    values of the RECH read (probe S-G, both engines); FloPy writes the
    reuse."""
    ml = _model(function_tmpdir, "disu")
    (function_tmpdir / "t.rch").write_text(_sg_text(5, 3))
    rch = _load(MfUsgRch, function_tmpdir / "t.rch", ml)
    out, _ = _write(rch, function_tmpdir / "w.rch")
    assert [_norm(r, 1) for r in _written_records(out)] == [
        ["R", 5],
        ["U", 3],
        ["U", -1],
    ]


def test_rch_disu_rech_reuse_irch_grows_rejected(function_tmpdir):
    """IRCH of 3 nodes then 5 with RECH reused: USG-T would take the
    recharge of nodes 4 and 5 from RECH positions never read
    (gwf2rch8u1.f :151); ValueError before the file is opened."""
    ml = _model(function_tmpdir, "disu")
    (function_tmpdir / "t.rch").write_text(_sg_text(3, 5))
    rch = _load(MfUsgRch, function_tmpdir / "t.rch", ml)
    rch.fn_path = str(function_tmpdir / "w.rch")
    with pytest.raises(ValueError, match=r"5 nodes but RECH is reused with 3"):
        rch.write_file(check=False)
    assert not (function_tmpdir / "w.rch").exists()


def _sg3_text(mode="flow", p1=(4.0e-3, 5.0e-3)):
    """DISU NRCHOP 2: periods 1 and 2 read RECH and IRCH of 5 and 3 nodes,
    period 3 reads IRCH of 5 nodes and reuses RECH (-1 5): USG-T takes RECH
    positions 1-3 from period 2 and 4-5 from period 1 (gwf2rch8u1.f :151,
    :318). p1: RECH of nodes 4 and 5 in period 1. mode conc: CONC, MCOMP 1
    and INCONC in every period; rts: RTS with 2 zones read in period 1."""
    head = {"flow": " 2 50\n", "conc": " 2 50 CONC\n", "rts": " 2 50 RTS 2\n"}
    text = "# RCH\n" + head[mode] + f" {N}\n" + (" 1\n" if mode == "conc" else "")
    inconc = " INCONC" if mode == "conc" else ""
    text += f" 0 {N}" + (" INRCHZONES 2" if mode == "rts" else "") + inconc
    text += "\n" + _blk([1.0e-3, 2.0e-3, 3.0e-3, *p1]) + _iblk(range(1, N + 1))
    text += _iblk(_ZN) if mode == "rts" else ""
    text += _blk([2.0] * N) if mode == "conc" else ""
    text += f" 0 3{inconc}\n" + _blk([6.0e-3, 7.0e-3, 8.0e-3]) + _iblk([1, 2, 3])
    text += _blk([3.0] * 3) if mode == "conc" else ""
    text += f" -1 {N}{inconc}\n" + _iblk(range(1, N + 1))
    return text + (_blk([4.0] * N) if mode == "conc" else "")


@pytest.mark.parametrize("mode", ["flow", "conc", "rts"])
def test_rch_disu_rech_reuse_earlier_positions(function_tmpdir, mode):
    """H1: IRCH of 5, 3 and 5 nodes with RECH read in periods 1 (5 values)
    and 2 (3 values) and reused in period 3, where USG-T takes RECH
    positions 4 and 5 from period 1: FloPy writes the same records and the
    reloaded package has the same RECH and IRCH."""
    mcomp = 1 if mode == "conc" else 0
    ml = _model(function_tmpdir / "a", "disu", mcomp=mcomp)
    (function_tmpdir / "a" / "t.rch").write_text(_sg3_text(mode))
    rch = _load(MfUsgRch, function_tmpdir / "a" / "t.rch", ml)
    out, _ = _write(rch, function_tmpdir / "a" / "w.rch")
    assert [_norm(r, 1)[:2] for r in _written_records(out)] == [
        ["R", 5],
        ["R", 3],
        ["U", 5],
    ]
    ml2 = _model(function_tmpdir / "b", "disu", mcomp=mcomp)
    (function_tmpdir / "b" / "t.rch").write_text(out)
    rch2 = _load(MfUsgRch, function_tmpdir / "b" / "t.rch", ml2)
    _same_arrays(_arrays(rch, ["rech", "irch"]), _arrays(rch2, ["rech", "irch"]))
    assert sorted(rch2.rech.transient_2ds) == [0, 1]


def test_rch_disu_rech_reuse_positions_never_read_rejected(function_tmpdir):
    """RECH read with 4 values and then 3, IRCH of 5 nodes with RECH reused:
    no RECH read set position 5 (gwf2rch8u1.f :151, :318); ValueError,
    with the most values read, before the file is opened."""
    ml = _model(function_tmpdir, "disu")
    text = "# RCH\n 2 50\n 5\n 0 4\n" + _blk([1.0e-3] * 4) + _iblk([1, 2, 3, 4])
    text += " 0 3\n" + _blk([2.0e-3] * 3) + _iblk([1, 2, 3])
    (function_tmpdir / "t.rch").write_text(text + " -1 5\n" + _iblk(range(1, 6)))
    rch = _load(MfUsgRch, function_tmpdir / "t.rch", ml)
    rch.fn_path = str(function_tmpdir / "w.rch")
    with pytest.raises(ValueError, match=r"5 nodes but RECH is reused with 4 "):
        rch.write_file(check=False)
    assert not (function_tmpdir / "w.rch").exists()


# ------------------------- N6 (R-001): what the upstream classes load
def _r001_case(p, form, grid):
    """Package text, extra files and name-file lines of a flow-only file
    that the upstream class loads: NRCHOP 3 / NEVTOP 2, reused in periods 2
    and 3. PARAMETER: one parameter (PARVAL 2.0, NONE ALL) for RECH / EVTR."""
    files, extra = {}, ""
    if p == "rch":
        head, rec, reuse = "# RCH\n 3 50\n", " 0\n", " -1\n"
        arrays = [_blk(_R1)]
    else:
        head = "# EVT\n 2 50\n" + (f" {N}\n" if grid == "disu" else "")
        rec, reuse = f" 0 0 0 {N}\n", " -1 -1 -1 -1\n"
        ievt = [1] * N if grid == "dis" else list(range(1, N + 1))
        arrays = [_blk(_SURF), _blk(_EVTR1), _blk(_EXDP), _iblk(ievt)]
    controls = [a.split("\n", 1)[0] for a in arrays]
    data = [a.split("\n", 1)[1] for a in arrays]
    if form == "plain":
        body = rec + "".join(arrays)
    elif form == "openclose":
        files = {f"a{i}.dat": d for i, d in enumerate(data)}
        body = rec + "".join(
            c.replace("INTERNAL", f"OPEN/CLOSE a{i}.dat") + "\n"
            for i, c in enumerate(controls)
        )
    elif form == "external":
        files = {f"a{i}.dat": d for i, d in enumerate(data)}
        extra = "".join(f"DATA {61 + i} a{i}.dat\n" for i in range(len(data)))
        body = rec + "".join(
            c.replace("INTERNAL", f"EXTERNAL {61 + i}") + "\n"
            for i, c in enumerate(controls)
        )
    elif p == "rch":
        head = "# RCH\nPARAMETER 1\n 3 50\n RP1 RCH 2.0 1\n NONE ALL\n"
        body = " 1\n RP1\n"
    else:
        head = "# EVT\nPARAMETER 1\n" + head[len("# EVT\n") :]
        head += " EP1 EVT 2.0 1\n NONE ALL\n"
        body = f" 0 1 0 {N}\n" + arrays[0] + " EP1\n" + arrays[2] + arrays[3]
    return head + body + reuse + reuse, files, extra


def _r001_model(ws, grid, p, text, files, extra):
    ml = _model(ws, grid)
    MfUsgBas(ml, ibound=1, strt=10.0)
    ml.write_input()
    ext = "rch" if p == "rch" else "evt"
    (Path(ws) / f"t.{ext}").write_text(text)
    for fname, body in files.items():
        (Path(ws) / fname).write_text(body)
    with open(Path(ws) / "t.nam", "a") as f:
        f.write(f"{p.upper()} 87 t.{ext}\n" + extra)
    return Path(ws) / "t.nam"


@pytest.mark.parametrize("form", ["plain", "openclose", "external", "parameter"])
@pytest.mark.parametrize("grid", ["dis", "disu"])
@pytest.mark.parametrize("p", ["rch", "evt"])
def test_reuse_loads_like_upstream(function_tmpdir, p, grid, form):
    """R-001: MfUsgRch / MfUsgEvt (the registry classes) load the same
    arrays per stress period as the upstream ModflowRch / ModflowEvt, with
    reuse, OPEN/CLOSE, EXTERNAL and PARAMETER, on DIS and DISU."""
    text, files, extra = _r001_case(p, form, grid)
    nam_r = _r001_model(function_tmpdir / "r", grid, p, text, files, extra)
    nam_u = _r001_model(function_tmpdir / "u", grid, p, text, files, extra)
    m = MfUsg.load(nam_r.name, model_ws=str(nam_r.parent), check=False, forgive=False)
    pkg = m.get_package(p.upper())
    assert type(pkg) is (MfUsgRch if p == "rch" else MfUsgEvt)
    mu = MfUsg.load(
        nam_u.name,
        model_ws=str(nam_u.parent),
        check=False,
        forgive=False,
        load_only=["dis" if grid == "dis" else "disu", "bas6"],
    )
    ext = parsenamefile(str(nam_u), mu.mfnam_packages, verbose=False)
    upcls = ModflowRch if p == "rch" else ModflowEvt
    try:
        item = next(v for v in ext.values() if v.filetype == p.upper())
        kw = {"check": False} if p == "rch" else {}
        upkg = upcls.load(item.filehandle, mu, ext_unit_dict=ext, **kw)
    finally:
        for v in ext.values():
            if v.filehandle is not None and not v.filehandle.closed:
                v.filehandle.close()
    attrs = ["rech"] if p == "rch" else ["surf", "evtr", "exdp", "ievt"]
    for a in attrs:
        for k in range(NPER):
            np.testing.assert_array_equal(
                getattr(pkg, a)[k].array, getattr(upkg, a)[k].array, err_msg=a
            )
    first = "rech" if p == "rch" else "evtr"
    v = _R1 if p == "rch" else _EVTR1
    if form == "parameter":
        v = [2.0] * N
    for k in range(NPER):
        np.testing.assert_allclose(getattr(pkg, first)[k].array.ravel(), v, rtol=1e-6)


# ---------------------------------------------------- engine controls
def _exe_model(ws, grid, mcomp=1, atsa=False, idisp=0, conc=1.0):
    """_model with BAS, LPF, SMS, CHD in cell 1 and OC, written; the
    package file is added to the name file by the caller."""
    ml = _model(ws, grid, mcomp=mcomp, idisp=idisp, conc=conc)
    MfUsgBas(ml, ibound=1, strt=10.0)
    MfUsgLpf(ml, laytyp=0, hk=1.0, vka=1.0, ss=1.0e-3, ipakcb=50)
    MfUsgSms(ml, linmeth=1)
    chd = [[0, 0, 0, 10.0, 10.0]] if grid == "dis" else [[0, 10.0, 10.0]]
    ModflowChd(ml, stress_period_data={0: chd})
    act = ["save head", "save budget", "print budget"]
    if mcomp:
        act.append("save concentration")
    if atsa:
        MfUsgOc(ml, atsa=1, stress_period_data={(k, 0): act for k in range(NPER)})
    else:
        spd = {(k, s): act for k in range(NPER) for s in range(2)}
        MfUsgOc(ml, stress_period_data=spd)
    ml.write_input()
    return ml


_NAM = {"rch": "RCH 87 t.rch", "evt": "EVT 88 t.evt", "ets": "ETS 89 t.ets"}


def _case_dir(ws, p, grid, text, rts=False, **kw):
    """Model directory with the package file text (and the RTS file)."""
    ml = _exe_model(ws, grid, atsa=rts, **kw)
    _, name, _ = _PKG[p]
    (Path(ws) / name).write_text(text)
    lines = [_NAM[p]]
    if rts:
        (Path(ws) / "rech.rts").write_text(_RTS4)
        lines.append("RTS 86 rech.rts")
    with open(Path(ws) / "t.nam", "a") as f:
        f.write("\n".join(lines) + "\n")
    return ml


def _flopy_dir(ws, p, grid, text, **kw):
    """The hand file loaded and written again by FloPy, in its own model."""
    ml = _case_dir(ws, p, grid, text, **kw)
    cls, name, _ = _PKG[p]
    pkg = _load(cls, Path(ws) / name, ml)
    out, _ = _write(pkg, Path(ws) / name)
    return out


def _run(ws):
    ws = Path(ws)
    ok, buff = run_model(USGT_EXE, "t.nam", model_ws=str(ws), silent=True, report=True)
    (ws / "engine_stdout.txt").write_text("\n".join(str(b) for b in buff))
    assert ok and any("normal termination" in str(b).lower() for b in buff)
    out = {e: (ws / f"t.{e}").read_bytes() for e in ("hds", "cbc", "con")
           if (ws / f"t.{e}").exists()}  # fmt: skip
    assert out["hds"]
    return out


def _records(b, grid):
    """Float records of a USG-T binary head or concentration file."""
    out, i = [], 0
    while i < len(b):
        a, c = np.frombuffer(b, "<i4", 2, i + 32)
        n = int(a * c) if grid == "dis" else int(c - a + 1)
        out.append(np.frombuffer(b, "<f4", n, i + 44).copy())
        i += 44 + 4 * n
    return out


def _m1_text(p, grid, changed=False):
    """Hand files of M1 (transport with MCOMP=1): RCH NRCHOP 2 CONC RTS,
    EVT NEVTOP 2 (IETFACTOR -1), ETS NETSOP 2 (NETSOP 1 on DIS, see the
    module docstring) with ESFACTOR 1. RCH reuses RECH and IRCH in periods 2
    and 3: the RTS record in effect at the start of period 3 is not the one
    RECH last took (glo2basu1.f :3342-3358, gwf2rch8u1.f :429-442), so
    reading RECH again there changes the flow. changed: period 2 reads the
    rate again with other values."""
    if p == "rch":
        text, recs = _rch(grid, True)
        text = text.replace(" 0 -1\n" + _blk(_R2), " -1 -1\n")
        if changed:
            text = text.replace(" -1 -1\n", " 0 -1\n" + _blk(_R2), 1)
    elif p == "evt":
        text, recs = _evt(grid, header=" -1")
    else:
        text, recs = _ets(
            grid, netseg=1, factor="1.0", netsop=1 if grid == "dis" else 2
        )
    if changed and p != "rch":
        reuse = recs[1] + "\n"
        text = text.replace(reuse, recs[2] + "\n" + _blk([4.0e-3] * N), 1)
    return text


@requires_usgt
@pytest.mark.parametrize("grid", ["dis", "disu"])
@pytest.mark.parametrize("p", ["rch", "evt", "ets"])
def test_usgt_exe_reuse_matches_hand(function_tmpdir, p, grid):
    """M1: the file FloPy writes after loading a hand file with reuse gives
    the same heads, budget and concentrations as the hand file; reading the
    rate again in the reused period changes them."""
    rts = p == "rch"
    hand = _m1_text(p, grid)
    _case_dir(function_tmpdir / "h", p, grid, hand, rts=rts)
    _flopy_dir(function_tmpdir / "w", p, grid, hand, rts=rts)
    _case_dir(function_tmpdir / "x", p, grid, _m1_text(p, grid, True), rts=rts)
    rh = _run(function_tmpdir / "h")
    rw = _run(function_tmpdir / "w")
    rx = _run(function_tmpdir / "x")
    assert rw == rh
    assert rx["hds"] != rh["hds"] or rx["con"] != rh["con"]


def _m2_text(n):
    """DIS EVT NEVTOP 2, IETFACTOR 1 (ETFACTOR 1.0): count n in every period,
    IEVT read in every period, SURF/EVTR/EXDP reused after period 1."""
    ievt = _iblk([1] * N)
    text = f"# EVT\n 2 50 1\n 1.00e+00\n 0 0 0 {n}\n"
    text += _blk([12.0] * N) + _blk([1.0e-3] * N) + _blk([5.0] * N) + ievt
    return text + f" -1 -1 -1 {n}\n{ievt}" * (NPER - 1)


@requires_usgt
def test_usgt_exe_counter_structured(function_tmpdir):
    """M2: a new structured EVT model with NEVTOP 2 and transport (one
    layer, MCOMP=1) gives the result of a hand file with INIEVT = NROW*NCOL;
    a hand file with INIEVT = 1 gives other concentrations."""
    ml = _exe_model(function_tmpdir / "w", "dis")
    pkg = MfUsgEvt(
        ml,
        nevtop=2,
        ipakcb=50,
        surf=12.0,
        evtr=1.0e-3,
        exdp=5.0,
        ievt=0,
        ietfactor=1,
        etfactor=1.0,
    )
    out, _ = _write(pkg, function_tmpdir / "w" / "t.evt")
    with open(function_tmpdir / "w" / "t.nam", "a") as f:
        f.write(_NAM["evt"] + "\n")
    _case_dir(function_tmpdir / "h", "evt", "dis", _m2_text(N))
    _case_dir(function_tmpdir / "x", "evt", "dis", _m2_text(1))
    rh = _run(function_tmpdir / "h")
    rw = _run(function_tmpdir / "w")
    rx = _run(function_tmpdir / "x")
    assert rw == rh
    assert rx["con"] != rh["con"]


@requires_usgt
def test_usgt_exe_rch_structured_irchconc_10(function_tmpdir):
    """M3: structured, one layer, MCOMP=2 with IDISP=1, IRCHCONC 1 0,
    NRCHOP 2 with RECH and IRCH reused in periods 2-3: FloPy gives the
    result of the hand file; another concentration of component 1 changes
    it; component 2 gets no mass."""

    def text(c):
        return (
            "# RCH\n 2 50 CONC\n 1 0\n 0 5 INCONC\n"
            + _blk(_R1)
            + _iblk([1] * N)
            + _blk([c] * N)
            + " -1 -1\n -1 -1\n"
        )

    kw = {"mcomp": 2, "idisp": 1, "conc": 0.0}
    _case_dir(function_tmpdir / "h", "rch", "dis", text(2.0), **kw)
    _flopy_dir(function_tmpdir / "w", "rch", "dis", text(2.0), **kw)
    _case_dir(function_tmpdir / "x", "rch", "dis", text(4.0), **kw)
    rh = _run(function_tmpdir / "h")
    rw = _run(function_tmpdir / "w")
    rx = _run(function_tmpdir / "x")
    assert rw == rh
    assert rx["con"] != rh["con"]
    recs = _records(rh["con"], "dis")
    assert max(float(r.max()) for r in recs[0::2]) > 0.0
    assert max(float(np.abs(r).max()) for r in recs[1::2]) == 0.0


@requires_usgt
@pytest.mark.parametrize("nop", [1, 3])
@pytest.mark.parametrize("p", ["rch", "evt", "ets"])
def test_usgt_exe_reuse_options_1_3(function_tmpdir, p, nop):
    """M4 (R-004): NRCHOP / NEVTOP / NETSOP 1 and 3 on DISU with transport
    and reuse: the file FloPy writes gives the result of the hand file."""
    if p == "rch":
        hand, _ = _rch("disu", True, nrchop=nop)
    elif p == "evt":
        hand, _ = _evt("disu", header=" -1", nevtop=nop)
    else:
        hand, _ = _ets("disu", netseg=1, factor="1.0", netsop=nop)
    rts = p == "rch"
    _case_dir(function_tmpdir / "h", p, "disu", hand, rts=rts)
    _flopy_dir(function_tmpdir / "w", p, "disu", hand, rts=rts)
    assert _run(function_tmpdir / "w") == _run(function_tmpdir / "h")


@requires_usgt
def test_usgt_exe_rch_disu_rech_reuse_irch_shrinks(function_tmpdir):
    """M5 (D3): DISU flow only, IRCH of 5 nodes then 3 with RECH reused: the
    file FloPy writes gives the result of the hand file; reading RECH in
    period 2 with other values changes it."""
    _case_dir(function_tmpdir / "h", "rch", "disu", _sg_text(5, 3), mcomp=0)
    _flopy_dir(function_tmpdir / "w", "rch", "disu", _sg_text(5, 3), mcomp=0)
    _case_dir(function_tmpdir / "x", "rch", "disu", _sg_text(5, 3, True), mcomp=0)
    rh = _run(function_tmpdir / "h")
    assert _run(function_tmpdir / "w") == rh
    assert _run(function_tmpdir / "x")["hds"] != rh["hds"]


def _rch_rates(ws):
    """Recharge rate in (listing) at the end of each time step, by stress
    period."""
    rates, kper = {}, None
    for ln in (Path(ws) / "t.list").read_text().splitlines():
        if "VOLUMETRIC BUDGET FOR ENTIRE MODEL" in ln:
            kper = int(ln.split()[-1])
        elif kper and "RECHARGE =" in ln:
            rates.setdefault(kper, []).append(float(ln.split()[-1]))
            kper = None
    return rates


@requires_usgt
@pytest.mark.parametrize("mode", ["flow", "conc", "rts"])
def test_usgt_exe_rch_disu_rech_reuse_earlier_positions(function_tmpdir, mode):
    """H1: IRCH of 5, 3 and 5 nodes, RECH read in periods 1 and 2 and reused
    in period 3: the file FloPy writes gives the result of the hand file,
    and the recharge of period 3 changes with the RECH of nodes 4 and 5
    read in period 1 while the one of period 2 does not."""
    kw = {"mcomp": 1 if mode == "conc" else 0, "rts": mode == "rts"}
    other = _sg3_text(mode, (9.0e-3, 1.0e-2))
    _case_dir(function_tmpdir / "h", "rch", "disu", _sg3_text(mode), **kw)
    _flopy_dir(function_tmpdir / "w", "rch", "disu", _sg3_text(mode), **kw)
    _case_dir(function_tmpdir / "x", "rch", "disu", other, **kw)
    rh = _run(function_tmpdir / "h")
    assert _run(function_tmpdir / "w") == rh
    _run(function_tmpdir / "x")
    qh = _rch_rates(function_tmpdir / "h")
    qx = _rch_rates(function_tmpdir / "x")
    assert qx[2] == qh[2]
    assert qx[3] != qh[3]
    if mode != "rts":
        # node 1 is CHD (no recharge): 1.5 from positions 2-3 of period 2,
        # and in period 3 also 0.9 from positions 4-5 of period 1
        np.testing.assert_allclose(qh[2], 1.5)
        np.testing.assert_allclose(qh[3], 2.4)
