"""LAK with transport and its options, as USG-Transport 2.8.1 reads them
(gwf2lak7u1.f GWF2LAK7U1AR and GWF2LAK7U1RPS, mfusg.f, gwt2bndsu1.f).

- NSOL is always 1 (mfusg.f:68): the engine reads one CLAKE per lake in data
  set 3 and one data set 9b line per lake, and indexes CLAKE(:,ICOMP) for
  every mobile component and the temperature (gwt2bndsu1.f:4056, 4096), so
  with MCOMP + IHEAT > 1 the other components use memory outside CLAKE.
- TRANSPORTBOUNDARY with BCT is undefined behaviour in USG-T (RMASLAK=0. at
  gwt2bndsu1.f:4153, a pointer allocated only without the option,
  gwf2lak7u1.f:201-204). The macOS arm64 executables (MODFLOW-ORG/mfusgt
  v2.8.1 release, local builds of 2.8.1 and 2.7.0) stop with SIGSEGV in
  GWT2LAK1BD; the Windows and Linux x86_64 executables of that 2.8.1
  release end normally, with results not verified. Other builds, including
  the one the engine author distributes, were not measured. FloPy warns
  (ENG-LAK-1) and does not reject it; no test here runs it. Without BCT
  the option is ignored (gwf2lak7u1.f:101-106).
- TABLEINPUT with transport in the lake: LAKTAB is not read in data set 3
  (gwf2lak7u1.f:533-544) and the tables are read from unit 0 (:571-584).
- NSSITR and SSCNCR follow THETA when ITRSS <= 0 (gwf2lak7u1.f:123-141);
  every period TRTOSS gives ITRSS=-1 in 2.8.1 (glo2basu1.f:857-866). With
  THETA < 0 in fixed format SURFDEPTH may be left blank (:154-161).

The executable tests use a one-layer DIS model (IDISP=0, MCOMP=1) built by
FloPy, with the LAK file written by hand from the Fortran or by FloPy.
"""

import gc
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

from autotest.usgt_exe import USGT_EXE, requires_usgt
from flopy.mfusg import (
    MfUsg,
    MfUsgBas,
    MfUsgBct,
    MfUsgDis,
    MfUsgLak,
    MfUsgLpf,
    MfUsgOc,
    MfUsgSms,
)
from flopy.modflow import ModflowChd, ModflowDis
from flopy.utils.mfreadnam import parsenamefile

# ---------------------------------------------------------------------------
# input/output helpers (3x3 grid, lake in the centre cell)
# ---------------------------------------------------------------------------

_ARR3 = "INTERNAL 1 (FREE) -1\n0 0 0\n0 1 0\n0 0 0\nCONSTANT 0.1\n"
_FLUX = {0: {0: [0.01, 0.0, 0.0, 0.0]}}


def _model(ws, name, steady=(False,), trtoss=None, free=True, mcomp=0, iheat=0):
    """Model with a 3x3 one-layer MfUsgDis and the BCT counts set by hand."""
    m = MfUsg(structured=True, model_ws=str(ws), modelname=name)
    MfUsgDis(
        m,
        nlay=1,
        nrow=3,
        ncol=3,
        nper=len(steady),
        perlen=1.0,
        nstp=1,
        steady=list(steady),
        trtoss=trtoss,
    )
    m.free_format_input = free
    if mcomp:
        m.itrnsp = 1
        m.mcomp = mcomp
        m.iheat = iheat
    return m


def _grids():
    lakarr = np.zeros((1, 3, 3), dtype=int)
    lakarr[0, 1, 1] = 1
    return {0: lakarr}, {0: np.full((1, 3, 3), 0.1)}


def _lak(model, **kw):
    lakarr, bdlknc = _grids()
    base = {
        "nlakes": 1,
        "stages": 8.0,
        "lakarr": lakarr,
        "bdlknc": bdlknc,
        "flux_data": _FLUX,
    }
    base.update(kw)
    return MfUsgLak(model, **base)


def _hand(opts, ds2, ds3, ds9b=None, nper=1):
    """LAK file written by hand from gwf2lak7u1.f (free format)."""
    text = "# hand-written LAK (gwf2lak7u1.f, USG-T 2.8.1)\n"
    text += f"{opts}\n1 0\n{ds2}\n{ds3}\n1 1 0\n{_ARR3}0\n0.01 0.0 0.0 0.0\n"
    if ds9b is not None:
        text += f"{ds9b}\n"
    text += "-1 -1 0\n" * (nper - 1)
    return text


def _fix(fmt, *values):
    return "".join(format(v, fmt) for v in values)


def _hand_fixed(ds2, ds3, nper=1):
    """LAK file written by hand from gwf2lak7u1.f (fixed format, no
    transport): (2I10), data set 2, data set 3, (3I10), (I5), (6F10.4)."""
    text = "# hand-written fixed-format LAK (gwf2lak7u1.f, USG-T 2.8.1)\n\n"
    text += _fix(">10d", 1, 0) + f"\n{ds2}\n{ds3}\n" + _fix(">10d", 1, 1, 0)
    text += f"\n{_ARR3}" + _fix(">5d", 0) + "\n"
    text += _fix(">10.4f", 0.01, 0.0, 0.0, 0.0) + "\n"
    text += (_fix(">10d", -1, -1, 0) + "\n") * (nper - 1)
    return text


def _write(ws, text, name="in.lak"):
    path = Path(ws) / name
    path.write_text(text, encoding="ascii")
    return path


def _lines(lak):
    """Write the package; return its lines after the heading."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lak.write_file()
    return Path(lak.fn_path).read_text(encoding="ascii").splitlines()[1:]


def _quiet(func, *args, **kwargs):
    """Call func and return (result, list of warning messages)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = func(*args, **kwargs)
    return out, [str(x.message) for x in w]


# ---------------------------------------------------------------------------
# guards: engine defects (probes in the O12-B evidence, USG-T 2.8.1 and 2.7.0)
# ---------------------------------------------------------------------------


# Written by the base f56218d0 (EVID g2b/gen_tb.py); the warning keeps it.
_TB_BCT = (
    "TRANSPORTBOUNDARY \n"
    "1 0 \n"
    "-1.0 0 0.0 0.0 \n"
    "8.0 100.0 \n"
    "1 1 0   # Stress period 1\n"
    "INTERNAL               1     (3I10) -1 #lakarr__period1 layer 1       \n"
    "         0         0         0\n"
    "         0         1         0\n"
    "         0         0         0\n"
    "INTERNAL               1   (3E15.6) -1 #bdlknc__period1 layer 1       \n"
    "   1.000000E-01   1.000000E-01   1.000000E-01\n"
    "   1.000000E-01   1.000000E-01   1.000000E-01\n"
    "   1.000000E-01   1.000000E-01   1.000000E-01\n"
    "0   # Data set 7\n"
    "0.01 0.0 0.0 0.0   # Data set 9a\n"
    "100.0   # Data set 9b\n"
    "-1 -1 0   # Stress period 2\n"
)


def _tb_bct_warning(msgs):
    """The ENG-LAK-1 warning: names the option and the engine versions."""
    return any(
        "TRANSPORTBOUNDARY" in s and "ENG-LAK-1" in s and "2.8.1" in s and "2.7.0" in s
        for s in msgs
    )


def test_lak_transportboundary_with_bct_warns(function_tmpdir):
    """TRANSPORTBOUNDARY with BCT and MCOMP + IHEAT = 1 is undefined
    behaviour in USG-T (RMASLAK=0. at gwt2bndsu1.f:4153 on a pointer
    allocated only without the option, gwf2lak7u1.f:201-204); whether the
    run stops depends on the executable. FloPy warns (ENG-LAK-1) and writes
    the file as before."""
    m = _model(function_tmpdir, "tb", steady=(False, False), mcomp=1)
    lak, msgs = _quiet(
        _lak,
        m,
        transportboundary=True,
        clake=[[100.0]],
        conc_data={0: {(0, 0): 100.0}},
    )
    assert _tb_bct_warning(msgs), msgs
    assert m.get_package("LAK") is lak
    assert "\n".join(_lines(lak)) + "\n" == _TB_BCT


def test_lak_transportboundary_with_bct_load_warns(function_tmpdir):
    """The file FloPy writes for TRANSPORTBOUNDARY with BCT loads as before,
    with the ENG-LAK-1 warning."""
    path = _write(function_tmpdir, "# LAK\n" + _TB_BCT)
    m = _model(function_tmpdir, "tbl", steady=(False, False), mcomp=1)
    lak, msgs = _quiet(MfUsgLak.load, str(path), m)
    assert _tb_bct_warning(msgs), msgs
    assert lak.transportboundary
    assert [float(x) for x in np.ravel(lak.clake)] == [100.0]
    lak.fn_path = str(Path(function_tmpdir) / "out.lak")
    lines = _lines(lak)
    assert lines[:4] == _TB_BCT.splitlines()[:4]
    assert lines[-2:] == _TB_BCT.splitlines()[-2:]


def test_lak_transportboundary_with_bct_load_fortran_form(function_tmpdir):
    """The c05 file: with TRANSPORTBOUNDARY data set 3 has no CLAKE
    (ILKTRNSPT=0, gwf2lak7u1.f:89-90, 501-526) and data set 9b one CLAKE per
    lake (:1060-1065). It loads like the FloPy form, which writes a CLAKE
    in data set 3 that the engine does not read (here 0.0, the default)."""
    texts = {
        "hand": _hand("TRANSPORTBOUNDARY", "1.0", "8.0", "100.0"),
        "flopy": _hand("TRANSPORTBOUNDARY", "1.0", "8.0 0.0", "100.0"),
    }
    out = {}
    for name, text in texts.items():
        ws = Path(function_tmpdir) / name
        ws.mkdir()
        path = _write(ws, text)
        lak, msgs = _quiet(MfUsgLak.load, str(path), _model(ws, name, mcomp=1))
        assert _tb_bct_warning(msgs), msgs
        assert lak.transportboundary
        assert lak.conc_data[0][(0, 0)] == 100.0
        out[name] = _lines(lak)
    assert out["hand"] == out["flopy"]
    assert out["hand"][3] == "8.0 0.0 "
    assert out["hand"][-1] == "100.0   # Data set 9b"


_TAB_TB = {
    "options": ["TABLEINPUT"],
    "tab_files": ["lake1.tab"],
    "tab_units": [71],
    "transportboundary": True,
    "clake": [[100.0]],
    "conc_data": {0: {(0, 0): 100.0}},
}


def _hand_tab_tb(free):
    """TABLEINPUT + TRANSPORTBOUNDARY written by hand from gwf2lak7u1.f:
    data set 3 is STAGES LAKTAB, no CLAKE (ILKTRNSPT=0, :501-518), and data
    set 9b one CLAKE per lake (:1060-1065)."""
    if free:
        return _hand("TABLEINPUT TRANSPORTBOUNDARY", "1.0", "8.0 71", "100.0")
    text = "# hand-written fixed-format LAK (gwf2lak7u1.f, USG-T 2.8.1)\n"
    text += "TABLEINPUT TRANSPORTBOUNDARY\n" + _fix(">10d", 1, 0) + "\n"
    text += _fix(">10.2f", 1.0) + "\n" + _fix(">10.4f", 8.0) + _fix(">5d", 71)
    text += "\n" + _fix(">10d", 1, 1, 0) + f"\n{_ARR3}" + _fix(">5d", 0) + "\n"
    text += _fix(">10.4f", 0.01, 0.0, 0.0, 0.0) + "\n" + _fix(">10.4f", 100.0)
    return text + "\n"


@pytest.mark.parametrize("free", [True, False], ids=["free", "fixed"])
def test_lak_tableinput_transportboundary_with_bct_writes_fortran_form(
    function_tmpdir, free
):
    """TABLEINPUT + TRANSPORTBOUNDARY with BCT: data set 3 is STAGES LAKTAB
    as USG-T reads it (gwf2lak7u1.f:501-518). The base wrote STAGES CLAKE
    LAKTAB and USG-T stopped at :518 (probe c20)."""
    m = _model(function_tmpdir, "ttb", mcomp=1, free=free)
    lak, msgs = _quiet(_lak, m, **_TAB_TB)
    lines = _lines(lak)
    hand = _hand_tab_tb(free).splitlines()
    assert lines[0].split() == hand[1].split()
    assert lines[3].rstrip() == hand[4]
    assert sum("Data set 9b" in ln for ln in lines) == 1
    assert _tb_bct_warning(msgs), msgs


@pytest.mark.parametrize("free", [True, False], ids=["free", "fixed"])
def test_lak_tableinput_transportboundary_with_bct_load_roundtrip(
    function_tmpdir, free
):
    """The hand-written TABLEINPUT + TRANSPORTBOUNDARY file loads with the
    ENG-LAK-1 warning and is written back with the same data set 3."""
    ws = Path(function_tmpdir)
    _write(ws, _hand_tab_tb(free))
    _write(ws, "", name="lake1.tab")
    _write(ws, "LAK 119 in.lak\nDATA 71 lake1.tab\n", name="in.nam")
    m = _model(ws, "ttbl", mcomp=1, free=free)
    ext = parsenamefile(str(ws / "in.nam"), m.mfnam_packages, verbose=False)
    try:
        lak, msgs = _quiet(MfUsgLak.load, ext[119].filehandle, m, ext_unit_dict=ext)
    finally:
        for item in ext.values():
            item.filehandle.close()
    assert _tb_bct_warning(msgs), msgs
    assert lak.transportboundary and lak.tabdata
    assert list(lak.iunit_tab) == [71]
    assert lak.conc_data[0][(0, 0)] == 100.0
    lak.fn_path = str(Path(function_tmpdir) / "out.lak")
    assert _lines(lak)[3].rstrip() == _hand_tab_tb(free).splitlines()[4]


@pytest.mark.parametrize(
    "mcomp, iheat", [(2, 0), (1, 1)], ids=["mcomp2", "mcomp1-heat"]
)
def test_lak_transportboundary_multicomponent_rejected(function_tmpdir, mcomp, iheat):
    """TRANSPORTBOUNDARY with MCOMP + IHEAT > 1 falls in the NSOL guard."""
    m = _model(function_tmpdir, f"tbm{mcomp}{iheat}", mcomp=mcomp, iheat=iheat)
    with pytest.raises(NotImplementedError, match="NSOL"):
        _lak(
            m,
            transportboundary=True,
            clake=[[100.0] * mcomp],
            conc_data={0: {(0, i): 100.0 for i in range(mcomp)}},
        )
    assert m.get_package("LAK") is None
    assert not list(Path(function_tmpdir).glob("*.lak"))


@pytest.mark.parametrize(
    "mcomp, iheat", [(2, 0), (1, 1)], ids=["mcomp2", "mcomp1-heat"]
)
def test_lak_multicomponent_rejected(function_tmpdir, mcomp, iheat):
    """MCOMP + IHEAT > 1 with transport in the lake: USG-T reads NSOL=1
    concentration per lake; NotImplementedError before any file is written."""
    m = _model(function_tmpdir, f"mc{mcomp}{iheat}", mcomp=mcomp, iheat=iheat)
    with pytest.raises(NotImplementedError, match="NSOL"):
        _lak(
            m,
            clake=[[100.0] * mcomp],
            conc_data={0: {(0, i): [0.0, 0.0] for i in range(mcomp)}},
        )
    assert m.get_package("LAK") is None
    assert not list(Path(function_tmpdir).glob("*.lak"))


@pytest.mark.parametrize(
    "mcomp, iheat", [(2, 0), (1, 1)], ids=["mcomp2", "mcomp1-heat"]
)
def test_lak_multicomponent_load_rejected(function_tmpdir, mcomp, iheat):
    """A hand-written file as USG-T reads it (one CLAKE in data set 3, one
    CPPT CRNF line per lake) loaded with MCOMP + IHEAT > 1 raises
    NotImplementedError."""
    path = _write(function_tmpdir, _hand("", "1.0", "8.0 100.0", "0.0 0.0"))
    m = _model(function_tmpdir, "mcl", mcomp=mcomp, iheat=iheat)
    with pytest.raises(NotImplementedError, match="NSOL"):
        MfUsgLak.load(str(path), m)


def test_lak_immobile_component_allowed(function_tmpdir):
    """IMCOMP > 0 with MCOMP = 1 is not rejected: immobile components skip
    the boundary terms (glo2btnu1.f:2496)."""
    m = _model(function_tmpdir, "im", mcomp=1)
    m.imcomp = 1
    lak = _lak(m, clake=[[100.0]], conc_data={0: {(0, 0): [0.0, 0.0]}})
    assert _lines(lak)[3] == "8.0 100.0 "


def test_lak_tableinput_with_lake_transport_rejected(function_tmpdir):
    """TABLEINPUT with transport in the lake: USG-T never reads LAKTAB and
    stops reading the tables from unit 0 (gwf2lak7u1.f:579)."""
    m = _model(function_tmpdir, "tt", mcomp=1)
    with pytest.raises(NotImplementedError, match="TABLEINPUT"):
        _lak(
            m,
            options=["TABLEINPUT"],
            tab_files=["lake1.tab"],
            clake=[[100.0]],
            conc_data={0: {(0, 0): [0.0, 0.0]}},
        )
    assert m.get_package("LAK") is None
    assert not list(Path(function_tmpdir).glob("*.lak"))


def test_lak_tableinput_with_lake_transport_load_rejected(function_tmpdir):
    """The hand-written file (data set 3 = STAGES CLAKE, no LAKTAB) loaded
    with BCT raises NotImplementedError."""
    path = _write(function_tmpdir, _hand("TABLEINPUT", "1.0", "8.0 100.0", "0.0 0.0"))
    with pytest.raises(NotImplementedError, match="TABLEINPUT"):
        MfUsgLak.load(str(path), _model(function_tmpdir, "ttl", mcomp=1))


@pytest.mark.parametrize(
    "opts, mcomp, match",
    [("", 2, "NSOL"), ("TABLEINPUT", 1, "TABLEINPUT")],
    ids=["mcomp2", "tableinput"],
)
def test_lak_load_rejected_closes_file(function_tmpdir, opts, mcomp, match):
    """When a guard stops MfUsgLak.load given a file name, the file that
    load opened is closed (no ResourceWarning names it)."""
    path = _write(function_tmpdir, _hand(opts, "1.0", "8.0 100.0", "0.0 0.0"))
    m = _model(function_tmpdir, "cl", mcomp=mcomp)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ResourceWarning)
        with pytest.raises(NotImplementedError, match=match) as excinfo:
            MfUsgLak.load(str(path), m)
        frames = [t.tb_frame for t in _tracebacks(excinfo.tb)]
        handles = [
            fr.f_locals["f"]
            for fr in frames
            if fr.f_code.co_name == "load" and "f" in fr.f_locals
        ]
        assert handles, "load frame not found"
        assert all(h.closed for h in handles)
        del excinfo, frames, handles
        gc.collect()
    # gc may also finalize files left open by other tests in this worker:
    # count only the warnings that name the file of this test
    name = repr(str(path))
    own = [
        str(x.message)
        for x in w
        if issubclass(x.category, ResourceWarning) and name in str(x.message)
    ]
    assert not own, own


def _tracebacks(tb):
    while tb is not None:
        yield tb
        tb = tb.tb_next


def _lak_before_bct(ws, bct_mcomp, **kw):
    """LAK built while the model has no transport (mcomp=0), then a BCT
    package with bct_mcomp mobile components."""
    m = _model(ws, "late")
    lak, _ = _quiet(_lak, m, **kw)
    MfUsgBct(m, mcomp=bct_mcomp, itvd=0, idisp=int(bct_mcomp > 1), prsity=0.2)
    assert m.mcomp == bct_mcomp
    return lak


def test_lak_built_before_bct_multicomponent_write_rejected(function_tmpdir):
    """The NSOL guard also runs in write_file, before the file is opened."""
    lak = _lak_before_bct(
        function_tmpdir,
        2,
        clake=[[100.0, 100.0]],
        conc_data={0: {(0, 0): [0.0, 0.0], (0, 1): [0.0, 0.0]}},
    )
    with pytest.raises(NotImplementedError, match="NSOL"):
        lak.write_file()
    assert not list(Path(function_tmpdir).glob("*.lak"))


def test_lak_built_before_bct_tableinput_write_rejected(function_tmpdir):
    """The TABLEINPUT guard also runs in write_file, before the file is
    opened."""
    lak = _lak_before_bct(
        function_tmpdir,
        1,
        options=["TABLEINPUT"],
        tab_files=["lake1.tab"],
        clake=[[100.0]],
        conc_data={0: {(0, 0): [0.0, 0.0]}},
    )
    with pytest.raises(NotImplementedError, match="TABLEINPUT"):
        lak.write_file()
    assert not list(Path(function_tmpdir).glob("*.lak"))


def test_lak_built_before_bct_transportboundary_write_warns(function_tmpdir):
    """TRANSPORTBOUNDARY built before a one-component BCT: the ENG-LAK-1
    warning comes when the file is written."""
    lak = _lak_before_bct(
        function_tmpdir,
        1,
        transportboundary=True,
        clake=[[100.0]],
        conc_data={0: {(0, 0): 100.0}},
    )
    _, msgs = _quiet(lak.write_file)
    assert _tb_bct_warning(msgs), msgs


def test_lak_transportboundary_with_bct_warns_once(function_tmpdir):
    """Built with BCT, the ENG-LAK-1 warning is given on construction and
    not again when the file is written."""
    m = _model(function_tmpdir, "once", mcomp=1)
    lak, msgs = _quiet(
        _lak,
        m,
        transportboundary=True,
        clake=[[100.0]],
        conc_data={0: {(0, 0): 100.0}},
    )
    assert _tb_bct_warning(msgs), msgs
    _, msgs = _quiet(lak.write_file)
    assert not any("ENG-LAK-1" in s for s in msgs), msgs


# ---------------------------------------------------------------------------
# TRANSPORTBOUNDARY without BCT: ignored by USG-T, kept by FloPy with a warning
# ---------------------------------------------------------------------------


def test_lak_transportboundary_without_bct_warns(function_tmpdir):
    m = _model(function_tmpdir, "tbn")
    lak, msgs = _quiet(_lak, m, transportboundary=True)
    assert any("TRANSPORTBOUNDARY" in s and "BCT" in s for s in msgs), msgs
    assert lak.transportboundary
    lines = _lines(lak)
    assert lines[0].split() == ["TRANSPORTBOUNDARY"]
    assert lines[1:4] == ["1 0 ", "-1.0 0 0.0 0.0 ", "8.0 "]


def test_lak_transportboundary_without_bct_load_roundtrip(function_tmpdir):
    path = _write(function_tmpdir, _hand("TRANSPORTBOUNDARY", "1.0", "8.0"))
    lak, msgs = _quiet(MfUsgLak.load, str(path), _model(function_tmpdir, "tbr"))
    assert any("TRANSPORTBOUNDARY" in s for s in msgs), msgs
    assert lak.transportboundary and lak.nlakes == 1
    lak.fn_path = str(Path(function_tmpdir) / "out.lak")
    lines = _lines(lak)
    assert lines[0].split() == ["TRANSPORTBOUNDARY"]
    assert lines[1:4] == ["1 0 ", "1.0 ", "8.0 "]


# ---------------------------------------------------------------------------
# NSSITR / SSCNCR / SURFDEPTH (data set 2)
# ---------------------------------------------------------------------------

_TRTOSS = {"steady": (False, False), "trtoss": [1.0, 1.0]}


@pytest.mark.parametrize(
    "free, expected",
    [(True, "1.0 5 0.001 "), (False, "    1.0000         5    0.0010")],
    ids=["free", "fixed"],
)
def test_lak_all_trtoss_writes_nssitr(function_tmpdir, free, expected):
    """Every period TRTOSS: ITRSS=-1 in USG-T 2.8.1, which reads THETA,
    NSSITR and SSCNCR (gwf2lak7u1.f:126/135); USG-T 2.7.0 reads THETA only
    (ITRSS=1), so the writer warns."""
    m = _model(function_tmpdir, "ts", free=free, **_TRTOSS)
    lak = _lak(m, theta=1.0, nssitr=5, sscncr=0.001)
    with pytest.warns(UserWarning, match="2.7.0"):
        lak.write_file()
    lines = Path(lak.fn_path).read_text(encoding="ascii").splitlines()
    assert lines[3] == expected


def test_lak_all_trtoss_negative_theta_no_warning(function_tmpdir):
    """With THETA < 0 both versions read NSSITR, SSCNCR and SURFDEPTH: no
    warning and the record is unchanged."""
    m = _model(function_tmpdir, "tsn", **_TRTOSS)
    lak = _lak(m, theta=-1.0, nssitr=5, sscncr=0.001, surfdep=0.1)
    _, msgs = _quiet(lak.write_file)
    assert not any("2.7.0" in s for s in msgs), msgs
    lines = Path(lak.fn_path).read_text(encoding="ascii").splitlines()
    assert lines[3] == "-1.0 5 0.001 0.1 "


_LOAD_CASES = {
    "mixed-free": (
        {"steady": (True, False)},
        _hand("", "1.0 5 0.001", "8.0 0.0 10.0", nper=2),
    ),
    "trtoss-free": (_TRTOSS, _hand("", "1.0 5 0.001", "8.0", nper=2)),
    "mixed-fixed": (
        {"steady": (True, False), "free": False},
        _hand_fixed(
            _fix(">10.2f", 1.0) + _fix(">10d", 5) + _fix(">10.5f", 0.001),
            _fix(">10.4f", 8.0, 0.0, 10.0),
            nper=2,
        ),
    ),
    "trtoss-fixed": (
        dict(free=False, **_TRTOSS),
        _hand_fixed(
            _fix(">10.2f", 1.0) + _fix(">10d", 5) + _fix(">10.5f", 0.001),
            _fix(">10.4f", 8.0),
            nper=2,
        ),
    ),
}


@pytest.mark.parametrize("case", list(_LOAD_CASES))
def test_lak_load_keeps_nssitr_when_itrss_le_0(function_tmpdir, case):
    """ITRSS <= 0 with THETA >= 0: USG-T reads NSSITR and SSCNCR after THETA
    (gwf2lak7u1.f:126/135); load keeps them and the rewrite writes them."""
    kw, text = _LOAD_CASES[case]
    path = _write(function_tmpdir, text)
    lak, _ = _quiet(MfUsgLak.load, str(path), _model(function_tmpdir, "ld", **kw))
    assert lak.theta == 1.0
    assert lak.nssitr == 5
    assert lak.sscncr == pytest.approx(0.001)
    lak.fn_path = str(Path(function_tmpdir) / "out.lak")
    record = _lines(lak)[2].split()
    assert [float(x) for x in record] == pytest.approx([1.0, 5.0, 0.001])


@pytest.mark.parametrize(
    "steady, ds2",
    [
        ((True, False), "1.0 5 0.001 "),
        ((True, True), "1.0 5 0.001 "),
        ((False, False), "1.0 "),
    ],
    ids=["mixed", "all-ss", "all-tr"],
)
def test_lak_itrss_rule_with_upstream_dis(function_tmpdir, steady, ds2):
    """A DIS package without itrss (flopy.modflow.ModflowDis) follows the
    same rule, ITRSS from the SS/TR flags (glo2basu1.f:857-866)."""
    m = MfUsg(structured=True, model_ws=str(function_tmpdir), modelname="ud")
    ModflowDis(m, nlay=1, nrow=3, ncol=3, nper=2, steady=list(steady))
    assert not hasattr(m.dis, "itrss")
    lak = _lak(m, theta=1.0, nssitr=5, sscncr=0.001)
    assert _lines(lak)[2] == ds2


def test_lak_fixed_negative_theta_without_surfdepth_loads(function_tmpdir):
    """Fixed format, THETA < 0 and a record of 30 characters: USG-T reads
    SURFDEPTH = 0 (gwf2lak7u1.f:154-161); load gives surfdep 0.0."""
    ds2 = _fix(">10.2f", -1.0) + _fix(">10d", 5) + _fix(">10.5f", 0.001)
    assert len(ds2) == 30
    path = _write(function_tmpdir, _hand_fixed(ds2, _fix(">10.4f", 8.0), nper=2))
    m = _model(function_tmpdir, "sd", steady=(False, False), free=False)
    lak, _ = _quiet(MfUsgLak.load, str(path), m)
    assert (lak.theta, lak.nssitr) == (-1.0, 5)
    assert lak.sscncr == pytest.approx(0.001)
    assert lak.surfdep == 0.0


# ---------------------------------------------------------------------------
# cases that were already right: the written bytes do not change
# ---------------------------------------------------------------------------


def _bytes_case(ws, case):
    if case == "classic-free":
        m = _model(ws, case, steady=(False, False), mcomp=1)
        return _lak(m, clake=[[5.0]], conc_data={0: {(0, 0): [3.0, 1.0]}})
    if case == "classic-fixed":
        m = _model(ws, case, steady=(False, False), mcomp=1, free=False)
        return _lak(m, clake=[[5.0]], conc_data={0: {(0, 0): [3.0, 1.0]}})
    if case == "tableinput":
        m = _model(ws, case)
        return _lak(m, options=["TABLEINPUT"], tab_files=["lake1.tab"], tab_units=[71])
    if case == "mixed":
        m = _model(ws, case, steady=(True, False))
        return _lak(m, theta=1.0, nssitr=5, sscncr=0.001, stage_range=[[0.0, 10.0]])
    if case == "all-tr":
        return _lak(_model(ws, case, steady=(False, False)), theta=1.0)
    if case == "negative-theta-fixed":
        m = _model(ws, case, steady=(False, False), free=False)
        return _lak(m, theta=-1.0, nssitr=5, sscncr=0.001, surfdep=0.1)
    raise ValueError(case)


# written by FloPy at the base commit (f56218d0) for the same input
# Written by the base f56218d0 (EVID g2/gen_bytes.py); the fix keeps them.
_BYTES = {
    "classic-free": (
        "\n"
        "1 0 \n"
        "-1.0 0 0.0 0.0 \n"
        "8.0 5.0 \n"
        "1 1 0   # Stress period 1\n"
        "INTERNAL               1     (3I10) -1 #lakarr__period1 layer 1       \n"
        "         0         0         0\n"
        "         0         1         0\n"
        "         0         0         0\n"
        "INTERNAL               1   (3E15.6) -1 #bdlknc__period1 layer 1       \n"
        "   1.000000E-01   1.000000E-01   1.000000E-01\n"
        "   1.000000E-01   1.000000E-01   1.000000E-01\n"
        "   1.000000E-01   1.000000E-01   1.000000E-01\n"
        "0   # Data set 7\n"
        "0.01 0.0 0.0 0.0   # Data set 9a\n"
        "3.0 1.0   # Data set 9b\n"
        "-1 -1 0   # Stress period 2\n"
    ),
    "classic-fixed": (
        "\n"
        "         1         0\n"
        "   -1.0000         0         0         0\n"
        "    8.0000    5.0000\n"
        "         1         1         0  # Stress period 1\n"
        "INTERNAL               1     (3I10) -1 #lakarr__period1 layer 1       \n"
        "         0         0         0\n"
        "         0         1         0\n"
        "         0         0         0\n"
        "INTERNAL               1   (3E15.6) -1 #bdlknc__period1 layer 1       \n"
        "   1.000000E-01   1.000000E-01   1.000000E-01\n"
        "   1.000000E-01   1.000000E-01   1.000000E-01\n"
        "   1.000000E-01   1.000000E-01   1.000000E-01\n"
        "    0  # Data set 7\n"
        "    0.0100         0         0         0  # Data set 9a\n"
        "    3.0000    1.0000  # Data set 9b\n"
        "        -1        -1         0  # Stress period 2\n"
    ),
    "tableinput": (
        "TABLEINPUT \n"
        "1 0 \n"
        "-1.0 0 0.0 0.0 \n"
        "8.0 71 \n"
        "1 1 0   # Stress period 1\n"
        "INTERNAL               1     (3I10) -1 #lakarr__period1 layer 1       \n"
        "         0         0         0\n"
        "         0         1         0\n"
        "         0         0         0\n"
        "INTERNAL               1   (3E15.6) -1 #bdlknc__period1 layer 1       \n"
        "   1.000000E-01   1.000000E-01   1.000000E-01\n"
        "   1.000000E-01   1.000000E-01   1.000000E-01\n"
        "   1.000000E-01   1.000000E-01   1.000000E-01\n"
        "0   # Data set 7\n"
        "0.01 0.0 0.0 0.0   # Data set 9a\n"
    ),
    "mixed": (
        "\n"
        "1 0 \n"
        "1.0 5 0.001 \n"
        "8.0 0.0 10.0 \n"
        "1 1 0   # Stress period 1\n"
        "INTERNAL               1     (3I10) -1 #lakarr__period1 layer 1       \n"
        "         0         0         0\n"
        "         0         1         0\n"
        "         0         0         0\n"
        "INTERNAL               1   (3E15.6) -1 #bdlknc__period1 layer 1       \n"
        "   1.000000E-01   1.000000E-01   1.000000E-01\n"
        "   1.000000E-01   1.000000E-01   1.000000E-01\n"
        "   1.000000E-01   1.000000E-01   1.000000E-01\n"
        "0   # Data set 7\n"
        "0.01 0.0 0.0 0.0   # Data set 9a\n"
        "-1 -1 0   # Stress period 2\n"
    ),
    "all-tr": (
        "\n"
        "1 0 \n"
        "1.0 \n"
        "8.0 \n"
        "1 1 0   # Stress period 1\n"
        "INTERNAL               1     (3I10) -1 #lakarr__period1 layer 1       \n"
        "         0         0         0\n"
        "         0         1         0\n"
        "         0         0         0\n"
        "INTERNAL               1   (3E15.6) -1 #bdlknc__period1 layer 1       \n"
        "   1.000000E-01   1.000000E-01   1.000000E-01\n"
        "   1.000000E-01   1.000000E-01   1.000000E-01\n"
        "   1.000000E-01   1.000000E-01   1.000000E-01\n"
        "0   # Data set 7\n"
        "0.01 0.0 0.0 0.0   # Data set 9a\n"
        "-1 -1 0   # Stress period 2\n"
    ),
    "negative-theta-fixed": (
        "\n"
        "         1         0\n"
        "   -1.0000         5    0.0010    0.1000\n"
        "    8.0000\n"
        "         1         1         0  # Stress period 1\n"
        "INTERNAL               1     (3I10) -1 #lakarr__period1 layer 1       \n"
        "         0         0         0\n"
        "         0         1         0\n"
        "         0         0         0\n"
        "INTERNAL               1   (3E15.6) -1 #bdlknc__period1 layer 1       \n"
        "   1.000000E-01   1.000000E-01   1.000000E-01\n"
        "   1.000000E-01   1.000000E-01   1.000000E-01\n"
        "   1.000000E-01   1.000000E-01   1.000000E-01\n"
        "    0  # Data set 7\n"
        "    0.0100         0         0         0  # Data set 9a\n"
        "        -1        -1         0  # Stress period 2\n"
    ),
}


@pytest.mark.parametrize(
    "case",
    [
        "classic-free",
        "classic-fixed",
        "tableinput",
        "mixed",
        "all-tr",
        "negative-theta-fixed",
    ],
)
def test_lak_written_bytes_unchanged(function_tmpdir, case):
    lak = _bytes_case(function_tmpdir, case)
    assert "\n".join(_lines(lak)) + "\n" == _BYTES[case]


# ---------------------------------------------------------------------------
# executable tests: one-layer DIS, lake in the centre cell, CHD on the edge
# ---------------------------------------------------------------------------

_ARR5 = (
    "INTERNAL 1 (FREE) -1\n"
    + "0 0 0 0 0\n0 0 0 0 0\n0 0 1 0 0\n0 0 0 0 0\n0 0 0 0 0\n"
    + "CONSTANT 1.0\n"
)


def _hand5(opts, ds2, ds3, ds9b=None):
    """Hand-written LAK for the 5x5 executable model, two periods."""
    text = "# hand-written LAK (gwf2lak7u1.f, USG-T 2.8.1)\n"
    text += f"{opts}\n1 0\n{ds2}\n{ds3}\n1 1 0\n{_ARR5}0\n0.01 0.0 0.0 0.0\n"
    if ds9b is not None:
        text += f"{ds9b}\n"
    return text + "-1 -1 0\n"


def _exe_model(ws, transport=True, steady=(False, False), trtoss=None, lak=None):
    """5x5 one-layer DIS (IDISP=0, MCOMP=1 when transport); LAK by FloPy
    with ``lak`` keywords (None: a plain LAK that a hand file replaces)."""
    ws = Path(ws)
    ws.mkdir(parents=True)
    nper = len(steady)
    m = MfUsg(modelname="p", model_ws=str(ws), structured=True, exe_name=USGT_EXE)
    MfUsgDis(
        m,
        nlay=1,
        nrow=5,
        ncol=5,
        delr=100.0,
        delc=100.0,
        top=10.0,
        botm=0.0,
        nper=nper,
        perlen=[100.0] * nper,
        nstp=[5] * nper,
        steady=list(steady),
        trtoss=trtoss,
    )
    ib = np.ones((1, 5, 5), dtype=int)
    ib[0, 2, 2] = 0
    MfUsgBas(m, ibound=ib, strt=5.0)
    MfUsgLpf(m, laytyp=0, hk=1.0, ss=1.0e-4, sy=0.1)
    MfUsgSms(m, linmeth=1, mxiter=2000)
    edge = [
        [0, r, c, 5.0, 5.0]
        for r in range(5)
        for c in range(5)
        if r in (0, 4) or c in (0, 4)
    ]
    ModflowChd(m, stress_period_data=dict.fromkeys(range(nper), edge))
    if transport:
        MfUsgBct(m, mcomp=1, itvd=0, idisp=0, prsity=0.2, conc=0.0)
    spd = {
        (k, 4): ["save head", "save concentration", "print budget"] for k in range(nper)
    }
    MfUsgOc(m, stress_period_data=spd)
    lakarr = np.zeros((1, 5, 5), dtype=int)
    lakarr[0, 2, 2] = 1
    kw = {
        "nlakes": 1,
        "ipakcb": 0,
        "theta": 1.0,
        "stages": 8.0,
        "lakarr": {0: lakarr},
        "bdlknc": {0: np.full((1, 5, 5), 1.0)},
        "flux_data": {0: {0: [0.01, 0.0, 0.0, 0.0]}},
    }
    if transport:
        kw.update(clake=[[100.0]], conc_data={0: {(0, 0): [0.0, 0.0]}})
    kw.update(lak or {})
    MfUsgLak(m, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.write_input()
    return m


def _set_lak(ws, text):
    (Path(ws) / "p.lak").write_text(text, encoding="ascii")


def _tables(ws, area=1.0e4):
    rows = [f"{0.1 * i:.4f} {area * 0.1 * i:.4f} {area}" for i in range(151)]
    (Path(ws) / "lake1.tab").write_text("\n".join(rows) + "\n", encoding="ascii")


def _run(ws):
    """Run USG-T in ws; return (listing text, heads bytes, conc bytes)."""
    import flopy

    ws = Path(ws)
    success, buff = flopy.mbase.run_model(
        USGT_EXE, "p.nam", model_ws=str(ws), silent=True, report=True
    )
    assert success and any("normal termination" in b.lower() for b in buff), buff
    lst = (ws / "p.list").read_text(encoding="ascii", errors="replace")
    assert "FAILED TO CONVERGE" not in lst
    con = ws / "p.con"
    return lst, (ws / "p.hds").read_bytes(), con.read_bytes() if con.exists() else b""


def _rewrite(src, dst):
    m = MfUsg.load("p.nam", model_ws=str(src), check=False, exe_name=USGT_EXE)
    m.change_model_ws(str(dst))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.write_input()
    return m


def _version(lst):
    return tuple(
        int(x) for x in re.search(r"USG-TRANSPORT VERSION\s+(\d+)\.(\d+)", lst).groups()
    )


def _echo(lst):
    n = int(re.search(r"\(NSSITR\) =\s+(\d+)", lst).group(1))
    c = float(re.search(r"\(SSCNCR\) =\s+(\S+)", lst).group(1))
    return n, c


@requires_usgt
def test_usgt_exe_lak_classic_transport(function_tmpdir):
    """Transport in the lake (MCOMP=1): the hand-written file, the FloPy file
    and FloPy load + rewrite give the same heads and concentrations; CLAKE
    and CPPT change the concentrations."""
    ws = Path(function_tmpdir)
    _exe_model(ws / "flopy")
    _exe_model(ws / "hand")
    _set_lak(ws / "hand", _hand5("", "1.0", "8.0 100.0", "0.0 0.0"))
    _rewrite(ws / "hand", ws / "rewritten")
    _exe_model(ws / "clake")
    _set_lak(ws / "clake", _hand5("", "1.0", "8.0 50.0", "0.0 0.0"))
    _exe_model(ws / "cppt")
    _set_lak(ws / "cppt", _hand5("", "1.0", "8.0 100.0", "1000.0 0.0"))
    lst, h, c = _run(ws / "hand")
    assert "Transport within lakes will be simulated" in lst
    for other in ("flopy", "rewritten"):
        _, h2, c2 = _run(ws / other)
        assert (h2, c2) == (h, c), other
    for other in ("clake", "cppt"):
        _, h2, c2 = _run(ws / other)
        assert h2 == h and c2 != c, other


@requires_usgt
def test_usgt_exe_lak_all_trtoss_nssitr(function_tmpdir):
    """Every period TRTOSS: the FloPy file runs and USG-T 2.8.1 reads
    NSSITR=5 and SSCNCR=1e-3 as in the hand-written file; NSSITR and SSCNCR
    change the heads. USG-T 2.7.0 reads THETA only (100 and 1e-5)."""
    ws = Path(function_tmpdir)
    kw = {"transport": False, "trtoss": [1.0, 1.0]}
    _exe_model(ws / "flopy", lak={"theta": 1.0, "nssitr": 5, "sscncr": 0.001}, **kw)
    _exe_model(ws / "hand", **kw)
    _set_lak(ws / "hand", _hand5("", "1.0 5 0.001", "8.0"))
    _exe_model(ws / "other", **kw)
    _set_lak(ws / "other", _hand5("", "1.0 1 0.5", "8.0"))
    lst, h, _ = _run(ws / "flopy")
    lst_h, h_h, _ = _run(ws / "hand")
    _, h_o, _ = _run(ws / "other")
    assert h == h_h
    if _version(lst) >= (2, 8):
        assert _echo(lst) == _echo(lst_h) == (5, pytest.approx(1.0e-3))
        assert h_o != h
    else:
        assert _echo(lst) == (100, pytest.approx(1.0e-5))
        assert h_o == h


@requires_usgt
def test_usgt_exe_lak_mixed_rewrite_keeps_nssitr(function_tmpdir):
    """SS then TR (ITRSS=-1): load + rewrite of the hand-written file keeps
    NSSITR=5 and SSCNCR=1e-3 as USG-T reads them, and the same heads."""
    ws = Path(function_tmpdir)
    _exe_model(ws / "hand", transport=False, steady=(True, False))
    _set_lak(ws / "hand", _hand5("", "1.0 5 0.001", "8.0 0.0 10.0"))
    _rewrite(ws / "hand", ws / "rewritten")
    lst, h, _ = _run(ws / "hand")
    lst_r, h_r, _ = _run(ws / "rewritten")
    assert _echo(lst) == (5, pytest.approx(1.0e-3))
    assert _echo(lst_r) == _echo(lst)
    assert h_r == h


@requires_usgt
def test_usgt_exe_lak_tableinput(function_tmpdir):
    """TABLEINPUT without transport: the hand-written file, the FloPy file
    and the rewrite (table copied) give the same heads; the unit in data set 3
    is the DATA unit of the name file; another table changes the heads."""
    ws = Path(function_tmpdir)
    tab = {"options": ["TABLEINPUT"], "tab_files": ["lake1.tab"], "tab_units": [71]}
    for d in ("flopy", "hand", "area"):
        _exe_model(ws / d, transport=False, lak=tab)
        _tables(ws / d, area=2.0e4 if d == "area" else 1.0e4)
    nam = (ws / "flopy" / "p.nam").read_text(encoding="ascii")
    assert re.search(r"^DATA\s+71\s+lake1\.tab\s*$", nam, re.M)
    assert (ws / "flopy" / "p.lak").read_text(encoding="ascii").splitlines()[
        4
    ].split() == [
        "8.0",
        "71",
    ]
    _set_lak(ws / "hand", _hand5("TABLEINPUT", "1.0", "8.0 71"))
    _rewrite(ws / "hand", ws / "rewritten")
    _tables(ws / "rewritten")
    nam_r = (ws / "rewritten" / "p.nam").read_text(encoding="ascii")
    assert len(re.findall(r"lake1\.tab", nam_r)) == 1
    _, h, _ = _run(ws / "hand")
    for d in ("flopy", "rewritten"):
        assert _run(ws / d)[1] == h, d
    assert _run(ws / "area")[1] != h


@requires_usgt
def test_usgt_exe_lak_transportboundary_without_bct(function_tmpdir):
    """TRANSPORTBOUNDARY without BCT: USG-T ignores it (same heads as without
    the option); FloPy load + rewrite keeps the option and the heads."""
    ws = Path(function_tmpdir)
    _exe_model(ws / "tb", transport=False)
    _set_lak(ws / "tb", _hand5("TRANSPORTBOUNDARY", "1.0", "8.0"))
    _exe_model(ws / "plain", transport=False)
    _set_lak(ws / "plain", _hand5("", "1.0", "8.0"))
    _rewrite(ws / "tb", ws / "rewritten")
    assert "TRANSPORTBOUNDARY" in (ws / "rewritten" / "p.lak").read_text(
        encoding="ascii"
    )
    lst, h, _ = _run(ws / "tb")
    assert "TRANSPORTBOUNDARY option is invalid and will be ignored" in lst
    assert _run(ws / "plain")[1] == h
    assert _run(ws / "rewritten")[1] == h
