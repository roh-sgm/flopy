"""MfUsgDdf with ISHARP != 0 (SHARPINT1AR, USG-T 2.8.1 and 2.7.0 density.f).

With ISHARP != 0, DDF1AR reads HSEA ISWIUN (density.f 2.8.1:744-753) and,
when CLN is active, ZETASWI for the CLN nodes (:759-761). FloPy refuses ISHARP
!= 0 with any CLN package. From the source: ZETASWI is read and not used, the
index ICLN of ZETANODE (:842-893) is never assigned, a horizontal node sets
the whole global TOP array (:878), and an angled node whose depth
FLENG*SIN(FANGLE) is less than its diameter is made horizontal
(cln2basu1.f:454-458). Measured (gfortran, macOS): a truly angled isolated
node changed the heads slightly with convertible CLN, one active vertical
node left the saturated fraction of the CLN as without DDF, and in one model
an inactive CLN node stopped the run; the causes of the first and the last
are not isolated. The guard tests below use hand-written DDF files with the
ZETASWI record the engine reads, for ISHARP 1 and other values. The engine
tests cover ISHARP values other than 1 and a structured grid of one layer,
without CLN.
"""

import gc
import warnings
from pathlib import Path

import numpy as np
import pytest

from autotest.usgt_exe import USGT_EXE, requires_usgt
from flopy.mfusg import (
    MfUsg,
    MfUsgBas,
    MfUsgCln,
    MfUsgDdf,
    MfUsgDisU,
    MfUsgLpf,
    MfUsgOc,
    MfUsgSms,
)
from flopy.modflow import ModflowChd, ModflowDis, ModflowWel

# what the guard message must state: the source facts (ICLN never assigned,
# global TOP set), the measured facts with their cause open, and the scope
GUARD_PHRASES = (
    "ICLN is never assigned",
    "density.f 2.8.1:842-893",
    ":872",
    ":878",
    "cln2basu1.f:454-458",
    "also one the engine made horizontal",
    "truly angled isolated CLN node",
    "only with convertible CLN",
    "cause not isolated",
    "saturated fraction of the CLN with DDF was equal to that without DDF",
    "in one model an inactive CLN node stopped the run with SIGILL",
    "gfortran",
    "macOS",
    "Windows and Linux not measured",
)

# the guard message starts with the reason USG-T gives no use to ZETASWI
GUARD_START = (
    "DDF with ISHARP != 0 and CLN (ZETASWI) is not supported: USG-T reads "
    "ZETASWI for the CLN nodes and does not use it. "
)

# the record the engine reads after HSEA ISWIUN when CLN is active
SHARP_CLN_TEXT = " 1000.0 1025.0 35.0 0 0 1\n 0.0 0\nCONSTANT 0.0\n"

# node_prop rows: [IFNO IFTYP IFDIR FLENG FELEV FANGLE IFLIN ICCWADI]
CLN_NODES = {
    "vertical": [1, 1, 0, 10.0, -30.0, 0.0, 0, 0],
    "angled": [1, 1, 2, 10.0, -30.0, 1.0, 0, 0],
    "horizontal": [1, 1, 1, 10.0, -30.0, 0.0, 0, 0],
    "confined": [1, 1, 0, 10.0, -30.0, 0.0, 1, 0],
}


def _model(ws, exe=None):
    ml = MfUsg(
        modelname="m", model_ws=str(ws), structured=False, exe_name=exe or "mfusgt"
    )
    MfUsgDisU(
        ml,
        nodes=5,
        nlay=1,
        njag=13,
        iac=np.array([2, 3, 3, 3, 2]),
        ja=np.array([0, 1, 1, 0, 2, 2, 1, 3, 3, 2, 4, 4, 3]),
        ivsd=0,
        cl12=50.0,
        fahl=100.0,
        top=10.0,
        bot=-40.0,
        area=10000.0,
        nper=1,
        perlen=1.0,
        nstp=1,
        steady=True,
    )
    MfUsgBas(ml, ibound=1, strt=[0.0, 0.3, 0.6, 0.9, 1.2], ifrefm=True)
    return ml


def _cln(ml, kind):
    return MfUsgCln(
        ml,
        ncln=1,
        iclnnds=-1,
        nndcln=1,
        nclngwc=1,
        node_prop=[CLN_NODES[kind]],
        cln_gwc=[[1, 3, 0, 0.0, 10.0, 1.0, 0]],
        cln_circ=[[1, 0.5, 3.23e10]],
    )


def _check_guard(excinfo):
    msg = str(excinfo.value)
    assert "CLN" in msg
    for phrase in GUARD_PHRASES:
        assert phrase in msg, phrase


def _own_resource_warnings(caught, name):
    """ResourceWarnings that name this test's file only (R-021)."""
    return [
        str(w.message)
        for w in caught
        if issubclass(w.category, ResourceWarning) and name in str(w.message)
    ]


# ---------------------------------------------------------------- guard


@pytest.mark.parametrize("kind", list(CLN_NODES))
def test_ddf_isharp_cln_guard_on_write(function_tmpdir, kind):
    """Building is allowed; writing refuses ISHARP != 0 with CLN, before
    the file is opened."""
    ml = _model(function_tmpdir)
    _cln(ml, kind)
    d = MfUsgDdf(ml, isharp=1, hsea=0.0)
    with pytest.raises(NotImplementedError) as excinfo:
        d.write_file()
    _check_guard(excinfo)
    assert not Path(d.fn_path).exists()


@pytest.mark.parametrize("kind", list(CLN_NODES))
def test_ddf_isharp_cln_guard_on_load_hand_file(function_tmpdir, kind):
    """Hand file as SHARPINT1AR reads it (HSEA ISWIUN, ZETASWI); the file
    FloPy opens is closed and the model is unchanged."""
    src = function_tmpdir / "hand.ddf"
    src.write_text(SHARP_CLN_TEXT, encoding="ascii")
    ml = _model(function_tmpdir / "m")
    _cln(ml, kind)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        with pytest.raises(NotImplementedError) as excinfo:
            MfUsgDdf.load(str(src), ml)
        _check_guard(excinfo)
        del excinfo
        gc.collect()
    assert not _own_resource_warnings(caught, "hand.ddf")
    assert ml.get_package("DDF") is None


def test_ddf_isharp_cln_guard_leaves_caller_handle_open(function_tmpdir):
    src = function_tmpdir / "hand.ddf"
    src.write_text(SHARP_CLN_TEXT, encoding="ascii")
    ml = _model(function_tmpdir / "m")
    _cln(ml, "confined")
    with open(src, encoding="ascii") as fh:
        with pytest.raises(NotImplementedError) as excinfo:
            MfUsgDdf.load(fh, ml)
        _check_guard(excinfo)
        assert not fh.closed


def test_ddf_isharp_cln_guard_message_start(function_tmpdir):
    """The first sentence of the guard message, on write and on load."""
    ml = _model(function_tmpdir)
    _cln(ml, "vertical")
    with pytest.raises(NotImplementedError) as on_write:
        MfUsgDdf(ml, isharp=1, hsea=0.0).write_file()
    src = function_tmpdir / "hand.ddf"
    src.write_text(SHARP_CLN_TEXT, encoding="ascii")
    ml2 = _model(function_tmpdir / "m")
    _cln(ml2, "vertical")
    with pytest.raises(NotImplementedError) as on_load:
        MfUsgDdf.load(str(src), ml2)
    for excinfo in (on_write, on_load):
        assert str(excinfo.value).startswith(GUARD_START)


@pytest.mark.parametrize("isharp", [-7, -1, 2, 99])
def test_ddf_isharp_cln_guard_any_nonzero_isharp(function_tmpdir, isharp):
    """USG-T reads ZETASWI for any ISHARP != 0 (density.f 2.8.1:102), so
    the guard is not bypassed by values other than 1, on write and on
    load of a hand file."""
    ml = _model(function_tmpdir)
    _cln(ml, "vertical")
    d = MfUsgDdf(ml, isharp=isharp, hsea=0.0)
    with pytest.raises(NotImplementedError) as excinfo:
        d.write_file()
    _check_guard(excinfo)
    assert not Path(d.fn_path).exists()
    src = function_tmpdir / "hand.ddf"
    src.write_text(
        f" 1000.0 1025.0 35.0 0 0 {isharp}\n 0.0 0\nCONSTANT 0.0\n",
        encoding="ascii",
    )
    ml2 = _model(function_tmpdir / "m")
    _cln(ml2, "vertical")
    with pytest.raises(NotImplementedError) as excinfo:
        MfUsgDdf.load(str(src), ml2)
    _check_guard(excinfo)
    assert ml2.get_package("DDF") is None


def test_ddf_isharp_cln_guard_before_table_read(function_tmpdir):
    """The guard comes before the NONLINEAR table is read: a hand file
    whose table stops after one of its two rows still gives the guard."""
    src = function_tmpdir / "hand.ddf"
    src.write_text(
        " 1000.0 1025.0 35.0 0 0 1 NONLINEAR 2\n 0.0 1000.0\n", encoding="ascii"
    )
    ml = _model(function_tmpdir / "m")
    _cln(ml, "vertical")
    with pytest.raises(NotImplementedError) as excinfo:
        MfUsgDdf.load(str(src), ml)
    _check_guard(excinfo)


@pytest.mark.parametrize("order", ["cln_first", "ddf_first"])
def test_ddf_isharp_cln_guard_on_name_file_load(function_tmpdir, order):
    """CLN loaded before the DDF entry, or only declared in the name file."""
    ml = _model(function_tmpdir)
    if order == "ddf_first":
        MfUsgDdf(ml, ithickav=0)
        _cln(ml, "vertical")
    else:
        _cln(ml, "vertical")
        MfUsgDdf(ml, ithickav=0)
    ml.write_input()
    (function_tmpdir / "m.ddf").write_text(SHARP_CLN_TEXT, encoding="ascii")
    nam = (function_tmpdir / "m.nam").read_text(encoding="ascii")
    first = nam.index("DDF") < nam.index("CLN")
    assert first == (order == "ddf_first")
    with pytest.raises(NotImplementedError) as excinfo:
        MfUsg.load("m.nam", model_ws=str(function_tmpdir), check=False)
    _check_guard(excinfo)


# ---------------------------------------------------------------- bytes

# body (after the heading) written by the base commit f88cc5a8 for these
# cases; the guard change must not change what was already written
BASE_BODIES = {
    "sharp_iswiun": (
        {"ithickav": 0, "isharp": 1, "hsea": 0.0, "iswiun": 60},
        " 1000.0 1025.0 35.0 0 0 1\n 0.0 60\n",
    ),
    "sharp_neg_table": (
        {
            "isharp": -1,
            "hsea": -2.5,
            "nonlinear": True,
            "density_table": [(0.0, 1000.0), (35.0, 1025.0)],
        },
        " 1000.0 1025.0 35.0 1 0 -1 NONLINEAR 2\n 0.0 1000.0\n 35.0 1025.0\n -2.5 0\n",
    ),
    "sharp_99": (
        {
            "rhofresh": 998.2,
            "rhostd": 1024.5,
            "cstd": 0.0,
            "ithickav": 1,
            "imphdd": 1,
            "isharp": 99,
            "hsea": 0.125,
        },
        " 998.2 1024.5 0.0 1 1 99\n 0.125 0\n",
    ),
    "nonsharp_cln": ({"ithickav": 0}, " 1000.0 1025.0 35.0 0 0 0\n"),
}


@pytest.mark.parametrize("name", list(BASE_BODIES))
def test_ddf_isharp_written_bytes_as_base(function_tmpdir, name):
    kw, body = BASE_BODIES[name]
    ml = _model(function_tmpdir)
    if name == "nonsharp_cln":
        _cln(ml, "vertical")
    d = MfUsgDdf(ml, **kw)
    d.write_file()
    # FloPy writes in text mode, so the line end is \r\n on Windows
    data = Path(d.fn_path).read_bytes().replace(b"\r\n", b"\n")
    assert data == f"{d.heading}\n{body}".encode("ascii")


# ---------------------------------------------------------------- engine


def _flow(ml):
    MfUsgLpf(ml, laytyp=4, hk=100.0, ss=1.0e-5, sy=0.2)
    MfUsgSms(ml, linmeth=1, mxiter=1000, iter1=200, nonlinmeth=1)
    MfUsgOc(ml, stress_period_data={(0, 0): ["save head"]})


def _run_disu(ws, ddf_kw=None, hand=None):
    ml = _model(ws, exe=USGT_EXE)
    _flow(ml)
    ModflowChd(ml, stress_period_data={0: [[0, 0.0, 0.0]]})
    ModflowWel(ml, stress_period_data={0: [[4, 20.0]]})
    return _run(ws, ml, ddf_kw, hand, structured=False)


def _run(ws, ml, ddf_kw, hand, structured):
    from flopy.utils import HeadFile, HeadUFile

    if hand is None:
        MfUsgDdf(ml, **ddf_kw)
    else:
        MfUsgDdf(ml, filenames="manual.ddf")
        ml.add_output_file(60, fname="m.zta", binflag=True, package="DDF")
    ml.write_input()
    if hand is not None:
        (Path(ws) / "manual.ddf").write_text(hand, encoding="ascii")
    ok, buff = ml.run_model(silent=True)
    assert ok, buff[-5:]
    reader = HeadFile if structured else HeadUFile
    out = []
    for fname, text in (
        ("m.hds", "head" if structured else "headu"),
        ("m.zta", "interface elev."),
    ):
        with reader(str(Path(ws) / fname), text=text) as hf:
            assert hf.get_times() == [1.0]
            data = np.ravel(np.asarray(hf.get_data(), float))
        assert np.isfinite(data).all()
        out.append(data)
    return out


@requires_usgt
@pytest.mark.parametrize("isharp", [-1, 99], ids=["isharp_m1", "isharp_99"])
def test_ddf_isharp_engine_value_equals_one(function_tmpdir, isharp):
    """Every ISHARP != 0 selects SHARPINT1AR (density.f 2.8.1:102); FloPy
    writes and loads the value and the engine gives the same as ISHARP 1."""
    kw = {"ithickav": 0, "isharp": isharp, "hsea": 0.0, "iswiun": 60}
    h1, z1 = _run_disu(function_tmpdir / "fp", kw)
    h0, z0 = _run_disu(
        function_tmpdir / "one", hand=" 1000.0 1025.0 35.0 0 0 1\n 0.0 60\n"
    )
    np.testing.assert_array_equal(h1, h0)
    np.testing.assert_array_equal(z1, z0)
    hand = f"1000. 1025. 35. 0 0 {isharp}\n0. 60\n"
    h2, z2 = _run_disu(function_tmpdir / "hand", hand=hand)
    np.testing.assert_array_equal(h2, h0)
    np.testing.assert_array_equal(z2, z0)
    d = MfUsgDdf.load(
        str(function_tmpdir / "hand" / "manual.ddf"), _model(function_tmpdir / "ld")
    )
    assert (d.isharp, d.hsea, d.iswiun) == (isharp, 0.0, 60)


def _structured(ws):
    ml = MfUsg(modelname="m", model_ws=str(ws), structured=True, exe_name=USGT_EXE)
    ModflowDis(
        ml,
        nlay=1,
        nrow=1,
        ncol=5,
        delr=100.0,
        delc=100.0,
        top=10.0,
        botm=-40.0,
        nper=1,
        perlen=1.0,
        nstp=1,
        steady=True,
    )
    MfUsgBas(ml, ibound=1, strt=[[0.0, 0.3, 0.6, 0.9, 1.2]], ifrefm=True)
    _flow(ml)
    ModflowChd(ml, stress_period_data={0: [[0, 0, 0, 0.0, 0.0]]})
    ModflowWel(ml, stress_period_data={0: [[0, 0, 4, 20.0]]})
    return ml


@requires_usgt
def test_ddf_isharp_engine_structured_one_layer(function_tmpdir):
    """Structured grid (SGWF2SWI1OT, density.f 2.8.1:939-1054): FloPy equals
    the hand file, the interface is clip((RHOSTD/RHOFRESH*HSEA - h)/0.025,
    BOT, TOP) and HSEA changes heads and interface."""
    res = {}
    for hsea in (0.0, 0.1):
        kw = {"ithickav": 0, "isharp": 1, "hsea": hsea, "iswiun": 60}
        ws = function_tmpdir / f"fp{hsea}"
        res[hsea] = _run(ws, _structured(ws), kw, None, structured=True)
    ws = function_tmpdir / "hand"
    h2, z2 = _run(
        ws,
        _structured(ws),
        None,
        " 1000.0 1025.0 35.0 0 0 1\n 0.0 60\n",
        structured=True,
    )
    np.testing.assert_array_equal(res[0.0][0], h2)
    np.testing.assert_array_equal(res[0.0][1], z2)
    for hsea, (h, z) in res.items():
        expect = np.clip((1.025 * hsea - h) / 0.025, -40.0, 10.0)
        np.testing.assert_allclose(z, expect, atol=1e-3)
    assert not np.allclose(res[0.0][0], res[0.1][0])
    assert not np.allclose(res[0.0][1], res[0.1][1])
