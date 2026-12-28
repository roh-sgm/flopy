"""MfUsgBct: ICT (total concentration formulation) is rejected on write.

USG-T 2.8.1 reads ICT in item 1a of BCT (glo2btnu1.f lines 147-158) and,
with ICT = 1, stops while reading BCT (lines 279-283) before DPT is read.
With any value other than 0 and 1 it runs its unfinished total
concentration branches, which ignore porosity, adsorption and decay, also
without DPT (glo2btnu1.f lines 3666-3669 and 3893-3896; gwt2dptu1.f lines
1409-1412).
Measured with the local gfortran builds of USG-T 2.8.1 and 2.7.0 on macOS;
the Windows executable was not tested.

Hand-written files follow the Fortran reads; they never come from the FloPy
writer. Engine tests (requires_usgt) compare runs of the same executable
with each other, not with stored numbers.
"""

import io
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
    MfUsgDisU,
    MfUsgDpt,
    MfUsgLpf,
    MfUsgOc,
    MfUsgSms,
)

SENTINEL = "SENTINEL BCT FILE\n"


def _hand_bct(ict):
    # item 1a, free format (glo2btnu1.f lines 151-171): ITRNSP IBCTCB MCOMP
    # ICBNDFLG ITVD IADSORB ICT CINACT CICLOSE IDISP IXDISP DIFFNC IZOD IFOD
    # IFMBC IHEAT IMCOMP IDISPCLN NSEQITR; then PRSITY and CONC
    return (
        f"1 0 1 1 1 0 {ict} -999.0 1.0e-6 0 0 0.0 0 0 0 0 0 0 0\n"
        "CONSTANT 0.2\nCONSTANT 10.0\n"
    )


def _hand_dpt(ifodim):
    # IDPTCB IDPTCON IC_BNDIM_FLG IADSORBIM IDISPIM IZODIM IFODIM
    # (gwt2dptu1.f lines 68-74); PHIF, PRSITYIM, DDTTR (263-306), FODRWIM
    # with IFODIM = 1, CONCIM
    text = f"0 77 1 0 0 0 {ifodim}\nCONSTANT 0.4\nCONSTANT 0.2\nCONSTANT 0.05\n"
    if ifodim == 1:
        text += "CONSTANT 0.1\n"
    return text + "CONSTANT 5.0\n"


def _model(ws, ict=0):
    """DISU of 5 nodes in one layer, no flow, one period of 10 d in 2 steps."""
    ml = MfUsg(modelname="m", model_ws=str(ws), structured=False, exe_name=USGT_EXE)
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
        nstp=2,
        steady=False,
    )
    MfUsgBas(ml, ibound=1, strt=9.5)
    MfUsgLpf(ml, laytyp=0, hk=1.0, ss=1.0e-3)
    MfUsgSms(ml, linmeth=1)
    MfUsgBct(ml, itrnsp=1, mcomp=1, prsity=0.2, idisp=0, ict=ict, conc=10.0)
    MfUsgOc(ml, stress_period_data={(0, 1): ["save head", "save concentration"]})
    return ml


def _values(text):
    """Tokens of the non-comment lines, without the CONSTANT keyword."""
    out = []
    for line in text.splitlines():
        line = line.split("#")[0]
        out += [t for t in line.split() if t.upper() != "CONSTANT"]
    return [float(t) for t in out]


def _assert_rejected_untouched(bct, exc, match):
    path = Path(bct.fn_path)
    with pytest.raises(exc, match=match):
        bct.write_file()
    assert not path.exists()
    path.write_text(SENTINEL)
    with pytest.raises(exc, match=match):
        bct.write_file()
    assert path.read_text() == SENTINEL
    f = io.StringIO()
    f.write("kept\n")
    with pytest.raises(exc, match=match):
        bct.write_file(f=f)
    assert f.getvalue() == "kept\n"
    assert not f.closed


def test_bct_ict1_write_rejected(function_tmpdir):
    bct = _model(function_tmpdir, ict=1).get_package("BCT")
    assert bct.ict == 1
    _assert_rejected_untouched(bct, NotImplementedError, "ict=1")


@pytest.mark.parametrize("ict", [2, -1], ids=["ict2", "ict_minus1"])
def test_bct_ict_out_of_domain_rejected(function_tmpdir, ict):
    bct = _model(function_tmpdir, ict=ict).get_package("BCT")
    assert bct.ict == ict
    _assert_rejected_untouched(bct, ValueError, f"ict={ict}")


def test_bct_ict1_load_hand_file_then_write(function_tmpdir):
    src = function_tmpdir / "hand.bct"
    src.write_text(_hand_bct(1))
    ml = _model(function_tmpdir / "m")
    ml.remove_package("BCT")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        bct = MfUsgBct.load(str(src), ml)
    assert bct.ict == 1
    with pytest.raises(NotImplementedError, match="ict=1"):
        bct.write_file()
    bct.ict = 0
    bct.write_file()
    assert _values(Path(bct.fn_path).read_text()) == _values(_hand_bct(0))


def test_bct_ict0_written_equals_hand(function_tmpdir):
    bct = _model(function_tmpdir).get_package("BCT")
    bct.write_file()
    assert _values(Path(bct.fn_path).read_text()) == _values(_hand_bct(0))


def _run_hand(ws, ict, ifodim=None):
    """Write the model with a hand BCT (and DPT when ``ifodim`` is given),
    run it; return (success, listing, CON bytes, CIM bytes)."""
    ml = _model(ws)
    if ifodim is not None:
        MfUsgDpt(ml, unitnumber=158, filenames="m.dpt")
        ml.add_output_file(77, fname="m.cim", binflag=True, package="DPT")
    hand = ("BCT", "DPT")
    ml.write_input(
        SelPackList=[p.name[0] for p in ml.packagelist if p.name[0] not in hand]
    )
    Path(ml.get_package("BCT").fn_path).write_text(_hand_bct(ict))
    if ifodim is not None:
        Path(ml.get_package("DPT").fn_path).write_text(_hand_dpt(ifodim))
    success, buff = ml.run_model(silent=True, report=True)
    ws = Path(ws)
    con, cim = ws / "m.con", ws / "m.cim"
    return (
        success and any("normal termination" in b.lower() for b in buff),
        (ws / "m.list").read_text(errors="replace"),
        con.read_bytes() if con.exists() else b"",
        cim.read_bytes() if cim.exists() else b"",
    )


@requires_usgt
def test_bct_engine_ict1_stops(function_tmpdir):
    ok, lst, _, _ = _run_hand(function_tmpdir / "ict1", 1)
    assert not ok
    assert "OPTION CURRENTLY NOT AVAILABLE" in lst
    assert "MASS BUDGET" not in lst
    # the same model with ICT = 0 runs transport
    ok, lst, con, _ = _run_hand(function_tmpdir / "ict0", 0)
    assert ok
    assert "OPTION CURRENTLY NOT AVAILABLE" not in lst
    assert con != b""


def _decay(lst):
    """IM MASS DECAY values of the last mass budget of a listing."""
    values = re.findall(r"IM MASS DECAY =\s*([-+0-9.E]+)", lst)
    assert len(values) == 4, values
    return [float(v) for v in values]


@requires_usgt
def test_dpt_engine_ict2_decay_not_applied(function_tmpdir):
    out = {
        (ict, ifodim): _run_hand(function_tmpdir / f"ict{ict}_f{ifodim}", ict, ifodim)
        for ict in (0, 2)
        for ifodim in (0, 1)
    }
    for ok, _, con, cim in out.values():
        assert ok
        assert con != b"" and cim != b""
    # ICT = 2: first-order decay in water is read and not applied
    assert "IMMOBILE DOMAIN FIRST-ORDER DECAY FLAG (IFODIM)" in out[(2, 1)][1]
    assert out[(2, 1)][2:] == out[(2, 0)][2:]
    assert _decay(out[(2, 1)][1]) == [0.0] * 4
    # ICT = 0: the same decay changes both domains
    assert out[(0, 1)][2] != out[(0, 0)][2]
    assert out[(0, 1)][3] != out[(0, 0)][3]
    assert max(_decay(out[(0, 1)][1])) > 0.0
