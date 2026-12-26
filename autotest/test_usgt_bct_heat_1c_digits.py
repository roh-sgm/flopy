"""BCT item 1c (IHEAT = 1): HTCONDW, RHOW and HTCAPW keep their digits.

USG-T 2.8.1 reads item 1c list-directed (glo2btnu1.f:386-388), in free and
in fixed format, into REAL variables (gmodules.f:313), so the written text
must reproduce each value's float32.
"""

import re

import numpy as np
import pytest

from autotest.usgt_exe import USGT_EXE, requires_usgt
from flopy.mfusg import (
    MfUsg,
    MfUsgBas,
    MfUsgBct,
    MfUsgDisU,
    MfUsgLpf,
    MfUsgOc,
    MfUsgSms,
)

HEAT = {"htcondw": 0.5984, "rhow": 998.2071, "htcapw": 4186.8}


def _model(ws, free, **heat):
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
    MfUsgBas(ml, ibound=1, strt=9.5, ifrefm=free)
    MfUsgLpf(ml, laytyp=0, hk=1.0, ss=1.0e-3)
    MfUsgSms(ml, linmeth=1)
    MfUsgBct(
        ml,
        itrnsp=1,
        mcomp=1,
        idisp=1,
        dl=0.0,
        dt=0.0,
        prsity=0.2,
        conc=10.0,
        iheat=1,
        htcaps=840.0,
        htconds=2.5,
        heat=15.0,
        **{**HEAT, **heat},
    )
    MfUsgOc(ml, stress_period_data={(0, 1): ["save head", "save concentration"]})
    return ml


def _item1c(path):
    # comment line, item 1a, then item 1c (no item 1b: IFMBC = 0)
    lines = path.read_text().replace("\r\n", "\n").split("\n")
    assert lines[0].startswith("#")
    return lines[2]


@pytest.mark.parametrize("free", [False, True], ids=["fixed", "free"])
def test_bct_heat_1c_digits(function_tmpdir, free):
    ml = _model(function_tmpdir, free)
    ml.write_input()
    words = _item1c(function_tmpdir / "m.bct").split()
    assert len(words) == 3
    got = [np.float32(float(w.replace("D", "E").replace("d", "e"))) for w in words]
    assert got == [np.float32(HEAT[k]) for k in ("htcondw", "rhow", "htcapw")]


_ECHO = re.compile(
    r"\((HTCONDW|RHOW|HTCAPW)\)\s*=\s*([-+0-9.EeDd]+)",
)


def _echo(ws):
    lst = (ws / "m.list").read_text(errors="replace")
    found = _ECHO.findall(lst)
    assert found, "no HTCONDW/RHOW/HTCAPW echo in the listing"
    return {k: float(v.replace("D", "E")) for k, v in found}


def _run(ws, free, hand=None, **heat):
    ml = _model(ws, free, **heat)
    ml.write_input()
    if hand is not None:
        p = ws / "m.bct"
        lines = p.read_text().split("\n")
        lines[2] = hand
        p.write_text("\n".join(lines))
    success, _ = ml.run_model(silent=True, report=True)
    assert success
    return _echo(ws)


@requires_usgt
@pytest.mark.parametrize("free", [False, True], ids=["fixed", "free"])
def test_usgt_exe_bct_heat_1c_flopy_equals_hand(function_tmpdir, free):
    flopy_echo = _run(function_tmpdir / "flopy", free)
    # list-directed item 1c by hand, full digits (glo2btnu1.f:386-388)
    hand_echo = _run(function_tmpdir / "hand", free, hand=" 0.5984 998.2071 4186.8")
    assert set(hand_echo) == {"HTCONDW", "RHOW", "HTCAPW"}
    assert flopy_echo == hand_echo


@requires_usgt
def test_usgt_exe_bct_heat_1c_rhow_sensitivity(function_tmpdir):
    base = _run(function_tmpdir / "a", False)
    other = _run(function_tmpdir / "b", False, rhow=998.4)
    assert base["RHOW"] != other["RHOW"]
