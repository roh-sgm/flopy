"""MfUsgWel: stress periods without data reuse the wells of the period before.

USG-T 2.8.1 GWF2WEL7U1RP (gwf2wel7u1.f:181-292) reads ITMP NP [ITMPCLN]
(:205-218, ITMPCLN only with CLN). ITMP < 0 keeps the groundwater wells of
the previous period and the count NNPWEL; ITMP >= 0 sets NNPWEL = ITMP
(:227-233). ITMPCLN works the same for the CLN wells and NNPWCLN (:237-243).
The groundwater wells are stored in WELL(1..NNPWEL) (:256-277), the CLN wells
after them, from WELL(NNPWEL+1) (:280-289), and NWELLS = NNPWEL + NNPWCLN
(:292). Reused CLN wells therefore keep their old positions: when ITMP
changes NNPWEL in a period with ITMPCLN < 0, the engine does not use the
previous CLN wells. In that case FloPy writes the previous CLN list again.

FloPy writes, for a period without data: 0 before the first period with
data, -1 after it (the docstring of MfUsgWel: the last list of wells
applies until the end of the simulation; ModflowWel does the same). A 0
given for a period, by the user or read from a file, is written as 0, and a
model with only CLN wells writes ITMP = 0 in every period.
"""

import warnings
from pathlib import Path

import numpy as np
import pytest

from autotest.usgt_exe import USGT_EXE, requires_usgt
from flopy.mfusg import (
    MfUsg,
    MfUsgBas,
    MfUsgCln,
    MfUsgDisU,
    MfUsgLpf,
    MfUsgOc,
    MfUsgSms,
    MfUsgWel,
)
from flopy.modflow import ModflowChd, ModflowDis
from flopy.utils import MfusgListBudget

NGW = 7  # groundwater nodes of the DISU line


def _disu_model(ws, nper, exe=None, external_path=None):
    """Line of NGW DISU nodes (one layer), CHD at both ends."""
    ml = MfUsg(
        modelname="m",
        model_ws=str(ws),
        structured=False,
        exe_name=exe or "mfusgt",
        external_path=external_path,
    )
    ja = []
    for i in range(NGW):
        ja += [i] + [j for j in (i - 1, i + 1) if 0 <= j < NGW]
    MfUsgDisU(
        ml,
        nodes=NGW,
        nlay=1,
        njag=len(ja),
        iac=np.array([2] + [3] * (NGW - 2) + [2]),
        ja=np.array(ja),
        ivsd=0,
        cl12=5.0,
        fahl=100.0,
        top=10.0,
        bot=0.0,
        area=100.0,
        nper=nper,
        perlen=1.0,
        nstp=1,
        steady=True,
    )
    MfUsgBas(ml, ibound=1, strt=5.0)
    MfUsgLpf(ml, laytyp=0, hk=1.0)
    MfUsgSms(ml, linmeth=1)
    ModflowChd(ml, stress_period_data={0: [[0, 10.0, 10.0], [NGW - 1, 0.0, 0.0]]})
    MfUsgOc(ml, stress_period_data={(k, 0): ["save head"] for k in range(nper)})
    return ml


def _cln(ml):
    """Two CLN nodes in one segment, linked to groundwater nodes 3 and 5."""
    return MfUsgCln(
        ml,
        ncln=1,
        iclnnds=-1,
        nndcln=2,
        nclngwc=2,
        node_prop=[[i, 1, 0, 10.0, 0.5, 1.57, 0, 0] for i in (1, 2)],
        cln_gwc=[[c, g, 0, 0.0, 10.0, 1.0, 0] for c, g in ((1, 3), (2, 5))],
        cln_circ=[[1, 0.5, 3.23e10]],
        strt=5.0,
    )


def _headers(path):
    """[ITMP, NP, ITMPCLN] of every stress period, in file order."""
    return [
        [int(t) for t in line.split("#")[0].split()]
        for line in Path(path).read_text().splitlines()
        if "# stress period" in line
    ]


@pytest.mark.parametrize("structured", [True, False], ids=["dis", "disu"])
def test_wel_omitted_periods_header(function_tmpdir, structured):
    """Periods without data: 0 before the first period with data, -1 after
    it, also between two periods with data."""
    ml = MfUsg(modelname="o", model_ws=str(function_tmpdir), structured=structured)
    ModflowDis(ml, nlay=1, nrow=1, ncol=NGW, nper=5)
    well = [0, 0, 3, -10.0] if structured else [3, -10.0]
    wel = MfUsgWel(ml, stress_period_data={1: [well], 3: [well, well]})
    wel.write_file()
    assert [h[0] for h in _headers(wel.fn_path)] == [0, 1, -1, 2, -1]
    assert [h[2] for h in _headers(wel.fn_path)] == [0] * 5
    re = MfUsgWel.load(wel.fn_path, ml, nper=5, check=False)
    for kper, n in ((0, 0), (1, 1), (2, 1), (3, 2), (4, 2)):
        data = re.stress_period_data[kper]
        assert (0 if data is None or np.isscalar(data) else len(data)) == n


def test_wel_cln_reuse_header(function_tmpdir):
    """A CLN period without data is -1 when the groundwater well count stays
    the same, and the previous CLN list written again when it changes."""
    ml = _disu_model(function_tmpdir, nper=4)
    wel = MfUsgWel(
        ml,
        stress_period_data={0: [[2, -1.0]], 2: [[2, -1.0], [4, -2.0]]},
        cln_stress_period_data={0: [[1, -3.0]]},
    )
    wel.write_file()
    assert _headers(wel.fn_path) == [[1, 0, 1], [-1, 0, -1], [2, 0, 1], [-1, 0, -1]]
    lines = Path(wel.fn_path).read_text().splitlines()
    i = next(k for k, line in enumerate(lines) if "# stress period 3" in line)
    assert [t.split()[:2] for t in lines[i + 1 : i + 4]] == [
        ["3", "-1.0"],
        ["5", "-2.0"],
        ["2", "-3.0"],
    ]


def test_wel_cln_explicit_reuse_expanded_with_warning(function_tmpdir):
    """An ITMPCLN of -1 given by the user where the groundwater well count
    changes is written as the previous CLN list, with a UserWarning; where
    the count stays the same it is written as -1 without a warning."""
    ml = _disu_model(function_tmpdir, nper=3)
    wel = MfUsgWel(
        ml,
        stress_period_data={0: [[2, -1.0]], 1: [[2, -1.0]], 2: [[2, -1.0], [4, -2.0]]},
        cln_stress_period_data={0: [[1, -3.0]], 1: -1, 2: -1},
    )
    with pytest.warns(UserWarning, match="stress period 3"):
        wel.write_file()
    assert _headers(wel.fn_path) == [[1, 0, 1], [1, 0, -1], [2, 0, 1]]

    wel2 = MfUsgWel(
        ml,
        stress_period_data={0: [[2, -1.0]], 1: [[2, -1.0]], 2: [[4, -2.0]]},
        cln_stress_period_data={0: [[1, -3.0]], 1: -1, 2: -1},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        wel2.write_file()
    assert _headers(wel2.fn_path) == [[1, 0, 1], [1, 0, -1], [1, 0, -1]]


# Groundwater and CLN reuse written by hand from the contract (free format,
# one well on node 3 in period 1, reused in period 2; one CLN well on CLN
# node 2 in period 1, reused in periods 2 and 3; two wells in period 3).
_HAND_WEL = """\
# WEL written by hand
2 0
1 0 1
3 -1.0
2 -3.0
-1 0 -1
2 0 -1
3 -1.0
5 -2.0
"""


def test_wel_hand_file_roundtrip(function_tmpdir):
    """A WEL file with ITMP and ITMPCLN of -1 loads with the lists of the
    previous period; FloPy rewrites it and the rewritten file loads to the
    same lists."""
    ml = _disu_model(function_tmpdir, nper=3)
    path = Path(function_tmpdir) / "hand.wel"
    path.write_text(_HAND_WEL)
    a = MfUsgWel.load(str(path), ml, nper=3, check=False)
    assert [list(a.stress_period_data[k]["node"]) for k in range(3)] == [
        [2],
        [2],
        [2, 4],
    ]
    assert [list(a.cln_stress_period_data[k]["node"]) for k in range(3)] == [
        [1],
        [1],
        [1],
    ]
    a.fn_path = str(function_tmpdir / "re.wel")
    a.write_file()
    b = MfUsgWel.load(a.fn_path, ml, nper=3, check=False)
    for k in range(3):
        for name in ("stress_period_data", "cln_stress_period_data"):
            x, y = getattr(a, name)[k], getattr(b, name)[k]
            np.testing.assert_array_equal(x["node"], y["node"])
            np.testing.assert_allclose(x["flux"], y["flux"])


def test_wel_only_cln_itmp_zero(function_tmpdir):
    """A model with only CLN wells writes ITMP = 0 in every period, never
    -1; the CLN periods without data reuse the CLN wells (ITMPCLN = -1)."""
    ml = _disu_model(function_tmpdir, nper=4)
    _cln(ml)
    wel = MfUsgWel(ml, cln_stress_period_data={0: [[1, -3.0]], 2: [[0, -1.0]]})
    wel.write_file()
    assert _headers(wel.fn_path) == [[0, 0, 1], [0, 0, -1], [0, 0, 1], [0, 0, -1]]


def test_wel_explicit_zero_header(function_tmpdir):
    """A 0 given for a period after a period with wells, for the groundwater
    and for the CLN wells, is written as 0 (no wells), not as -1."""
    ml = _disu_model(function_tmpdir, nper=4)
    _cln(ml)
    wel = MfUsgWel(
        ml,
        stress_period_data={0: [[2, -1.0]], 1: 0, 2: [[4, -2.0]]},
        cln_stress_period_data={0: [[1, -3.0]], 1: 0, 2: [[0, -1.0]]},
    )
    wel.write_file()
    assert _headers(wel.fn_path) == [[1, 0, 1], [0, 0, 0], [1, 0, 1], [-1, 0, -1]]


# Only CLN wells, written by hand: ITMP = 0 in every period, one CLN well
# in period 1 reused in period 2, none in period 3.
_HAND_WEL_ONLY_CLN = """\
# WEL written by hand
1 0
0 0 1
2 -3.0
0 0 -1
0 0 0
"""

# ITMP = 0 and ITMPCLN = 0 in the middle of the simulation, written by hand.
_HAND_WEL_ZERO = """\
# WEL written by hand
2 0
1 0 1
3 -1.0
2 -3.0
0 0 0
1 0 1
5 -2.0
1 -1.0
"""


@pytest.mark.parametrize(
    "text, expected",
    [
        (_HAND_WEL_ONLY_CLN, [[0, 0, 1], [0, 0, 1], [0, 0, 0]]),
        (_HAND_WEL_ZERO, [[1, 0, 1], [0, 0, 0], [1, 0, 1]]),
    ],
    ids=["only_cln", "zero_mid"],
)
def test_wel_hand_file_zero_roundtrip(function_tmpdir, text, expected):
    """A hand file with ITMP or ITMPCLN = 0 loads with no wells in that
    period, and FloPy writes the 0 again (not -1). A -1 loads as the list of
    the previous period and is written as that list."""
    ml = _disu_model(function_tmpdir, nper=3)
    _cln(ml)
    path = Path(function_tmpdir) / "hand.wel"
    path.write_text(text)
    a = MfUsgWel.load(str(path), ml, nper=3, check=False)
    a.fn_path = str(function_tmpdir / "re.wel")
    a.write_file()
    assert _headers(a.fn_path) == expected


def _wells_out(ws, nper):
    """Rate of the WELLS term (out) in each stress period, from the listing."""
    lst = MfusgListBudget(str(Path(ws) / "m.list"))
    inc = lst.get_incremental()
    assert len(inc) == nper
    name = next(n for n in inc.dtype.names if n.upper().startswith("WELLS_OUT"))
    return np.array(inc[name], dtype=float)


def _run(ml):
    ml.write_input()
    success, buff = ml.run_model(silent=True, report=True)
    assert success and any("normal termination" in b.lower() for b in buff)


@requires_usgt
def test_usgt_exe_wel_omitted_period_rate(function_tmpdir):
    """The well of period 1 keeps pumping in the periods without data: the
    FloPy file and the file written by hand with ITMP = -1 give the same
    rates; a hand file with ITMP = 0 stops the well."""
    rates = {}
    for case in ("flopy", "hand_m1", "hand_0"):
        ws = function_tmpdir / case
        ml = _disu_model(ws, nper=3, exe=USGT_EXE)
        wel = MfUsgWel(ml, stress_period_data={0: [[3, -2.0]]})
        if case != "flopy":
            itmp = "-1" if case == "hand_m1" else "0"
            text = f"# hand\n1 0\n1 0\n4 -2.0\n{itmp} 0\n{itmp} 0\n"
            ml.write_input()
            Path(wel.fn_path).write_text(text)
            success, buff = ml.run_model(silent=True, report=True)
            assert success and any("normal termination" in b.lower() for b in buff)
        else:
            _run(ml)
        rates[case] = _wells_out(ws, 3)
    np.testing.assert_allclose(rates["flopy"], [2.0, 2.0, 2.0], rtol=1e-6)
    np.testing.assert_allclose(rates["flopy"], rates["hand_m1"], rtol=1e-6)
    np.testing.assert_allclose(rates["hand_0"], [2.0, 0.0, 0.0], atol=1e-6)


@requires_usgt
def test_usgt_exe_wel_cln_reuse_count_change(function_tmpdir):
    """Period 2 adds a groundwater well and gives no CLN data: the CLN well
    of period 1 keeps pumping in the FloPy file (the CLN list written again),
    the same as a hand file that repeats the list."""
    rates = {}
    for case in ("flopy", "hand_repeat"):
        ws = function_tmpdir / case
        ml = _disu_model(ws, nper=2, exe=USGT_EXE)
        _cln(ml)
        wel = MfUsgWel(
            ml,
            stress_period_data={0: [[2, -1.0]], 1: [[2, -1.0], [4, -2.0]]},
            cln_stress_period_data={0: [[1, -3.0]]},
        )
        if case == "flopy":
            _run(ml)
        else:
            ml.write_input()
            Path(wel.fn_path).write_text(
                "# hand\n3 0\n1 0 1\n3 -1.0\n2 -3.0\n2 0 1\n3 -1.0\n5 -2.0\n2 -3.0\n"
            )
            success, buff = ml.run_model(silent=True, report=True)
            assert success and any("normal termination" in b.lower() for b in buff)
        rates[case] = _wells_out(ws, 2)
    np.testing.assert_allclose(rates["hand_repeat"], [4.0, 6.0], rtol=1e-6)
    np.testing.assert_allclose(rates["flopy"], rates["hand_repeat"], rtol=1e-6)


@requires_usgt
@pytest.mark.parametrize("case", ["only_cln", "explicit_zero", "hand_zero"])
def test_usgt_exe_wel_zero_rate(function_tmpdir, case):
    """ITMP and ITMPCLN = 0 in the FloPy file give the same rates as a file
    written by hand: only CLN wells (ITMP = 0 in every period, the CLN well
    reused), a 0 given for period 2 (no wells in periods 2 and 3), and a
    hand file with 0 in period 2 rewritten by FloPy."""
    hand = {
        "only_cln": "# hand\n1 0\n0 0 1\n2 -3.0\n0 0 -1\n0 0 -1\n",
        "explicit_zero": "# hand\n2 0\n1 0 1\n3 -1.0\n2 -3.0\n0 0 0\n-1 0 -1\n",
        "hand_zero": _HAND_WEL_ZERO,
    }[case]
    expected = {
        "only_cln": [3.0, 3.0, 3.0],
        "explicit_zero": [4.0, 0.0, 0.0],
        "hand_zero": [4.0, 0.0, 3.0],
    }[case]
    rates = {}
    for run in ("flopy", "hand"):
        ws = function_tmpdir / run
        ml = _disu_model(ws, nper=3, exe=USGT_EXE)
        _cln(ml)
        if case == "only_cln":
            wel = MfUsgWel(ml, cln_stress_period_data={0: [[1, -3.0]]})
        elif case == "explicit_zero":
            wel = MfUsgWel(
                ml,
                stress_period_data={0: [[2, -1.0]], 1: 0},
                cln_stress_period_data={0: [[1, -3.0]], 1: 0},
            )
        else:
            wel = MfUsgWel(ml, stress_period_data={0: [[2, -1.0]]})
        ml.write_input()
        if run == "hand":
            Path(wel.fn_path).write_text(hand)
        elif case == "hand_zero":
            path = ws / "hand.wel"
            path.write_text(hand)
            re = MfUsgWel.load(str(path), ml, nper=3, check=False)
            re.fn_path = wel.fn_path
            re.write_file()
            assert _headers(wel.fn_path) == [[1, 0, 1], [0, 0, 0], [1, 0, 1]]
        success, buff = ml.run_model(silent=True, report=True)
        assert success and any("normal termination" in b.lower() for b in buff)
        rates[run] = _wells_out(ws, 3)
    np.testing.assert_allclose(rates["hand"], expected, atol=1e-6)
    np.testing.assert_allclose(rates["flopy"], rates["hand"], atol=1e-6)


# The count of wells kept by the engine is reset by a 0 given for a period:
# for the CLN wells (a later -1 where NNPWEL changes then reuses no CLN
# wells) and for the groundwater wells (a later list of the same length
# changes NNPWEL, so the reused CLN list is written again). Rates W0 = 1,
# W1 = 2 (groundwater nodes 3 and 5), C0 = 4, C1 = 8 (CLN nodes 1 and 2);
# WELLS out of each period, computed by hand.
_ZERO_RESET = {
    "cln_zero": (
        {0: [[2, -1.0]], 2: [[2, -1.0], [4, -2.0]]},
        {0: [[0, -4.0]], 1: 0},
        [[1, 0, 1], [-1, 0, 0], [2, 0, -1]],
        [5.0, 1.0, 3.0],
    ),
    "gwf_zero": (
        {0: [[2, -1.0]], 1: 0, 2: [[4, -2.0]]},
        {0: [[0, -4.0]], 1: [[1, -8.0]]},
        [[1, 0, 1], [0, 0, 1], [1, 0, 1]],
        [5.0, 8.0, 10.0],
    ),
}


@pytest.mark.parametrize("case", list(_ZERO_RESET))
def test_wel_zero_resets_count_header(function_tmpdir, case):
    """After a 0 given for the CLN wells, a -1 where NNPWEL changes stays
    -1 (no CLN wells to reuse); after a 0 given for the groundwater wells, a
    list of one well changes NNPWEL and the CLN list is written again."""
    gwf, cln, headers, _ = _ZERO_RESET[case]
    ml = _disu_model(function_tmpdir, nper=3)
    _cln(ml)
    wel = MfUsgWel(ml, stress_period_data=gwf, cln_stress_period_data=cln)
    wel.write_file()
    assert _headers(wel.fn_path) == headers


@requires_usgt
@pytest.mark.parametrize("case", list(_ZERO_RESET))
def test_usgt_exe_wel_zero_resets_count_rate(function_tmpdir, case):
    """The rates of the cases above, run with the engine, are the ones
    computed by hand."""
    gwf, cln, headers, rates = _ZERO_RESET[case]
    ml = _disu_model(function_tmpdir, nper=3, exe=USGT_EXE)
    _cln(ml)
    wel = MfUsgWel(ml, stress_period_data=gwf, cln_stress_period_data=cln)
    _run(ml)
    assert _headers(wel.fn_path) == headers
    np.testing.assert_allclose(_wells_out(function_tmpdir, 3), rates, atol=1e-6)


def _records(path, ws, ncol):
    """(node, flux) of every list of a WEL file, in file order, with the
    open/close files read (text, or float32 records when BINARY)."""
    out = []
    for line in Path(path).read_text().splitlines()[2:]:
        if "# stress period" in line:
            continue
        tokens = line.split()
        if tokens[0].lower() == "open/close":
            fn = Path(ws) / tokens[1]
            if "(BINARY)" in line:
                rec = np.fromfile(fn, dtype=np.float32).reshape(-1, ncol)
                out += [(int(r[0]), float(r[1])) for r in rec]
            else:
                out += [
                    (int(t.split()[0]), float(t.split()[1]))
                    for t in fn.read_text().splitlines()
                ]
        else:
            out.append((int(tokens[0]), float(tokens[1])))
    return out


# Groundwater and CLN lists of each case (nper 3), and the stress periods
# (1-based) that write both lists to a file, where the external files
# collide; None when no period does. In gwf_int0 period 2 gives ITMP = 0
# (no groundwater list written), so only period 1 collides.
_SHARED_FILES = {
    "gwf_only": ({0: [[2, -1.0]], 2: [[2, -1.0], [4, -2.0]]}, {}, None),
    "cln_only": ({}, {0: [[0, -4.0]], 2: [[1, -8.0]]}, None),
    "same_period": ({0: [[2, -1.0]]}, {0: [[0, -4.0]]}, "1"),
    "different_periods": ({0: [[2, -1.0]]}, {1: [[0, -4.0]]}, None),
    "cln_rewritten": (
        {1: [[2, -1.0]], 2: [[2, -1.0], [4, -2.0]]},
        {0: [[0, -4.0]]},
        None,
    ),
    "count_change": (
        {0: [[2, -1.0]], 2: [[2, -1.0], [4, -2.0]]},
        {0: [[0, -4.0]]},
        "1",
    ),
    "gwf_int0": ({0: [[2, -1.0]], 1: 0}, {0: [[0, -4.0]], 1: [[1, -8.0]]}, "1"),
}


@pytest.mark.parametrize("mode", ["internal", "external", "binary", "fixed"])
@pytest.mark.parametrize("case", list(_SHARED_FILES))
def test_wel_shared_list_files_warning(function_tmpdir, case, mode):
    """With external or binary lists, a UserWarning naming the stress
    periods is given exactly when a period writes both lists to a file: the
    files then differ from the internal lists (the CLN list overwrites the
    groundwater one). The written file is the same with or without the
    warning. With fixed format and an external_path the lists stay in the
    WEL file and there is no warning."""
    gwf, cln, shared = _SHARED_FILES[case]
    ml = _disu_model(function_tmpdir / "internal", nper=3)
    ref = MfUsgWel(
        ml, stress_period_data=gwf or None, cln_stress_period_data=cln or None
    )
    ref.write_file()
    ws = function_tmpdir / mode
    ext = "ext" if mode in ("external", "fixed") else None
    ml = _disu_model(ws, nper=3, external_path=ext)
    if mode == "fixed":
        ml.array_free_format = False
    wel = MfUsgWel(
        ml,
        stress_period_data=gwf or None,
        cln_stress_period_data=cln or None,
        binary=mode == "binary",
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wel.write_file()
    warned = [w for w in caught if "share the same file name" in str(w.message)]
    expected = shared is not None and mode in ("external", "binary")
    assert len(warned) == int(expected)
    if expected:
        assert issubclass(warned[0].category, UserWarning)
        assert f"stress periods {shared} share" in str(warned[0].message)
    if mode == "fixed":
        assert "open/close" not in Path(wel.fn_path).read_text()
    assert _headers(wel.fn_path) == _headers(ref.fn_path)
    ncol = len(wel.stress_period_data.dtype.names)
    same = _records(wel.fn_path, ws, ncol) == _records(
        ref.fn_path, function_tmpdir / "internal", ncol
    )
    assert same is not expected
