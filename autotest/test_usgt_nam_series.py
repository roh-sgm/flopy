"""USG-T time-series files of recharge (RTS, name-file type RTS) and of
evapotranspiration (EVS, name-file type EVS): MfUsgRts and MfUsgEvs.

USG-T 2.8.1 and 2.7.0 read one record per READ(unit,*): tstart, tend, factor
and one value per zone (gwf2rch8u1.f:418, gwf2evt8u1.f:443, glo2basu1.f:3332,
:3372). The number of zones is INRCHZONES (RCH, > 0) or INEVTZONES (EVT, >= 0)
of stress period 1, not the number given with the RTS / ETS option
(gwf2rch8u1.f:408, gwf2evt8u1.f:434). RCH adds the series to the recharge of
the period; EVT replaces the ET rate (glo2basu1.f:3357, :3396).
MfUsg.load keeps both files as opaque references; a series package added to
the model takes the place of the kept entry of its type.
"""

import re
from pathlib import Path

import numpy as np
import pytest

import flopy.mfusg as fmu
from autotest.test_usg_transport import (
    _G03_BASE,
    _G03_EVS_LINE,
    _G03_EVT_PLAIN,
    _G03_RCH_PLAIN,
    _g03_fixture,
    _g03_load,
    _g03_nam_entries,
)
from autotest.usgt_exe import USGT_EXE, requires_usgt
from flopy.mbase import run_model
from flopy.mfusg import (
    MfUsg,
    MfUsgBas,
    MfUsgChd,
    MfUsgDisU,
    MfUsgLpf,
    MfUsgOc,
    MfUsgRch,
    MfUsgSms,
)
from flopy.modflow import ModflowChd, ModflowDis
from flopy.utils import HeadFile, HeadUFile

KINDS = {
    "rts": ("MfUsgRts", "RTS", 161, 2),
    "evs": ("MfUsgEvs", "EVS", 162, 1),
}


def _cls(kind):
    """The series class; on the base tree it does not exist (red test)."""
    name = KINDS[kind][0]
    cls = getattr(fmu, name, None)
    assert cls is not None, f"{name} does not exist in flopy.mfusg"
    return cls


# hand-written records (one zone more for RTS than for EVS)
DATA = {
    "rts": [
        [0.0, 4.0, 1.0, 1.0e-3, 2.0e-3],
        [4.0, 10.0, 1.0, 3.0e-3, 1.0e-3],
        [10.0, 1.0e6, 1.0, 0.0, 0.0],
    ],
    "evs": [[0.0, 6.0, 1.0, 5.0e-4], [6.0, 10.0, 1.0, 1.0e-4], [10.0, 1.0e6, 1.0, 0.0]],
}
# what FloPy writes for DATA (repr of each value, one record per line)
TEXT = {
    "rts": "0.0 4.0 1.0 0.001 0.002\n4.0 10.0 1.0 0.003 0.001\n"
    "10.0 1000000.0 1.0 0.0 0.0\n",
    "evs": "0.0 6.0 1.0 0.0005\n6.0 10.0 1.0 0.0001\n10.0 1000000.0 1.0 0.0\n",
}


def _model(ws):
    return MfUsg(modelname="t", model_ws=str(ws), structured=False)


# ------------------------------------------------------------ N1, N8: build


@pytest.mark.parametrize("kind", ["rts", "evs"])
def test_series_build_write_exact(function_tmpdir, kind):
    """Records are written one per line with the exact float text, under the
    default unit and the name-file type of the series."""
    cls = _cls(kind)
    _, ftype, unit, nz = KINDS[kind]
    ml = _model(function_tmpdir)
    pkg = cls(ml, data=DATA[kind])
    assert ml.get_package(ftype) is pkg
    assert pkg.unit_number == [unit] and pkg.file_name == [f"t.{kind}"]
    assert pkg.nzones == nz and pkg.data.shape == (3, 3 + nz)
    np.testing.assert_array_equal(pkg.tstart, [0.0, DATA[kind][1][0], 10.0])
    np.testing.assert_array_equal(pkg.values, [r[3:] for r in DATA[kind]])
    pkg.write_file(check=False)
    assert (function_tmpdir / f"t.{kind}").read_text() == TEXT[kind]
    assert f"{ftype:14s} {unit:5d}  t.{kind}" in ml.get_name_file_entries()


def test_series_data_is_a_copy(function_tmpdir):
    cls = _cls("rts")
    given = np.array(DATA["rts"])
    pkg = cls(_model(function_tmpdir), data=given)
    given[0, 3] = 9.0
    assert pkg.data[0, 3] == 1.0e-3


# ------------------------------------------------------------ N2: load


_LOAD_CASES = {
    # id: (text, expected records, warning match or None)
    "plain": (
        "0 4 1 1.0e-3 2.0e-3\n4 10 1 3.0e-3 1.0e-3\n",
        [[0, 4, 1, 1e-3, 2e-3], [4, 10, 1, 3e-3, 1e-3]],
        None,
    ),
    "commas_d_repeat": (
        "0.0, 4.0, 1.0, 1.0d-3, 2.0D-3\n4.0,10.0,1.0 2*2.0e-3\n",
        [[0, 4, 1, 1e-3, 2e-3], [4, 10, 1, 2e-3, 2e-3]],
        None,
    ),
    "blank_lines": (
        "\n0 4 1 1e-3 2e-3\n\n   \n4 10 1 3e-3 1e-3\n\n",
        [[0, 4, 1, 1e-3, 2e-3], [4, 10, 1, 3e-3, 1e-3]],
        None,
    ),
    "multiline_no_gap": (
        "0 4 1 1e-3\n 2e-3\n4 10 1\n 3e-3 1e-3\n",
        [[0, 4, 1, 1e-3, 2e-3], [4, 10, 1, 3e-3, 1e-3]],
        "one line",
    ),
    "extra_values": (
        "0 4 1 1e-3 2e-3 9.0\n4 10 1 3e-3 1e-3 9.0 8.0\n",
        [[0, 4, 1, 1e-3, 2e-3], [4, 10, 1, 3e-3, 1e-3]],
        "not read by USG-T",
    ),
    # after the last value of a record USG-T reads nothing (probes in both
    # engines run the same as without it)
    "comment_after_record": (
        "0 4 1 1e-3 2e-3 # note\n4 10 1 3e-3 1e-3#note\n",
        [[0, 4, 1, 1e-3, 2e-3], [4, 10, 1, 3e-3, 1e-3]],
        "not read by USG-T",
    ),
    "slash_after_record": (
        "0 4 1 1e-3 2e-3 /\n4 10 1 3e-3 1e-3/\n",
        [[0, 4, 1, 1e-3, 2e-3], [4, 10, 1, 3e-3, 1e-3]],
        "not read by USG-T",
    ),
    "text_after_record": (
        "0 4 1 1e-3 2e-3 abc ,, 0*1\n4 10 1 3e-3 1e-3\n",
        [[0, 4, 1, 1e-3, 2e-3], [4, 10, 1, 3e-3, 1e-3]],
        "not read by USG-T",
    ),
    # a comma at the end of a line, or at the start of a continuation line,
    # only separates
    "comma_starts_continuation": (
        "0 4 1 1e-3\n, 2e-3\n4 10 1 3e-3 1e-3\n",
        [[0, 4, 1, 1e-3, 2e-3], [4, 10, 1, 3e-3, 1e-3]],
        "one line",
    ),
    "comma_ends_line": (
        "0 4 1 1e-3,\n2e-3\n4 10 1 3e-3 1e-3\n",
        [[0, 4, 1, 1e-3, 2e-3], [4, 10, 1, 3e-3, 1e-3]],
        "one line",
    ),
}


@pytest.mark.parametrize("case", list(_LOAD_CASES))
def test_series_load_handwritten(function_tmpdir, case):
    """Hand-written files are read as USG-T reads them (READ(unit,*) with
    the number of zones known); the rewrite has one record per line and
    reloads to the same numbers."""
    cls = _cls("rts")
    text, expected, warn = _LOAD_CASES[case]
    src = function_tmpdir / "hand.rts"
    src.write_text(text)
    ml = _model(function_tmpdir / "out")
    if warn is None:
        pkg = cls.load(str(src), ml, nzones=2, check=False)
    else:
        with pytest.warns(UserWarning, match=warn):
            pkg = cls.load(str(src), ml, nzones=2, check=False)
    np.testing.assert_array_equal(pkg.data, np.array(expected, dtype=float))
    pkg.write_file(check=False)
    out = Path(pkg.fn_path).read_text()
    assert len(out.splitlines()) == len(expected)
    again = cls.load(pkg.fn_path, _model(function_tmpdir / "again"), nzones=2)
    np.testing.assert_array_equal(again.data, pkg.data)


def test_series_load_evs_zero_zones(function_tmpdir):
    """INEVTZONES 0: three values per record (USG-T applies no ET); nzones=0
    is a valid count, distinct from None."""
    cls = _cls("evs")
    src = function_tmpdir / "z.evs"
    src.write_text("0 6 1\n6 10 1\n")
    ml = _model(function_tmpdir)
    pkg = cls.load(str(src), ml, nzones=0, check=False)
    assert pkg.nzones == 0
    np.testing.assert_array_equal(pkg.data, [[0, 6, 1], [6, 10, 1]])
    # 0 is a known count, not "unknown" (None): on a model like this one,
    # without nzones the class cannot tell the count
    with pytest.raises(ValueError, match="not known"):
        cls.load(str(src), _model(function_tmpdir / "other"), check=False)


# ------------------------------------------------------------ N3: nzones


def _rch_model(function_tmpdir, header="RTS 2"):
    ws = _g03_fixture(function_tmpdir / "m", evs=None)
    rch = (ws / "t.rch").read_text().replace("RTS 2", header)
    (ws / "t.rch").write_text(rch)
    return _g03_load(ws, load_only=_G03_BASE + ["RCH"])


@pytest.mark.parametrize("source", ["argument", "rch", "rch_header_differs"])
def test_series_nzones_source(function_tmpdir, source):
    """RTS takes the number of zones from the argument, else from INRCHZONES
    of period 1 of the model RCH (not from the RTS option, gwf2rch8u1.f:408)."""
    cls = _cls("rts")
    header = "RTS 5" if source == "rch_header_differs" else "RTS 2"
    ml = _rch_model(function_tmpdir, header)
    src = function_tmpdir / "x.rts"
    src.write_text("0 4 1 1e-3 2e-3\n4 1e6 1 3e-3 1e-3\n")
    kw = {"nzones": 2} if source == "argument" else {}
    pkg = cls.load(str(src), ml, check=False, **kw)
    assert pkg.nzones == 2


@pytest.mark.parametrize("kind", ["rts", "evs"])
def test_series_nzones_unknown_rejected(function_tmpdir, kind):
    cls = _cls(kind)
    ml = _model(function_tmpdir)
    src = function_tmpdir / f"x.{kind}"
    src.write_text("0 4 1 1e-3 2e-3\n")
    with pytest.raises(ValueError, match="number of zones"):
        cls.load(str(src), ml)
    assert ml.get_package(KINDS[kind][1]) is None


# ------------------------------------------------------------ N4: rejected


_BAD = {
    # id: (text, match)
    "comment_line": ("0 4 1 1e-3 2e-3\n# note\n4 1e6 1 0 0\n", "comment"),
    "comment_mid_record": (
        "0 4 1 1e-3 2e-3\n4 6 1 # 3e-3 1e-3\n6 1e6 1 0 0\n",
        "comment",
    ),
    "slash": ("0 4 1 1e-3 2e-3\n4 6 1 3e-3 /\n6 1e6 1 0 0\n", "every value"),
    "slash_after_comma": (
        "0 4 1 1e-3 2e-3\n4 6 1 3e-3, /\n6 1e6 1 0 0\n",
        "has '/'",
    ),
    "null_commas": ("0 4 1 1e-3 2e-3\n4,1e6,1,,1e-3\n", "every value"),
    "null_repeat": ("0 4 1 1e-3 2e-3\n4 1e6 1 2*\n", "every value"),
    "multiline_after_gap": (
        "0 4 1 1e-3 2e-3\n6 10 1\n 3e-3 1e-3\n10 1e6 1 0 0\n",
        "one record per line",
    ),
    "incomplete_end": ("0 4 1 1e-3\n", "incomplete record"),
    "empty": ("\n\n", "no record"),
    "not_a_number": ("0 4 1 1e-3 abc\n", "line 1: 'abc' is not a number"),
    "zero_repeat": ("0 4 1 1e-3 2e-3\n4 1e6 1 0*3 1e-3\n", "not a number"),
    "comma_starts_record": (
        "0 4 1 1e-3 2e-3\n, 4 1e6 1 0 0\n",
        "starts a record with a comma, which USG-T reads as a null value: the "
        "values that follow are read one place later",
    ),
    "comma_starts_first_record": (
        ", 4 1 1e-3 2e-3\n4 1e6 1 0 0\n",
        "line 1 starts a record with a comma, which USG-T reads as a null "
        "value: the values that follow are read one place later",
    ),
    # a comment between records, and a complete record after it on two lines
    "comment_line_then_record_on_two_lines": (
        "0 4 1 1e-3 2e-3\n# note\n4 1e6\n 1 0 0\n",
        "comment",
    ),
    # lines after the last complete record (USG-T does not read them when
    # the last tend is far after the end, probes p19c-p19g)
    "after_last_comment": (
        "0 4 1 1e-3 2e-3\n4 1e6 1 0 0\n# note\n",
        "after the last complete record",
    ),
    "after_last_slash": (
        "0 4 1 1e-3 2e-3\n4 1e6 1 0 0\n/\n",
        "after the last complete record",
    ),
    "after_last_text": (
        "0 4 1 1e-3 2e-3\n4 1e6 1 0 0\nend\n",
        "after the last complete record",
    ),
    "after_last_incomplete": (
        "0 4 1 1e-3 2e-3\n4 1e6 1 0 0\n1e6 2e6 1\n",
        "after the last complete record",
    ),
    "after_last_comment_mid": (
        "0 4 1 1e-3 2e-3\n4 1e6 1 0 0\n1e6 2e6 # 1 0 0\n",
        "after the last complete record",
    ),
    "after_last_one_short_then_comment": (
        "0 4 1 1e-3 2e-3\n4 1e6 1 0 0\n1e6 2e6 1 0 # note\n",
        "after the last complete record",
    ),
    "after_last_incomplete_two_lines": (
        "0 4 1 1e-3 2e-3\n4 1e6 1 0 0\n1e6 2e6\n 1 3e-3\n",
        "line 3 is after the last complete record",
    ),
    "after_last_incomplete_three_lines": (
        "0 4 1 1e-3 2e-3\n4 1e6 1 0 0\n1e6\n 2e6\n 1\n",
        "line 3 is after the last complete record",
    ),
    "exponent_no_letter": ("0 4 1 1e-3 2e-3\n4 1e6 1 1.0-3 0\n", "not a number"),
    "comma_ends_and_starts_line": (
        "0 4 1 1e-3 2e-3\n4 1e6 1 3e-3,\n, 1e-3\n",
        "null value",
    ),
    "comma_blank_line_comma": (
        "0 4 1 1e-3 2e-3\n4 1e6 1 3e-3,\n\n, 1e-3\n",
        "null value",
    ),
}


@pytest.mark.parametrize("case", list(_BAD))
def test_series_load_rejected(function_tmpdir, case):
    """Forms that USG-T stops on, or reads with values of another record,
    raise ValueError (with what to write instead); no package is added."""
    cls = _cls("rts")
    text, match = _BAD[case]
    src = function_tmpdir / "bad.rts"
    src.write_text(text)
    ml = _model(function_tmpdir)
    with pytest.raises(ValueError, match=match):
        cls.load(str(src), ml, nzones=2)
    assert ml.get_package("RTS") is None and ml.packagelist == []


# ------------------------------------------------------------ N5: data


_BAD_DATA = {
    "one_dim": [0.0, 4.0, 1.0, 1e-3, 2e-3],
    "no_rows": np.zeros((0, 5)),
    "too_few_columns": [[0.0, 4.0, 1.0]],
    "nan": [[0.0, 4.0, 1.0, np.nan, 2e-3]],
    "inf": [[0.0, np.inf, 1.0, 1e-3, 2e-3]],
    "text": [["a", "b", "c", "d", "e"]],
    "ragged": [[0.0, 4.0, 1.0, 1e-3], [4.0, 10.0, 1.0]],
}


@pytest.mark.parametrize("case", list(_BAD_DATA))
def test_series_invalid_data_rejected(function_tmpdir, case):
    cls = _cls("rts")
    ml = _model(function_tmpdir)
    with pytest.raises(ValueError, match="data"):
        cls(ml, data=_BAD_DATA[case])
    assert ml.packagelist == []


def test_series_evs_needs_three_columns(function_tmpdir):
    cls = _cls("evs")
    ml = _model(function_tmpdir)
    with pytest.raises(ValueError, match="data"):
        cls(ml, data=[[0.0, 6.0]])
    assert cls(ml, data=[[0.0, 6.0, 1.0]]).nzones == 0


@pytest.mark.parametrize("case", ["nan", "too_few_columns", "one_dim"])
def test_series_write_checks_data_first(function_tmpdir, case):
    """data changed after construction is checked before the file is
    opened: no file is written."""
    cls = _cls("rts")
    ml = _model(function_tmpdir)
    pkg = cls(ml, data=DATA["rts"])
    pkg.data = _BAD_DATA[case]
    with pytest.raises(ValueError, match="data"):
        pkg.write_file(check=False)
    assert not (function_tmpdir / "t.rts").exists()


# ------------------------------------------------------------ N6: check


def _check_model(function_tmpdir, with_rch=None, with_evt=False):
    ws = _g03_fixture(function_tmpdir / "m", rts=None, evs=None)
    load_only = list(_G03_BASE)
    if with_rch is not None:
        (ws / "t.rch").write_text(with_rch)
        nam = (ws / "t.nam").read_text() + "RCH               18  t.rch\n"
        (ws / "t.nam").write_text(nam)
        load_only.append("RCH")
    if with_evt:
        (ws / "t.evt").write_text(_G03_EVT_PLAIN)
        nam = (ws / "t.nam").read_text() + "EVT               17  t.evt\n"
        (ws / "t.nam").write_text(nam)
        load_only.append("EVT")
    return _g03_load(ws, load_only=load_only)


_RCH_RTS2 = (
    "# RCH\n 1 0 RTS 2\n 0 INRCHZONES 2\nCONSTANT 0.0\nINTERNAL 1 (FREE) -1\n 0 1 2\n"
)
_GOOD = [[0.0, 4.0, 1.0, 1e-3, 2e-3], [4.0, 1e6, 1.0, 0.0, 0.0]]
_CHECKS = {
    # id: (kind, rch text or None, evt, data, match)
    "rch_without_rts": ("rts", _G03_RCH_PLAIN, False, _GOOD, "no RTS option"),
    "zones_differ": ("rts", _RCH_RTS2, False, [[0, 1e6, 1, 1e-3]], "zones"),
    "evt_without_ets": ("evs", None, True, [[0, 1e6, 1, 1e-4]], "ETS"),
    "tend_not_after_tstart": (
        "rts",
        _RCH_RTS2,
        False,
        [[0, 4, 1, 0, 0], [5, 5, 1, 0, 0], [5, 1e6, 1, 0, 0]],
        "tend",
    ),
    "tend_not_increasing": (
        "rts",
        _RCH_RTS2,
        False,
        [[0, 4, 1, 0, 0], [1, 2, 1, 0, 0], [4, 1e6, 1, 0, 0]],
        "tend",
    ),
    "last_tend_short": ("rts", _RCH_RTS2, False, [[0, 10, 1, 0, 0]], "simulated"),
    "first_tstart_late": ("rts", _RCH_RTS2, False, [[2, 1e6, 1, 0, 0]], "first"),
}


@pytest.mark.parametrize("case", list(_CHECKS))
def test_series_check_warnings(function_tmpdir, case):
    """check() warns (UserWarning and summary), and writing never raises."""
    kind, rch, evt, data, match = _CHECKS[case]
    cls = _cls(kind)
    ml = _check_model(function_tmpdir, with_rch=rch, with_evt=evt)
    pkg = cls(ml, data=data)
    with pytest.warns(UserWarning, match=match):
        chk = pkg.check(verbose=False)
    assert any(re.search(match, str(d)) for d in chk.summary_array["desc"])
    with pytest.warns(UserWarning, match=match):
        pkg.write_file()
    assert Path(pkg.fn_path).exists()
    ml.write_input()  # the model write does not run package checks


def test_series_check_clean(function_tmpdir, recwarn):
    cls = _cls("rts")
    ml = _check_model(function_tmpdir, with_rch=_RCH_RTS2)
    chk = cls(ml, data=_GOOD).check(verbose=False)
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]
    assert len(chk.summary_array) == 0


# ------------------------------------------------------------ N7: handle


@pytest.mark.parametrize("kind", ["rts", "evs"])
def test_series_caller_handle_not_closed(function_tmpdir, kind):
    cls = _cls(kind)
    src = function_tmpdir / f"h.{kind}"
    src.write_text(TEXT[kind])
    with open(src) as fh:
        pkg = cls.load(fh, _model(function_tmpdir), nzones=KINDS[kind][3])
        assert not fh.closed
    np.testing.assert_array_equal(pkg.data, DATA[kind])


@pytest.mark.parametrize("kind", ["rts", "evs"])
def test_series_write_to_caller_handle(function_tmpdir, kind):
    """write_file(f=handle) writes the records there and leaves it open; the
    package file is not written."""
    cls = _cls(kind)
    pkg = cls(_model(function_tmpdir), data=DATA[kind])
    out = function_tmpdir / "out.txt"
    with open(out, "w") as fh:
        pkg.write_file(check=False, f=fh)
        assert not fh.closed
        fh.write("end\n")
    assert out.read_text() == TEXT[kind] + "end\n"
    assert not Path(pkg.fn_path).exists()


# ------------------------------------------------------------ N9: kept entries


_RTS_FLOPY = (
    "0.0 4.0 1.0 0.001 0.002\n4.0 10.0 1.0 0.003 0.001\n10.0 1000000.0 1.0 0.0 0.0\n"
)


def _adopt(ml, ws, rel="ts/rech.rts"):
    cls = _cls("rts")
    with pytest.warns(UserWarning, match="rewritten"):
        return cls.load(str(Path(ws) / rel), ml, nzones=2, check=False)


def test_series_adopts_kept_entry_same_ws(function_tmpdir):
    """Loaded as a package, the series takes the unit and relative path of
    the kept entry; the name file lists it once and the file is rewritten
    with FloPy's format. The EVS entry stays kept."""
    ws = _g03_fixture(function_tmpdir)
    ml = _g03_load(ws)
    pkg = _adopt(ml, ws)
    assert pkg.unit_number == [40] and pkg.file_name == ["ts/rech.rts"]
    ml.write_input()
    assert _g03_nam_entries(ws) == ["RTS               40  ts/rech.rts", _G03_EVS_LINE]
    assert (ws / "ts" / "rech.rts").read_text() == _RTS_FLOPY


def test_series_adopts_kept_entry_new_ws(function_tmpdir):
    """In a new workspace the package writes its file and creates its folder
    (the kept RTS entry, which would copy it, is neither written nor copied).
    Paths are compared as posix (the name file writes them so)."""
    src = _g03_fixture(function_tmpdir / "src")
    ml = _g03_load(src)
    pkg = _adopt(ml, src)
    assert Path(pkg.file_name[0]).as_posix() == "ts/rech.rts"
    new = function_tmpdir / "new"
    ml.change_model_ws(str(new))
    assert not (new / "ts").exists()
    ml.write_input()
    rts, evs = _g03_nam_entries(new)
    ftype, unit, fname = rts.split()
    assert (ftype, unit) == ("RTS", "40")
    assert Path(fname).as_posix() == "ts/rech.rts"
    assert evs == _G03_EVS_LINE
    assert (new / "ts" / "rech.rts").read_text() == _RTS_FLOPY
    assert (new / "et.evs").read_bytes() == (src / "et.evs").read_bytes()


def test_series_adopt_drops_options(function_tmpdir):
    _cls("rts")
    ws = _g03_fixture(function_tmpdir, rts="RTS               40  ts/rech.rts FLUSH")
    ml = _g03_load(ws)
    with pytest.warns(UserWarning, match="FLUSH"):
        _adopt(ml, ws)
    ml.write_input()
    assert _g03_nam_entries(ws)[0] == "RTS               40  ts/rech.rts"


def test_series_adopt_path_with_spaces_default_name(function_tmpdir):
    """A path the package name-file line cannot carry (spaces) is replaced by
    the default file name; the unit is kept."""
    _cls("rts")
    ws = _g03_fixture(function_tmpdir, rts="RTS               40  'ts dir/r s.rts'")
    ml = _g03_load(ws)
    with pytest.warns(UserWarning, match="default name"):
        pkg = _cls("rts").load(str(ws / "ts dir" / "r s.rts"), ml, nzones=2)
    assert pkg.unit_number == [40] and pkg.file_name == ["t.rts"]
    ml.write_input()
    assert _g03_nam_entries(ws)[0] == "RTS               40  t.rts"
    assert (ws / "t.rts").read_text() == _RTS_FLOPY
    assert (ws / "ts dir" / "r s.rts").read_text() != _RTS_FLOPY  # untouched


def test_series_constructed_replaces_kept_entry(function_tmpdir):
    """A series built with the class (no load) also takes the place of the
    kept entry of its type, under its own unit."""
    ws = _g03_fixture(function_tmpdir)
    ml = _g03_load(ws)
    before = (ws / "ts" / "rech.rts").read_bytes()
    _cls("rts")(ml, data=DATA["rts"])
    ml.write_input()
    assert _g03_nam_entries(ws) == ["RTS              161  t.rts", _G03_EVS_LINE]
    assert (ws / "ts" / "rech.rts").read_bytes() == before
    # the kept entries still list what the name file had
    assert [e["filetype"] for e in ml.preserved_nam_entries] == ["RTS", "EVS"]


def test_series_removed_package_restores_kept_entry(function_tmpdir):
    ws = _g03_fixture(function_tmpdir)
    ml = _g03_load(ws)
    before = (ws / "ts" / "rech.rts").read_bytes()
    _cls("rts")(ml, data=DATA["rts"])
    ml.remove_package("RTS")
    ml.write_input()
    assert _g03_nam_entries(ws) == ["RTS               40  ts/rech.rts", _G03_EVS_LINE]
    assert (ws / "ts" / "rech.rts").read_bytes() == before


def test_series_two_models_no_shared_state(function_tmpdir):
    """Two models loaded from the same files: the one with the package lists
    the package, the other keeps both opaque entries (no shared state)."""
    src = _g03_fixture(function_tmpdir / "src")
    ml1, ml2 = _g03_load(src), _g03_load(src)
    _cls("evs")(ml1, data=DATA["evs"])
    for ml, name in ((ml1, "one"), (ml2, "two")):
        ml.change_model_ws(str(function_tmpdir / name))
    ml2.write_input()
    ml1.write_input()
    assert _g03_nam_entries(function_tmpdir / "two") == [
        "RTS               40  ts/rech.rts",
        _G03_EVS_LINE,
    ]
    assert (function_tmpdir / "two" / "et.evs").read_bytes() == (
        src / "et.evs"
    ).read_bytes()
    assert _g03_nam_entries(function_tmpdir / "one") == [
        "EVS              162  t.evs",
        "RTS               40  ts/rech.rts",
    ]
    assert not (function_tmpdir / "one" / "et.evs").exists()
    assert ml1.preserved_nam_entries == ml2.preserved_nam_entries


# ------------------------------------------------------------ engine


_E_DISU = """# DISU
3 1 7 0 1 4 2 0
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
     10.000000             1  1.000000  TR
"""
_E_FILES = {
    "t.disu": _E_DISU,
    "t.bas": "# BAS6\nUNSTRUCTURED FREE\nCONSTANT 1 #ibound\n   -999.99\n"
    "CONSTANT 10.0 #strt\n",
    "t.lpf": "# LPF\n 0 -1E+30 0 0\n 0\n 0\n 1.0\n 0\n 0\n"
    "CONSTANT 1.0 #hk\nCONSTANT 1.0 #vka\nCONSTANT 1.0E-3 #ss\n",
    "t.sms": "# SMS\n  1.00e-09  1.00e-11       100       100         2         1"
    "         1\n  7.00e-01  1.00e-01  2.00e-01  1.00e-03        20  1.00e+04"
    "  2.00e-01  1.00e+02\n         2         0         7         2         0"
    "  0.00e+00         0  1.00e-03\n",
    "t.chd": "# CHD\n 1\n 1 0\n 1 10.0 10.0\n",
    "t.oc": "# OC\nATSA NPSTPS 1\nHEAD PRINT FORMAT 0\nHEAD SAVE UNIT 51\n"
    "COMPACT BUDGET AUX\nperiod 1 step 1\n  save head\n  print budget\n",
    "t.rch": "# RCH\n 1 0 RTS 2\n 0 INRCHZONES 2\nCONSTANT 1.0e-3\n"
    "INTERNAL 1 (FREE) -1\n 0 1 2\n",
    "t.evt": "# EVT\n 1 0 ETS 1\n 0 0 0 INEVTZONES 1\nCONSTANT 5.0\nCONSTANT 2.0e-4\n"
    "CONSTANT 1.0\nINTERNAL 1 (FREE) -1\n 0 1 1\n",
    # gap 4-6 in RTS; record 2 of RTS on two lines (no gap before it is
    # read: it follows the gap record, which is on one line); a comment
    # after the last value of record 1 (USG-T does not read it)
    "t.rts": "0.0 4.0 1.0 1.0e-3 2.0e-3 # note\n6.0 8.0 1.0 3.0e-3 1.0e-3\n"
    "8.0 10.0 2.0\n 1.0e-3\n 1.0e-3\n10.0 1.0e6 1.0 0.0 0.0\n",
    # gap 3-5 in EVS; '/' after the last value of record 1 (not read)
    "t.evs": "0.0 3.0 1.0 5.0e-4 /\n5.0 10.0 1.0 1.0e-4\n10.0 1.0e6 1.0 0.0\n",
    "t.nam": "LIST 2 t.list\nDISU 11 t.disu\nBAS6 13 t.bas\nLPF 15 t.lpf\n"
    "SMS 32 t.sms\nCHD 24 t.chd\nOC 14 t.oc\nDATA(BINARY) 51 t.hds\n"
    "RCH 18 t.rch\nRTS 40 t.rts\nEVT 17 t.evt\nEVS 41 t.evs\n",
}


def _run(ws, head_cls=HeadUFile):
    """Normal termination, and per time step the end time (days), the
    recharge IN rate and the ET OUT rate of the listing, and the heads."""
    ok, buff = run_model(USGT_EXE, "t.nam", model_ws=str(ws), silent=True, report=True)
    lst = (Path(ws) / "t.list").read_text()
    assert ok and any("normal termination" in b.lower() for b in buff)
    assert "NEGATIVE TIME STEP" not in lst
    steps = []
    for block in lst.split("VOLUMETRIC BUDGET FOR ENTIRE MODEL")[1:]:
        rch = re.search(r"^\s+RECHARGE =\s+\S+\s+RECHARGE =\s+(\S+)", block, re.M)
        ets = re.findall(r"^\s+ET =\s+\S+\s+ET =\s+(\S+)", block, re.M)
        time = re.search(r"^\s+TOTAL TIME(?:\s+\S+){3}\s+(\S+)", block, re.M)
        steps.append(
            (
                float(time.group(1)),
                float(rch.group(1)) if rch else None,
                float(ets[-1]) if ets else None,
            )
        )
    with head_cls(str(Path(ws) / "t.hds")) as hf:
        heads = [
            np.asarray(hf.get_data(idx=i), float).ravel()
            for i in range(len(hf.get_times()))
        ]
    assert steps and steps[-1][0] == 10.0
    return {"steps": steps, "heads": heads}


@requires_usgt
def test_usgt_series_roundtrip_engine(function_tmpdir):
    """(a) Hand-written RTS and EVS run the same before and after FloPy loads
    and rewrites them (one record per line); changing a value changes the
    result. EVT stays hand-written (MfUsgEvt has no ETS option)."""
    orig, work = function_tmpdir / "orig", function_tmpdir / "work"
    for ws in (orig, work):
        ws.mkdir()
        for name, text in _E_FILES.items():
            (ws / name).write_text(text)
    a = _run(orig)
    rts_cls, evs_cls = _cls("rts"), _cls("evs")
    ml = MfUsg.load(
        "t.nam",
        model_ws=str(work),
        load_only=["DISU", "BAS6", "LPF", "SMS", "CHD", "OC", "RCH"],
        check=False,
    )
    with (
        pytest.warns(UserWarning, match="one line"),
        pytest.warns(UserWarning, match="not read by USG-T"),
    ):
        rts = rts_cls.load(str(work / "t.rts"), ml, check=False)
    with (
        pytest.warns(UserWarning, match="rewritten"),
        pytest.warns(UserWarning, match="not read by USG-T"),
    ):
        evs = evs_cls.load(str(work / "t.evs"), ml, nzones=1, check=False)
    assert (rts.unit_number, evs.unit_number) == ([40], [41])
    ml.write_input()
    assert (work / "t.rts").read_text() != _E_FILES["t.rts"]
    assert len((work / "t.rts").read_text().splitlines()) == 4
    assert (work / "t.evt").read_text() == _E_FILES["t.evt"]
    b = _run(work)
    assert a["steps"] == b["steps"]
    for x, y in zip(a["heads"], b["heads"]):
        np.testing.assert_array_equal(x, y)
    # sensitivity: a different RTS value changes the recharge
    rts.data[0, 3] = 5.0e-3
    evs.data[0, 3] = 1.0e-3
    rts.write_file(check=False)
    evs.write_file(check=False)
    c = _run(work)
    assert [s[1] for s in c["steps"]] != [s[1] for s in a["steps"]]
    assert [s[2] for s in c["steps"]] != [s[2] for s in a["steps"]]


def _flopy_flow(ws):
    """3-node DISU line (area 100), CHD h=10 at node 1, one transient period
    of 10 days, OC with ATS and output every step, all built with FloPy."""
    ml = MfUsg(modelname="t", model_ws=str(ws), structured=False, exe_name=USGT_EXE)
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
        nper=1,
        perlen=10.0,
        nstp=1,
        steady=False,
        itmuni=4,
    )
    MfUsgBas(ml, ibound=1, strt=10.0)
    MfUsgLpf(ml, laytyp=0, hk=1.0, ss=1.0e-3)
    MfUsgSms(ml, linmeth=1)
    MfUsgChd(ml, stress_period_data={0: [[0, 10.0, 10.0]]})
    MfUsgOc(
        ml,
        atsa=1,
        npsteps=1,
        stress_period_data={(0, 0): ["save head", "print budget"]},
    )
    return ml


def _rates_by_interval(steps, col, edge):
    """Rates of the steps that end at or before edge, and after it."""
    before = sorted({s[col] for s in steps if s[0] <= edge})
    after = sorted({s[col] for s in steps if s[0] > edge})
    return before, after


@requires_usgt
def test_usgt_rts_from_scratch_engine(function_tmpdir):
    """(b) RCH (RECH 1e-3, zones 0 1 2) and MfUsgRts built with FloPy.
    By hand: node 1 is CHD; nodes 2 and 3 (area 100) get 1e-3*100 each from
    RECH plus the zone rate * 100 * factor. 0-4: 0.2 + 0.1 + 0.2 = 0.5;
    4-10: 0.2 + 0.3 + 0.1 = 0.6. Another value changes the recharge."""
    ml = _flopy_flow(function_tmpdir / "a")
    MfUsgRch(ml, nrchop=1, rech=1.0e-3, mxrtzones=2, iznrch=np.array([[0, 1, 2]]))
    rts = _cls("rts")(ml, data=DATA["rts"])
    ml.write_input()
    a = _run(ml.model_ws)
    assert _rates_by_interval(a["steps"], 1, 4.0) == ([0.5], [0.6])
    rts.data[1, 3] = 5.0e-3  # zone 1 from 4 to 10: 0.2 + 0.5 + 0.1 = 0.8
    rts.write_file(check=False)
    b = _run(ml.model_ws)
    assert _rates_by_interval(b["steps"], 1, 4.0) == ([0.5], [0.8])


def _fixed_format_model(ws):
    """Structured model in fixed format (BAS without FREE): one row of three
    10 x 10 cells (area 100), CHD h=10 in cell 1, one transient period of
    10 days, OC with ATS; RCH with RTS 2 (RECH 1e-3, zones 0 1 2)."""
    ml = MfUsg(modelname="t", model_ws=str(ws), exe_name=USGT_EXE)
    ModflowDis(
        ml,
        nlay=1,
        nrow=1,
        ncol=3,
        nper=1,
        perlen=10.0,
        nstp=1,
        steady=False,
        delr=10.0,
        delc=10.0,
        top=30.0,
        botm=0.0,
        itmuni=4,
    )
    MfUsgBas(ml, ibound=1, strt=10.0, ifrefm=False)
    MfUsgLpf(ml, laytyp=0, hk=1.0, ss=1.0e-3)
    MfUsgSms(ml, linmeth=1)
    ModflowChd(ml, stress_period_data={0: [[0, 0, 0, 10.0, 10.0]]})
    MfUsgOc(
        ml,
        atsa=1,
        npsteps=1,
        stress_period_data={(0, 0): ["save head", "print budget"]},
    )
    MfUsgRch(ml, nrchop=1, rech=1.0e-3, mxrtzones=2, iznrch=np.array([[0, 1, 2]]))
    return ml


def test_series_fixed_format_model(function_tmpdir):
    """E/S with a structured model in fixed format: the RTS file loads back
    with the number of zones of the RCH loaded from the fixed-format files,
    and is written back the same."""
    ws = function_tmpdir / "a"
    ml = _fixed_format_model(ws)
    _cls("rts")(ml, data=DATA["rts"])
    ml.write_input()
    assert "FREE" not in (ws / "t.bas").read_text().upper()
    assert (ws / "t.rts").read_text() == TEXT["rts"]
    ml2 = MfUsg.load("t.nam", model_ws=str(ws), check=False)
    assert not ml2.free_format_input and ml2.get_package("RTS") is None
    with pytest.warns(UserWarning, match="rewritten"):
        rts = _cls("rts").load(str(ws / "t.rts"), ml2)
    np.testing.assert_array_equal(rts.data, DATA["rts"])
    ml2.change_model_ws(str(function_tmpdir / "b"))
    ml2.write_input()
    assert (function_tmpdir / "b" / "t.rts").read_text() == TEXT["rts"]


@requires_usgt
def test_usgt_rts_fixed_format_engine(function_tmpdir):
    """The RCH and RTS test of test_usgt_rts_from_scratch_engine with a
    structured model in fixed format. By hand: cell 1 is CHD; cells 2 and 3
    (area 100) get 1e-3*100 each from RECH plus the zone rate * 100. 0-4:
    0.2 + 0.1 + 0.2 = 0.5; 4-10: 0.2 + 0.3 + 0.1 = 0.6."""
    ml = _fixed_format_model(function_tmpdir / "a")
    rts = _cls("rts")(ml, data=DATA["rts"])
    ml.write_input()
    a = _run(ml.model_ws, head_cls=HeadFile)
    assert _rates_by_interval(a["steps"], 1, 4.0) == ([0.5], [0.6])
    rts.data[1, 3] = 5.0e-3  # zone 1 from 4 to 10: 0.2 + 0.5 + 0.1 = 0.8
    rts.write_file(check=False)
    b = _run(ml.model_ws, head_cls=HeadFile)
    assert _rates_by_interval(b["steps"], 1, 4.0) == ([0.5], [0.8])


@requires_usgt
def test_usgt_evs_from_scratch_engine(function_tmpdir):
    """Reduced criterion for EVS: MfUsgEvs built with FloPy, EVT written by
    hand (ETS 1, EVTR 2e-4, SURF 5 above the heads, zones 0 1 1). By hand
    the series replaces EVTR: 0-6: 5e-4*100*2 = 0.1; 6-10: 1e-4*100*2 =
    0.02 (EVTR alone would give 0.04)."""
    ml = _flopy_flow(function_tmpdir / "a")
    Path(ml.model_ws).mkdir(parents=True, exist_ok=True)
    (Path(ml.model_ws) / "t.evt").write_text(_E_FILES["t.evt"])
    ml.add_existing_package("t.evt", ptype="EVT", copy_to_model_ws=False)
    evs = _cls("evs")(ml, data=DATA["evs"])
    ml.write_input()
    a = _run(ml.model_ws)
    assert _rates_by_interval(a["steps"], 2, 6.0) == ([0.1], [0.02])
    evs.data[0, 3] = 1.0e-3  # 0-6: 1e-3*100*2 = 0.2
    evs.write_file(check=False)
    b = _run(ml.model_ws)
    assert _rates_by_interval(b["steps"], 2, 6.0) == ([0.2], [0.02])


@requires_usgt
def test_usgt_series_hand_vs_flopy_text_engine(function_tmpdir):
    """The file FloPy writes for the hand-written RTS of the engine fixture
    runs the same as the hand file under the same model."""
    hand, flopy_ws = function_tmpdir / "hand", function_tmpdir / "flopy"
    for ws in (hand, flopy_ws):
        ws.mkdir()
        for name, text in _E_FILES.items():
            (ws / name).write_text(text)
    cls = _cls("rts")
    ml = _model(flopy_ws)
    with (
        pytest.warns(UserWarning, match="one line"),
        pytest.warns(UserWarning, match="not read by USG-T"),
    ):
        pkg = cls.load(str(hand / "t.rts"), ml, nzones=2, check=False)
    pkg.write_file(check=False)
    assert (flopy_ws / "t.rts").read_text() == (
        "0.0 4.0 1.0 0.001 0.002\n6.0 8.0 1.0 0.003 0.001\n"
        "8.0 10.0 2.0 0.001 0.001\n10.0 1000000.0 1.0 0.0 0.0\n"
    )
    a, b = _run(hand), _run(flopy_ws)
    assert a["steps"] == b["steps"]
    for x, y in zip(a["heads"], b["heads"]):
        np.testing.assert_array_equal(x, y)


@requires_usgt
def test_usgt_series_full_precision_engine(function_tmpdir):
    """FloPy writes each value with repr (17 significant digits, exponent
    when small or large). USG-T reads the zone values as single precision:
    a FloPy file with 1.2345678901234568e-05 runs the same as a hand file
    with 1.2345679e-05 (the same single-precision value), and a tend of
    1e+22 is read as a number."""
    hand, flopy_ws = function_tmpdir / "hand", function_tmpdir / "flopy"
    for ws in (hand, flopy_ws):
        ws.mkdir()
        for name, text in _E_FILES.items():
            (ws / name).write_text(text)
    (hand / "t.rts").write_text(
        "0.0 4.0 1.0 1.2345679e-05 3.4567890e-05\n4.0 1.0e22 1.0 2.0e-3 1.0e-3\n"
    )
    (hand / "t.evs").write_text("0.0 6.0 1.0 9.8765432e-05\n6.0 1.0e22 1.0 1.0e-4\n")
    rts_cls, evs_cls = _cls("rts"), _cls("evs")
    ml = _model(flopy_ws)
    rts = rts_cls(
        ml,
        data=[
            [0.0, 4.0, 1.0, 1.2345678901234568e-05, 3.456789012345679e-05],
            [4.0, 1.0e22, 1.0, 2.0e-3, 1.0e-3],
        ],
    )
    evs = evs_cls(
        ml, data=[[0.0, 6.0, 1.0, 9.876543210987653e-05], [6.0, 1e22, 1.0, 1e-4]]
    )
    rts.write_file(check=False)
    evs.write_file(check=False)
    assert (flopy_ws / "t.rts").read_text() == (
        "0.0 4.0 1.0 1.2345678901234568e-05 3.456789012345679e-05\n"
        "4.0 1e+22 1.0 0.002 0.001\n"
    )
    assert (flopy_ws / "t.evs").read_text() == (
        "0.0 6.0 1.0 9.876543210987653e-05\n6.0 1e+22 1.0 0.0001\n"
    )
    a, b = _run(hand), _run(flopy_ws)
    assert a["steps"] == b["steps"]
    for x, y in zip(a["heads"], b["heads"]):
        np.testing.assert_array_equal(x, y)
    # the small values are applied: 0-4 recharge differs from 4-10
    before, after = _rates_by_interval(b["steps"], 1, 4.0)
    assert len(before) == 1 and before != after
