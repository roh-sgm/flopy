"""SMS with LINMETH 5 (IMS linear solver of USG-Transport 2.8.1).

Without a preset (record 1a empty) USG-T reads one IMS line after record 2
(ims7wrap.f90): URDCOM skips lines with '#' in column 1, then 8 free-format
URWORD fields ACCEL ISCL IORD INNER_RCLOSE RELAX LEVEL DROPTOL NORTH. MfUsgSms
maps them onto existing attributes: clin, iscl, iord, rclosepcgu, relaxpcgu,
level, epsrn and north. With SIMPLE, MODERATE or COMPLEX no line is read.

The executable tests use a hand-written one-layer DIS model (1x5 or 10x10)
and a FloPy-written BCT model (1x5, IDISP 0, one component). They compare a
hand-written SMS file with its FloPy rewrite (or an API-built file) run by
the same engine on the same machine. USG-T 2.7.0 has no IMS: it stops with
"Incorrect value for Linear solution method" for every file with LINMETH 5,
which the executable tests assert when they run on 2.7.
"""

import math
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

from autotest.usgt_exe import USGT_EXE, requires_usgt
from flopy.mfusg import MfUsg, MfUsgBas, MfUsgBct, MfUsgLpf, MfUsgOc, MfUsgPcb, MfUsgSms
from flopy.modflow import ModflowChd, ModflowDis
from flopy.utils import HeadFile, MfusgTransportListBudget

# ---------------------------------------------------------------------------
# common texts and helpers

# record 1b with IMS: Newton (record 2 follows) and Picard
_H5 = " 1.0E-3 1.0E-9 50 200 1 1 5"
_H5P = " 1.0E-3 1.0E-9 50 200 1 0 5"
_R2 = " 0.7 0.1 0.2 0.001 0\n"
_BASE_LINE = " BCGS 0 0 1.0E-1 0.0 0 0.0 0\n"
# the 8 fields away from the API defaults (bcgs 0 0 0.1 1.0 7 1e-3 2)
_ND_LINE = " CG 1 1 1.0E-2 0.97 3 1.0E-4 4\n"
_ND = ("CG", 1, 1, 1.0e-2, 0.97, 3, 1.0e-4, 4)
_B2 = "BEGIN PERIOD 2\n  HCLOSE 1.0E-6\n  ITER1 30\nEND PERIOD\n"

_FIELDS = ("clin", "iscl", "iord", "rclosepcgu", "relaxpcgu", "level", "epsrn", "north")
_REALS = ("rclosepcgu", "relaxpcgu", "epsrn")


def _model(ws, nper=3):
    ws = Path(ws)
    ws.mkdir(parents=True, exist_ok=True)
    m = MfUsg(modelname="t", model_ws=str(ws))
    ModflowDis(m, nlay=1, nrow=1, ncol=5, nper=nper)
    return m


def _quiet(func, *args, **kwargs):
    """Call func and return (result, list of warning messages)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = func(*args, **kwargs)
    return out, [str(x.message) for x in w]


def _load(ws, text, nper=3):
    """Load '# SMS\\n' + text; return (sms, warning messages)."""
    ws = Path(ws)
    ws.mkdir(parents=True, exist_ok=True)
    p = ws / "in.sms"
    p.write_text("# SMS\n" + text, encoding="ascii")
    return _quiet(MfUsgSms.load, str(p), _model(ws, nper))


def _written(sms):
    """Write sms; return (lines after the heading, warning messages)."""
    _, msgs = _quiet(sms.write_file)
    return Path(sms.fn_path).read_text(encoding="ascii").splitlines()[1:], msgs


def _ims_line(sms, lines):
    """The IMS line of a written file without preset: after record 1b and,
    with NONLINMETH != 0, record 2."""
    return lines[1 + (1 if sms.nonlinmeth != 0 else 0)]


def _fields(sms):
    return tuple(getattr(sms, name) for name in _FIELDS)


def _assert_fields(sms, expected):
    """The 8 IMS attributes: clin text, INTEGER fields as int, REAL fields
    equal as single precision (what USG-T reads)."""
    for name, exp in zip(_FIELDS, expected):
        got = getattr(sms, name)
        if name in _REALS:
            assert got is not None, name
            assert np.float32(got) == np.float32(exp), (name, got, exp)
        elif name == "clin":
            assert got == exp, (name, got, exp)
        else:
            assert isinstance(got, (int, np.integer)), (name, got)
            assert not isinstance(got, (bool, np.bool_)), (name, got)
            assert got == exp, (name, got, exp)


def _no_new_messages(msgs):
    """No ACCEL or IMS warning, and no load message with 'ignores'."""
    for msg in msgs:
        assert "ACCEL" not in msg, msg
        assert "IMS" not in msg, msg
        assert "ignores" not in msg, msg


def _sentinel(sms):
    p = Path(sms.fn_path)
    p.write_text("SENTINEL\n", encoding="ascii")
    return p


# ---------------------------------------------------------------------------
# N1 loading


_LOAD_FIELDS = {
    # id: (text after the heading, expected 8 fields)
    "bcgs_newton": (
        _H5 + "\n" + _R2 + " BCGS 0 0 1.0E-1 0.0 0 0.0 0\n",
        ("BCGS", 0, 0, 0.1, 0.0, 0, 0.0, 0),
    ),
    "cg_picard": (
        _H5P + "\n CG 1 2 1.0E-2 0.97 3 1.0E-4 4\n",
        ("CG", 1, 2, 0.01, 0.97, 3, 1.0e-4, 4),
    ),
    "lowercase": (
        _H5 + "\n" + _R2 + " bcgs 2 1 5.0e-2 0.5 1 2.0e-3 7\n",
        ("BCGS", 2, 1, 0.05, 0.5, 1, 2.0e-3, 7),
    ),
    # missing trailing fields are read as 0 / 0.0
    "short_line": (
        _H5 + "\n" + _R2 + " BCGS 1 1 1.0E-1\n",
        ("BCGS", 1, 1, 0.1, 0.0, 0, 0.0, 0),
    ),
    "commas_d_exp": (
        _H5 + "\n" + _R2 + " BCGS,1,0\t1.0D-1,0.5,2,1.0D-3,3\n",
        ("BCGS", 1, 0, 0.1, 0.5, 2, 1.0e-3, 3),
    ),
    # URDCOM skips lines with '#' in column 1
    "comment_before": (
        _H5 + "\n" + _R2 + "# c\n# d\n CG 0 1 1.0E-1 0.0 0 0.0 0\n",
        ("CG", 0, 1, 0.1, 0.0, 0, 0.0, 0),
    ),
    "quoted": (
        _H5 + "\n" + _R2 + " 'BCGS' 0 0 1.0E-1 0.0 0 0.0 0\n",
        ("BCGS", 0, 0, 0.1, 0.0, 0, 0.0, 0),
    ),
    # NUMTRACK > 0: record 2 has BTOL BREDUC RES_LIM, then the IMS line
    "numtrack_record2": (
        _H5 + "\n 0.7 0.1 0.2 0.001 5 1.1 0.2 100.0\n BCGS 2 2 1.0E-1 1.0 4 0.0 5\n",
        ("BCGS", 2, 2, 0.1, 1.0, 4, 0.0, 5),
    ),
    # RELAX and its checks are single precision, as USG-T reads it: above 1
    # in the text but 1.0 as a REAL, and a negative value that is -0.0
    "relax_rounds_to_1": (
        _H5 + "\n" + _R2 + " BCGS 0 0 1.0E-1 1.00000001 0 0.0 0\n",
        ("BCGS", 0, 0, 0.1, 1.0, 0, 0.0, 0),
    ),
    "relax_tiny_negative": (
        _H5 + "\n" + _R2 + " BCGS 0 0 1.0E-1 -1.0E-50 0 0.0 0\n",
        ("BCGS", 0, 0, 0.1, 0.0, 0, 0.0, 0),
    ),
    # a sign before an INTEGER is read by USG-T
    "iscl_plus_sign": (
        _H5 + "\n" + _R2 + " BCGS +1 0 1.0E-1 0.0 0 0.0 0\n",
        ("BCGS", 1, 0, 0.1, 0.0, 0, 0.0, 0),
    ),
    # USG-T reads an INTEGER of 30 characters and the 4-byte INTEGER limits
    "int_limits": (
        _H5
        + "\n"
        + _R2
        + " BCGS "
        + "0" * 29
        + "1 -2147483648 1.0E-1 0.0 2147483647 0.0 0\n",
        ("BCGS", 1, -2147483648, 0.1, 0.0, 2147483647, 0.0, 0),
    ),
}


@pytest.mark.parametrize("case", list(_LOAD_FIELDS))
def test_sms_ims_load_fields(function_tmpdir, case):
    """Each of the 8 fields of the IMS line is loaded into its attribute."""
    text, expected = _LOAD_FIELDS[case]
    sms, msgs = _load(function_tmpdir, text)
    assert sms.linmeth == 5 and sms.options == []
    _assert_fields(sms, expected)
    _no_new_messages(msgs)
    if case == "numtrack_record2":
        assert sms.numtrack == 5
        assert np.float32(sms.btol) == np.float32(1.1)
        assert np.float32(sms.reslim) == np.float32(100.0)


# ---------------------------------------------------------------------------
# N2 round trip


def test_sms_ims_roundtrip(function_tmpdir):
    """load -> write -> load keeps the 8 fields (REAL values equal in single
    precision); the written IMS line has 8 fields."""
    ws = Path(function_tmpdir)
    cases = ("cg_picard", "lowercase", "numtrack_record2", "relax_rounds_to_1")
    for k, case in enumerate(cases):
        text, expected = _LOAD_FIELDS[case]
        sms, _ = _load(ws / f"a{k}", text)
        _assert_fields(sms, expected)
        sms.fn_path = str(ws / f"a{k}" / "out.sms")
        lines, _ = _written(sms)
        tokens = _ims_line(sms, lines).split()
        assert len(tokens) == 8, lines
        assert tokens[0].upper() == expected[0]
        again, _ = _quiet(MfUsgSms.load, sms.fn_path, _model(ws / f"b{k}"))
        _assert_fields(again, expected)
        _assert_fields(again, _fields(sms))


# ---------------------------------------------------------------------------
# N3 ACCEL normalized like the Fortran (cval(1:4) == 'BCGS', else CG)


_ACCEL = {
    # id: (ACCEL word in the file, clin after loading)
    "xyz": ("XYZ", "CG"),
    "bcgsx": ("BCGSX", "BCGS"),
    "quoted_space": ("'BCGS X'", "BCGS"),
    "numeric_first_word": ("0", "CG"),
    # BCGS not at the start of the word is CG
    "xbcgs": ("XBCGS", "CG"),
    "quoted_blank_bcgs": ("' BCGS'", "CG"),
}


@pytest.mark.parametrize("case", list(_ACCEL))
def test_sms_ims_accel_normalized(function_tmpdir, case):
    """A word that is not exactly CG or BCGS is normalized with a
    UserWarning; bcgs and CG (any case) load without it."""
    word, clin = _ACCEL[case]
    ws = Path(function_tmpdir)
    sms, msgs = _load(ws / "w", _H5 + "\n" + _R2 + f" {word} 0 0 1.0E-1 0.0 0 0.0 0\n")
    assert any("MfUsgSms" in m and "ACCEL" in m for m in msgs), msgs
    assert not any("ignores" in m for m in msgs), msgs
    _assert_fields(sms, (clin, 0, 0, 0.1, 0.0, 0, 0.0, 0))
    for exact in ("bcgs", "CG"):
        sms, msgs = _load(
            ws / exact, _H5 + "\n" + _R2 + f" {exact} 0 0 1.0E-1 0.0 0 0.0 0\n"
        )
        assert not any("ACCEL" in m for m in msgs), msgs
        _assert_fields(sms, (exact.upper(), 0, 0, 0.1, 0.0, 0, 0.0, 0))


# ---------------------------------------------------------------------------
# N4 more than 8 words


def test_sms_ims_more_than_eight_words_warns(function_tmpdir):
    """USG-T reads 8 words and ignores the rest: FloPy warns and keeps 8."""
    sms, msgs = _load(
        function_tmpdir, _H5 + "\n" + _R2 + " BCGS 0 0 1.0E-1 0.0 0 0.0 0 9\n"
    )
    assert any("MfUsgSms" in m and "IMS" in m for m in msgs), msgs
    assert not any("ignores" in m for m in msgs), msgs
    _assert_fields(sms, ("BCGS", 0, 0, 0.1, 0.0, 0, 0.0, 0))


# ---------------------------------------------------------------------------
# N5 rejected on load


def _ims(line):
    return _H5 + "\n" + _R2 + line + "\n"


_LOAD_REJECTED = {
    # id: (text after the heading, regexes the message must match)
    "iscl3": (_ims(" BCGS 3 0 1.0E-1 0.0 0 0.0 0"), ("MfUsgSms", r"ISCL|iscl")),
    "iord3": (_ims(" BCGS 0 3 1.0E-1 0.0 0 0.0 0"), ("MfUsgSms", r"IORD|iord")),
    "north_neg": (_ims(" BCGS 0 0 1.0E-1 0.0 0 0.0 -1"), ("MfUsgSms", r"NORTH|north")),
    "rclose0": (_ims(" BCGS 0 0 0.0 0.0 0 0.0 0"), ("MfUsgSms", r"RCLOSE|rclosepcgu")),
    # 0.0 as the single-precision REAL USG-T reads
    "rclose_tiny": (
        _ims(" BCGS 0 0 1.0E-50 0.0 0 0.0 0"),
        ("MfUsgSms", r"RCLOSE|rclosepcgu"),
    ),
    # what FloPy wrote before the IMS line was supported
    "blank_line": (
        _H5 + "\n" + _R2 + "\n",
        ("MfUsgSms", "blank", "preset", "8-field"),
    ),
    "relax_neg": (
        _ims(" BCGS 0 0 1.0E-1 -0.1 0 0.0 0"),
        ("MfUsgSms", r"RELAX|relaxpcgu"),
    ),
    "relax_gt1": (
        _ims(" BCGS 0 0 1.0E-1 1.5 0 0.0 0"),
        ("MfUsgSms", r"RELAX|relaxpcgu"),
    ),
    "int_as_real": (_ims(" BCGS 1.0 0 1.0E-1 0.0 0 0.0 0"), ("MfUsgSms", r"ISCL|iscl")),
    # Python int() reads 0_1, USG-T stops
    "iscl_underscore": (
        _ims(" BCGS 0_1 0 1.0E-1 0.0 0 0.0 0"),
        ("MfUsgSms", r"ISCL|iscl"),
    ),
    "text_in_real": (
        _ims(" BCGS 0 0 abc 0.0 0 0.0 0"),
        ("MfUsgSms", r"RCLOSE|rclosepcgu"),
    ),
    "missing_line_eof": (_H5 + "\n" + _R2, ("MfUsgSms", "IMS", r"\bends\b")),
    "eof_after_comments": (
        _H5 + "\n" + _R2 + "# a\n# b\n",
        ("MfUsgSms", "IMS", r"\bends\b"),
    ),
    # '#' not in column 1 is not a comment for URDCOM: USG-T reads "#" as
    # ACCEL and "x" as ISCL and stops (ERROR CONVERTING)
    "hash_not_col1": (
        _H5 + "\n" + _R2 + " # x\n" + _BASE_LINE,
        ("MfUsgSms", r"ISCL|iscl"),
    ),
    # RCLOSE missing is 0
    "rclose_missing": (_ims(" BCGS 0 0"), ("MfUsgSms", r"RCLOSE|rclosepcgu")),
    "relax_neg_tiny": (
        _ims(" BCGS 0 0 1.0E-1 -1.0E-30 0 0.0 0"),
        ("MfUsgSms", r"RELAX|relaxpcgu"),
    ),
    # INTEGER words USG-T cannot convert (ERROR CONVERTING): more than 30
    # characters, outside the 4-byte INTEGER range, an unclosed apostrophe
    "int_31_chars": (
        _ims(" BCGS " + "0" * 30 + "1 0 1.0E-1 0.0 0 0.0 0"),
        ("MfUsgSms", r"ISCL", "30 characters", "ERROR CONVERTING"),
    ),
    "level_int4_over": (
        _ims(" BCGS 0 0 1.0E-1 0.0 2147483648 0.0 0"),
        ("MfUsgSms", r"LEVEL", "INTEGER range", "ERROR CONVERTING"),
    ),
    "north_int4_over": (
        _ims(" BCGS 0 0 1.0E-1 0.0 0 0.0 99999999999"),
        ("MfUsgSms", r"NORTH", "INTEGER range", "ERROR CONVERTING"),
    ),
    "north_unclosed_quote": (
        _ims(" BCGS 0 0 1.0E-1 0.0 0 0.0 '2"),
        ("MfUsgSms", "apostrophe", "ERROR CONVERTING"),
    ),
    # USG-T reads PERIOD as ISCL and stops (ERROR CONVERTING)
    "missing_line_then_period": (
        _H5
        + " STRESSPERIODSETTINGS\n"
        + _R2
        + "BEGIN PERIOD 2\n  HCLOSE 1.0E-6\nEND PERIOD\n",
        ("MfUsgSms", r"ISCL|iscl"),
    ),
}


@pytest.mark.parametrize("case", list(_LOAD_REJECTED))
def test_sms_ims_rejected_on_load(function_tmpdir, case):
    """Values and lines with which USG-T 2.8.1 stops raise ValueError."""
    text, words = _LOAD_REJECTED[case]
    with pytest.raises(ValueError) as e:
        _load(function_tmpdir, text)
    msg = str(e.value)
    for word in words:
        assert re.search(word, msg), (word, msg)
    assert "ignores" not in msg, msg


_FLOPY_LIMITS = {
    # id: (IMS line USG-T 2.8.1 reads, name in the message)
    "iscl_quoted_blank": (" BCGS ' 1' 0 1.0E-1 0.0 0 0.0 0", "ISCL"),
    "rclose_quoted_blank": (" BCGS 0 0 ' 0.01' 0.0 0 0.0 0", "RCLOSE"),
    "droptol_infinity": (" BCGS 0 0 1.0E-1 0.0 0 Infinity 0", "DROPTOL"),
    "rclose_beyond_real": (" BCGS 0 0 1.0E+39 0.0 0 0.0 0", "RCLOSE"),
}


@pytest.mark.parametrize("case", list(_FLOPY_LIMITS))
def test_sms_ims_flopy_limits_on_load(function_tmpdir, case):
    """Words USG-T 2.8.1 reads but FloPy rejects (a limit of FloPy): the
    message does not say that USG-T stops on them."""
    line, name = _FLOPY_LIMITS[case]
    with pytest.raises(ValueError) as e:
        _load(function_tmpdir, _ims(line))
    msg = str(e.value)
    assert "MfUsgSms" in msg and name in msg, msg
    assert "FloPy" in msg and "reads" in msg, msg
    assert "IMS SETUP FAILURE" not in msg, msg
    if "quoted_blank" in case and name == "ISCL":
        assert "stops" not in msg, msg


# ---------------------------------------------------------------------------
# N6 rejected before the file is opened


_H_PCGU = " 1.0E-3 1.0E-4 50 100 1 0 2\n bcgs 3 0 0 1.0E-1 1.0\n"

_WRITE_REJECTED = {
    # id: (keyword arguments of MfUsgSms with linmeth=5, regex of the message)
    "iscl3": ({"iscl": 3}, r"ISCL|iscl"),
    "iord3": ({"iord": 3}, r"IORD|iord"),
    "north_neg": ({"north": -1}, r"NORTH|north"),
    "rclose0": ({"rclosepcgu": 0.0}, r"RCLOSE|rclosepcgu"),
    "rclose_tiny": ({"rclosepcgu": 1.0e-50}, r"RCLOSE|rclosepcgu"),
    "relax_neg": ({"relaxpcgu": -0.1}, r"RELAX|relaxpcgu"),
    "relax_gt1": ({"relaxpcgu": 1.5}, r"RELAX|relaxpcgu"),
    "clin_unknown": ({"clin": "XYZ"}, r"ACCEL|clin"),
    "clin_int": ({"clin": 5}, r"ACCEL|clin"),
    "iscl_bool": ({"iscl": True}, r"ISCL|iscl"),
    "iscl_float": ({"iscl": 1.5}, r"ISCL|iscl"),
    "relax_nan": ({"relaxpcgu": math.nan}, r"RELAX|relaxpcgu"),
    "level_float": ({"level": 2.5}, r"LEVEL|level"),
    "north_none": ({"north": None}, r"NORTH|north"),
    # a PCGU file loaded has no LEVEL, DROPTOL or NORTH (None)
    "none_after_pcgu_load": (None, None),
    "rclose_nan": ({"rclosepcgu": math.nan}, r"RCLOSE|rclosepcgu"),
    "rclose_out_of_range": ({"rclosepcgu": 1.0e40}, r"RCLOSE|rclosepcgu"),
    "droptol_inf": ({"epsrn": math.inf}, r"DROPTOL|epsrn|EPSRN"),
    "relax_neg_tiny": ({"relaxpcgu": -1.0e-30}, r"RELAX|relaxpcgu"),
    # USG-T cannot convert an INTEGER outside the 4-byte range
    "level_int4_over": ({"level": 2**40}, r"LEVEL.*INTEGER range"),
    "north_int4_over_np": ({"north": np.int64(2**31)}, r"NORTH.*INTEGER range"),
    "iscl_int4_under": ({"iscl": -(2**31) - 1}, r"ISCL.*INTEGER range"),
}


@pytest.mark.parametrize("case", list(_WRITE_REJECTED))
def test_sms_ims_rejected_before_writing(function_tmpdir, case):
    """ValueError before the file is opened: the sentinel text is kept."""
    kwargs, pattern = _WRITE_REJECTED[case]
    ws = Path(function_tmpdir)
    if kwargs is None:
        sms, _ = _load(ws, _H_PCGU)
        assert sms.linmeth == 2
        sms.linmeth = 5
    else:
        sms = MfUsgSms(_model(ws), linmeth=5, **kwargs)
    p = _sentinel(sms)
    with pytest.raises(ValueError) as e:
        _quiet(sms.write_file)
    assert "MfUsgSms" in str(e.value), str(e.value)
    if pattern is not None:
        assert re.search(pattern, str(e.value)), str(e.value)
    assert p.read_text(encoding="ascii").splitlines() == ["SENTINEL"]


def test_sms_ims_droptol_digits_written(function_tmpdir):
    """A DROPTOL (and RCLOSE) with more digits than 9.2e keeps is written
    with the digits USG-T needs to read the same single-precision value."""
    ws = Path(function_tmpdir)
    sms = MfUsgSms(_model(ws), linmeth=5, rclosepcgu=1.23456789e-2, epsrn=1.23456789e-4)
    lines, _ = _written(sms)
    tokens = _ims_line(sms, lines).split()
    assert np.float32(float(tokens[3])) == np.float32(1.23456789e-2), tokens
    assert np.float32(float(tokens[6])) == np.float32(1.23456789e-4), tokens
    again, _ = _quiet(MfUsgSms.load, sms.fn_path, _model(ws / "b"))
    assert np.float32(again.epsrn) == np.float32(1.23456789e-4)


# ---------------------------------------------------------------------------
# N7 negative ISCL, IORD and RCLOSE run in USG-T (ISCL, IORD < 0 -> 0)


def test_sms_ims_negative_iscl_iord_rclose_kept(function_tmpdir):
    ws = Path(function_tmpdir)
    expected = ("BCGS", -1, -2, -0.1, 0.0, 0, 0.0, 0)
    sms, msgs = _load(ws / "a", _ims(" BCGS -1 -2 -1.0E-1 0.0 0 0.0 0"))
    _assert_fields(sms, expected)
    sms.fn_path = str(ws / "a" / "out.sms")
    lines, _ = _written(sms)
    assert _ims_line(sms, lines).split() == [
        "BCGS",
        "-1",
        "-2",
        "-1.00e-01",
        "0.00e+00",
        "0",
        "0.00e+00",
        "0",
    ]
    again, _ = _quiet(MfUsgSms.load, sms.fn_path, _model(ws / "b"))
    _assert_fields(again, expected)


# ---------------------------------------------------------------------------
# N8 USG-T 2.7 stops with LINMETH 5: warning on write


@pytest.mark.parametrize("case", ["preset", "ims_line"])
def test_sms_ims_warns_270_on_write(function_tmpdir, case):
    kwargs = {"options": ["SIMPLE"]} if case == "preset" else {}
    sms = MfUsgSms(_model(function_tmpdir), linmeth=5, **kwargs)
    _, msgs = _written(sms)
    assert any("2.7" in m and "LINMETH 5" in m for m in msgs), msgs


# ---------------------------------------------------------------------------
# N9 presets with IMS: no IMS line (regression)


@pytest.mark.parametrize("case", ["simple", "moderate", "complex"])
def test_sms_ims_preset_writes_no_line(function_tmpdir, case):
    sms = MfUsgSms(_model(function_tmpdir), linmeth=5, options=[case.upper()])
    lines, _ = _written(sms)
    assert lines[0] == case.upper()
    assert lines[1].split() == ["1.00e-04", "1.00e-04", "100", "20", "2", "0", "5"]
    assert lines[2:] == [""]


# ---------------------------------------------------------------------------
# N10 STRESSPERIODSETTINGS: the PERIOD blocks follow the IMS line


def test_sms_ims_periods_after_ims_line(function_tmpdir):
    ws = Path(function_tmpdir)
    text = _H5 + " STRESSPERIODSETTINGS\n" + _R2 + _ND_LINE + _B2

    def check(sms):
        _assert_fields(sms, _ND)
        sps = sms.stress_period_settings
        assert sorted(sps) == [1] and sorted(sps[1]) == ["HCLOSE", "ITER1"], sps
        assert np.float32(sps[1]["HCLOSE"]) == np.float32(1.0e-6)
        assert sps[1]["ITER1"] == 30

    sms, _ = _load(ws / "a", text)
    check(sms)
    sms.fn_path = str(ws / "a" / "out.sms")
    lines, _ = _written(sms)
    assert _ims_line(sms, lines).split()[0].upper() == "CG"
    assert lines.index("BEGIN PERIOD 2") > 2
    again, _ = _quiet(MfUsgSms.load, sms.fn_path, _model(ws / "b"))
    check(again)


def test_sms_ims_preset_periods_after_record_1b(function_tmpdir):
    """With a preset no IMS line is read: a PERIOD block right after record
    1b is loaded."""
    text = (
        "SIMPLE\n 1.0E-3 1.0E-9 50 200 1 1 5 STRESSPERIODSETTINGS\n"
        "BEGIN PERIOD 2\n  ITER1 1\nEND PERIOD\n"
    )
    sms, _ = _load(function_tmpdir, text)
    assert sms.options == ["SIMPLE"] and sms.linmeth == 5
    assert sms.stress_period_settings == {1: {"ITER1": 1}}


# ---------------------------------------------------------------------------
# N11 the API default line


def test_sms_ims_api_default_line(function_tmpdir):
    sms = MfUsgSms(_model(function_tmpdir), linmeth=5)
    lines, _ = _written(sms)
    # record 1b, the IMS line and nothing after it
    assert len(lines) == 2, lines
    assert lines[0].split() == ["1.00e-04", "1.00e-04", "100", "20", "2", "0", "5"]
    assert lines[1].split() == [
        "bcgs",
        "0",
        "0",
        "1.00e-01",
        "1.00e+00",
        "7",
        "1.00e-03",
        "2",
    ]


# ---------------------------------------------------------------------------
# N12 LINMETH 1 and 2 written as by 13d094a9 (regression). The expected
# lines were produced by running that code (g2_n12_literals.py in the
# evidence folder of this change), not written by hand.

_N12_API = {
    "api_linmeth1_default": {"linmeth": 1},
    "api_linmeth2_default": {"linmeth": 2},
    "api_linmeth1_newton": {"linmeth": 1, "nonlinmeth": 1},
    "api_linmeth2_newton": {"linmeth": 2, "nonlinmeth": 1},
    "api_linmeth2_shift": {"linmeth": 2, "options2": [" SHIFT"]},
    "api_linmeth1_simple": {"linmeth": 1, "options": ["SIMPLE"]},
    "api_linmeth2_simple": {"linmeth": 2, "options": ["SIMPLE"]},
}

_N12_HAND = {
    "hand_xmd_newton": (
        " 1.0E-3 1.0E-9 50 200 1 1 1\n 0.7 0.1 0.2 0.001 0\n 2 0 0 2 0 0.0 0 1.0E-3\n"
    ),
    "hand_pcgu_picard": " 1.0E-3 1.0E-4 50 100 1 0 2\n bcgs 3 0 0 1.0E-1 1.0\n",
    "hand_pcgu_numtrack_options": (
        " 1.0E-3 1.0E-4 50 100 1 1 2 DAMPBOT SHIFT\n"
        " 0.7 0.1 0.2 0.001 5 1.1 0.2 100.0\n CG 2 1 1 5.0E-2\n"
    ),
    "hand_pcgu_periods": (
        " 1.0E-3 1.0E-4 50 100 1 1 2 STRESSPERIODSETTINGS\n"
        " 0.7 0.1 0.2 0.001 0\n bcgs 3 0 0 1.0E-1 1.0\n"
        "BEGIN PERIOD 2\n  HCLOSE 1.0E-6\n  MXITER 40\nEND PERIOD\n"
    ),
    "hand_xmd_simple": "SIMPLE\n 1.0E-3 1.0E-4 50 100 1 1 1\n",
    # PCGU reads one line also with a preset: a blank line before the block
    "hand_pcgu_simple_periods": (
        "SIMPLE\n 1.0E-3 1.0E-4 50 100 1 1 2 STRESSPERIODSETTINGS\n\n"
        "BEGIN PERIOD 2\n  HCLOSE 1.0E-6\nEND PERIOD\n"
    ),
}

_N12_EXPECTED = {
    "api_linmeth1_default": [
        "  1.00e-04  1.00e-04       100        20         2         0         1 ",
        "         2         0         7         2         0  0.00e+00         0  1.00e-03",  # noqa: E501
        "",
    ],
    "api_linmeth2_default": [
        "  1.00e-04  1.00e-04       100        20         2         0         2 ",
        " bcgs              3         0         0  1.00e-01  1.00e+00",
        "",
    ],
    "api_linmeth1_newton": [
        "  1.00e-04  1.00e-04       100        20         2         1         1 ",
        "  7.00e-01  1.00e-01  2.00e-01  1.00e-03        20  1.00e+04  2.00e-01  1.00e+02",  # noqa: E501
        "         2         0         7         2         0  0.00e+00         0  1.00e-03",  # noqa: E501
        "",
    ],
    "api_linmeth2_newton": [
        "  1.00e-04  1.00e-04       100        20         2         1         2 ",
        "  7.00e-01  1.00e-01  2.00e-01  1.00e-03        20  1.00e+04  2.00e-01  1.00e+02",  # noqa: E501
        " bcgs              3         0         0  1.00e-01  1.00e+00",
        "",
    ],
    "api_linmeth2_shift": [
        "  1.00e-04  1.00e-04       100        20         2         0         2  SHIFT",
        " bcgs              3         0         0  1.00e-01  1.00e+00",
        "",
    ],
    "api_linmeth1_simple": [
        "SIMPLE",
        "  1.00e-04  1.00e-04       100        20         2         0         1 ",
        "",
    ],
    "api_linmeth2_simple": [
        "SIMPLE",
        "  1.00e-04  1.00e-04       100        20         2         0         2 ",
        "",
    ],
    "hand_xmd_newton": [
        "  1.00e-03  1.00e-09        50       200         1         1         1 ",
        "  7.00e-01  1.00e-01  2.00e-01  1.00e-03         0",
        "         2         0         0         2         0  0.00e+00         0  1.00e-03",  # noqa: E501
        "",
    ],
    "hand_pcgu_picard": [
        "  1.00e-03  1.00e-04        50       100         1         0         2 ",
        " bcgs              3         0         0  1.00e-01  1.00e+00",
        "",
    ],
    "hand_pcgu_numtrack_options": [
        "  1.00e-03  1.00e-04        50       100         1         1         2  DAMPBOT  SHIFT",  # noqa: E501
        "  7.00e-01  1.00e-01  2.00e-01  1.00e-03         5  1.10e+00  2.00e-01  1.00e+02",  # noqa: E501
        " CG                2         1         1  5.00e-02  9.70e-01",
        "",
    ],
    "hand_pcgu_periods": [
        "  1.00e-03  1.00e-04        50       100         1         1         2  STRESSPERIODSETTINGS",  # noqa: E501
        "  7.00e-01  1.00e-01  2.00e-01  1.00e-03         0",
        " bcgs              3         0         0  1.00e-01  1.00e+00",
        "",
        "BEGIN PERIOD 2",
        "  HCLOSE 1.00e-06",
        "  MXITER 40",
        "END PERIOD",
    ],
    "hand_xmd_simple": [
        "SIMPLE",
        "  1.00e-03  1.00e-04        50       100         1         1         1 ",
        "",
    ],
    "hand_pcgu_simple_periods": [
        "SIMPLE",
        "  1.00e-03  1.00e-04        50       100         1         1         2  STRESSPERIODSETTINGS",  # noqa: E501
        "",
        "BEGIN PERIOD 2",
        "  HCLOSE 1.00e-06",
        "END PERIOD",
    ],
}


@pytest.mark.parametrize("case", list(_N12_EXPECTED))
def test_sms_linmeth_1_2_bytes_unchanged(function_tmpdir, case):
    ws = Path(function_tmpdir)
    if case in _N12_API:
        sms = MfUsgSms(_model(ws), **_N12_API[case])
    else:
        sms, _ = _load(ws, _N12_HAND[case])
        sms.fn_path = str(ws / "t.sms")
    lines, _ = _written(sms)
    assert lines == _N12_EXPECTED[case]


# ---------------------------------------------------------------------------
# executable tests: hand-written one-layer DIS model, 3 stress periods (SS 1
# step, TR 5 steps, TR 5 steps), convertible LPF, CHD in column 1, WEL in
# the last column; 5 cells (1x5) or 100 cells (10x10). The BCT model is
# written by FloPy (1x5, IDISP 0, one component) with a hand-written SMS.


def _hand_model(ws, sms_text, grid10=False):
    ws = Path(ws)
    ws.mkdir(parents=True, exist_ok=True)
    nrow, ncol = (10, 10) if grid10 else (1, 5)
    (ws / "t.dis").write_text(
        f"# DIS\n         1 {nrow:9d} {ncol:9d}         3         4         2\n  0\n"
        "CONSTANT 10.0 #delr\nCONSTANT 10.0 #delc\nCONSTANT 30.0 #top\n"
        "CONSTANT 0.0 #botm\n     1.0   1   1.0   SS\n    10.0   5   1.0   TR\n"
        "    10.0   5   1.0   TR\n",
        encoding="ascii",
    )
    (ws / "t.bas").write_text(
        "# BAS6\nFREE\nCONSTANT 1 #ibound\n   -999.99\nCONSTANT 20.0 #strt\n",
        encoding="ascii",
    )
    (ws / "t.lpf").write_text(
        "# LPF\n 0 -1E+30 0 0\n 1\n 0\n 1.0\n 0\n 0\nCONSTANT 1.0 #hk\n"
        "CONSTANT 1.0 #vka\nCONSTANT 1.0E-5 #ss\nCONSTANT 0.1 #sy\n",
        encoding="ascii",
    )
    chd = "".join(f" 1 {r} 1 10.0 10.0\n" for r in range(1, nrow + 1))
    (ws / "t.chd").write_text(
        f"# CHD\n {nrow}\n {nrow} 0\n{chd} -1 0\n -1 0\n", encoding="ascii"
    )
    row = (nrow + 1) // 2
    (ws / "t.wel").write_text(
        "# WEL\n 1 0\n"
        + "".join(f" 1 0\n 1 {row} {ncol} {q}\n" for q in ("-2.0", "-4.0", "-6.0")),
        encoding="ascii",
    )
    oc = "# OC\nHEAD PRINT FORMAT 0\nHEAD SAVE UNIT 51\nCOMPACT BUDGET AUX\n"
    oc += "period 1 step 1\n  save head\n  print budget\n"
    for k in (2, 3):
        for s in range(1, 6):
            oc += f"period {k} step {s}\n  save head\n  print budget\n"
    (ws / "t.oc").write_text(oc, encoding="ascii")
    (ws / "t.sms").write_text("# SMS\n" + sms_text, encoding="ascii")
    (ws / "t.nam").write_text(
        "LIST 2 t.list\nDIS 11 t.dis\nBAS6 13 t.bas\nLPF 15 t.lpf\nSMS 32 t.sms\n"
        "OC 14 t.oc\nCHD 24 t.chd\nWEL 20 t.wel\nDATA(BINARY) 51 t.hds\n",
        encoding="ascii",
    )
    return ws


def _bct_model(ws, sms_text):
    """BCT model written by FloPy; its SMS file replaced by sms_text."""
    ws = Path(ws)
    ws.mkdir(parents=True, exist_ok=True)

    def build():
        ml = MfUsg(modelname="tran", model_ws=str(ws), structured=True)
        ModflowDis(
            ml,
            nlay=1,
            nrow=1,
            ncol=5,
            nper=1,
            perlen=100.0,
            nstp=10,
            steady=False,
            delr=10.0,
            delc=10.0,
            top=10.0,
            botm=0.0,
        )
        MfUsgBas(ml, ibound=1, strt=5.0)
        MfUsgLpf(ml, laytyp=0, hk=1.0, ss=1.0e-5, ipakcb=0)
        MfUsgSms(ml, linmeth=1)
        MfUsgBct(ml, itrnsp=1, mcomp=1, prsity=0.2, conc=0.0, idisp=0)
        MfUsgPcb(ml, stress_period_data={0: [[0, 0, 0, 1, 1.0]]})
        MfUsgOc(ml, stress_period_data={(0, 9): ["save head", "save concentration"]})
        ModflowChd(
            ml, stress_period_data={0: [[0, 0, 0, 8.0, 8.0], [0, 0, 4, 2.0, 2.0]]}
        )
        ml.write_input()

    _quiet(build)
    (ws / "tran.sms").write_text("# SMS\n" + sms_text, encoding="ascii")
    return ws


def _echo(lst):
    """IMS echo block of the listing: from the IMSLINEAR line to the first
    blank line after RELAXATION FACTOR (NUMBER OF LEVELS and DROP TOLERANCE
    follow it with ILUT)."""
    lines = lst.splitlines()
    for i, line in enumerate(lines):
        if "IMSLINEAR -- UNSTRUCTURED" in line:
            break
    else:
        return []
    out, seen = [], False
    for line in lines[i:]:
        if "RELAXATION FACTOR" in line:
            seen = True
        elif seen and not line.strip():
            break
        out.append(line.rstrip())
    return out


def _field_echo(echo, prefix):
    return [x for x in echo if x.strip().startswith(prefix)]


def _inner(lst):
    """Total inner iterations of each solve (solver summary tables)."""
    totals, s, on = [], 0, False
    for line in lst.splitlines():
        if "Outer-Iteration  Inner-Iteration" in line:
            s, on = 0, True
        elif "CALLS TO SPARSE" in line:
            totals.append(s)
            on = False
        elif on:
            w = line.split()
            if len(w) >= 3 and w[0].isdigit() and w[1].isdigit():
                s += int(w[1])
    return totals


def _run(ws, name="t"):
    from flopy.mbase import run_model

    ws = Path(ws)
    success, buff = run_model(
        USGT_EXE, f"{name}.nam", model_ws=str(ws), silent=True, report=True
    )
    p = ws / f"{name}.list"
    lst = p.read_text(encoding="ascii", errors="replace") if p.exists() else ""
    m = re.search(r"USG-TRANSPORT VERSION\s+(\d+)\.(\d+)", lst)
    out = {
        "version": (int(m.group(1)), int(m.group(2))) if m else None,
        "normal": success and any("normal termination" in b.lower() for b in buff),
        "text": lst + "\n" + "\n".join(buff),
        # USG-T 2.7.0 has no IMS (LINMETH 5): it stops with this message
        "no_ims": "Incorrect value for Linear solution method" in lst,
        "echo": _echo(lst),
        "calls": [
            tuple(int(x) for x in t)
            for t in re.findall(
                r"(\d+) CALLS TO SPARSE MATRIX SOLVER PACKAGE\s+IN FLOW TIME STEP\s+"
                r"(\d+) STRESS PERIOD\s+(\d+)",
                lst,
            )
        ],
        "inner": _inner(lst),
        "pct": re.findall(r"PERCENT DISCREPANCY =\s+(\S+)", lst),
        "heads": None,
        "con": None,
        "tbud": None,
    }
    hds = ws / f"{name}.hds"
    if out["normal"] and hds.exists() and hds.stat().st_size:
        hf = HeadFile(str(hds))
        out["heads"] = np.array([hf.get_data(totim=t) for t in hf.get_times()])
    con = ws / f"{name}.con"
    if out["normal"] and con.exists():
        out["con"] = con.read_bytes()
        budget = MfusgTransportListBudget(str(p), species=1).get_budget()
        # compared as text: equal also where a value is nan
        out["tbud"] = repr([b.tolist() for b in budget])
    return out


def _is281(out):
    # the tests expect USG-T 2.7 or 2.8 (CI pins 2.8.1)
    assert out["version"] in ((2, 8), (2, 7)), out["version"]
    return out["version"] == (2, 8)


def _same(a, b):
    """Same run: termination, outer and inner iterations, budget, IMS echo,
    heads (exact) and, for BCT, concentrations and transport budget."""
    if a["normal"]:
        for key in ("calls", "inner", "pct", "echo"):
            assert a[key], f"{key} empty in the listing"
    for key in ("version", "normal", "calls", "inner", "pct", "echo", "con", "tbud"):
        assert a[key] == b[key], key
    if a["heads"] is None:
        assert b["heads"] is None
    else:
        np.testing.assert_array_equal(a["heads"], b["heads"])


def _rewrite(ws, name="t", nper=3):
    """Load <name>.sms with FloPy and write it back in place."""
    ws = Path(ws)
    m = MfUsg(modelname=name, model_ws=str(ws))
    ModflowDis(m, nlay=1, nrow=1, ncol=5, nper=nper)
    sms, _ = _quiet(MfUsgSms.load, str(ws / f"{name}.sms"), m)
    sms.fn_path = str(ws / f"{name}.sms")
    _quiet(sms.write_file)
    return sms


def _assert_rewritten(path, hand_text):
    """The SMS file at path was written by FloPy: it is not the hand text."""
    lines = Path(path).read_text(encoding="ascii").splitlines()
    assert lines[0] != "# SMS", lines[0]
    assert lines != ("# SMS\n" + hand_text).splitlines()


def _norm(fields):
    return tuple(np.float32(v) if n in _REALS else v for n, v in zip(_FIELDS, fields))


def _assert_fields_kept(control, rewritten, nper=3):
    """The 8 IMS fields FloPy loads from the hand file are loaded again from
    the rewritten (or API-built) file; none of them is missing."""
    a, _ = _quiet(
        MfUsgSms.load, str(control), _model(Path(control).parent / "fa", nper)
    )
    b, _ = _quiet(
        MfUsgSms.load, str(rewritten), _model(Path(rewritten).parent / "fb", nper)
    )
    fa, fb = _fields(a), _fields(b)
    assert None not in fa and None not in fb, ("IMS fields not loaded", fa, fb)
    assert _norm(fa) == _norm(fb), (fa, fb)


_BCT_SMS = " 1.0E-6 1.0E-9 50 200 1 0 5\n CG 0 0 1.0E-6 0.0 0 0.0 0\n"

_E1 = {
    # id: (SMS text, grid10)
    "bcgs_newton": (_H5 + "\n" + _R2 + _BASE_LINE, False),
    "cg_picard": (_H5P + "\n CG 0 0 1.0E-1 0.97 0 0.0 0\n", False),
    "short_line": (_H5 + "\n" + _R2 + " BCGS 0 0 1.0E-1\n", False),
    "lowercase": (_H5 + "\n" + _R2 + " bcgs 0 0 1.0E-1 0.0 0 0.0 0\n", False),
    "comment_before": (_H5 + "\n" + _R2 + "# c\n" + _BASE_LINE, False),
    "solveactive": (_H5 + " SOLVEACTIVE\n" + _R2 + _BASE_LINE, False),
    "numtrack_record2": (
        _H5 + "\n 0.7 0.1 0.2 0.001 5 1.1 0.2 100.0\n" + _BASE_LINE,
        False,
    ),
    "periods_after_line": (
        _H5 + " STRESSPERIODSETTINGS\n" + _R2 + _BASE_LINE + _B2,
        False,
    ),
    "g10_nondefault": (_H5P + "\n" + _ND_LINE, True),
    "bct_transport": (_BCT_SMS, False),
    "commas_d_exp": (_H5 + "\n" + _R2 + " BCGS,0,0\t1.0D-1,0.0,0,0.0,0\n", False),
    "quoted": (_H5 + "\n" + _R2 + " 'BCGS' 0 0 1.0E-1 0.0 0 0.0 0\n", False),
    # USG-T reads XYZ as CG; FloPy writes CG
    "accel_normalized": (_H5 + "\n" + _R2 + " XYZ 0 0 1.0E-1 0.0 0 0.0 0\n", False),
    # ACCEL "0" is CG for USG-T
    "numeric_first_word": (_H5 + "\n" + _R2 + " 0 0 0 1.0E-1 0.0 0 0.0 0\n", False),
}


@requires_usgt
@pytest.mark.parametrize("case", list(_E1))
def test_usgt_exe_sms_ims_rewrite_matches_control(function_tmpdir, case):
    """A hand-written IMS file and its FloPy rewrite run the same on USG-T
    2.8.1; on 2.7.0 both stop at LINMETH 5 (the rewrite is still made)."""
    text, grid10 = _E1[case]
    ws = Path(function_tmpdir)
    if case == "bct_transport":
        name, nper = "tran", 1
        control = _run(_bct_model(ws / "control", text), name)
        _bct_model(ws / "rewrite", text)
    else:
        name, nper = "t", 3
        control = _run(_hand_model(ws / "control", text, grid10))
        _hand_model(ws / "rewrite", text, grid10)
    is281 = _is281(control)
    if is281:
        assert control["normal"] and control["echo"], "control run"
        if case == "bct_transport":
            assert control["con"] is not None and control["tbud"], "control run"
    _rewrite(ws / "rewrite", name, nper)
    _assert_rewritten(ws / "rewrite" / f"{name}.sms", text)
    _assert_fields_kept(
        ws / "control" / f"{name}.sms", ws / "rewrite" / f"{name}.sms", nper
    )
    run = _run(ws / "rewrite", name)
    if is281:
        assert control["calls"] and control["heads"] is not None
        _same(control, run)
    else:
        assert control["no_ims"] and run["no_ims"]
        assert not control["normal"] and not run["normal"]


_E2 = {
    # id: (MfUsgSms keywords, hand-written SMS text with the same values)
    "default": (
        {"nonlinmeth": 1},
        _H5 + "\n" + _R2 + " bcgs 0 0 1.00e-01 1.00e+00 7 1.00e-03 2\n",
    ),
    "nondefault": (
        {
            "nonlinmeth": 0,
            "clin": "CG",
            "iscl": 1,
            "iord": 1,
            "rclosepcgu": 1.0e-2,
            "relaxpcgu": 0.97,
            "level": 3,
            "epsrn": 1.0e-4,
            "north": 4,
        },
        _H5P + "\n" + _ND_LINE,
    ),
}


@requires_usgt
@pytest.mark.parametrize("case", list(_E2))
def test_usgt_exe_sms_ims_api_matches_hand(function_tmpdir, case):
    """An API-built IMS file runs like the hand-written file."""
    kwargs, text = _E2[case]
    ws = Path(function_tmpdir)
    hand = _run(_hand_model(ws / "hand", text, grid10=True))
    is281 = _is281(hand)
    if is281:
        assert hand["normal"] and hand["echo"], "hand run"
    _hand_model(ws / "api", text, grid10=True)
    m = MfUsg(modelname="t", model_ws=str(ws / "api"))
    ModflowDis(m, nlay=1, nrow=10, ncol=10, nper=3)
    sms = MfUsgSms(
        m,
        hclose=1.0e-3,
        hiclose=1.0e-9,
        mxiter=50,
        iter1=200,
        iprsms=1,
        linmeth=5,
        theta=0.7,
        akappa=0.1,
        gamma=0.2,
        amomentum=0.001,
        numtrack=0,
        **kwargs,
    )
    sms.fn_path = str(ws / "api" / "t.sms")
    _quiet(sms.write_file)
    _assert_rewritten(ws / "api" / "t.sms", text)
    _assert_fields_kept(ws / "hand" / "t.sms", ws / "api" / "t.sms")
    api = _run(ws / "api")
    if is281:
        assert hand["calls"] and hand["heads"] is not None
        _same(hand, api)
    else:
        assert hand["no_ims"] and api["no_ims"]
        assert not hand["normal"] and not api["normal"]


_E3 = {
    # id: (IMS line with only that field changed from _BASE_LINE, echo line)
    "accel": (" CG 0 0 1.0E-1 0.0 0 0.0 0\n", "LINEAR ACCELERATION METHOD"),
    "iscl": (" BCGS 1 0 1.0E-1 0.0 0 0.0 0\n", "MATRIX SCALING APPROACH"),
    "iord": (" BCGS 0 1 1.0E-1 0.0 0 0.0 0\n", "MATRIX REORDERING APPROACH"),
    "rclose": (
        " BCGS 0 0 1.0E+2 0.0 0 0.0 0\n",
        "RESIDUAL CHANGE CRITERION FOR CLOSURE",
    ),
    "relax": (" BCGS 0 0 1.0E-1 0.97 0 0.0 0\n", "RELAXATION FACTOR"),
    "droptol": (" BCGS 0 0 1.0E-1 0.0 0 1.0E-3 0\n", "DROP TOLERANCE"),
    "north": (" BCGS 0 0 1.0E-1 0.0 0 0.0 4\n", "NUMBER OF ORTHOGONALIZATIONS"),
    # LEVEL has no echo line of its own: it changes the preconditioner type
    "level": (" BCGS 0 0 1.0E-1 0.0 3 0.0 0\n", "MATRIX PRECONDITIONING TYPE"),
}


@requires_usgt
@pytest.mark.parametrize("case", list(_E3))
def test_usgt_exe_sms_ims_field_echo(function_tmpdir, case):
    """Each field reaches USG-T: its echo line differs from the one of the
    base line, and the FloPy rewrite of the variant echoes the same block as
    the hand-written variant."""
    line, prefix = _E3[case]
    ws = Path(function_tmpdir)
    base = _run(_hand_model(ws / "base", _H5 + "\n" + _R2 + _BASE_LINE))
    hand = _run(_hand_model(ws / "hand", _H5 + "\n" + _R2 + line))
    is281 = _is281(hand)
    if is281:
        assert base["normal"] and hand["normal"], "hand runs"
        assert _field_echo(hand["echo"], prefix), hand["echo"]
        # the base list may be empty: DROP TOLERANCE is echoed only with ILUT
        assert _field_echo(hand["echo"], prefix) != _field_echo(base["echo"], prefix)
    _hand_model(ws / "rewrite", _H5 + "\n" + _R2 + line)
    _rewrite(ws / "rewrite")
    _assert_rewritten(ws / "rewrite" / "t.sms", _H5 + "\n" + _R2 + line)
    _assert_fields_kept(ws / "hand" / "t.sms", ws / "rewrite" / "t.sms")
    run = _run(ws / "rewrite")
    if is281:
        assert run["normal"]
        assert run["echo"] == hand["echo"]
    else:
        assert base["no_ims"] and hand["no_ims"] and run["no_ims"]
        assert not hand["normal"] and not run["normal"]


_E5 = {
    # id: (hand-written SMS text, fragment of the USG-T 2.8.1 stop)
    "iscl3": (_ims(" BCGS 3 0 1.0E-1 0.0 0 0.0 0"), "IMS SETUP FAILURE"),
    "iord3": (_ims(" BCGS 0 3 1.0E-1 0.0 0 0.0 0"), "IMS SETUP FAILURE"),
    "north_neg": (_ims(" BCGS 0 0 1.0E-1 0.0 0 0.0 -1"), "IMS SETUP FAILURE"),
    "rclose0": (_ims(" BCGS 0 0 0.0 0.0 0 0.0 0"), "IMS SETUP FAILURE"),
    "blank_line": (_H5 + "\n" + _R2 + "\n", "IMS SETUP FAILURE"),
    "relax_neg": (_ims(" BCGS 0 0 1.0E-1 -0.1 0 0.0 0"), "IMS SETUP FAILURE"),
    "relax_gt1": (_ims(" BCGS 0 0 1.0E-1 1.5 0 0.0 0"), "IMS SETUP FAILURE"),
    "int_as_real": (_ims(" BCGS 1.0 0 1.0E-1 0.0 0 0.0 0"), "ERROR CONVERTING"),
    "text_in_real": (_ims(" BCGS 0 0 abc 0.0 0 0.0 0"), "ERROR CONVERTING"),
    "missing_line_then_period": (
        _H5
        + " STRESSPERIODSETTINGS\n"
        + _R2
        + "BEGIN PERIOD 2\n  HCLOSE 1.0E-6\nEND PERIOD\n",
        "ERROR CONVERTING",
    ),
    # '#' not in column 1: USG-T reads "x" as ISCL
    "hash_not_col1": (_H5 + "\n" + _R2 + " # x\n" + _BASE_LINE, "ERROR CONVERTING"),
    # the file ends after record 2: a gfortran runtime end-of-file error, no
    # stable message of USG-T to assert (only that the run is not normal)
    "missing_line_eof": (_H5 + "\n" + _R2, None),
}


@requires_usgt
@pytest.mark.parametrize("case", list(_E5))
def test_usgt_exe_sms_ims_guard_probes(function_tmpdir, case):
    """Each new load ValueError with the hand-written file that triggers it
    and what the engine does with that file: USG-T 2.8.1 stops (short
    stable fragment of its message), 2.7.0 stops at LINMETH 5."""
    text, fragment = _E5[case]
    ws = Path(function_tmpdir)
    out = _run(_hand_model(ws / "probe", text))
    assert not out["normal"]
    if _is281(out):
        if fragment is not None:
            assert fragment in out["text"], fragment
    else:
        assert out["no_ims"]
    with pytest.raises(ValueError):
        _quiet(MfUsgSms.load, str(ws / "probe" / "t.sms"), _model(ws / "flopy"))
