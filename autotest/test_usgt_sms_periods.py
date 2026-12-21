"""SMS STRESSPERIODSETTINGS: per-stress-period solver settings in PERIOD
blocks, as USG-Transport 2.8.1 reads them (glo2sms-u1.f SMS_PERSP_READ and
SMS_PERSP_APPLY). Hand-written SMS files are loaded, rewritten and run; the
executable tests use a hand-written one-layer DIS model without transport.
USG-T 2.7.0 does not know the option: it ignores the option and the blocks
without an error, which the executable tests assert when they run on 2.7.
"""

import math
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

from autotest.usgt_exe import USGT_EXE, requires_usgt
from flopy.mfusg import MfUsg, MfUsgSms
from flopy.modflow import ModflowDis
from flopy.utils import HeadFile

# record 1b (Newton, PCGU), record 2 and the PCGU record of most cases
_H = (
    " 1.0E-3 1.0E-4 50 100 1 1 2 STRESSPERIODSETTINGS\n"
    " 0.7 0.1 0.2 0.001 0\n"
    " bcgs 3 0 0 1.0E-1 1.0\n"
)
_H_NOOPT = _H.replace(" STRESSPERIODSETTINGS", "")
_B2 = "BEGIN PERIOD 2\n  HCLOSE 1.0E-6\nEND PERIOD\n"


def _model(ws, nper=3):
    ws = Path(ws)
    ws.mkdir(parents=True, exist_ok=True)
    m = MfUsg(modelname="t", model_ws=str(ws))
    if nper:
        ModflowDis(m, nlay=1, nrow=1, ncol=5, nper=nper)
    return m


def _load(ws, text, nper=3):
    """Load '# SMS\\n' + text with a model of nper stress periods."""
    ws = Path(ws)
    ws.mkdir(parents=True, exist_ok=True)
    p = ws / "in.sms"
    p.write_text("# SMS\n" + text, encoding="utf-8")
    return MfUsgSms.load(str(p), _model(ws, nper))


def _quiet(func, *args, **kwargs):
    """Call func and return (result, list of warning messages)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = func(*args, **kwargs)
    return out, [str(x.message) for x in w]


def _written(sms):
    """Write sms; return its lines after the heading."""
    _quiet(sms.write_file)
    return Path(sms.fn_path).read_text().splitlines()[1:]


def _sentinel(sms):
    p = Path(sms.fn_path)
    p.write_text("SENTINEL\n", encoding="utf-8")
    return p, p.stat().st_mtime_ns


# ---------------------------------------------------------------------------
# loading


_LOAD_RULES = {
    # id: (text after the standard records, expected settings)
    "reference": (_B2, {1: {"HCLOSE": 1.0e-6}}),
    "lower_case": (
        "begin period 2\n  hclose 1.0e-6\nend period\n",
        {1: {"HCLOSE": 1.0e-6}},
    ),
    "blank_and_comments": (
        "\n  # comment before\n\nBEGIN PERIOD 2\n\n   # inside\n  HCLOSE 1.0E-6\n"
        "#x\nEND PERIOD\n\n# after\n",
        {1: {"HCLOSE": 1.0e-6}},
    ),
    "empty_block": ("BEGIN PERIOD 2\nEND PERIOD\n", {1: {}}),
    "repeated_block": (
        "BEGIN PERIOD 2\n  HCLOSE 1.0E-2\n  MXITER 40\nEND PERIOD\n"
        "BEGIN PERIOD 2\n  HCLOSE 1.0E-6\nEND PERIOD\n",
        {1: {"HCLOSE": 1.0e-6, "MXITER": 40}},
    ),
    "out_of_order": (
        "BEGIN PERIOD 3\n  HCLOSE 1.0E-2\nEND PERIOD\n" + _B2,
        {1: {"HCLOSE": 1.0e-6}, 2: {"HCLOSE": 1.0e-2}},
    ),
    "trailing_text": (
        "BEGIN PERIOD 2\n  HCLOSE 1.0E-6 extra words 99\nEND PERIOD foo\n",
        {1: {"HCLOSE": 1.0e-6}},
    ),
    "trailing_comment": (
        "BEGIN PERIOD 2\n  HCLOSE 1.0E-6 # trailing comment\n  #HCLOSE 5\nEND PERIOD\n",
        {1: {"HCLOSE": 1.0e-6}},
    ),
    "no_end_at_eof": ("BEGIN PERIOD 2\n  HCLOSE 1.0E-6\n", {1: {"HCLOSE": 1.0e-6}}),
    # USG-T reads the third word as the period and nothing after it
    "begin_trailing_text": (
        "BEGIN PERIOD 2 foo 3\n  HCLOSE 1.0E-6\nEND PERIOD\n",
        {1: {"HCLOSE": 1.0e-6}},
    ),
    "begin_other_word": (
        "BEGIN FOO 2\n  HCLOSE 1.0E-6\nEND PERIOD\n",
        {1: {"HCLOSE": 1.0e-6}},
    ),
    "comma_tab": (
        "BEGIN,PERIOD,2\n\tHCLOSE\t1.0D-6\nEND PERIOD\n",
        {1: {"HCLOSE": 1.0e-6}},
    ),
    "d_exponent": (
        "BEGIN PERIOD 2\n  HCLOSE 1.0D-6\nEND PERIOD\n",
        {1: {"HCLOSE": 1.0e-6}},
    ),
    "first_period": (
        "BEGIN PERIOD 1\n  HCLOSE 1.0E-6\nEND PERIOD\n",
        {0: {"HCLOSE": 1.0e-6}},
    ),
    "integer_and_real_words": (
        "BEGIN PERIOD 2\n  MXITER 7\n  NUMTRACK 2.5\n  ITER1 30\n  THETA 1\n"
        "END PERIOD\n",
        {1: {"MXITER": 7, "NUMTRACK": 2.5, "ITER1": 30, "THETA": 1}},
    ),
    "all_fourteen": (
        "BEGIN PERIOD 3\n  HCLOSE 1.0E-3\n  HICLOSE 1.0E-4\n  MXITER 50\n"
        "  ITER1 100\n  THETA 0.7\n  AKAPPA 0.1\n  GAMMA 0.2\n  AMOMENTUM 0.001\n"
        "  NUMTRACK 0\n  BTOL 0\n  BREDUC 0\n  RESLIM 0\n"
        "  TRUNCATEDNEWTONCUTOFF 0\n  RCLOSE 1.0E-1\nEND PERIOD\n",
        {
            2: {
                "HCLOSE": 1.0e-3,
                "HICLOSE": 1.0e-4,
                "MXITER": 50,
                "ITER1": 100,
                "THETA": 0.7,
                "AKAPPA": 0.1,
                "GAMMA": 0.2,
                "AMOMENTUM": 0.001,
                "NUMTRACK": 0,
                "BTOL": 0,
                "BREDUC": 0,
                "RESLIM": 0,
                "TRUNCATEDNEWTONCUTOFF": 0,
                "RCLOSE": 0.1,
            }
        },
    ),
    "no_blocks": ("", {}),
    # a line of spaces only is blank for USG-T (LEN_TRIM 0, glo2sms-u1.f:453,
    # :471), between blocks and inside a block
    "spaces_line": (
        _B2 + "   \nBEGIN PERIOD 3\n   \n  HCLOSE 1.0E-2\nEND PERIOD\n",
        {1: {"HCLOSE": 1.0e-6}, 2: {"HCLOSE": 1.0e-2}},
    ),
}


@pytest.mark.parametrize("case", list(_LOAD_RULES))
def test_sms_periods_load_rules(function_tmpdir, case):
    """Reading rules of SMS_PERSP_READ (glo2sms-u1.f:451-517), each one run
    with USG-T 2.8.1 in the gate 1 probes: any case (URWORD mode 1), blanks,
    tabs and commas, '#' first words, text after the value, empty, repeated
    (merged, the last value of a word wins) and unordered blocks, no END at
    the end of the file, any word after BEGIN. Periods are zero-based."""
    text, expected = _LOAD_RULES[case]
    sms, msgs = _quiet(_load, function_tmpdir, _H + text)
    assert sms.stress_period_settings == expected
    for kper in expected:
        for word, value in expected[kper].items():
            assert type(sms.stress_period_settings[kper][word]) is type(value)
    assert not [m for m in msgs if "MfUsgSms" in m]
    assert " STRESSPERIODSETTINGS" in sms.options2


_START = {
    # id: (options record 1a or "", standard records): blocks follow directly
    "pcgu": ("", _H),
    "picard_pcgu": (
        "",
        " 1.0E-3 1.0E-4 50 100 1 0 2 STRESSPERIODSETTINGS\n bcgs 3 0 0 1.0E-1 1.0\n",
    ),
    "xmd": (
        "",
        " 1.0E-3 1.0E-4 50 100 1 1 1 STRESSPERIODSETTINGS\n 0.7 0.1 0.2 0.001 0\n"
        " 1 0 7 2 0 0.0 0 1.0E-3\n",
    ),
    "ims": (
        "",
        " 1.0E-3 1.0E-4 50 100 1 1 5 STRESSPERIODSETTINGS\n 0.7 0.1 0.2 0.001 0\n"
        " BCGS 0 0 1.0E-1 0.0 0 0.0 0\n",
    ),
    "simple_pcgu_blank": (
        "SIMPLE\n",
        " 1.0E-3 1.0E-4 50 100 1 1 2 STRESSPERIODSETTINGS\n\n",
    ),
    "simple_xmd": ("SIMPLE\n", " 1.0E-3 1.0E-4 50 100 1 1 1 STRESSPERIODSETTINGS\n"),
    "simple_ims": ("SIMPLE\n", " 1.0E-3 1.0E-4 50 100 1 1 5 STRESSPERIODSETTINGS\n"),
    "comments_between": (
        "",
        " 1.0E-3 1.0E-4 50 100 1 1 2 STRESSPERIODSETTINGS\n# c1\n 0.7 0.1 0.2 0.001 0\n"
        "# c2\n bcgs 3 0 0 1.0E-1 1.0\n# c3\n",
    ),
    "option_in_1a_and_1b": (
        "SIMPLE STRESSPERIODSETTINGS\n",
        " 1.0E-3 1.0E-4 50 100 1 1 2 STRESSPERIODSETTINGS\n\n",
    ),
    # the PCGU line USG-T reads with a preset may be a line of tabs (URDCOM)
    "simple_pcgu_tab": (
        "SIMPLE\n",
        " 1.0E-3 1.0E-4 50 100 1 1 2 STRESSPERIODSETTINGS\n\t\n",
    ),
    "simple_pcgu_comments": (
        "SIMPLE\n",
        " 1.0E-3 1.0E-4 50 100 1 1 2 STRESSPERIODSETTINGS\n# c\n# d\n\t\n",
    ),
    "option_twice": (
        "",
        _H.replace(
            "STRESSPERIODSETTINGS", "STRESSPERIODSETTINGS SHIFT stressperiodsettings"
        ),
    ),
}


@pytest.mark.parametrize("case", list(_START))
def test_sms_periods_load_start_line(function_tmpdir, case):
    """The blocks start after the lines the engine reads before them
    (glo2sms-u1.f:416-417): record 2 without preset, the XMD and IMS records
    without preset, and always one line for PCGU (pcgu7.f:174, also with a
    preset). '#' lines in column 1 between records are skipped (URDCOM)."""
    opt, records = _START[case]
    sms, msgs = _quiet(_load, function_tmpdir, opt + records + _B2)
    assert sms.stress_period_settings == {1: {"HCLOSE": 1.0e-6}}
    assert not [m for m in msgs if "ignores" in m]


def test_sms_periods_option_off_blocks_not_read(function_tmpdir):
    """Blocks without the option in record 1b are not read by USG-T
    (probe b27) nor by FloPy; a preset line with the word keeps only the
    preset (probe a02: USG-T ignores the word and the blocks)."""
    sms = _load(function_tmpdir / "a", _H_NOOPT + _B2)
    assert sms.stress_period_settings is None
    text = "SIMPLE STRESSPERIODSETTINGS\n 1.0E-3 1.0E-4 50 100 1 1 2\n\n" + _B2
    sms = _load(function_tmpdir / "b", text)
    assert sms.stress_period_settings is None
    assert sms.options == ["SIMPLE"]


_LOAD_REJECTED = {
    # id: (block text, error match); the engine stops at each (gate 1 probes)
    # except missing_value (read as 0.0 without a message), mxiter_zero and
    # mxiter_negative (no outer iteration, normal termination) and the
    # INTEGER overflows (NINT of a REAL outside INTEGER, compiler dependent).
    # G6 uses the REAL the engine reads (RVAL, glo2sms-u1.f:441), not the
    # Python number: 2147483600 reads as 2147483648.
    "period_zero": ("BEGIN PERIOD 0\n  HCLOSE 1.0E-6\nEND PERIOD\n", "PERIOD"),
    "period_beyond_nper": ("BEGIN PERIOD 4\n  HCLOSE 1.0E-6\nEND PERIOD\n", "PERIOD"),
    "period_missing": ("BEGIN PERIOD\n  HCLOSE 1.0E-6\nEND PERIOD\n", "PERIOD"),
    "period_not_integer": ("BEGIN PERIOD 2.0\n  HCLOSE 1.0E-6\nEND PERIOD\n", "PERIOD"),
    # Python int() reads these as 2; USG-T stops (verifier finding 5)
    "period_underscore": ("BEGIN PERIOD 0_2\n  HCLOSE 1.0E-6\nEND PERIOD\n", "PERIOD"),
    "begin_options": ("BEGIN OPTIONS\nEND OPTIONS\n", "PERIOD"),
    "unknown_word": ("BEGIN PERIOD 2\n  HCLOSEX 1.0E-6\nEND PERIOD\n", "HCLOSEX"),
    "endperiod": ("BEGIN PERIOD 2\n  HCLOSE 1.0E-6\nENDPERIOD\n", "ENDPERIOD"),
    "nested_begin": (
        "BEGIN PERIOD 2\n  HCLOSE 1.0E-6\nBEGIN PERIOD 3\nEND PERIOD\n",
        "BEGIN",
    ),
    "missing_value": ("BEGIN PERIOD 2\n  AKAPPA\nEND PERIOD\n", "AKAPPA"),
    # a line of tabs or commas is not blank for USG-T (only LEN_TRIM 0 is,
    # glo2sms-u1.f:471): inside a block it has no word and USG-T stops with
    # UNKNOWN KEYWORD (designer probe c2_tab_inside)
    "tab_inside": ("BEGIN PERIOD 2\n\t\n  HCLOSE 1.0E-6\nEND PERIOD\n", "no word"),
    "comma_inside": ("BEGIN PERIOD 2\n  HCLOSE 1.0E-6\n,\nEND PERIOD\n", "no word"),
    "text_value": ("BEGIN PERIOD 2\n  HCLOSE abc\nEND PERIOD\n", "HCLOSE"),
    "value_overflow": ("BEGIN PERIOD 2\n  BTOL 1.0E39\nEND PERIOD\n", "BTOL"),
    "mxiter_zero": ("BEGIN PERIOD 2\n  MXITER 0\nEND PERIOD\n", "MXITER"),
    "mxiter_negative": ("BEGIN PERIOD 2\n  MXITER -5\nEND PERIOD\n", "MXITER"),
    "mxiter_rounds_to_zero": ("BEGIN PERIOD 2\n  MXITER 0.4\nEND PERIOD\n", "MXITER"),
    "mxiter_overflow": ("BEGIN PERIOD 2\n  MXITER 3.0E9\nEND PERIOD\n", "MXITER"),
    "iter1_overflow": ("BEGIN PERIOD 2\n  ITER1 2147483648\nEND PERIOD\n", "ITER1"),
    "mxiter_real_overflow": (
        "BEGIN PERIOD 2\n  MXITER 2147483600\nEND PERIOD\n",
        "MXITER",
    ),
    "iter1_real_overflow": (
        "BEGIN PERIOD 2\n  ITER1 2147483600\nEND PERIOD\n",
        "ITER1",
    ),
    "iter1_real_overflow_negative": (
        "BEGIN PERIOD 2\n  ITER1 -2147483800\nEND PERIOD\n",
        "ITER1",
    ),
    "numtrack_real_overflow": (
        "BEGIN PERIOD 2\n  NUMTRACK 2147483600\nEND PERIOD\n",
        "NUMTRACK",
    ),
    "numtrack_real_overflow_negative": (
        "BEGIN PERIOD 2\n  NUMTRACK -2147483800\nEND PERIOD\n",
        "NUMTRACK",
    ),
    "numtrack_overflow": (
        "BEGIN PERIOD 2\n  NUMTRACK -3.0E9\nEND PERIOD\n",
        "NUMTRACK",
    ),
}


@pytest.mark.parametrize("case", list(_LOAD_REJECTED))
def test_sms_periods_load_rejected(function_tmpdir, case):
    """Guards G1-G6 on load (ValueError); a file handle of the caller is
    not closed."""
    block, match = _LOAD_REJECTED[case]
    ws = Path(function_tmpdir)
    p = ws / "in.sms"
    p.write_text("# SMS\n" + _H + block, encoding="utf-8")
    with open(p, encoding="utf-8") as fh:
        with pytest.raises(ValueError, match=match) as e:
            _quiet(MfUsgSms.load, fh, _model(ws))
        assert not fh.closed
    assert "MfUsgSms" in str(e.value)


_STOPS = {
    # id: (records and blocks, expected settings, line number, line text)
    "garbage_after_block": (
        _H + _B2 + "GARBAGE line\nBEGIN PERIOD 3\n  HCLOSE 1.0E-2\nEND PERIOD\n",
        {1: {"HCLOSE": 1.0e-6}},
        8,
        "GARBAGE line",
    ),
    "begin_typo": (
        _H + _B2 + "BEGN PERIOD 3\n  HCLOSE 1.0E-2\nEND PERIOD\n",
        {1: {"HCLOSE": 1.0e-6}},
        8,
        "BEGN PERIOD 3",
    ),
    "end_before_begin": (
        _H + "END PERIOD\n" + _B2,
        {},
        5,
        "END PERIOD",
    ),
    "end_glued_to_begin": (
        _H + "BEGIN PERIOD 2\n  MXITER 40\nEND PERIODBEGIN PERIOD 3\n  HCLOSE 1.0E-2\n"
        "END PERIOD\n",
        {1: {"MXITER": 40}},
        8,
        "HCLOSE 1.0E-2",
    ),
    # a line of tabs or commas is not blank for USG-T (glo2sms-u1.f:453): it
    # ends the reading like a line that is not BEGIN (designer probes
    # c2_tab_between and c2_comma_between: same heads as one block)
    "tab_between": (
        _H + _B2 + "\t\nBEGIN PERIOD 3\n  HCLOSE 1.0E-2\nEND PERIOD\n",
        {1: {"HCLOSE": 1.0e-6}},
        8,
        r"'\t'",
    ),
    "comma_between": (
        _H + _B2 + ",\nBEGIN PERIOD 3\n  HCLOSE 1.0E-2\nEND PERIOD\n",
        {1: {"HCLOSE": 1.0e-6}},
        8,
        "','",
    ),
    "preset_pcgu_without_blank": (
        "SIMPLE\n 1.0E-3 1.0E-4 50 100 1 1 2 STRESSPERIODSETTINGS\n" + _B2,
        {},
        5,
        "HCLOSE 1.0E-6",
    ),
}


@pytest.mark.parametrize("case", list(_STOPS))
def test_sms_periods_load_stops_at_non_begin(function_tmpdir, case):
    """The first line that is not BEGIN ends the reading without an error
    (glo2sms-u1.f:457); USG-T ignores that line and every block after it
    (probes b14, b23, b28, b29, a04). FloPy reads the same and warns with the
    line number (from 1, heading included) and its text."""
    text, expected, lineno, line = _STOPS[case]
    with pytest.warns(UserWarning, match=f"line {lineno}") as w:
        sms = _load(function_tmpdir, text)
    assert sms.stress_period_settings == expected
    msg = " ".join(str(x.message) for x in w if f"line {lineno}" in str(x.message))
    assert line in msg and "ignores" in msg and "MfUsgSms" in msg
    # loading and writing again drops what USG-T ignored: the warning says so
    assert "not written" in msg


def test_sms_periods_load_warnings(function_tmpdir):
    """G7 and G8: the file is read as it is and a UserWarning says what each
    linear solver does with the value (PCGU and IMS keep their own value, XMD
    uses it)."""
    for word, value in (("ITER1", "0"), ("HICLOSE", "-1"), ("RCLOSE", "0")):
        text = _H + f"BEGIN PERIOD 2\n  {word} {value}\nEND PERIOD\n"
        with pytest.warns(UserWarning, match=word) as w:
            sms = _load(Path(function_tmpdir) / word, text)
        assert sms.stress_period_settings == {1: {word: int(float(value))}}
        msg = " ".join(str(x.message) for x in w)
        assert "XMD" in msg and "PCGU" in msg


_OPTION_FORMS = {
    # record 1b where USG-T and the FloPy reading of options disagree on
    # STRESSPERIODSETTINGS (verifier finding 1, designer probe probe_verif;
    # executor probe g01_glued_hash: glued to '#x' USG-T does not read it)
    "hash_before": " 1.0E-3 1.0E-4 50 100 1 1 2 # STRESSPERIODSETTINGS\n",
    "semicolon_before": " 1.0E-3 1.0E-4 50 100 1 1 2 ; STRESSPERIODSETTINGS\n",
    "quoted": " 1.0E-3 1.0E-4 50 100 1 1 2 'STRESSPERIODSETTINGS'\n",
    "glued_hash": " 1.0E-3 1.0E-4 50 100 1 1 2 STRESSPERIODSETTINGS#x\n",
    # Gate 4b (verifier delta, designer probe_g4_v3): USG-T reads the word
    # with trailing blanks between apostrophes (Fortran ignores them in the
    # comparison) and up to the end of the line after an apostrophe that is
    # not closed (letters that are not a-z: test_sms_periods_non_ascii)
    "quoted_trailing_blank": " 1.0E-3 1.0E-4 50 100 1 1 2 'STRESSPERIODSETTINGS '\n",
    "unclosed_quote": " 1.0E-3 1.0E-4 50 100 1 1 2 'STRESSPERIODSETTINGS\n",
}


@pytest.mark.parametrize("case", list(_OPTION_FORMS))
def test_sms_periods_option_form_rejected(function_tmpdir, case):
    """The option in a form USG-T reads differently from FloPy (after a
    comment character, between apostrophes, glued to other text) is a
    ValueError on load: the blocks are not lost without a message."""
    text = _OPTION_FORMS[case] + _H.split("\n", 1)[1] + _B2
    with pytest.raises(ValueError, match="STRESSPERIODSETTINGS") as e:
        _quiet(_load, function_tmpdir, text)
    assert "MfUsgSms" in str(e.value) and "cannot keep" in str(e.value)
    # the message says how to fix the file
    assert "remove" in str(e.value)


_NON_ASCII = {
    # Gate 4b: URWORD puts only a-z in upper case (utl7u1.f:89-96), so a
    # word with another letter is not the same word for USG-T. Each case is
    # (text after '# SMS', check); the file holds UTF-8 bytes and is loaded
    # through a handle with an explicit encoding, as a load by path uses the
    # encoding of the platform (cp1252 on Windows)
    "period_not_ascii": (
        _H + "BEGIN PERIOD \u0662\n  HCLOSE 1.0E-6\nEND PERIOD\n",
        "period",
    ),
    # HCLO\u017fE (long s) is not HCLOSE: USG-T stops with UNKNOWN KEYWORD
    "word_long_s": (
        _H + "BEGIN PERIOD 2\n  HCLO\u017fE 1.0E-6\nEND PERIOD\n",
        "word",
    ),
    # BEG\u0131N (dotless i) is not BEGIN: USG-T stops reading the blocks
    "begin_dotless_i": (
        _H + _B2 + "BEG\u0131N PERIOD 3\n  HCLOSE 1.0E-2\nEND PERIOD\n",
        "stop",
    ),
    # the option with a long s or a dotless i in record 1b
    "long_s": (
        " 1.0E-3 1.0E-4 50 100 1 1 2 STRESSPERIOD\u017fETTINGS\n"
        + _H.split("\n", 1)[1]
        + _B2,
        "option",
    ),
    "dotless_i": (
        " 1.0E-3 1.0E-4 50 100 1 1 2 STRESSPER\u0131ODSETTINGS\n"
        + _H.split("\n", 1)[1]
        + _B2,
        "option",
    ),
}


@pytest.mark.parametrize("encoding", ["utf-8", "cp1252"])
@pytest.mark.parametrize("case", list(_NON_ASCII))
def test_sms_periods_non_ascii(function_tmpdir, case, encoding):
    """Letters that are not a-z, read as UTF-8 and as cp1252 (FloPy on
    Windows; executor probe g4c_probe_cp1252). USG-T reads the bytes and
    FloPy the decoded text, so the two readings differ only for the option
    in record 1b: as UTF-8 the Python upper() of the option reading gives
    STRESSPERIODSETTINGS and the word comparison does not (ValueError); as
    cp1252 neither gives it, and FloPy loads without the option and without
    a warning, as USG-T does."""
    text, check = _NON_ASCII[case]
    ws = Path(function_tmpdir)
    p = ws / "in.sms"
    p.write_bytes(("# SMS\n" + text).encode("utf-8"))
    with open(p, encoding=encoding) as fh:
        if check == "period":
            with pytest.raises(ValueError, match="PERIOD") as e:
                _quiet(MfUsgSms.load, fh, _model(ws))
        elif check == "word":
            with pytest.raises(ValueError, match="not a word of") as e:
                _quiet(MfUsgSms.load, fh, _model(ws))
        elif check == "stop":
            # the line as it was decoded is the one in the warning
            line = "BEG\u0131N PERIOD 3".encode("utf-8").decode(encoding)
            with pytest.warns(UserWarning, match="line 8") as w:
                sms = MfUsgSms.load(fh, _model(ws))
            assert sms.stress_period_settings == {1: {"HCLOSE": 1.0e-6}}
            msg = " ".join(str(x.message) for x in w if "line 8" in str(x.message))
            assert line in msg and "ignores" in msg and "MfUsgSms" in msg
        elif encoding == "utf-8":
            with pytest.raises(ValueError, match="STRESSPERIODSETTINGS") as e:
                _quiet(MfUsgSms.load, fh, _model(ws))
            assert "cannot keep" in str(e.value) and "remove" in str(e.value)
        else:
            sms, msgs = _quiet(MfUsgSms.load, fh, _model(ws))
            assert sms.stress_period_settings is None
            assert not [m for m in msgs if "MfUsgSms" in m]
        assert not fh.closed
    if check in ("period", "word") or (check == "option" and encoding == "utf-8"):
        assert "MfUsgSms" in str(e.value)


_OPTION_NOT_READ = {
    # the text without the word as URWORD takes it (a longer word, a word
    # between apostrophes with spaces): USG-T does not read the option
    # (executor probes g05_longer_word and g06_quoted_phrase)
    "longer_word": " 1.0E-3 1.0E-4 50 100 1 1 2 # sin STRESSPERIODSETTINGSX\n",
    "quoted_phrase": " 1.0E-3 1.0E-4 50 100 1 1 2 'ver STRESSPERIODSETTINGS'\n",
    # only a trailing space is ignored in the comparison, not a tab
    "quoted_trailing_tab": " 1.0E-3 1.0E-4 50 100 1 1 2 'STRESSPERIODSETTINGS\t'\n",
}


def test_sms_periods_option_as_unit_message(function_tmpdir):
    """After SOLVEROUTPUTFILE, USG-T takes STRESSPERIODSETTINGS as the unit
    number and stops (verifier delta): the ValueError says so and does not
    say that USG-T reads the option."""
    text = (
        " 1.0E-3 1.0E-4 50 100 1 1 2 SOLVEROUTPUTFILE STRESSPERIODSETTINGS\n"
        + _H.split("\n", 1)[1]
        + _B2
    )
    with pytest.raises(ValueError, match="unit") as e:
        _quiet(_load, function_tmpdir, text)
    assert "SOLVEROUTPUTFILE" in str(e.value)
    assert "reads STRESSPERIODSETTINGS there" not in str(e.value)


@pytest.mark.parametrize("case", list(_OPTION_NOT_READ))
def test_sms_periods_option_text_not_a_word(function_tmpdir, case):
    """Text that holds STRESSPERIODSETTINGS but not as a word URWORD takes
    loads without the option and without an error, like USG-T."""
    text = _OPTION_NOT_READ[case] + _H.split("\n", 1)[1] + _B2
    sms, msgs = _quiet(_load, function_tmpdir, text)
    assert sms.stress_period_settings is None
    assert not [m for m in msgs if "MfUsgSms" in m]


def test_sms_periods_g8_on_the_real(function_tmpdir):
    """G8 is decided on the single-precision REAL USG-T reads: 1e-46 is 0.0
    for USG-T and warns, on load and on write (verifier finding 6)."""
    ws = Path(function_tmpdir)
    text = _H + "BEGIN PERIOD 2\n  HICLOSE 1.0E-46\nEND PERIOD\n"
    with pytest.warns(UserWarning, match="HICLOSE"):
        _load(ws / "load", text)
    sms = _api(ws / "write", {1: {"RCLOSE": 1.0e-46}})
    with pytest.warns(UserWarning, match="RCLOSE"):
        sms.write_file()


def test_sms_periods_mxiter_nint(function_tmpdir):
    """MXITER is rounded with NINT (half away from zero): 0.5 is 1 and is
    accepted, 2.5 is 3 and is clamped by a record 1b MXITER of 2 (A2). A
    MXITER equal to the one of record 1b is not clamped: no A2 warning."""
    ws = Path(function_tmpdir)
    sms, _ = _quiet(
        _load, ws / "half", _H + "BEGIN PERIOD 2\n  MXITER 0.5\nEND PERIOD\n"
    )
    assert sms.stress_period_settings == {1: {"MXITER": 0.5}}
    with pytest.warns(UserWarning, match="MXITER"):
        _api(ws / "a2", {1: {"MXITER": 2.5}}, mxiter=2).write_file()
    _, msgs = _quiet(_api(ws / "equal", {1: {"MXITER": 50}}, mxiter=50).write_file)
    assert not [m for m in msgs if "MXITER" in m]
    _, msgs = _quiet(_api(ws / "above", {1: {"MXITER": 51}}, mxiter=50).write_file)
    assert [m for m in msgs if "MXITER" in m]


# ---------------------------------------------------------------------------
# writing


def _api(ws, settings, **kwargs):
    kwargs.setdefault("nonlinmeth", 1)
    kwargs.setdefault("numtrack", 0)
    return MfUsgSms(_model(ws), stress_period_settings=settings, **kwargs)


_HEAD_1B = "  1.00e-04  1.00e-04       100        20         2         1         2"
_REC2 = "  7.00e-01  1.00e-01  2.00e-01  1.00e-03         0"
_PCGU = " bcgs              3         0         0  1.00e-01  1.00e+00"


def test_sms_periods_written(function_tmpdir):
    """Exact text: the option in record 1b (before the options of options2),
    the blocks after the
    final blank line, by period, the words in the Fortran order
    (glo2sms-u1.f:477-504), INTEGER values as written and REAL values with
    the shortest text USG-T reads as the same REAL. Keys are zero-based:
    {1: ...} is written as BEGIN PERIOD 2."""
    sms = _api(
        function_tmpdir,
        {
            2: {"theta": 0.5, "HCLOSE": 1.0e-6, "Rclose": 1.23456789e-4},
            1: {"MXITER": 40, "numtrack": 2.5},
            0: {},
        },
    )
    assert _written(sms) == [
        _HEAD_1B + " STRESSPERIODSETTINGS",
        _REC2,
        _PCGU,
        "",
        "BEGIN PERIOD 1",
        "END PERIOD",
        "BEGIN PERIOD 2",
        "  MXITER 40",
        "  NUMTRACK 2.50e+00",
        "END PERIOD",
        "BEGIN PERIOD 3",
        "  HCLOSE 1.00e-06",
        "  THETA 5.00e-01",
        "  RCLOSE 1.2345679e-04",
        "END PERIOD",
    ]


def test_sms_periods_real_words_written_as_real(function_tmpdir):
    """A Python int in a word that is not INTEGER is written as REAL text:
    10**30 written as an int has 31 characters and USG-T stops (verifier
    finding 2). Only MXITER, ITER1 and NUMTRACK keep an int as an int."""
    sms = _api(
        function_tmpdir,
        {1: {"MXITER": 40, "HCLOSE": 1, "BTOL": -(10**29), "RESLIM": 10**30}},
    )
    assert _written(sms)[4:] == [
        "BEGIN PERIOD 2",
        "  HCLOSE 1.00e+00",
        "  MXITER 40",
        "  BTOL -1.00e+29",
        "  RESLIM 1.00e+30",
        "END PERIOD",
    ]


def test_sms_periods_zero_based_keys(function_tmpdir):
    """Request 1 of the gate 1 answer: {1: ...} writes BEGIN PERIOD 2 and
    loads back as key 1."""
    sms = _api(function_tmpdir, {1: {"HCLOSE": 1.0e-6}})
    lines = _written(sms)
    assert "BEGIN PERIOD 2" in lines and "BEGIN PERIOD 1" not in lines
    again = MfUsgSms.load(sms.fn_path, _model(function_tmpdir))
    assert again.stress_period_settings == {1: {"HCLOSE": 1.0e-6}}


def test_sms_periods_none_and_empty(function_tmpdir):
    """Request 2: None is no option; {} is the option without blocks; both
    come back from a write and a load."""
    ws = Path(function_tmpdir)
    off = _api(ws / "off", None)
    assert off.stress_period_settings is None
    assert _written(off)[0] == _HEAD_1B + " "
    again = MfUsgSms.load(off.fn_path, _model(ws / "off"))
    assert again.stress_period_settings is None
    on = _api(ws / "on", {})
    lines = _written(on)
    assert lines[0] == _HEAD_1B + " STRESSPERIODSETTINGS"
    assert not [x for x in lines if x.startswith("BEGIN")]
    again = MfUsgSms.load(on.fn_path, _model(ws / "on"))
    assert again.stress_period_settings == {}
    _, msgs = _quiet(again.write_file)
    # the loaded option is kept in options2 as " STRESSPERIODSETTINGS" and
    # written after the space of record 1b, like any loaded option
    rewritten = Path(again.fn_path).read_text().splitlines()[1:]
    assert [x.split() for x in rewritten] == [x.split() for x in lines]


_ROUNDTRIP = (
    "SIMPLE\n"
    " 1.0E-3 1.0E-4 50 100 1 1 2 STRESSPERIODSETTINGS\n"
    "\n"
    "BEGIN PERIOD 3\n  NUMTRACK 3\n  BTOL 1.23456789E-1\n  TRUNCATEDNEWTONCUTOFF -1\n"
    "END PERIOD\n"
    "begin period 1\n  mxiter 6.6\n  hiclose 1.0000001E-6\nend period\n"
)


def test_sms_periods_roundtrip(function_tmpdir):
    """A hand-written file loads, is written in the canonical form and loads
    to the same settings; REAL values keep the single-precision value USG-T
    reads (RVAL is REAL, glo2sms-u1.f:441)."""
    ws = Path(function_tmpdir)
    sms, _ = _quiet(_load, ws, _ROUNDTRIP)
    got = sms.stress_period_settings
    assert got == {
        0: {"MXITER": 6.6, "HICLOSE": 1.0000001e-6},
        2: {"NUMTRACK": 3, "BTOL": 0.123456789, "TRUNCATEDNEWTONCUTOFF": -1},
    }
    sms.fn_path = str(ws / "out.sms")
    lines = _written(sms)
    assert lines[3:] == [
        "BEGIN PERIOD 1",
        "  HICLOSE 1.0000001e-06",
        "  MXITER 6.60e+00",
        "END PERIOD",
        "BEGIN PERIOD 3",
        "  NUMTRACK 3",
        "  BTOL 1.2345679e-01",
        "  TRUNCATEDNEWTONCUTOFF -1.00e+00",
        "END PERIOD",
    ]
    again, _ = _quiet(MfUsgSms.load, sms.fn_path, _model(ws))
    for kper, words in got.items():
        for word, value in words.items():
            assert np.float32(again.stress_period_settings[kper][word]) == np.float32(
                value
            )


# G6 boundary: the largest REAL below 2**31 and the REAL -2**31 are INTEGER
# after NINT; each value is accepted on load and on write. -2147483700 is
# below -2**31 as a Python number but USG-T reads it as the REAL -2**31.
_G6_BOUNDARY = {
    "mxiter_real_max": ("MXITER", 2147483520),
    "iter1_real_max": ("ITER1", 2147483520),
    "iter1_real_min": ("ITER1", -2147483700),
    "numtrack_real_max": ("NUMTRACK", 2147483520),
    "numtrack_real_min": ("NUMTRACK", -2147483700),
}


@pytest.mark.parametrize("case", list(_G6_BOUNDARY))
def test_sms_periods_integer_boundary(function_tmpdir, case):
    """G6 is computed on the single-precision REAL USG-T reads (RVAL,
    glo2sms-u1.f:441) before NINT (:563, :573, :578): these values pass, the
    ones next to them in test_sms_periods_load_rejected and
    test_sms_periods_rejected_before_writing do not."""
    word, value = _G6_BOUNDARY[case]
    ws = Path(function_tmpdir)
    text = _H + f"BEGIN PERIOD 2\n  {word} {value}\nEND PERIOD\n"
    sms, _ = _quiet(_load, ws / "load", text)
    assert sms.stress_period_settings == {1: {word: value}}
    sms = _api(ws / "write", {1: {word: value}})
    _quiet(sms.write_file)
    assert f"  {word} {value}" in Path(sms.fn_path).read_text().splitlines()


_REJECTED = {
    # id: (stress_period_settings, options, error match)
    "not_a_dict": ([(1, {"HCLOSE": 1e-6})], None, "stress_period_settings"),
    "block_not_a_dict": ({1: [("HCLOSE", 1e-6)]}, None, "PERIOD"),
    "period_negative": ({-1: {"HCLOSE": 1e-6}}, None, "PERIOD"),
    "period_beyond_nper": ({3: {"HCLOSE": 1e-6}}, None, "PERIOD"),
    "period_bool": ({True: {"HCLOSE": 1e-6}}, None, "PERIOD"),
    "period_text": ({"1": {"HCLOSE": 1e-6}}, None, "PERIOD"),
    "period_float": ({1.0: {"HCLOSE": 1e-6}}, None, "PERIOD"),
    "unknown_word": ({1: {"HCLOSEX": 1e-6}}, None, "HCLOSEX"),
    "word_not_text": ({1: {5: 1e-6}}, None, "5"),
    "value_text": ({1: {"HCLOSE": "abc"}}, None, "HCLOSE"),
    "value_none": ({1: {"HCLOSE": None}}, None, "HCLOSE"),
    "value_bool": ({1: {"THETA": True}}, None, "THETA"),
    "value_nan": ({1: {"GAMMA": math.nan}}, None, "GAMMA"),
    "value_inf": ({1: {"BTOL": math.inf}}, None, "BTOL"),
    "value_overflow": ({1: {"RESLIM": 1.0e39}}, None, "RESLIM"),
    "value_int_overflow": ({1: {"RESLIM": 10**400}}, None, "RESLIM"),
    "mxiter_int_overflow": ({1: {"MXITER": 10**400}}, None, "MXITER"),
    "mxiter_zero": ({1: {"MXITER": 0}}, None, "MXITER"),
    "mxiter_negative": ({1: {"MXITER": -5}}, None, "MXITER"),
    "mxiter_rounds_to_zero": ({1: {"MXITER": 0.4}}, None, "MXITER"),
    "mxiter_overflow": ({1: {"MXITER": 3.0e9}}, None, "MXITER"),
    "iter1_overflow": ({1: {"ITER1": 2**31}}, None, "ITER1"),
    "numtrack_overflow": ({1: {"NUMTRACK": -3.0e9}}, None, "NUMTRACK"),
    "mxiter_real_overflow": ({1: {"MXITER": 2147483600}}, None, "MXITER"),
    "iter1_real_overflow": ({1: {"ITER1": 2147483600}}, None, "ITER1"),
    "iter1_real_overflow_negative": ({1: {"ITER1": -2147483800}}, None, "ITER1"),
    "numtrack_real_overflow": ({1: {"NUMTRACK": 2147483600}}, None, "NUMTRACK"),
    "numtrack_real_overflow_negative": (
        {1: {"NUMTRACK": -2147483800}},
        None,
        "NUMTRACK",
    ),
    "option_in_record_1a": (
        {1: {"HCLOSE": 1e-6}},
        ["SIMPLE STRESSPERIODSETTINGS"],
        "STRESSPERIODSETTINGS",
    ),
    "option_alone_in_1a": (None, ["stressperiodsettings"], "STRESSPERIODSETTINGS"),
}


@pytest.mark.parametrize("case", list(_REJECTED))
def test_sms_periods_rejected_before_writing(function_tmpdir, case):
    """Guards G1, G2, G4, G5, G6 and G9 before the file is opened: the
    destination is left untouched."""
    settings, options, match = _REJECTED[case]
    sms = _api(function_tmpdir, settings, options=options)
    p, mtime = _sentinel(sms)
    with pytest.raises(ValueError, match=match) as e:
        _quiet(sms.write_file)
    assert "MfUsgSms" in str(e.value)
    assert p.read_text() == "SENTINEL\n" and p.stat().st_mtime_ns == mtime


def test_sms_periods_write_warnings(function_tmpdir):
    """A1: USG-T 2.7.0 ignores the option without an error (gate 1 probes on
    2.7.0); A2: a MXITER above the one of record 1b is clamped by USG-T
    (glo2sms-u1.f:562-572); G7 and G8: ITER1 <= 0, HICLOSE <= 0 or
    RCLOSE <= 0 is written and a warning says what each solver does."""
    ws = Path(function_tmpdir)
    with pytest.warns(UserWarning, match="2.7"):
        _api(ws / "a1", {}).write_file()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _api(ws / "none", None).write_file()
    cases = {
        "a2": ({1: {"MXITER": 80}}, "MXITER"),
        "g7": ({1: {"ITER1": 0}}, "ITER1"),
        "g8h": ({1: {"HICLOSE": -1.0}}, "HICLOSE"),
        "g8r": ({1: {"RCLOSE": 0.0}}, "RCLOSE"),
    }
    for name, (settings, match) in cases.items():
        sms = _api(ws / name, settings, mxiter=50)
        with pytest.warns(UserWarning, match=match):
            sms.write_file()
        assert "BEGIN PERIOD 2" in Path(sms.fn_path).read_text()


def test_sms_periods_options2_text_kept(function_tmpdir):
    """The word STRESSPERIODSETTINGS in options2 is kept as written (any
    case, commas, tabs) and not repeated; settings without the word add it
    before the options of options2."""
    ws = Path(function_tmpdir)
    for i, options2 in enumerate(
        (
            ["SHIFT,STRESSPERIODSETTINGS"],
            ["shift\tstressperiodsettings"],
            ["SHIFT", "dampbot, StressPeriodSettings"],
        )
    ):
        sms = _api(ws / str(i), None, options2=list(options2))
        first = _written(sms)[0]
        assert first == _HEAD_1B + " " + " ".join(options2)
        again = MfUsgSms.load(sms.fn_path, _model(ws / str(i)))
        assert again.stress_period_settings == {}
    sms = _api(ws / "add", {1: {"HCLOSE": 1e-6}}, options2=[" SHIFT"])
    assert _written(sms)[0] == _HEAD_1B + " STRESSPERIODSETTINGS  SHIFT"
    assert sms.options2 == [" SHIFT"]


def test_sms_periods_option_before_cutoff(function_tmpdir):
    """The added STRESSPERIODSETTINGS goes before the options of options2:
    after a TRUNCATEDNEWTONCUTOFF without a value (0.0, valid as the last
    word) USG-T would read it as the cutoff REAL and stop (designer probe
    c1_api). The file is read back with the blocks; options2 is unchanged."""
    ws = Path(function_tmpdir)
    settings = {1: {"HCLOSE": 1e-6}}
    sms = _api(ws, settings, options2=["TRUNCATEDNEWTONCUTOFF"])
    assert _written(sms)[0] == (
        _HEAD_1B + " STRESSPERIODSETTINGS TRUNCATEDNEWTONCUTOFF"
    )
    assert sms.options2 == ["TRUNCATEDNEWTONCUTOFF"]
    again, _ = _quiet(MfUsgSms.load, sms.fn_path, _model(ws))
    assert again.stress_period_settings == settings


def test_sms_periods_changed_after_load(function_tmpdir):
    """The option added to options2 after a load is written and read back;
    settings changed after a load are checked before the file is opened."""
    ws = Path(function_tmpdir)
    sms, _ = _quiet(_load, ws / "a", _H_NOOPT)
    sms.options2 += ["DAMPBOT,stressperiodsettings"]
    _quiet(sms.write_file)
    again = MfUsgSms.load(sms.fn_path, _model(ws / "a"))
    assert again.stress_period_settings == {}
    sms, _ = _quiet(_load, ws / "b", _H + _B2)
    sms.stress_period_settings[1]["HCLOSEX"] = 1.0
    p, mtime = _sentinel(sms)
    with pytest.raises(ValueError, match="HCLOSEX"):
        _quiet(sms.write_file)
    assert p.read_text() == "SENTINEL\n" and p.stat().st_mtime_ns == mtime


# expected text (after the heading) of SMS files without the option, as the
# base a6b3ad8c writes them: criterion (d), fixed bytes
_NO_OPTION = {
    "default": (
        {},
        [
            "  1.00e-04  1.00e-04       100        20         2         0         2 ",
            " bcgs              3         0         0  1.00e-01  1.00e+00",
            "",
        ],
    ),
    "newton_xmd_shift": (
        {"nonlinmeth": 1, "linmeth": 1, "options2": [" SHIFT"]},
        [
            "  1.00e-04  1.00e-04       100        20         2"
            "         1         1  SHIFT",
            "  7.00e-01  1.00e-01  2.00e-01  1.00e-03        20"
            "  1.00e+04  2.00e-01  1.00e+02",
            "         2         0         7         2         0"
            "  0.00e+00         0  1.00e-03",
            "",
        ],
    ),
    "simple_pcgu": (
        {"options": ["SIMPLE"]},
        [
            "SIMPLE",
            "  1.00e-04  1.00e-04       100        20         2         0         2 ",
            "",
        ],
    ),
}


@pytest.mark.parametrize("case", list(_NO_OPTION))
def test_sms_periods_no_option_bytes_unchanged(function_tmpdir, case):
    """Without the option the file is byte for byte the one of the base."""
    kwargs, expected = _NO_OPTION[case]
    sms = MfUsgSms(_model(function_tmpdir), **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sms.write_file()
    assert Path(sms.fn_path).read_text().splitlines()[1:] == expected


def test_sms_periods_signature(function_tmpdir):
    """stress_period_settings is the last parameter, None by default; the
    positional order of the others is unchanged."""
    import inspect

    params = list(inspect.signature(MfUsgSms.__init__).parameters.values())
    assert params[-1].name == "stress_period_settings"
    assert params[-1].default is None
    assert [p.name for p in params[-6:-1]] == [
        "extension",
        "options",
        "options2",
        "unitnumber",
        "filenames",
    ]
    sms = MfUsgSms(_model(function_tmpdir))
    assert sms.stress_period_settings is None


def test_sms_periods_line_length_and_newline(function_tmpdir):
    """Requests 4 and 5: SMS_PERSP_READ reads lines of up to 400 characters
    (CHARACTER*400, glo2sms-u1.f:438); the longest block line FloPy writes is
    far below that. The blocks are lines of the text file like the rest of
    it (compared as text lines, as test_oc_words_bytes_unchanged does, so the
    newline of the platform is not part of the check)."""
    words = (
        "HCLOSE HICLOSE MXITER ITER1 THETA AKAPPA GAMMA AMOMENTUM NUMTRACK BTOL "
        "BREDUC RESLIM TRUNCATEDNEWTONCUTOFF RCLOSE"
    ).split()
    extreme = {}
    for i, w in enumerate(words):
        if w in ("MXITER", "ITER1", "NUMTRACK"):
            # largest and smallest values that are INTEGER after NINT of
            # the REAL USG-T reads (test_sms_periods_integer_boundary)
            extreme[w] = 2147483520 if w != "NUMTRACK" else -2147483648
        else:
            extreme[w] = -float(np.nextafter(np.float32(1.0e-38), np.float32(1)))
    sms = _api(
        function_tmpdir, {0: extreme, 1: {"BTOL": -3.4028235e38}}, mxiter=2**31 - 1
    )
    _quiet(sms.write_file)
    lines = Path(sms.fn_path).read_text().splitlines()
    block = lines[lines.index("BEGIN PERIOD 1") :]
    assert max(len(x) for x in block) <= 40
    assert block[-1] == "END PERIOD" and block.count("END PERIOD") == 2


# ---------------------------------------------------------------------------
# executable tests: hand-written one-layer DIS model, 3 stress periods (SS 1
# step, TR 5 steps, TR 5 steps), convertible LPF, CHD in column 1, WEL in
# the last column. 5 cells (1x5) or 100 cells (10x10).


def _hand_model(ws, sms_text, grid10=False, oc_text=None):
    ws = Path(ws)
    ws.mkdir(parents=True, exist_ok=True)
    nrow, ncol = (10, 10) if grid10 else (1, 5)
    (ws / "t.dis").write_text(
        f"# DIS\n         1 {nrow:9d} {ncol:9d}         3         4         2\n  0\n"
        "CONSTANT 10.0 #delr\nCONSTANT 10.0 #delc\nCONSTANT 30.0 #top\n"
        "CONSTANT 0.0 #botm\n     1.0   1   1.0   SS\n    10.0   5   1.0   TR\n"
        "    10.0   5   1.0   TR\n",
        encoding="utf-8",
    )
    (ws / "t.bas").write_text(
        "# BAS6\nFREE\nCONSTANT 1 #ibound\n   -999.99\nCONSTANT 20.0 #strt\n",
        encoding="utf-8",
    )
    (ws / "t.lpf").write_text(
        "# LPF\n 0 -1E+30 0 0\n 1\n 0\n 1.0\n 0\n 0\nCONSTANT 1.0 #hk\n"
        "CONSTANT 1.0 #vka\nCONSTANT 1.0E-5 #ss\nCONSTANT 0.1 #sy\n",
        encoding="utf-8",
    )
    chd = "".join(f" 1 {r} 1 10.0 10.0\n" for r in range(1, nrow + 1))
    (ws / "t.chd").write_text(
        f"# CHD\n {nrow}\n {nrow} 0\n{chd} -1 0\n -1 0\n", encoding="utf-8"
    )
    row = (nrow + 1) // 2
    (ws / "t.wel").write_text(
        "# WEL\n 1 0\n"
        + "".join(f" 1 0\n 1 {row} {ncol} {q}\n" for q in ("-2.0", "-4.0", "-6.0")),
        encoding="utf-8",
    )
    if oc_text is None:
        oc_text = "# OC\nHEAD PRINT FORMAT 0\nHEAD SAVE UNIT 51\nCOMPACT BUDGET AUX\n"
        oc_text += "period 1 step 1\n  save head\n  print budget\n"
        for k in (2, 3):
            for s in range(1, 6):
                oc_text += f"period {k} step {s}\n  save head\n  print budget\n"
    (ws / "t.oc").write_text(oc_text, encoding="utf-8")
    (ws / "t.sms").write_text("# SMS\n" + sms_text, encoding="utf-8")
    (ws / "t.nam").write_text(
        "LIST 2 t.list\nDIS 11 t.dis\nBAS6 13 t.bas\nLPF 15 t.lpf\nSMS 32 t.sms\n"
        "OC 14 t.oc\nCHD 24 t.chd\nWEL 20 t.wel\nDATA(BINARY) 51 t.hds\n",
        encoding="utf-8",
    )
    return ws


def _run(ws):
    from flopy.mbase import run_model

    ws = Path(ws)
    success, buff = run_model(
        USGT_EXE, "t.nam", model_ws=str(ws), silent=True, report=True
    )
    lst = (ws / "t.list").read_text() if (ws / "t.list").exists() else ""
    m = re.search(r"USG-TRANSPORT VERSION\s+(\d+)\.(\d+)", lst)
    out = {
        "version": (int(m.group(1)), int(m.group(2))) if m else None,
        "normal": success and any("normal termination" in b.lower() for b in buff),
        "buff": "\n".join(buff),
        "option": "PER-STRESS-PERIOD SOLVER SETTINGS" in lst,
        # USG-T 2.7.0 has no IMS (LINMETH 5): it stops with this message
        "no_ims": "Incorrect value for Linear solution method" in lst,
        "setting": re.findall(r"SMS PER-SP SETTING.*", lst),
        "applied": re.findall(r"SMS PER-SP SETTINGS APPLIED.*", lst),
        "stops": re.findall(
            r"\*\*\* SMS STRESSPERIODSETTINGS.*|ERROR CONVERTING.*", lst
        ),
        "clamped": re.findall(r"\*\*\* SMS PER-SP MXITER.*CLAMPED\.", lst),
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
    }
    hds = ws / "t.hds"
    if out["normal"] and hds.exists() and hds.stat().st_size:
        hf = HeadFile(str(hds))
        out["heads"] = np.array([hf.get_data(totim=t) for t in hf.get_times()])
    return out


def _inner(lst):
    """Total inner iterations of each time step (solver summary tables)."""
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


def _rewrite(ws):
    """Load t.sms with FloPy and write it back in place."""
    ws = Path(ws)
    m = MfUsg(modelname="t", model_ws=str(ws))
    ModflowDis(m, nlay=1, nrow=1, ncol=5, nper=3)
    sms, _ = _quiet(MfUsgSms.load, str(ws / "t.sms"), m)
    sms.fn_path = str(ws / "t.sms")
    _quiet(sms.write_file)
    return sms


def _settings_read(lines):
    """Settings USG-T read, from its SMS PER-SP SETTING echo: {(period,
    word): value text}, the last one of each pair. A hand-written file with
    unordered or repeated blocks echoes them in its own order; the FloPy
    rewrite has them sorted and merged."""
    out, iper = {}, None
    for line in lines:
        w = line.split()
        if "BEGIN" in w:
            iper = int(w[-1])
        elif "APPLIED," not in w:
            out[(iper, w[3])] = w[-1]
    return out


def _same(a, b):
    for key in ("version", "normal", "option", "applied", "calls", "inner", "pct"):
        assert a[key] == b[key], key
    assert _settings_read(a["setting"]) == _settings_read(b["setting"])
    if a["heads"] is None:
        assert b["heads"] is None
    else:
        np.testing.assert_array_equal(a["heads"], b["heads"])


def _is281(out):
    assert out["version"] in ((2, 8), (2, 7)), out["version"]
    return out["version"] == (2, 8)


_EXE_CASES = {
    # id: (SMS text, grid10)
    "pcgu_newton": (
        _H
        + "BEGIN PERIOD 2\n  HCLOSE 1.0E-6\n  MXITER 40\n  THETA 0.5\nEND PERIOD\n"
        + "BEGIN PERIOD 3\n  HCLOSE 1.0E-2\nEND PERIOD\n",
        False,
    ),
    "hand_forms": (
        _H
        + "\n# c\nbegin period 3\n\thclose,1.0D-2 extra\nend period\n"
        + "BEGIN PERIOD 2\n  HCLOSE 1.0E-2\n  MXITER 40\nEND PERIOD\n"
        + "BEGIN PERIOD 2\n  HCLOSE 1.0E-6\n",
        False,
    ),
    "xmd": (
        " 1.0E-3 1.0E-9 50 200 1 1 1 STRESSPERIODSETTINGS\n 0.7 0.1 0.2 0.001 0\n"
        " 2 0 0 2 0 0.0 0 1.0E-3\n"
        "BEGIN PERIOD 2\n  ITER1 2\n  RCLOSE 1.0E2\nEND PERIOD\n",
        True,
    ),
    "simple_xmd": (
        "SIMPLE\n 1.0E-3 1.0E-4 50 100 1 1 1 STRESSPERIODSETTINGS\n" + _B2,
        False,
    ),
    "simple_pcgu": (
        "SIMPLE\n 1.0E-3 1.0E-4 50 100 1 1 2 STRESSPERIODSETTINGS\n\n" + _B2,
        False,
    ),
    # URDCOM skips '#' lines before the PCGU line USG-T reads with a preset
    "simple_pcgu_comments": (
        "SIMPLE\n 1.0E-3 1.0E-4 50 100 1 1 2 STRESSPERIODSETTINGS\n# c\n\t\n" + _B2,
        False,
    ),
    # IMS (LINMETH 5) only with a preset: without it FloPy does not write the
    # IMS record (CORE-22, not in this lane)
    "simple_ims": (
        "SIMPLE\n 1.0E-3 1.0E-9 50 200 1 1 5 STRESSPERIODSETTINGS\n"
        "BEGIN PERIOD 2\n  ITER1 1\nEND PERIOD\n",
        True,
    ),
    "all_fourteen": (_H + _LOAD_RULES["all_fourteen"][0], False),
    # D4: the block after the non-BEGIN line is ignored by USG-T and dropped
    # by the FloPy rewrite; both runs are the same (probe b29)
    "begin_typo": (
        _H + _B2 + "BEGN PERIOD 3\n  HCLOSE 1.0E-2\nEND PERIOD\n",
        False,
    ),
    "mxiter_clamped": (_H + "BEGIN PERIOD 2\n  MXITER 80\nEND PERIOD\n", False),
    # a line of one tab between blocks ends the reading (designer probe
    # c2_tab_between): USG-T ignores block 3 and the FloPy rewrite drops it
    "tab_between": (
        _H + _B2 + "\t\nBEGIN PERIOD 3\n  HCLOSE 1.0E-2\nEND PERIOD\n",
        False,
    ),
}


@requires_usgt
@pytest.mark.parametrize("case", list(_EXE_CASES))
def test_usgt_exe_sms_periods_rewrite_matches_control(function_tmpdir, case):
    """A hand-written file and its FloPy rewrite run the same: heads, budget,
    iterations and the SMS PER-SP listing lines. USG-T 2.8.1 must echo the
    option (the test fails, it is not skipped, when it does not); USG-T 2.7.0
    ignores it and runs as without the option."""
    text, grid10 = _EXE_CASES[case]
    ws = Path(function_tmpdir)
    control = _run(_hand_model(ws / "control", text, grid10))
    _hand_model(ws / "rewrite", text, grid10)
    _rewrite(ws / "rewrite")
    run = _run(ws / "rewrite")
    _same(control, run)
    # without the option USG-T does not read the blocks (probe b27)
    plain = _run(
        _hand_model(ws / "plain", text.replace(" STRESSPERIODSETTINGS", ""), grid10)
    )
    if _is281(control):
        assert control["normal"] and control["option"] and control["setting"]
        if case in ("all_fourteen", "mxiter_clamped"):
            # the item values again (probe c22), or MXITER 80 clamped to the
            # 50 of record 1b (probe c03): same run as without blocks
            assert control["calls"] == plain["calls"]
            np.testing.assert_array_equal(control["heads"], plain["heads"])
        else:
            assert not np.array_equal(control["heads"], plain["heads"])
        if case == "mxiter_clamped":
            assert control["clamped"]
    elif case == "simple_ims":
        assert control["no_ims"] and plain["no_ims"] and not control["normal"]
    else:
        assert control["normal"] and not control["option"]
        assert not control["setting"]
        assert control["calls"] == plain["calls"]
        np.testing.assert_array_equal(control["heads"], plain["heads"])


@requires_usgt
def test_usgt_exe_sms_periods_api_matches_control(function_tmpdir):
    """A model built by the API runs like the hand-written file."""
    ws = Path(function_tmpdir)
    text = _EXE_CASES["pcgu_newton"][0]
    control = _run(_hand_model(ws / "control", text))
    api = _hand_model(ws / "api", "")
    m = MfUsg(modelname="t", model_ws=str(api))
    ModflowDis(m, nlay=1, nrow=1, ncol=5, nper=3)
    sms = MfUsgSms(
        m,
        hclose=1.0e-3,
        hiclose=1.0e-4,
        mxiter=50,
        iter1=100,
        iprsms=1,
        nonlinmeth=1,
        linmeth=2,
        theta=0.7,
        akappa=0.1,
        gamma=0.2,
        amomentum=0.001,
        numtrack=0,
        clin="bcgs",
        ipc=3,
        iscl=0,
        iord=0,
        rclosepcgu=0.1,
        relaxpcgu=1.0,
        stress_period_settings={
            1: {"hclose": 1.0e-6, "mxiter": 40, "theta": 0.5},
            2: {"hclose": 1.0e-2},
        },
    )
    sms.fn_path = str(api / "t.sms")
    _quiet(sms.write_file)
    _same(control, _run(api))


@requires_usgt
def test_usgt_exe_sms_periods_api_option_before_cutoff(function_tmpdir):
    """options2 ending with TRUNCATEDNEWTONCUTOFF without a value and blocks
    given through the API: the written file runs like the hand-written one
    with the option before the cutoff (designer probe c1_api: with the
    option after it USG-T stops reading the cutoff REAL)."""
    ws = Path(function_tmpdir)
    text = (
        _H.replace("STRESSPERIODSETTINGS", "STRESSPERIODSETTINGS TRUNCATEDNEWTONCUTOFF")
        + _B2
    )
    control = _run(_hand_model(ws / "control", text))
    api = _hand_model(ws / "api", "")
    m = MfUsg(modelname="t", model_ws=str(api))
    ModflowDis(m, nlay=1, nrow=1, ncol=5, nper=3)
    sms = MfUsgSms(
        m,
        hclose=1.0e-3,
        hiclose=1.0e-4,
        mxiter=50,
        iter1=100,
        iprsms=1,
        nonlinmeth=1,
        linmeth=2,
        options2=["TRUNCATEDNEWTONCUTOFF"],
        theta=0.7,
        akappa=0.1,
        gamma=0.2,
        amomentum=0.001,
        numtrack=0,
        clin="bcgs",
        ipc=3,
        iscl=0,
        iord=0,
        rclosepcgu=0.1,
        relaxpcgu=1.0,
        stress_period_settings={1: {"hclose": 1.0e-6}},
    )
    sms.fn_path = str(api / "t.sms")
    _quiet(sms.write_file)
    run = _run(api)
    _same(control, run)
    assert control["normal"] and not control["stops"]
    if _is281(control):
        assert control["option"] and control["setting"]


# sensitivity, pairs of gate 1 probes: (reference SMS text, changed text,
# grid10); each pair differs in one group of words only
_BT = "BEGIN PERIOD 2\n  NUMTRACK 3\n  BTOL 0.5\n  BREDUC 0.2\n  RESLIM 0.0\n"
_GP = (
    " 1.0E-3 1.0E-1 50 200 1 1 2 STRESSPERIODSETTINGS\n 0.7 0.1 0.2 0.001 0\n"
    " bcgs 0 0 0 1.0E-9 1.0\n"
)
_GX = (
    " 1.0E-3 1.0E-9 50 200 1 1 1 STRESSPERIODSETTINGS\n 0.7 0.1 0.2 0.001 0\n"
    " 2 0 0 2 0 0.0 0 1.0E-3\n"
)
_GI = "SIMPLE\n 1.0E-3 1.0E-9 50 200 1 1 5 STRESSPERIODSETTINGS\n"
_SENS = {
    "hclose": (_H, _H + _B2, False),  # b01
    "mxiter": (_H, _H + "BEGIN PERIOD 2\n  MXITER 3\nEND PERIOD\n", False),  # c02
    "amomentum": (
        _H,
        _H + "BEGIN PERIOD 2\n  AMOMENTUM 0.5\nEND PERIOD\n",
        False,
    ),  # c09
    "backtracking": (_H, _H + _BT + "END PERIOD\n", False),  # d00
    "truncated_newton": (
        _H + _BT + "  TRUNCATEDNEWTONCUTOFF 0\nEND PERIOD\n",
        _H + _BT + "  TRUNCATEDNEWTONCUTOFF 0.05\nEND PERIOD\n",
        False,
    ),  # d06, d05
    "pcgu_rclose": (
        _GP,
        _GP + "BEGIN PERIOD 2\n  RCLOSE 1.0E2\nEND PERIOD\n",
        True,
    ),  # gp4, gp5
    "xmd_hiclose": (
        _GX,
        _GX + "BEGIN PERIOD 2\n  HICLOSE 1.0E-2\nEND PERIOD\n",
        True,
    ),  # gx0, gx1
    "ims_preset_iter1": (
        _GI,
        _GI + "BEGIN PERIOD 2\n  ITER1 1\nEND PERIOD\n",
        True,
    ),  # gi8, gi9
}


@requires_usgt
@pytest.mark.parametrize("case", list(_SENS))
def test_usgt_exe_sms_periods_sensitivity(function_tmpdir, case):
    """Changing a group of words changes the iterations or the heads in
    USG-T 2.8.1 (gate 1 probes), and the FloPy rewrite of the changed file
    follows; USG-T 2.7.0 runs both files the same."""
    ref_text, new_text, grid10 = _SENS[case]
    ws = Path(function_tmpdir)
    ref = _run(_hand_model(ws / "ref", ref_text, grid10))
    new = _run(_hand_model(ws / "new", new_text, grid10))
    _hand_model(ws / "rewrite", new_text, grid10)
    _rewrite(ws / "rewrite")
    _same(new, _run(ws / "rewrite"))
    if _is281(ref):
        if case == "mxiter":
            # failure to converge in stress period 2 (probe c02)
            assert ref["normal"] and not new["normal"]
        else:
            assert not np.array_equal(ref["heads"], new["heads"])
    elif case == "ims_preset_iter1":
        assert ref["no_ims"] and new["no_ims"]
    else:
        assert ref["normal"] and new["normal"]
        assert ref["calls"] == new["calls"] and ref["inner"] == new["inner"]
        np.testing.assert_array_equal(ref["heads"], new["heads"])


_GUARD_PROBES = {
    # id: (SMS text, what USG-T 2.8.1 does, FloPy on load: error or warning)
    "period_out_of_range": (
        _H + "BEGIN PERIOD 4\n  HCLOSE 1.0E-6\nEND PERIOD\n",
        "stop",
        ValueError,
    ),
    "unknown_word": (
        _H + "BEGIN PERIOD 2\n  HCLOSEX 1.0E-6\nEND PERIOD\n",
        "stop",
        ValueError,
    ),
    "period_not_integer": (
        _H + "BEGIN PERIOD 2.0\n  HCLOSE 1.0E-6\nEND PERIOD\n",
        "stop",
        ValueError,
    ),
    "text_value": (
        _H + "BEGIN PERIOD 2\n  HCLOSE abc\nEND PERIOD\n",
        "stop",
        ValueError,
    ),
    "missing_value": (
        _H + "BEGIN PERIOD 2\n  AKAPPA\nEND PERIOD\n",
        "zero",
        ValueError,
    ),
    # MXITER 0 ends "normally": mfusg.f does not reset ICNVG before the
    # DO KITER loop (:371), which does not run, so ICNVG keeps the value of
    # the time step before (converged). With the block in stress period 2
    # the logic fixes that value; in stress period 1 it would come from a
    # variable that is not initialized, so the block stays in period 2.
    "mxiter_zero": (
        _H + "BEGIN PERIOD 2\n  MXITER 0\nEND PERIOD\n",
        "no_solve",
        ValueError,
    ),
    "begin_typo": (
        _H + _B2 + "BEGN PERIOD 3\n  HCLOSE 1.0E-2\nEND PERIOD\n",
        "ignored",
        UserWarning,
    ),
    "iter1_zero": (
        _H + "BEGIN PERIOD 2\n  ITER1 0\nEND PERIOD\n",
        "pcgu_keeps",
        UserWarning,
    ),
}


@requires_usgt
@pytest.mark.parametrize("case", list(_GUARD_PROBES))
def test_usgt_exe_sms_periods_guard_probes(function_tmpdir, case):
    """Each guard of FloPy with the hand-written file that triggers it and
    what the engine does with that file (rule R-005), only where the Fortran
    fixes it: stop messages, MXITER <= 0 ends without solving. The INTEGER
    overflow of NINT (probe c23, MXITER 3.0E9) depends on the compiler and
    is not run here."""
    text, effect, flopy_reaction = _GUARD_PROBES[case]
    ws = Path(function_tmpdir)
    out = _run(_hand_model(ws / "probe", text))
    p = ws / "probe" / "t.sms"
    if flopy_reaction is ValueError:
        with pytest.raises(ValueError):
            _quiet(MfUsgSms.load, str(p), _model(ws / "flopy"))
    else:
        with pytest.warns(UserWarning):
            MfUsgSms.load(str(p), _model(ws / "flopy"))
    if not _is281(out):
        assert out["normal"] and not out["option"]
        return
    plain = _run(_hand_model(ws / "plain", _H))
    if effect == "stop":
        assert not out["normal"] and out["stops"]
    elif effect == "zero":
        # read as 0.0 without a message (probe b10); the echo is a G15.6
        # format (glo2sms-u1.f:516), printed fixed or with an exponent
        # depending on the compiler: compare the number, not the text
        assert out["normal"]
        echo = [x.split() for x in out["setting"] if "AKAPPA" in x]
        assert len(echo) == 1 and echo[0][3:5] == ["AKAPPA", "="]
        assert float(echo[0][-1]) == 0.0
        assert not np.array_equal(out["heads"], plain["heads"])
    elif effect == "no_solve":
        assert out["normal"] and len(out["calls"]) == 1
    elif effect == "ignored":
        ref = _run(_hand_model(ws / "ref", _H + _B2))
        _same(ref, out)
    elif effect == "pcgu_keeps":
        # PCGU keeps the ITER1 of record 1b (probe c18)
        assert out["calls"] == plain["calls"] and out["inner"] == plain["inner"]
        np.testing.assert_array_equal(out["heads"], plain["heads"])


@requires_usgt
def test_usgt_exe_sms_periods_oc_order(function_tmpdir):
    """Order of SMS and OC solver words (mfusg.f:158-172 and :499-503).
    Without ATS the OC record of a time step is read after that step is
    solved, so an OC word set at stress period 2 step 1 applies from step 2
    on, over the SMS value (probes o0, o2). With ATS the OC is read at the
    start of the stress period, before the SMS settings: the SMS wins
    (probes o5, o7). No exact iteration count is asserted."""
    ws = Path(function_tmpdir)
    sms = _H + "BEGIN PERIOD 2\n  HCLOSE 1.0E-2\nEND PERIOD\n"
    step_oc = "# OC\nHEAD PRINT FORMAT 0\nHEAD SAVE UNIT 51\nCOMPACT BUDGET AUX\n{x}"
    steps = "period 1 step 1\n  save head\n  print budget\n"
    for k in (2, 3):
        for n in range(1, 6):
            steps += f"period {k} step {n}\n  save head\n  print budget\n"
            if (k, n) == (2, 1):
                steps += "{y}"
    sms_only = _run(
        _hand_model(ws / "sms", sms, oc_text=(step_oc + steps).format(x="", y=""))
    )
    both = _run(
        _hand_model(
            ws / "both",
            sms,
            oc_text=(step_oc + steps).format(x="", y="  HCLOSE 1.0E-6\n"),
        )
    )
    ats_oc = (
        "# OC\nATSA\nHEAD PRINT FORMAT 0\nHEAD SAVE UNIT 51\nCOMPACT BUDGET AUX\n"
        "period 1 step 1\n  save head\n  print budget\nperiod 2 step 1\n{x}"
        "  save head\n  print budget\nperiod 3 step 1\n  save head\n  print budget\n"
    )
    ats_sms = _run(_hand_model(ws / "ats_sms", sms, oc_text=ats_oc.format(x="")))
    ats_both = _run(
        _hand_model(ws / "ats_both", sms, oc_text=ats_oc.format(x="  HCLOSE 1.0E-6\n"))
    )
    for out in (sms_only, both, ats_sms, ats_both):
        assert out["normal"]
    if not _is281(sms_only):
        assert not sms_only["option"]
        return
    # probes o0 and o2: up to stress period 2 step 1 both runs are the same
    # (SMS HCLOSE 1.0E-2); from step 2 on the OC HCLOSE 1.0E-6 applies
    assert sms_only["calls"][:2] == both["calls"][:2]
    np.testing.assert_array_equal(sms_only["heads"][:2], both["heads"][:2])
    assert sum(c[0] for c in both["calls"][2:6]) > sum(
        c[0] for c in sms_only["calls"][2:6]
    )
    assert not np.array_equal(sms_only["heads"][2], both["heads"][2])
    # probes o5 and o7: with ATS the SMS value wins in the stress period
    _same(ats_sms, ats_both)
