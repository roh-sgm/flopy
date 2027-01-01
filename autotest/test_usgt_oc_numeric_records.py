"""MfUsgOc, numeric output control with ATS records that the word form cannot
represent: kept as the lines of the file and written back as they are.

Checked against USG-T 2.8.1:

- glo2basu1.f, first OC record (1065-1216): options ATS or ATSA, NPTIMES,
  NPSTPS, FASTFORWARD(C) and BOOTSTRAPPING; 4 integers, or 6 with BCT in
  the name file.
- PTIMES1RP (1255-1290): TIMOT is allocated with the NPTIMES of the first
  line plus one value 1.0E20, read with a list-directed READ, and must
  increase (USG-T stops otherwise).
- GWF2BAS7OC (3578-3700): 4 flags, or 5 with transport; IOFLG with 4 or 6
  values, one line per layer for INCODE > 0, one line for all layers with
  XSECTION (3692-3699).
- ATS1RP (4197-4273): one record per stress period, read with URDCOM
  (lines with '#' in column 1 are skipped); the record NPTIMES and NPSTPS
  replace those of the first line; DELTAT is capped by TIMOT(KPER).
- The TIMOT loops of ATS1AD, ATS1AJ, GWF2READHEADS and GWF2FASTFORWARD stop
  at TIMOT(NPTIMES+1) = 1.0E20, so a record NPTIMES larger than the one of
  the first line reads no value beyond the array.

Files that the word form represents are still loaded as words. The others
that USG-T runs are kept as records: ``stress_period_data`` is empty and
``ats_records`` holds the lines of each stress period. Files that USG-T
does not run, and lines FloPy does not read, are rejected with the line
number, the stress period and the line.

The OC files are hand-written as USG-T reads them; nothing here is written
by FloPy except the rewritten OC that is compared with the hand-written one.
Model: 3-node DISU line, one layer (two layers for XSECTION). The engine
runs need USGT_EXE.
"""

import copy
import re
from pathlib import Path

import pytest

from autotest.test_usgt_oc_numeric import (
    _TM5,
    ATS,
    FLAGS,
    TIMOT3,
    _per,
    num,
)
from autotest.test_usgt_oc_numeric import _model as _model2
from autotest.test_usgt_oc_numeric_write import (
    _FFC_OPTS,
    _FIXED_FLAGS,
    _OUT,
    _SS10,
    _TM8,
    _TR,
    UNREADABLE,
    _boot,
    _f,
    _ff,
    _first,
    _fixed_oc,
    _head_unit,
    _itrnsp,
    _load,
    _ml,
    _model,
    _pair,
    _records,
    _run,
    _short,
    _source,
    _written,
)
from autotest.usgt_exe import requires_usgt
from flopy.mfusg import MfUsg, MfUsgOc

# id: hand-written numeric OC of a flow model that the word form cannot
#     represent and that USG-T runs to the end of every stress period
_FLOW_RECORDS = {
    "nptimes_mixed": (
        num(
            " NPTIMES 3", TIMOT3, [f"{ATS} 3 2 0 0", f"{ATS} 0 2 0 0", f"{ATS} 3 2 0 0"]
        )
    ),
    "npstps_varies": (num(recs=[f"{ATS} 0 2 0 0", f"{ATS} 0 3 0 0", f"{ATS} 0 2 0 0"])),
    # three TIMOT pending at period 2, which ends at its second time step
    # (7 and 3): ATS1AJ caps no time step there
    "nptimes_pending_two_steps": (
        num(
            " NPTIMES 4",
            "5.0 12.0 14.0 40.0\n",
            [
                "1.0 1.0E-5 40.0 2.0 2.0 0 1000 0 0",
                "7.0 1.0E-5 40.0 2.0 2.0 4 1000 0 0",
                "1.0 1.0E-5 40.0 2.0 2.0 0 1000 0 0",
            ],
        )
    ),
    # NPSTPS on the first line and other NPSTPS in the records
    "npstps_first_line": (
        num(" NPSTPS 4", recs=[f"{ATS} 0 2 0 0", f"{ATS} 0 3 0 0", f"{ATS} 0 2 0 0"])
    ),
    "deltat_cap_not_real": (
        num(
            " NPTIMES 3",
            "0.3 9.3 25.0\n",
            ["5.0 1.0E-5 40.0 1.5 2.0 3 2 0 0"]
            + ["1.0 1.0E-5 40.0 1.5 2.0 3 2 0 0"] * 2,
        )
    ),
    "icbcfl_before_2": (num(flags=[FLAGS, "0 1 1 2\n0 0 1 0\n", FLAGS])),
    "nptimes_window_edge": (
        num(
            " NPTIMES 3",
            "2.0 20.000001 25.0\n",
            [f"{ATS} 3 2 0 0", f"{ATS} 0 2 0 0", f"{ATS} 3 2 0 0"],
        )
    ),
    "nptimes_tmaxat": (
        num(
            " NPTIMES 3",
            "2.0 5.0 21.0\n",
            [f"{ATS} 3 2 0 0", f"{ATS} 0 2 0 0", f"{ATS} 3 2 0 0"],
        )
    ),
    "nptimes_rounding": (
        num(
            " NPTIMES 3",
            "2.0 5.0 24.00001\n",
            [f"{ATS} 3 2 0 0", f"{ATS} 0 2 0 0", f"{ATS} 3 2 0 0"],
        )
    ),
    "nptimes_lag": (
        num(
            " NPTIMES 3",
            "3.0 6.0 25.0\n",
            [f"{ATS} 3 2 0 0", f"{ATS} 0 2 0 0", f"{ATS} 3 2 0 0"],
        )
    ),
    "nptimes_lag_second_step": (
        num(
            " NPTIMES 3",
            "7.0 8.0 25.0\n",
            [
                "6.0 1.0E-5 40.0 1.5 2.0 3 2 0 0",
                "1.0 1.0E-5 40.0 1.5 2.0 0 2 0 0",
                "1.0 1.0E-5 40.0 1.5 2.0 3 2 0 0",
            ],
        )
    ),
    "nptimes_lag_period_end": (
        num(
            " NPTIMES 4",
            "2.0 9.999995 10.000005 25.0\n",
            [f"{ATS} 4 2 0 0", f"{ATS} 0 2 0 0", f"{ATS} 0 2 0 0"],
        )
    ),
    "nptimes_window_steady": (
        num(
            " NPTIMES 3",
            "2.0 15.0 25.0\n",
            [f"{ATS} 3 2 0 0", f"{ATS} 0 2 0 0", f"{ATS} 3 2 0 0"],
        )
    ),
    "nptimes_rounding_first_step": (
        num(
            " NPTIMES 2",
            "10.000008 25.0\n",
            [
                "9.999995 1.0E-5 40.0 1.5 2.0 2 2 0 0",
                "1.0 1.0E-5 40.0 1.5 2.0 0 2 0 0",
                "1.0 1.0E-5 40.0 1.5 2.0 2 2 0 0",
            ],
        )
    ),
    "nptimes_drift_lag_ss": (
        num(
            " NPTIMES 3",
            "11.0 15.0 40.0\n",
            [
                "9.5 1.0 4.0 1.5 2.0 3 1000 0 0",
                "1.0 1.0 4.0 1.5 2.0 3 1000 0 0",
                "1.0 1.0 4.0 1.5 2.0 0 1000 0 0",
            ],
        )
    ),
    "nptimes_drift_lag_ss_control": (
        num(
            " NPTIMES 3",
            "10.4 15.0 40.0\n",
            [
                "9.5 1.0 4.0 1.5 2.0 3 1000 0 0",
                "1.0 1.0 4.0 1.5 2.0 3 1000 0 0",
                "1.0 1.0 4.0 1.5 2.0 0 1000 0 0",
            ],
        )
    ),
    "nptimes_band_lag_ss": (
        num(
            " NPTIMES 3",
            f"{10.0 + _TM5 + 4e-9!r} 15.0 40.0\n",
            [
                "1.0 1.0E-5 4.0 1.5 2.0 3 1000 0 0",
                "1.0 1.0E-5 4.0 1.5 2.0 3 1000 0 0",
                "1.0 1.0E-5 4.0 1.5 2.0 0 1000 0 0",
            ],
        )
    ),
    "nptimes_lag_tminat_drop": (
        num(
            " NPTIMES 3",
            "9.5 10.9 40.0\n",
            [
                "1.0 1.0 4.0 1.5 2.0 3 1000 0 0",
                "0.05 1.0E-5 4.0 1.5 2.0 3 1000 0 0",
                "1.0 1.0E-5 4.0 1.5 2.0 0 1000 0 0",
            ],
        )
    ),
    "nptimes_lag_tminat_drop_control": (
        num(
            " NPTIMES 3",
            "9.5 10.4 40.0\n",
            [
                "1.0 1.0 4.0 1.5 2.0 3 1000 0 0",
                "0.05 1.0E-5 4.0 1.5 2.0 3 1000 0 0",
                "1.0 1.0E-5 4.0 1.5 2.0 0 1000 0 0",
            ],
        )
    ),
    "nptimes_lag_1313": (
        num(
            " NPTIMES 11",
            "0.088337771 8.142265227 13.298800012 13.300500012 13.301250012 "
            "13.650000006 13.700500018 13.701001018 66.201020018 66.289164295 "
            "66.500020018\n",
            [
                "0.08833776414394379 0.001 40.0 3.0 2.0 11 1000 0 0",
                "0.30000001192092896 1.0 4.0 3.0 2.0 11 1000 0 0",
                "0.3880000114440918 0.001 2.0 3.0 2.0 11 2 0 0",
                "0.0016999999061226845 0.001 4.0 1.5 2.0 11 1000 0 0",
                "0.30000001192092896 1e-05 40.0 1.2 2.0 0 1000 0 0",
            ],
        )
    ),
    "nptimes_lag_cleared": (
        num(
            " NPTIMES 3",
            "3.0 6.0 35.0\n",
            [f"{ATS} 3 2 0 0", f"{ATS} 3 2 0 0", f"{ATS} 0 2 0 0"],
        )
    ),
    "nptimes_drift_two_periods": (
        num(
            " NPTIMES 2",
            "19.5 40.0\n",
            ["1.0 1.0 4.0 1.5 2.0 2 2 0 0"] * 2 + ["1.0 1.0 4.0 1.5 2.0 0 2 0 0"],
        )
    ),
    "nptimes_first_steps_series": (
        num(
            " NPTIMES 3",
            "2.0 8.2 40.0\n",
            ["1.0 1.0 4.0 1.5 2.0 3 2 0 0"] * 2 + ["1.0 1.0 4.0 1.5 2.0 0 2 0 0"],
        )
    ),
    "nptimes_rounding_window": (
        num(
            " NPTIMES 3",
            f"2.0 {20.0 + _TM5 + 5e-9!r} 25.0\n",
            [f"{ATS} 3 2 0 0", f"{ATS} 0 2 0 0", f"{ATS} 3 2 0 0"],
        )
    ),
    # two TIMOT passed while NPTIMES is off: the first two time steps of
    # period 3 output them
    "nptimes_two_passed": (
        num(
            " NPTIMES 4",
            "2.0 12.0 14.0 25.0\n",
            [f"{ATS} 4 2 0 0", f"{ATS} 0 2 0 0", f"{ATS} 4 2 0 0"],
        )
    ),
    "nptimes_two_passed_tight": (
        num(
            " NPTIMES 4",
            "2.0 19.0 19.5 25.0\n",
            [f"{ATS} 4 2 0 0", f"{ATS} 0 2 0 0", f"{ATS} 4 2 0 0"],
        )
    ),
    # NPSTPS 0 in a steady-state record, other NPSTPS in the transient ones
    # ... rejected: see LOCATED
}
_FLOW_PERIODS = {
    "nptimes_lag": _SS10 + _TR * 2,
    "nptimes_window_steady": _TR + _SS10 + _TR,
    "nptimes_rounding_first_step": _TR + _SS10 + _TR,
    "nptimes_drift_lag_ss": _TR + _SS10 + _TR,
    "nptimes_drift_lag_ss_control": _TR + _SS10 + _TR,
    "nptimes_band_lag_ss": _TR + _SS10 + _TR,
    "nptimes_lag_tminat_drop": _per((10.0, 0), (0.5, 0), (10.0, 0)),
    "nptimes_lag_tminat_drop_control": _per((10.0, 0), (0.5, 0), (10.0, 0)),
    "nptimes_lag_1313": _per((0.4, 0), (12.5, 0), (0.4, 1), (0.4, 0), (12.5, 0)),
    "nptimes_lag_cleared": _SS10 + _TR * 2,
    "nptimes_rounding_window": _TR + _SS10 + _TR,
}


def _case(kind, text, periods=_TR * 3, fixed=False, extra=None):
    return {
        "kind": kind,
        "text": text,
        "periods": periods,
        "fixed": fixed,
        "extra": extra,
    }


RECORDS = {
    k: _case("flow", t, _FLOW_PERIODS.get(k, _TR * 3)) for k, t in _FLOW_RECORDS.items()
}
RECORDS.update(
    {
        # fixed format: DOUBLE values that are not REAL values
        "fixed_deltat_not_real": _case(
            "flow",
            _fixed_oc(_f("0.1", _TM8, "4.0", "1.5", "2.0", 0, 1, 0, 0), _FIXED_FLAGS),
            fixed=True,
        ),
        "fixed_tadjat_not_real": _case(
            "flow",
            _fixed_oc(_f("1.0", _TM8, "4.0", "1.2", "2.0", 0, 1, 0, 0), _FIXED_FLAGS),
            fixed=True,
        ),
        "fixed_tminat_not_real": _case(
            "flow",
            _fixed_oc(
                _f("1.0", "1.0E-5", "4.0", "1.5", "2.0", 0, 1, 0, 0), _FIXED_FLAGS
            ),
            fixed=True,
        ),
        "fixed_tcutat_not_real": _case(
            "flow",
            _fixed_oc(_f("1.0", _TM8, "4.0", "1.5", "2.2", 0, 1, 0, 0), _FIXED_FLAGS),
            fixed=True,
        ),
        # FASTFORWARD(C) with a record NPTIMES larger than the one of the
        # first line, and with NPTIMES on and off
        "fastforward_nptimes_larger": _case("flow", _ff(20), extra="ff"),
        "fastforward_nptimes_mixed": _case(
            "flow", _ff(None, recs=[9, 0, 9]), extra="ff"
        ),
        "fastforwardc_nptimes_larger": _case(
            "transport", _ff(20, _FFC_OPTS, "transport"), extra="ffc"
        ),
        "fastforwardc_nptimes_mixed": _case(
            "transport",
            _ff(None, _FFC_OPTS, "transport", recs=[9, 0, 9]),
            extra="ffc",
        ),
        # heads read from the head unit 51; a record NPTIMES larger than
        # the one of the first line
        "itrnsp2_nptimes_larger": _case(
            "itrnsp2", _head_unit("itrnsp2", 9), extra="heads"
        ),
        # TIMOT closer than the first time steps: with ITRNSP 2 USG-T moves
        # past the TIMOT before TOTIM when it reads the heads
        "itrnsp2_dense_timot": _case("itrnsp2", _itrnsp("itrnsp2", 9), extra="heads"),
        "itrnsp2_no_head_save": _case(
            "itrnsp2", _head_unit("itrnsp2", 5, save=False), extra="heads"
        ),
        "itrnsp4_no_head_save": _case(
            "itrnsp4", _head_unit("itrnsp4", 1, save=False), extra="heads"
        ),
        "transport_npstps_varies": _case(
            "transport",
            "# OC numeric with ATS (hand)\n"
            + _first("transport")
            + f" {ATS} 0 1 0 0\n 0 1 1 1 1\n 0 0 1 0 0 1\n"
            + f" {ATS} 0 3 0 0\n 0 1 1 1 1\n 0 0 1 0 0 1\n" * 2,
        ),
        "cln_icbcfl_before_2": _case(
            "cln",
            "# OC numeric with ATS (hand)\n"
            + _first("cln")
            + f" {ATS} 0 1 0 0\n 0 1 1 1\n 0 0 1 0\n"
            + f" {ATS} 0 1 0 0\n 0 1 1 2\n 0 0 1 0\n" * 2,
        ),
    }
)
# id: files where USG-T can end the run early on a negative time step
#     (TIMOT, time steps and convergence decide it; FloPy does not check
#     it): they load as records and are written back as they are
_STEPS_UNCHECKED = {
    # three TIMOT passed while NPTIMES is off, output one per time step in
    # period 3
    "nptimes_three_passed": _case(
        "flow",
        num(
            " NPTIMES 5",
            "2.0 12.0 14.0 16.0 25.0\n",
            [f"{ATS} 5 2 0 0", f"{ATS} 0 2 0 0", f"{ATS} 5 2 0 0"],
        ),
    ),
    # a period of one time step outputs one TIMOT
    "one_step_period": _case(
        "flow",
        num(
            " NPTIMES 4",
            "5.0 15.0 22.0 22.5\n",
            [
                "1.0 1.0E-5 40.0 2.0 2.0 0 1000 0 0",
                "10.0 1.0E-5 40.0 2.0 2.0 4 1000 0 0",
                "1.0 1.0E-5 40.0 2.0 2.0 4 1000 0 0",
            ],
        ),
    ),
    # two TIMOT within the second time step
    "two_in_second_step": _case(
        "flow",
        num(
            " NPTIMES 3",
            "1.5 2.5 25.0\n",
            [
                "1.0 1.0E-5 40.0 2.0 2.0 3 2 0 0",
                "1.0 1.0E-5 40.0 2.0 2.0 3 3 0 0",
                "1.0 1.0E-5 40.0 2.0 2.0 3 2 0 0",
            ],
        ),
    ),
    # FASTFORWARD to a period whose record has NPTIMES off
    "fastforward_period_off": _case(
        "flow",
        _ff(None, opts=" NPTIMES 9 FASTFORWARD 2 3 60", recs=[9, 0, 9]),
        extra="ff",
    ),
    # FASTFORWARDC alone, TIMOT before the fast-forward period
    "fastforwardc_alone": _case(
        "transport",
        "# OC (hand)\n"
        + _first("transport", " NPTIMES 3 FASTFORWARDC 3 1 61")
        + "5.0 15.0 25.0\n"
        + (f" {ATS} 3 2 0 0\n 0 1 1 1 1\n 0 0 1 0 0 1\n")
        + (f" {ATS} 3 3 0 0\n 0 1 1 1 1\n 0 0 1 0 0 1\n")
        + (f" {ATS} 3 2 0 0\n 0 1 1 1 1\n 0 0 1 0 0 1\n"),
        extra="ffc",
    ),
    # ITRNSP 4 reads the heads in the first time step only, dense TIMOT
    "itrnsp4_dense_timot": _case("itrnsp4", _itrnsp("itrnsp4", 9), extra="heads"),
}
RECORDS.update(_STEPS_UNCHECKED)
_ITRNSP = {"flow": 0, "cln": 0, "transport": 1, "itrnsp2": 2, "itrnsp4": 4}


def _insert(text, lineno, *lines):
    """text with lines inserted before line lineno (1-based)."""
    old = text.splitlines(keepends=True)
    return "".join(old[: lineno - 1] + [f"{x}\n" for x in lines] + old[lineno - 1 :])


# comment lines ('#' in column 1) before an ATS record: USG-T skips them
RECORDS.update(
    {
        "comment_before_record": _case(
            "flow", _insert(_FLOW_RECORDS["npstps_varies"], 6, "# comment")
        ),
        "comments_before_record": _case(
            "flow",
            _insert(_FLOW_RECORDS["npstps_varies"], 6, "# comment 1", "#comment 2"),
        ),
        "comment_after_timot": _case(
            "flow", _insert(_FLOW_RECORDS["nptimes_mixed"], 4, "# comment")
        ),
        "comment_fixed": _case(
            "flow",
            _insert(RECORDS["fixed_deltat_not_real"]["text"], 6, "# comment"),
            fixed=True,
        ),
        # a comment after the 9 values of a record: USG-T reads the 9 values
        # and not the rest of the line
        "record_nine_then_comment": _case(
            "flow",
            _FLOW_RECORDS["npstps_varies"].replace(
                f" {ATS} 0 3 0 0\n", f" {ATS} 0 3 0 0 # comment\n", 1
            ),
        ),
    }
)


def test_oc_numeric_records_line_ends(function_tmpdir):
    """Lines read with CRLF line ends and trailing blanks: the records keep
    the trailing blanks, without the line end, and are written back so."""
    text = _FLOW_RECORDS["npstps_varies"].replace("0 1 1 1\n", "0 1 1 1  \n", 1)
    crlf = text.replace("\n", "\r\n")
    a = _load(function_tmpdir / "a", text)
    b = _load(function_tmpdir / "b", crlf)
    lines = [x for p in a.ats_records["periods"] for x in p]
    assert "0 1 1 1  " in lines
    assert b.ats_records == a.ats_records
    assert _written(b, function_tmpdir / "b.oc") == _written(
        a, function_tmpdir / "a.oc"
    )


def _first_line(line, fixed, nints):
    """(integers, options) of a first numeric line: the options as
    (keyword, values) pairs in order, ATS as ATSA, NPTIMES 0 and NPSTPS 0
    left out."""
    if fixed:
        ints = [int(line[10 * k : 10 * k + 10]) for k in range(nints)]
        words = line[10 * nints :].split()
    else:
        words = line.split()
        ints = [int(w) for w in words[:nints]]
        words = words[nints:]
    opts, key = [], None
    for w in (w.upper() for w in words):
        if re.fullmatch(r"[+-]?\d+", w) and key is not None:
            opts[-1][1].append(int(w))
        else:
            key = "ATSA" if w == "ATS" else w
            opts.append((key, []))
    opts = [
        (k, v) for k, v in opts if (k, v) not in (("NPTIMES", [0]), ("NPSTPS", [0]))
    ]
    return ints, opts


def _parts(text, fixed, nints):
    """(first-line integers, options, TIMOT, lines after TIMOT) of an OC
    file (its leading comment lines left out)."""
    lines = text.splitlines()
    i = 0
    while lines[i].startswith("#"):
        i += 1
    ints, opts = _first_line(lines[i], fixed, nints)
    nptimes = dict(opts).get("NPTIMES", [0])[0]
    timot, j = [], i + 1
    while len(timot) < nptimes:
        timot += [float(w) for w in re.split(r"[\s,]+", lines[j].strip()) if w]
        j += 1
    return ints, opts, timot, lines[j:]


def _nints(case):
    return 4 if case["kind"] in ("flow", "cln") else 6


def _hand(ws, case):
    """Load the hand-written case."""
    return _load(ws, case["text"], case["kind"], case["periods"], case["fixed"])


def _nper(case):
    return len(case["periods"].splitlines())


# ---------------------------------------------------------------- load


@pytest.mark.parametrize("case", list(RECORDS))
def test_oc_numeric_records_load(function_tmpdir, case):
    """A file the word form cannot represent loads as records: no
    stress_period_data, the lines of each stress period as in the file, and
    the first line in the attributes."""
    c = RECORDS[case]
    oc = _hand(function_tmpdir, c)
    rec = oc.ats_records
    assert oc.stress_period_data == {}
    assert rec["format"] == ("fixed" if c["fixed"] else "free")
    assert rec["itrnsp"] == _ITRNSP[c["kind"]]
    assert rec["nlay"] == 1
    periods = rec["periods"]
    assert len(periods) == _nper(c)
    assert all(isinstance(p, tuple) and p for p in periods)
    _, opts, timot, body = _parts(c["text"], c["fixed"], _nints(c))
    assert body
    assert [line for p in periods for line in p] == body
    # each period: comment lines, its ATS record, the flags and IOFLG
    for p in periods:
        rest = [x for x in p if not x.startswith("#")]
        assert len(rest) >= 3
        if not c["fixed"]:
            assert len(rest[0].replace(",", " ").split()) >= 5
    opts = dict(opts)
    assert oc.atsa == 1
    assert oc.nptimes == opts.get("NPTIMES", [0])[0]
    assert oc.npsteps == opts.get("NPSTPS", [0])[0]
    assert (oc.timot or []) == timot


@pytest.mark.parametrize(
    "text",
    [
        num(),
        num(" NPTIMES 3", TIMOT3, [f"{ATS} 3 2 0 0"] * 3),
        num(recs=[f"{ATS} 0 0 0 0"] * 3),
    ],
    ids=["control", "control_nptimes3", "all_npstps0"],
)
def test_oc_numeric_records_words_unchanged(function_tmpdir, text):
    """A file the word form represents still loads as words."""
    oc = _load(function_tmpdir, text)
    assert oc.ats_records is None
    assert oc.stress_period_data


def test_oc_numeric_records_words_comment(function_tmpdir):
    """A comment line before an ATS record of a file the word form represents
    is skipped: the same words as without it."""
    a = _load(function_tmpdir / "a", num())
    b = _load(function_tmpdir / "b", _insert(num(), 6, "# comment"))
    assert b.ats_records is None
    assert a.stress_period_data
    assert b.stress_period_data == a.stress_period_data


# ---------------------------------------------------------------- write


@pytest.mark.parametrize("case", list(RECORDS))
def test_oc_numeric_records_write(function_tmpdir, case):
    """FloPy writes the first line from the attributes, TIMOT, and the lines
    of each stress period as they were read; loading what it writes gives
    the same records, and writing again the same bytes."""
    c = RECORDS[case]
    oc = _hand(function_tmpdir / "hand", c)
    out = _model(
        function_tmpdir / "out", c["text"], c["kind"], c["periods"], c["fixed"]
    )
    written = _written(oc, out / "t.oc")
    assert written and not written[0].startswith("#")
    hand = _parts(c["text"], c["fixed"], _nints(c))
    assert _parts("\n".join(written), c["fixed"], _nints(c)) == hand
    again = _load(out, (out / "t.oc").read_text(), c["kind"], c["periods"], c["fixed"])
    assert again.ats_records == oc.ats_records
    assert _written(again, function_tmpdir / "again.oc") == written


_INCODE1 = num(
    recs=[f"{ATS} 0 2 0 0", f"{ATS} 0 3 0 0", f"{ATS} 0 2 0 0"],
    flags=["1 1 1 1\n0 0 1 0\n"] * 3,
)


def _nptimes_off(oc):
    """NPTIMES off and no TIMOT, with records that give NPTIMES > 0."""
    oc.nptimes = 0
    oc.timot = None


def _set(attr, value):
    def change(oc):
        setattr(oc, attr, value)

    return change


def _rec(key, value):
    def change(oc):
        oc.ats_records[key] = value

    return change


def _periods(change):
    def apply(oc):
        oc.ats_records["periods"] = change(oc.ats_records["periods"])

    return apply


def _npstps0(periods):
    return [periods[0], tuple(x.replace(" 0 3 0 0", " 0 0 0 0") for x in periods[1])]


def _drop(key):
    def change(oc):
        del oc.ats_records[key]

    return change


def _atsa_off(attr):
    """atsa 0 with nptimes or npsteps positive."""

    def change(oc):
        assert getattr(oc, attr) > 0
        oc.atsa = 0

    return change


def _ff_smaller(oc):
    """The record NPTIMES of stress period 2 below the 9 of the first line
    (FASTFORWARD)."""
    periods = list(oc.ats_records["periods"])
    assert oc.fastforward and oc.nptimes == 9 and " 20 1000 " in periods[1][0]
    periods[1] = (periods[1][0].replace(" 20 1000 ", " 1 1000 "),) + periods[1][1:]
    oc.ats_records["periods"] = periods


# id: (case text, change, match); each change makes write_file raise
_WRITE_REJECTED = {
    "periods_count": (
        _FLOW_RECORDS["npstps_varies"],
        lambda oc: oc.ats_records.update(periods=oc.ats_records["periods"][:2]),
        "NPER",
    ),
    "format": (_FLOW_RECORDS["npstps_varies"], _rec("format", "fixed"), "format"),
    "itrnsp": (_FLOW_RECORDS["npstps_varies"], _rec("itrnsp", 1), "ITRNSP"),
    "nlay_incode1": (_INCODE1, _rec("nlay", 2), "NLAY"),
    "stress_period_data": (
        _FLOW_RECORDS["npstps_varies"],
        _set("stress_period_data", {(0, 0): ["save head"]}),
        "stress_period_data",
    ),
    "chedfm": (_FLOW_RECORDS["npstps_varies"], _set("chedfm", "(10G11.4)"), "HEAD"),
    "cddnfm": (
        _FLOW_RECORDS["npstps_varies"],
        _set("cddnfm", "(10G11.4)"),
        "DRAWDOWN",
    ),
    "cboufm": (_FLOW_RECORDS["npstps_varies"], _set("cboufm", "(20I4)"), "IBOUND"),
    "cspcfm": (_FLOW_RECORDS["npstps_varies"], _set("cspcfm", "(10G11.4)"), "CONC"),
    "save_ibound": (_FLOW_RECORDS["npstps_varies"], _set("saveibnd", True), "IBOUND"),
    "timot_order": (
        _FLOW_RECORDS["nptimes_mixed"],
        _set("timot", [13.0, 2.0, 25.0]),
        "TIMOT",
    ),
    "nptimes_off": (_FLOW_RECORDS["nptimes_mixed"], _nptimes_off, "NPTIMES"),
    "atsa_off": (_FLOW_RECORDS["npstps_varies"], _set("atsa", 0), "atsa"),
    "atsa_off_nptimes": (
        _FLOW_RECORDS["nptimes_mixed"],
        _atsa_off("nptimes"),
        "atsa = 0",
    ),
    "atsa_off_npsteps": (
        _FLOW_RECORDS["npstps_first_line"],
        _atsa_off("npsteps"),
        "atsa = 0",
    ),
    **{
        f"no_{key}": (
            _FLOW_RECORDS["npstps_varies"],
            _drop(key),
            rf"ats_records has no '{key}'",
        )
        for key in ("format", "itrnsp", "nlay", "periods")
    },
    "not_dict": (
        _FLOW_RECORDS["npstps_varies"],
        _set("ats_records", [("line",)]),
        "ats_records must be a dict, got list",
    ),
    "fastforward_nptimes_smaller": (
        RECORDS["fastforward_nptimes_larger"]["text"],
        _ff_smaller,
        r"(?s)stress period 2.*FASTFORWARD.*record NPTIMES smaller than the one "
        r"of the first line \(9\)",
    ),
    "blank_record": (
        _FLOW_RECORDS["npstps_varies"],
        _periods(lambda p: [("",) + p[0][1:]] + p[1:]),
        r"(?s)stress period 1.*empty.*FloPy does not write it \(a FloPy limit\)",
    ),
    # the lines are read back as load reads them
    "periods_empty": (
        _FLOW_RECORDS["npstps_varies"],
        _periods(lambda p: [(), (), ()]),
        "end of file before the ATS record of stress period 1",
    ),
    "period_lines": (
        _FLOW_RECORDS["npstps_varies"],
        _periods(lambda p: [p[0] + ("# comment",)] + p[1:]),
        "lines of stress period 1 are not the lines USG-T reads",
    ),
    "npstps0": (
        _FLOW_RECORDS["npstps_varies"],
        _periods(lambda p: _npstps0(p) + p[2:]),
        r"(?s)stress period 2.*NPSTPS 0",
    ),
}


@pytest.mark.parametrize("case", list(_WRITE_REJECTED))
def test_oc_numeric_records_write_rejected(function_tmpdir, case):
    """A change the records cannot follow raises ValueError on write, and
    nothing is written."""
    text, change, match = _WRITE_REJECTED[case]
    oc = _load(function_tmpdir, text)
    assert oc.ats_records is not None
    change(oc)
    path = function_tmpdir / "out.oc"
    with pytest.raises(ValueError, match=match):
        _written(oc, path)
    assert not path.exists()


def test_oc_numeric_records_write_timot_changed(function_tmpdir):
    """TIMOT changed on the attribute is written with the records as they
    are (FloPy does not check how USG-T steps through it): loading what
    FloPy writes gives the same records and TIMOT, and writing again the
    same bytes."""
    oc = _load(function_tmpdir, _FLOW_RECORDS["nptimes_two_passed"])
    assert oc.ats_records is not None
    oc.timot = [12.0, 14.0, 16.0, 25.0]
    written = _written(oc, function_tmpdir / "out.oc")
    assert written[1] == "12.0 14.0 16.0 25.0"
    again = _load(function_tmpdir / "again", "\n".join(written) + "\n")
    assert again.ats_records == oc.ats_records
    assert again.timot == [12.0, 14.0, 16.0, 25.0]
    assert _written(again, function_tmpdir / "again.oc") == written


# ---------------------------------------------------------------- __init__


def test_oc_numeric_records_init(function_tmpdir):
    """MfUsgOc built with ats_records has no stress_period_data, keeps the
    head unit, and writes what the loaded package writes."""
    c = RECORDS["npstps_varies"]
    oc = _hand(function_tmpdir / "hand", c)
    rec = copy.deepcopy(oc.ats_records)
    ml = _ml(_model(function_tmpdir / "new", c["text"]), "flow")
    new = MfUsgOc(ml, unitnumber=[14, 51, 0, 0, 0, 0], ats_records=rec, atsa=1)
    assert new.stress_period_data == {}
    assert new.iuhead == 51
    assert _written(new, function_tmpdir / "new.oc") == _written(
        oc, function_tmpdir / "old.oc"
    )


def test_oc_numeric_records_init_spd_none(function_tmpdir):
    """With ats_records, stress_period_data=None gives no stress_period_data
    (not a SAVE HEAD per period)."""
    c = RECORDS["npstps_varies"]
    rec = _hand(function_tmpdir / "hand", c).ats_records
    ml = _ml(_model(function_tmpdir / "new", c["text"]), "flow")
    new = MfUsgOc(ml, stress_period_data=None, ats_records=rec, atsa=1)
    assert new.stress_period_data == {}


def test_oc_numeric_records_init_spd_rejected(function_tmpdir):
    """stress_period_data other than None or the default, with ats_records,
    raises ValueError; the default given by hand is taken as none."""
    c = RECORDS["npstps_varies"]
    rec = _hand(function_tmpdir / "hand", c).ats_records
    ml = _ml(_model(function_tmpdir / "new", c["text"]), "flow")
    for spd in ({(0, 0): ["save head", "print budget"]}, {}):
        with pytest.raises(ValueError, match="ats_records"):
            MfUsgOc(ml, stress_period_data=spd, ats_records=rec)
    oc = MfUsgOc(ml, stress_period_data={(0, 0): ["save head"]}, ats_records=rec)
    assert oc.stress_period_data == {}
    assert oc.atsa == 1


# ---------------------------------------------------------------- packages


_ONE_PERIOD = {
    "format": "free",
    "itrnsp": 0,
    "nlay": 1,
    "periods": [(f" {ATS} 0 3 0 0", " 0 1 1 1", " 0 0 1 0")],
}


def test_oc_numeric_records_evt(function_tmpdir):
    """EVT with ETS warns when the OC has no ATS; an OC of records has ATS
    (ats_records sets atsa), so it does not warn."""
    import warnings

    from autotest.test_usgt_ets_evt_series import _flopy_evt, _seg_model

    got = {}
    for name in ("words", "records"):
        ml = _seg_model(function_tmpdir / name, structured=False, nper=1)
        if name == "words":
            MfUsgOc(ml, stress_period_data={(0, 0): ["save head"]})
        else:
            MfUsgOc(ml, ats_records=copy.deepcopy(_ONE_PERIOD))
        evt = _flopy_evt(ml)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            evt.check(verbose=False)
        got[name] = [str(x.message) for x in w if "adaptive" in str(x.message)]
    assert got["words"]
    assert got["records"] == []


@pytest.mark.parametrize("binflag", [True, False], ids=["binary", "text"])
def test_oc_numeric_records_dpt(function_tmpdir, binflag):
    """DPT takes the IDPTCON file as binary without CONC SAVE FORMAT: an OC
    of records has none, so a binary IDPTCON output is kept and a text one
    is rejected, as with the word form without cspcfm."""
    from autotest.test_usgt_dpt_units import DPT
    from autotest.test_usgt_dpt_units import _model as _dpt_model
    from flopy.mfusg import MfUsgDpt

    rec = dict(copy.deepcopy(_ONE_PERIOD), itrnsp=1)
    rec["periods"] = [(f" {ATS} 0 3 0 0", " 0 1 1 1 1", " 0 0 1 0 0 1")]
    out = {}
    for name in ("words", "records"):
        ml = _dpt_model(function_tmpdir / name)
        if name == "records":
            MfUsgOc(ml, ats_records=rec)
        assert ml.get_package("OC").cspcfm is None
        ml.add_output_file(33, fname="mine.out", binflag=binflag, package="DPT")
        try:
            MfUsgDpt(ml, unitnumber=158, idptcon=33, **DPT).write_file()
            out[name] = "kept"
        except ValueError as e:
            out[name] = "text" if "text" in str(e) else str(e)
    assert out["records"] == out["words"] == ("kept" if binflag else "text")


def test_oc_numeric_records_fhb(function_tmpdir):
    """FHB with STAIRCASE sees the same ATS with an OC of records (atsa set
    by ats_records) and with an OC of words: the same error, or the same
    file."""
    from autotest.test_usgt_fhb_staircase import _ats_model

    rec = {
        "format": "free",
        "itrnsp": 0,
        "nlay": 1,
        "periods": [(f" {ATS} 0 3 0 0", " 0 1 1 1", " 0 0 1 0")],
    }
    out = {}
    for name in ("words", "records"):
        for nflw in (0, 1):
            m, pkg = _ats_model(function_tmpdir / f"{name}{nflw}", nflw=nflw)
            if name == "records":
                MfUsgOc(m, ats_records=copy.deepcopy(rec))
            try:
                pkg.write_file()
                lines = Path(pkg.fn_path).read_text().splitlines()[1:]
                out[name, nflw] = ("file", lines)
            except NotImplementedError as e:
                out[name, nflw] = ("error", str(e))
    assert out["words", 0][0] == "error"
    assert out["words", 1][0] == "file" and out["words", 1][1]
    for nflw in (0, 1):
        assert out["records", nflw] == out["words", nflw]


def test_oc_numeric_records_cleared(function_tmpdir):
    """After ats_records = None the package is the word form: it writes what
    a word-form MfUsgOc with the same attributes and stress_period_data
    writes."""
    c = RECORDS["npstps_varies"]
    oc = _hand(function_tmpdir / "hand", c)
    oc.ats_records = None
    spd = {(k, 0): ["save head", "print budget"] for k in range(3)}
    oc.stress_period_data = spd
    ml = _ml(_model(function_tmpdir / "words", c["text"]), "flow")
    words = MfUsgOc(
        ml,
        stress_period_data=spd,
        atsa=1,
        compact=oc.compact,
        compact_aux=oc.compact_aux,
    )
    got = _written(oc, function_tmpdir / "cleared.oc")
    assert any(line.strip().upper().startswith("PERIOD") for line in got)
    assert got == _written(words, function_tmpdir / "words.oc")
    # without stress_period_data: the same header, no PERIOD
    oc.stress_period_data = {}
    empty = _written(oc, function_tmpdir / "empty.oc")
    assert empty
    assert not any(line.strip().upper().startswith("PERIOD") for line in empty)
    assert got[: len(empty)] == empty
    assert got[len(empty)].strip().upper().startswith("PERIOD")


# ---------------------------------------------------------------- name file


def _nam_entries(path):
    """(file type, unit, file name) of each entry of a name file."""
    out = set()
    for line in Path(path).read_text().splitlines():
        words = line.split()
        if words and not words[0].startswith("#"):
            out.add((words[0].upper(), int(words[1]), words[2]))
    return out


@pytest.mark.parametrize(
    "case",
    [
        "control",
        "transport_control",
        "npstps_varies",
        "transport_npstps_varies",
        "itrnsp2_no_head_save",
    ],
)
def test_oc_numeric_records_name_file(function_tmpdir, case):
    """The name file FloPy writes for the whole model loaded from the hand
    files has the entries and units of the hand-written one (the controls
    load as words)."""
    controls = {
        "control": _case("flow", num()),
        "transport_control": _case(
            "transport",
            "# OC numeric with ATS (hand)\n"
            + _first("transport")
            + f" {ATS} 0 1 0 0\n 0 1 1 1 1\n 0 0 1 0 0 1\n" * 3,
        ),
    }
    c = controls[case] if case in controls else RECORDS[case]
    hand = _model(function_tmpdir / "hand", c["text"], c["kind"], c["periods"])
    ml = MfUsg.load("t.nam", model_ws=str(hand), check=False)
    assert ml.get_package("OC") is not None
    out = function_tmpdir / "out"
    ml.change_model_ws(str(out))
    ml.write_name_file()
    expected = _nam_entries(hand / "t.nam")
    assert ("DATA(BINARY)", 51, "t.hds") in expected
    assert _nam_entries(out / "t.nam") == expected


# ---------------------------------------------------------------- rejected

# id: (exception, match): a file with a FloPy limit and a file USG-T does
#     not run: the second is rejected wherever the two are
_ORDER = {
    # fixed DELTAT not REAL in every period, INCODE < 0 in period 1
    "fixed_deltat_incode_sp1": (
        "flow",
        _fixed_oc(_f("0.1", _TM8, "4.0", "1.5", "2.0", 0, 1, 0, 0), _f(-1, 1, 1, 1)),
        True,
        NotImplementedError,
        r"(?s)line 4 \(stress period 1\b.*INCODE < 0",
    ),
    # ICBCFL 2 after 1 in period 2, TIMOT beyond NPTIMES+1 in period 3
    "icbcfl_p2_beyond_p3": (
        "flow",
        num(
            " NPTIMES 1",
            "2.0\n",
            [f"{ATS} 1 2 0 0", f"{ATS} 0 2 0 0", f"{ATS} 1 2 0 0"],
            ["0 1 1 1\n0 0 1 0\n", "0 1 1 2\n0 0 1 0\n", FLAGS],
        ),
        False,
        NotImplementedError,
        r"(?s)line 10 \(stress period 3\b.*beyond NPTIMES",
    ),
    "npstps_p2_beyond_p3": (
        "flow",
        num(
            " NPTIMES 1",
            "2.0\n",
            [f"{ATS} 1 2 0 0", f"{ATS} 0 3 0 0", f"{ATS} 1 2 0 0"],
        ),
        False,
        NotImplementedError,
        r"(?s)line 10 \(stress period 3\b.*beyond NPTIMES",
    ),
    "incode_sp1_icbcfl_p2": (
        "flow",
        num(flags=["-1 1 1 1\n", "0 1 1 2\n0 0 1 0\n", FLAGS]),
        False,
        NotImplementedError,
        r"(?s)line 4 \(stress period 1\b.*INCODE < 0",
    ),
    # FASTFORWARD with a larger record NPTIMES, TIMOT that does not increase
    "fastforward_larger_timot_order": (
        "flow",
        _ff(20).replace(" 1.5 2.0 2.5", " 2.0 1.5 2.5"),
        False,
        ValueError,
        r"(?s)line 3\b.*TIMOT",
    ),
    # NPSTPS that varies, then '#' after 4 of the 5 flags in period 3
    "transport_npstps_comment_p3": (
        "transport",
        "# OC numeric with ATS (hand)\n"
        + _first("transport")
        + f" {ATS} 0 1 0 0\n 0 1 1 1 1\n 0 0 1 0 0 1\n"
        + f" {ATS} 0 3 0 0\n 0 1 1 1 1\n 0 0 1 0 0 1\n"
        + f" {ATS} 0 3 0 0\n 0 1 1 1 # comment\n 0 0 1 0 0 1\n",
        False,
        NotImplementedError,
        r"(?s)line 10 \(stress period 3\b.*then '#'",
    ),
    # CLN: ICBCFL 2 after 1 in period 2, TIMOT beyond NPTIMES+1 in period 3
    "cln_icbcfl_p2_beyond_p3": (
        "cln",
        "# OC numeric with ATS (hand)\n"
        + _first("cln", " NPTIMES 1")
        + "2.0\n"
        + f" {ATS} 1 1 0 0\n 0 1 1 1\n 0 0 1 0\n"
        + f" {ATS} 0 1 0 0\n 0 1 1 2\n 0 0 1 0\n"
        + f" {ATS} 1 1 0 0\n 0 1 1 1\n 0 0 1 0\n",
        False,
        NotImplementedError,
        r"(?s)line 10 \(stress period 3\b.*beyond NPTIMES",
    ),
    # fixed DELTAT not REAL in period 1, a field FloPy does not read in 2
    # (the field gfortran reads as 1.0: a FloPy limit, rejected)
    "fixed_deltat_field_p2": (
        "flow",
        "# OC numeric with ATS, fixed format (hand)\n"
        + _f(0, 0, 51, 0)[:-1]
        + " ATS\n"
        + _f("0.1", _TM8, "4.0", "1.5", "2.0", 0, 1, 0, 0)
        + _FIXED_FLAGS
        + _f("1.0E+", _TM8, "4.0", "1.5", "2.0", 0, 1, 0, 0)
        + _FIXED_FLAGS
        + _f("0.1", _TM8, "4.0", "1.5", "2.0", 0, 1, 0, 0)
        + _FIXED_FLAGS,
        True,
        ValueError,
        r"(?s)line 6 \(stress period 2\b.*DELTAT",
    ),
}


@pytest.mark.parametrize("case", list(_ORDER))
def test_oc_numeric_records_check_order(function_tmpdir, case):
    """A FloPy limit does not hide a later rejection: the file is rejected
    at the line of that rejection."""
    kind, text, fixed, exc, match = _ORDER[case]
    with pytest.raises(exc, match=match):
        _load(function_tmpdir, text, kind, fixed=fixed)


# id: (kind, text, fixed, exception, line, stress period or None, match);
#     the message gives the line number, the stress period, the line as in
#     the file and what USG-T does with it
_COMMA = (
    " has a comma: FloPy does not read a comma in a fixed-format field "
    r"\(a FloPy limit; USG-T may read the fields that follow from other "
    r"columns, or stop\)"
)
LOCATED = {
    "short_flags": (
        "transport",
        _short(" 0 1 1 1\n 0 0 1 0 0 1\n"),
        False,
        NotImplementedError,
        4,
        1,
        r"(?s)transport.*4 of the 5.*next line\. FloPy does not read values "
        r"split across lines\.",
    ),
    "short_ioflg": (
        "transport",
        _short(" 0 1 1 1 1\n 0 0 1 0\n"),
        False,
        NotImplementedError,
        5,
        1,
        r"(?s)transport.*4 of the 6.*next line",
    ),
    "short_ioflg_incode1": (
        "transport",
        _short(" 1 1 1 1 1\n 0 0 1 0\n"),
        False,
        NotImplementedError,
        5,
        1,
        r"(?s)transport.*4 of the 6.*next line",
    ),
    "short_flags_comment": (
        "transport",
        _short(" 0 1 1 1 # comment\n 0 0 1 0 0 1\n"),
        False,
        NotImplementedError,
        4,
        1,
        r"(?s)transport.*4 of the 5.*then '#'.*USG-T stops",
    ),
    "short_ioflg_comment": (
        "transport",
        _short(" 0 1 1 1 1\n 0 0 1 0 # comment\n"),
        False,
        NotImplementedError,
        5,
        1,
        r"(?s)transport.*4 of the 6.*then '#'.*USG-T stops",
    ),
    "short_flags_comment_int": (
        "transport",
        _short(" 0 1 1 1 # 1\n 0 0 1 0 0 1\n"),
        False,
        NotImplementedError,
        4,
        1,
        r"(?s)transport.*4 of the 5.*then '#'.*USG-T stops",
    ),
    "flags_slash": (
        "transport",
        _short(" 0 1 1 1 /\n 0 0 1 0 0 1\n"),
        False,
        NotImplementedError,
        4,
        1,
        r"(?s)transport.*4 of the 5.*then '/'.*FloPy limit",
    ),
    "flags_empty": (
        "transport",
        "# OC numeric with ATS, transport, empty value (hand)\n"
        + _first("transport")
        + f" {ATS} 0 1 0 0\n 0 1 1 1 1\n 0 0 1 0 0 1\n"
        + f" {ATS} 0 1 0 0\n0,1,1,1,,\n 0 0 1 0 0 1\n"
        + f" {ATS} 0 1 0 0\n 0 1 1 1 1\n 0 0 1 0 0 1\n",
        False,
        NotImplementedError,
        7,
        2,
        r"(?s)period 2.*4 of the 5.*then an empty value.*FloPy limit",
    ),
    "flags_repeat": (
        "transport",
        _short(" 0 4*1\n 0 0 1 0 0 1\n"),
        False,
        NotImplementedError,
        4,
        1,
        r"(?s)4\*1.*FloPy limit",
    ),
    "ioflg_repeat": (
        "transport",
        _short(" 0 1 1 1 1\n 2*0 1 2*0 1\n"),
        False,
        NotImplementedError,
        5,
        1,
        r"(?s)2\*0.*FloPy limit",
    ),
    "flags_fifth_next_line": (
        "transport",
        _short(" 0 1 1 1\n 1\n 0 0 1 0 0 1\n"),
        False,
        NotImplementedError,
        4,
        1,
        r"(?s)transport.*4 of the 5.*next line",
    ),
    # the first word is ATS: USG-T reads the file as numeric and stops
    "first_word_ats": (
        "flow",
        num(" NPTIMES 3", TIMOT3, [f"{ATS} 3 2 0 0"] * 3).replace(
            " 0 0 51 0 ATS", "ATS"
        ),
        False,
        ValueError,
        2,
        None,
        r"(?s)ATS.*USG-T.*stops.*ATSA",
    ),
    "nptimes_without_timot": (
        "flow",
        num(recs=[f"{ATS} 2 2 0 0"] * 3),
        False,
        NotImplementedError,
        3,
        1,
        r"(?s)NPTIMES.*TIMOT",
    ),
    "beyond_nptimes": (
        "flow",
        num(" NPTIMES 1", "2.0\n", [f"{ATS} 1 2 0 0"] * 3),
        False,
        NotImplementedError,
        10,
        3,
        r"beyond NPTIMES",
    ),
    "incode_sp1": (
        "flow",
        num(flags=["-1 1 1 1\n", FLAGS, FLAGS]),
        False,
        NotImplementedError,
        4,
        1,
        r"(?s)INCODE < 0.*IOFLG",
    ),
    "timot_order_off": (
        "flow",
        num(" NPTIMES 3", "13.0 2.0 25.0\n", [f"{ATS} 0 2 0 0"] * 3),
        False,
        ValueError,
        3,
        None,
        r"(?s)TIMOT.*USG-T stops",
    ),
    "timot_order_on": (
        "flow",
        num(" NPTIMES 3", "13.0 2.0 25.0\n", [f"{ATS} 3 2 0 0"] * 3),
        False,
        ValueError,
        3,
        None,
        r"(?s)TIMOT.*USG-T stops",
    ),
    "record_four_values": (
        "flow",
        num(recs=["1.0 1.0E-5 4.0 1.5", f"{ATS} 0 2 0 0", f"{ATS} 0 2 0 0"]),
        False,
        NotImplementedError,
        3,
        1,
        r"must give DELTAT TMINAT",
    ),
    "record_npstps0": (
        "flow",
        num(recs=[f"{ATS} 0 2 0 0", f"{ATS} 0 0 0 0", f"{ATS} 0 2 0 0"]),
        False,
        NotImplementedError,
        6,
        2,
        r"NPSTPS 0",
    ),
    # fixed fields: one message that does not say what USG-T does
    "fixed_exponent_no_digits": (
        "flow",
        _fixed_oc(_f("1.0E+", _TM8, "4.0", "1.5", "2.0", 0, 1, 0, 0), _FIXED_FLAGS),
        True,
        ValueError,
        3,
        1,
        r"(?s)DELTAT.*not a number FloPy reads under F10\.3",
    ),
    "fixed_letters": (
        "flow",
        UNREADABLE["deltat_letters"],
        True,
        ValueError,
        3,
        1,
        r"(?s)DELTAT.*not a number FloPy reads under F10\.3",
    ),
    "fixed_npstps_real": (
        "flow",
        UNREADABLE["npstps_real"],
        True,
        ValueError,
        3,
        1,
        r"(?s)NPSTPS.*not an INTEGER FloPy reads under I10",
    ),
    "fixed_flag_letters": (
        "flow",
        UNREADABLE["flag_letters"],
        True,
        ValueError,
        4,
        1,
        r"(?s)INCODE.*not an INTEGER FloPy reads under I10",
    ),
    "fixed_ioflg_letters": (
        "flow",
        _fixed_oc(
            _f("1.0", _TM8, "4.0", "1.5", "2.0", 0, 1, 0, 0),
            _f(0, 1, 1, 1) + _f(0, 0, "x", 0),
        ),
        True,
        ValueError,
        5,
        1,
        r"(?s)IOFLG.*not an INTEGER FloPy reads under I10",
    ),
    # the sixth IOFLG value of (5I10) is on the next line: the message names
    # the first line of the values
    "fixed_ioflg_two_lines": (
        "transport",
        _fixed_oc(
            _f("1.0", _TM8, "4.0", "1.5", "2.0", 0, 1, 0, 0),
            _f(1, 1, 1, 1, 1) + _f(0, 0, 1, 0, 0) + _f("x"),
            "transport",
        ),
        True,
        ValueError,
        5,
        1,
        r"(?s)IOFLG.*not an INTEGER FloPy reads under I10",
    ),
    "free_beyond_real": (
        "flow",
        num(recs=["1.0E40 1.0E-5 4.0 1.5 2.0 0 2 0 0"] + [f"{ATS} 0 2 0 0"] * 2),
        False,
        NotImplementedError,
        3,
        1,
        r"(?s)DELTAT.*REAL.*FloPy limit",
    ),
    "timot_token": (
        "flow",
        num(" NPTIMES 3", "2.0 x 25.0\n", [f"{ATS} 3 2 0 0"] * 3),
        False,
        ValueError,
        3,
        None,
        r"(?s)TIMOT 'x'",
    ),
    # TIMOT on two lines: the message names the first one
    "timot_two_lines": (
        "flow",
        num(" NPTIMES 3", "2.0\n13.0 x\n", [f"{ATS} 3 2 0 0"] * 3),
        False,
        ValueError,
        3,
        None,
        r"(?s)TIMOT 'x'",
    ),
    # flow: a short flag or IOFLG line
    "flow_short_flags": (
        "flow",
        num(flags=[" 0 1 1\n 0 0 1 0\n", FLAGS, FLAGS]),
        False,
        NotImplementedError,
        4,
        1,
        r"(?s)USG-T reads 4 integer values here.*3 of the 4.*next line",
    ),
    "flow_short_ioflg": (
        "flow",
        num(flags=[" 0 1 1 1\n 0 0 1\n", FLAGS, FLAGS]),
        False,
        NotImplementedError,
        5,
        1,
        r"(?s)USG-T reads 4 integer values here.*3 of the 4.*next line",
    ),
    "itrnsp2_nptimes_smaller": (
        "itrnsp2",
        _itrnsp("itrnsp2", 1),
        False,
        NotImplementedError,
        4,
        1,
        r"(?s)\A(?!.*negative).*ITRNSP 2.*record NPTIMES smaller than the "
        r"one of the first line \(5\) is not loaded by FloPy \(a FloPy limit\)",
    ),
    "fastforward_nptimes_smaller": (
        "flow",
        _ff(1),
        False,
        NotImplementedError,
        4,
        1,
        r"(?s)FASTFORWARD.*record NPTIMES.*first line.*negative time step",
    ),
    "fastforwardc_nptimes_smaller": (
        "transport",
        _ff(1, _FFC_OPTS, "transport"),
        False,
        NotImplementedError,
        4,
        1,
        r"(?s)FASTFORWARD.*record NPTIMES.*first line.*negative time step",
    ),
    "bootstrapping_dpf": (
        "dpf",
        _boot("dpf"),
        False,
        NotImplementedError,
        2,
        None,
        r"(?s)BOOTSTRAPPING.*DPF.*FloPy limit",
    ),
    "bootstrapping_dpt": (
        "dpt",
        _boot("dpt"),
        False,
        NotImplementedError,
        2,
        None,
        r"(?s)BOOTSTRAPPING.*DPT.*FloPy limit",
    ),
    "comment_before_flags": (
        "flow",
        num(flags=[FLAGS, "# comment\n" + FLAGS, FLAGS]),
        False,
        ValueError,
        7,
        2,
        r"(?s)comment.*USG-T stops",
    ),
    "comment_before_ioflg": (
        "flow",
        num(flags=[FLAGS, "0 1 1 1\n# comment\n0 0 1 0\n", FLAGS]),
        False,
        ValueError,
        8,
        2,
        r"(?s)comment.*USG-T stops",
    ),
    "comment_before_timot": (
        "flow",
        _insert(num(" NPTIMES 3", TIMOT3, [f"{ATS} 3 2 0 0"] * 3), 3, "# comment"),
        False,
        ValueError,
        3,
        None,
        r"(?s)comment.*USG-T stops",
    ),
    "indented_comment_before_record": (
        "flow",
        _insert(num(), 6, " # comment"),
        False,
        ValueError,
        6,
        2,
        r"(?s)comment.*USG-T stops",
    ),
    "record_then_comment": (
        "flow",
        num(
            recs=[
                f"{ATS} 0 2 0 0",
                "1.0 1.0E-5 4.0 1.5 2.0 # comment",
                f"{ATS} 0 2 0 0",
            ]
        ),
        False,
        ValueError,
        6,
        2,
        r"(?s)comment.*USG-T stops",
    ),
    "blank_before_record": (
        "flow",
        _insert(num(), 6, ""),
        False,
        NotImplementedError,
        6,
        2,
        r"(?s)empty.*every value 0.*FloPy does not load it",
    ),
    # a blank line in place of the record: USG-T runs it with the defaults
    "blank_record": (
        "flow",
        num(recs=[f"{ATS} 0 2 0 0", "", f"{ATS} 0 3 0 0"]),
        False,
        NotImplementedError,
        6,
        2,
        r"(?s)empty.*every value 0.*FloPy does not load it",
    ),
    # a comma in a fixed-format field: USG-T runs some of these files and
    # stops on others; FloPy does not decide it
    "fixed_real_comma": (
        "flow",
        _fixed_oc(_f("1.0", _TM8, "4.0", "1,5", "2.0", 0, 1, 0, 0), _FIXED_FLAGS),
        True,
        NotImplementedError,
        3,
        1,
        r"(?s)TADJAT field '       1,5'" + _COMMA,
    ),
    "fixed_real_comma_left": (
        "flow",
        _fixed_oc(
            _f("1.0", _TM8, "4.0", f"{'1,5':<10}", "2.0", 0, 1, 0, 0), _FIXED_FLAGS
        ),
        True,
        NotImplementedError,
        3,
        1,
        r"(?s)TADJAT field '1,5       '" + _COMMA,
    ),
    "fixed_real_comma_letter": (
        "flow",
        _fixed_oc(_f("1.0", _TM8, "4.0", "x,5", "2.0", 0, 1, 0, 0), _FIXED_FLAGS),
        True,
        NotImplementedError,
        3,
        1,
        r"(?s)TADJAT field '       x,5'" + _COMMA,
    ),
    "fixed_npstps_comma": (
        "flow",
        _fixed_oc(_f("1.0", _TM8, "4.0", "1.5", "2.0", 0, "1,", 0, 0), _FIXED_FLAGS),
        True,
        NotImplementedError,
        3,
        1,
        r"(?s)NPSTPS field '        1,'" + _COMMA,
    ),
    "fixed_flags_comma": (
        "flow",
        _fixed_oc(
            _f("1.0", _TM8, "4.0", "1.5", "2.0", 0, 1, 0, 0),
            _f(0, 1, "1,", 1) + _f(0, 0, 1, 0),
        ),
        True,
        NotImplementedError,
        4,
        1,
        r"(?s)INCODE IHDDFL IBUDFL ICBCFL field '        1,'" + _COMMA,
    ),
    "fixed_ioflg_comma": (
        "flow",
        _fixed_oc(
            _f("1.0", _TM8, "4.0", "1.5", "2.0", 0, 1, 0, 0),
            _f(0, 1, 1, 1) + _f("1,", 0, 1, 0),
        ),
        True,
        NotImplementedError,
        5,
        1,
        r"(?s)IOFLG field '        1,'" + _COMMA,
    ),
    # a negative head unit with ITRNSP 2 or 4: USG-T reads the heads from it
    # and stops
    "head_unit_negative_itrnsp4": (
        "itrnsp4",
        _head_unit("itrnsp4", 5).replace(" 0 0 51 0 0 52", " 0 0 -51 0 0 52"),
        False,
        ValueError,
        2,
        None,
        r"(?s)first line.*IHEDUN -51.*ITRNSP 4: "
        r"USG-T reads the heads from this unit and stops",
    ),
    "head_unit_zero_itrnsp4": (
        "itrnsp4",
        _head_unit("itrnsp4", 5).replace(" 0 0 51 0 0 52", " 0 0 0 0 0 52"),
        False,
        ValueError,
        2,
        None,
        r"(?s)first line.*IHEDUN 0 with ITRNSP 4: "
        r"USG-T reads the heads from this unit and stops \(a unit below 1\)",
    ),
    "head_unit_zero_itrnsp2": (
        "itrnsp2",
        _head_unit("itrnsp2", 5).replace(" 0 0 51 0 0 52", " 0 0 0 0 0 52"),
        False,
        ValueError,
        2,
        None,
        r"(?s)first line.*IHEDUN 0 with ITRNSP 2: "
        r"USG-T reads the heads from this unit and stops \(a unit below 1\)",
    ),
    "head_unit_negative_itrnsp2": (
        "itrnsp2",
        _head_unit("itrnsp2", 5).replace(" 0 0 51 0 0 52", " 0 0 -51 0 0 52"),
        False,
        ValueError,
        2,
        None,
        r"(?s)first line.*IHEDUN -51.*ITRNSP 2: "
        r"USG-T reads the heads from this unit and stops",
    ),
}


@pytest.mark.parametrize("case", list(LOCATED))
def test_oc_numeric_records_rejected_located(function_tmpdir, case):
    """Each rejected file names the line number, the stress period and the
    line as it is in the file."""
    kind, text, fixed, exc, lineno, kper, match = LOCATED[case]
    line = text.splitlines()[lineno - 1]
    where = rf"line {lineno}\b" + (rf" \(stress period {kper}\b" if kper else "")
    with pytest.raises(exc) as info:
        _load(function_tmpdir, text, kind, fixed=fixed)
    msg = str(info.value)
    assert re.search(where, msg), msg
    assert repr(line) in msg, msg
    assert re.search(match, msg), msg


def test_oc_numeric_records_steady_npstps0(function_tmpdir):
    """NPSTPS 0 in a steady-state record, other NPSTPS in the transient
    ones: the file loads as records and is rejected."""
    text = num(recs=[f"{ATS} 0 0 0 0", f"{ATS} 0 2 0 0", f"{ATS} 0 3 0 0"])
    line = text.splitlines()[2]
    with pytest.raises(NotImplementedError, match=r"line 3 \(stress period 1\b") as e:
        _load(function_tmpdir, text, periods=_SS10 + _TR * 2)
    assert repr(line) in str(e.value) and "NPSTPS 0" in str(e.value)


@pytest.mark.parametrize("cut, part", [(1, "IOFLG"), (2, "flags"), (3, "ATS record")])
def test_oc_numeric_records_truncated(function_tmpdir, cut, part):
    """A file that ends before the lines of the last stress period: USG-T
    stops; ValueError."""
    text = "".join(_FLOW_RECORDS["npstps_varies"].splitlines(keepends=True)[:-cut])
    with pytest.raises(
        ValueError, match=f"end of file before the {part} of stress period 3"
    ):
        _load(function_tmpdir, text)


@pytest.mark.parametrize("ioflg", [" 0 0 1\n", "\n"])
def test_oc_numeric_no_ats_short_ioflg(function_tmpdir, ioflg):
    """Numeric OC without ATS: an IOFLG line with fewer than 4 values raises
    IndexError, as before numeric OC with ATS records."""
    text = "# OC numeric without ATS (hand)\n 0 0 51 0\n 0 1 1 1\n" + ioflg
    text += " 0 1 1 1\n 0 0 1 0\n" * 2
    with pytest.raises(IndexError):
        _load(function_tmpdir, text)


def test_oc_numeric_records_write_line_numbers(function_tmpdir):
    """A line rejected on write is named by its number in the file
    write_file writes (heading, first line, TIMOT, then the periods)."""
    oc = _load(function_tmpdir, _FLOW_RECORDS["nptimes_mixed"])
    written = _written(oc, function_tmpdir / "ok.oc")
    periods = list(oc.ats_records["periods"])
    n = written.index(periods[1][0]) + 2  # 1-based, after the heading
    periods[1] = (" 1.0 1.0E-5 4.0 1.5",) + periods[1][1:]
    oc.ats_records["periods"] = periods
    with pytest.raises(ValueError, match=rf"line {n} \(stress period 2, ATS record\)"):
        _written(oc, function_tmpdir / "bad.oc")


# NPSTPS < 0 on the first line of a file loaded as records: USG-T reads it
# (glo2basu1.f 1074-1076), leaves it below 0 (1152-1153), and each ATS
# record replaces it (ATS1RP 4235) before its only use (ATS1AD 3266)
_NPSTPS_NEGATIVE = _FLOW_RECORDS["npstps_varies"].replace(
    " ATS\n", " ATS NPSTPS -2\n", 1
)


def test_oc_numeric_records_npsteps_negative(function_tmpdir):
    """NPSTPS < 0 on the first line of a file loaded as records loads as 0
    and is not written; the file written loads with the same records."""
    assert "NPSTPS -2" in _NPSTPS_NEGATIVE
    oc = _load(function_tmpdir, _NPSTPS_NEGATIVE)
    assert oc.ats_records is not None and oc.npsteps == 0
    path = function_tmpdir / "w.oc"
    written = _written(oc, path)
    assert "NPSTPS" not in written[0]
    again = _load(function_tmpdir / "again", path.read_text())
    assert again.ats_records == oc.ats_records


@requires_usgt
def test_oc_numeric_records_npsteps_negative_engine(function_tmpdir):
    """USG-T gives the same results for the file with NPSTPS -2 on the first
    line and for the file FloPy writes without it."""
    a, _ = _pair(function_tmpdir, "flow", _NPSTPS_NEGATIVE)
    assert _records(a["t.hds"])


# a negative head unit without ITRNSP 2 or 4 saves no heads, as 0
# (gwf2basu1.f 1196)
_HEAD_UNIT_NEGATIVE = _FLOW_RECORDS["npstps_varies"].replace(
    " 0 0 51 0 ATS", " 0 0 -51 0 ATS", 1
)


def test_oc_numeric_records_head_unit_negative_flow(function_tmpdir):
    """Without ITRNSP 2 or 4 a negative head unit loads as no head unit."""
    assert " -51 " in _HEAD_UNIT_NEGATIVE
    oc = _load(function_tmpdir, _HEAD_UNIT_NEGATIVE)
    assert oc.ats_records is not None and oc.iuhead == 0


@requires_usgt
def test_oc_numeric_records_head_unit_negative_flow_engine(function_tmpdir):
    """USG-T gives the same results (no heads saved) for the file with head
    unit -51 and for the file FloPy writes with 0."""
    a, b = _pair(function_tmpdir, "flow", _HEAD_UNIT_NEGATIVE)
    assert not _records(a["t.hds"]) and not _records(b["t.hds"])


def _with_head_unit(text, unit):
    """text with head unit unit on the first line (6 integers)."""
    assert text.count(" 0 0 51 0 0 52 ATS") == 1
    return text.replace(" 0 0 51 0 0 52 ATS", f" 0 0 {unit} 0 0 52 ATS")


# head unit of a file loaded as records: a unit below 1 is rejected with
# ITRNSP 2 or 4 (USG-T reads the heads from it), not with ITRNSP 1
_HEAD_UNIT_TEXT = {
    "itrnsp2": RECORDS["itrnsp2_no_head_save"]["text"],
    "itrnsp4": RECORDS["itrnsp4_no_head_save"]["text"],
    "transport": RECORDS["transport_npstps_varies"]["text"],
}


@pytest.mark.parametrize(
    "kind, unit",
    [("itrnsp2", 51), ("itrnsp4", 51), ("transport", -51), ("transport", 0)],
)
def test_oc_numeric_records_head_unit_loads(function_tmpdir, kind, unit):
    """Head unit 51 with ITRNSP 2 or 4, and -51 or 0 with ITRNSP 1, load as
    records; a unit below 1 loads as no head unit."""
    oc = _load(function_tmpdir, _with_head_unit(_HEAD_UNIT_TEXT[kind], unit), kind)
    assert oc.ats_records is not None
    assert oc.iuhead == max(unit, 0)


@pytest.mark.parametrize("unit", [-51, 0])
@pytest.mark.parametrize("kind", ["itrnsp2", "itrnsp4"])
def test_oc_numeric_records_write_head_unit_below_one(function_tmpdir, kind, unit):
    """write_file rejects a head unit below 1 with ITRNSP 2 or 4 with the
    message of load, and writes nothing."""
    oc = _load(function_tmpdir, _HEAD_UNIT_TEXT[kind], kind)
    assert oc.ats_records is not None and oc.iuhead == 51
    oc.iuhead = unit
    path = function_tmpdir / "out.oc"
    with pytest.raises(
        ValueError,
        match=rf"first line: IHEDUN {unit} with ITRNSP {kind[-1]}: USG-T reads "
        r"the heads from this unit and stops \(a unit below 1\)",
    ):
        _written(oc, path)
    assert not path.exists()


@pytest.mark.parametrize(
    "kind, unit",
    [("itrnsp2", 51), ("itrnsp4", 51), ("transport", -51), ("transport", 0)],
)
def test_oc_numeric_records_write_head_unit_kept(function_tmpdir, kind, unit):
    """write_file writes head unit 51 with ITRNSP 2 or 4, and -51 or 0 with
    ITRNSP 1; the file written loads with the same records."""
    oc = _load(function_tmpdir, _HEAD_UNIT_TEXT[kind], kind)
    assert oc.ats_records is not None and oc.iuhead == 51
    oc.iuhead = unit
    written = _written(oc, function_tmpdir / "out.oc")
    assert written[0].split()[2] == str(unit)
    again = _load(function_tmpdir / "again", "\n".join(written) + "\n", kind)
    assert again.ats_records == oc.ats_records
    assert again.iuhead == max(unit, 0)


def test_oc_numeric_records_head_unit_before_timot(function_tmpdir):
    """A head unit below 1 with ITRNSP 4 on the first line and TIMOT that do
    not increase on the next one: the first line is reported."""
    rec = f" {ATS} 2 1000 0 0\n 0 1 1 0 1\n 0 0 1 0 0 1\n"
    text = "# OC numeric (hand)\n 0 0 -51 0 0 52 ATS NPTIMES 2\n5.0 5.0\n" + rec * 3
    with pytest.raises(ValueError, match=r"(?s)\AMfUsgOc: .*line 2 \(first line\)"):
        _load(function_tmpdir, text, "itrnsp4")


@pytest.mark.parametrize("kind", ["itrnsp2", "itrnsp4"])
def test_oc_numeric_records_head_unit_zero_no_ats(function_tmpdir, kind):
    """Numeric OC without ATS with ITRNSP 2 or 4 and head unit 0 is not
    rejected: it loads as words, as before."""
    text = (
        "# OC numeric without ATS (hand)\n 0 0 0 0 0 52\n"
        + " 0 1 1 0 1\n 0 0 0 0 0 1\n" * 3
    )
    oc = _load(function_tmpdir, text, kind, periods=" 1.0 1 1.0 TR\n" * 3)
    assert oc.ats_records is None
    assert oc.stress_period_data


# id: (line of stress period 2: 1 the flags, 2 IOFLG; the line put there,
#     match); lines of a transport file loaded as records that load does
#     not read (a limit of FloPy): write_file says they are not written
_WRITE_LIMIT = {
    "flags_repeat": (
        1,
        " 0 4*1",
        r"'4\*1' is a repeat count.*FloPy does not write it \(a FloPy limit",
    ),
    "flags_slash": (
        1,
        " 0 1 1 1 /",
        r"then '/'.*FloPy does not write it \(a FloPy limit",
    ),
    "flags_empty": (
        1,
        "0,1,1,1,,",
        r"then an empty value.*FloPy does not write it \(a FloPy limit",
    ),
    "ioflg_slash": (
        2,
        " 0 0 1 /",
        r"then '/'.*FloPy does not write it \(a FloPy limit",
    ),
    "ioflg_repeat": (
        2,
        " 2*0 1 2*0 1",
        r"'2\*0' is a repeat count.*FloPy does not write it \(a FloPy limit",
    ),
    "flags_split": (
        1,
        " 0 1 1 1",
        r"4 of the 5.*next line\. FloPy does not write values split across "
        r"lines\.",
    ),
}


@pytest.mark.parametrize("case", list(_WRITE_LIMIT))
def test_oc_numeric_records_write_flags_limit(function_tmpdir, case):
    """A flag or IOFLG line FloPy does not read, put in the records: the
    ValueError of write_file says FloPy does not write it, and nothing is
    written."""
    index, line, match = _WRITE_LIMIT[case]
    oc = _load(function_tmpdir, _HEAD_UNIT_TEXT["transport"], "transport")
    periods = list(oc.ats_records["periods"])
    assert len(periods[1]) == 3
    periods[1] = tuple(line if i == index else x for i, x in enumerate(periods[1]))
    oc.ats_records["periods"] = periods
    path = function_tmpdir / "out.oc"
    with pytest.raises(ValueError, match=rf"(?s)stress period 2.*{match}"):
        _written(oc, path)
    assert not path.exists()


def test_oc_numeric_records_write_itrnsp2_nptimes_smaller(function_tmpdir):
    """A record NPTIMES smaller than the one of the first line with ITRNSP
    2, put in the records: the ValueError of write_file says FloPy does not
    write it, and nothing is written."""
    text = RECORDS["itrnsp2_nptimes_larger"]["text"]
    oc = _load(function_tmpdir, text, "itrnsp2")
    periods = list(oc.ats_records["periods"])
    assert oc.nptimes == 5 and periods[1][0].count(" 9 1000 ") == 1
    periods[1] = (periods[1][0].replace(" 9 1000 ", " 1 1000 "),) + periods[1][1:]
    oc.ats_records["periods"] = periods
    path = function_tmpdir / "out.oc"
    with pytest.raises(
        ValueError,
        match=r"(?s)\A(?!.*negative).*stress period 2.*ITRNSP 2.*record NPTIMES "
        r"smaller than the one of the first line \(5\) is not written by "
        r"FloPy \(a FloPy limit\)",
    ):
        _written(oc, path)
    assert not path.exists()


def test_oc_numeric_records_init_not_dict(function_tmpdir):
    """ats_records that is not a dict raises ValueError."""
    c = RECORDS["npstps_varies"]
    ml = _ml(_model(function_tmpdir, c["text"]), "flow")
    with pytest.raises(ValueError, match="ats_records must be a dict, got list"):
        MfUsgOc(ml, unitnumber=[14, 51, 0, 0, 0, 0], ats_records=[], atsa=1)


def test_oc_numeric_records_init_atsa_zero(function_tmpdir):
    """With ats_records the constructor sets atsa to 1, also when atsa 0 is
    given."""
    c = RECORDS["npstps_varies"]
    rec = _hand(function_tmpdir / "hand", c).ats_records
    ml = _ml(_model(function_tmpdir / "new", c["text"]), "flow")
    oc = MfUsgOc(ml, unitnumber=[14, 51, 0, 0, 0, 0], ats_records=rec, atsa=0)
    assert oc.atsa == 1


@pytest.mark.parametrize("key", ["format", "itrnsp", "nlay", "periods"])
def test_oc_numeric_records_init_keys(function_tmpdir, key):
    """ats_records without one of its keys raises ValueError."""
    c = RECORDS["npstps_varies"]
    rec = copy.deepcopy(_hand(function_tmpdir / "hand", c).ats_records)
    del rec[key]
    ml = _ml(_model(function_tmpdir / "new", c["text"]), "flow")
    with pytest.raises(ValueError, match=rf"ats_records.*'{key}'"):
        MfUsgOc(ml, unitnumber=[14, 51, 0, 0, 0, 0], ats_records=rec, atsa=1)


def test_oc_numeric_records_xsection(function_tmpdir):
    """INCODE > 0 with XSECTION in BAS6 and two layers: USG-T reads one
    IOFLG line for all layers, FloPy would read one per layer; rejected."""
    text = num(flags=["1 1 1 1\n0 0 1 0\n", FLAGS, FLAGS])
    ws = _model2(function_tmpdir, text, nlay=2)
    bas = (ws / "t.bas").read_text()
    (ws / "t.bas").write_text(
        bas.replace("UNSTRUCTURED FREE", "UNSTRUCTURED FREE XSECTION")
    )
    ml = MfUsg.load("t.nam", model_ws=str(ws), check=False, load_only=["DISU", "BAS6"])
    assert ml.get_package("BAS6").ixsec
    with pytest.raises(NotImplementedError, match=r"(?s)line 4\b.*XSECTION"):
        MfUsgOc.load(str(ws / "t.oc"), ml)


# ---------------------------------------------------------------- engine


@requires_usgt
@pytest.mark.parametrize("unit", [-51, 0])
def test_oc_numeric_records_head_unit_transport_engine(function_tmpdir, unit):
    """With ITRNSP 1 USG-T gives the same results for the file with head
    unit -51 or 0 and for the file FloPy writes (with 0)."""
    text = _with_head_unit(_HEAD_UNIT_TEXT["transport"], unit)
    a, _ = _pair(function_tmpdir, "transport", text)
    assert _records(a["t.con"])


@requires_usgt
@pytest.mark.parametrize("kind", ["itrnsp2", "itrnsp4"])
def test_oc_numeric_records_head_unit_zero_engine(function_tmpdir, kind):
    """With ITRNSP 2 or 4 and head unit 0 (rejected) USG-T does not end
    normally; the control with head unit 51 does."""
    extra = _extra(function_tmpdir, "heads")
    text = _HEAD_UNIT_TEXT[kind]
    zero = _model(function_tmpdir / "zero", _with_head_unit(text, 0), kind, extra=extra)
    control = _model(function_tmpdir / "control", text, kind, extra=extra)
    ctl = _run(control)
    assert ctl["normal"] and ctl["steps"]
    assert not _run(zero)["normal"]


def _extra(ws, need):
    """Files a case reads: heads for FASTFORWARD, heads and concentrations
    for FASTFORWARDC, heads of short time steps for ITRNSP 2 and 4."""
    if need is None:
        return None
    if need == "ff":
        src = _source(ws / "src")
        return {"ff.hds": (src["t.hds"], "DATA(BINARY) 60 ff.hds\n")}
    if need == "ffc":
        src = _source(ws / "src", "transport")
        return {
            "ff.hds": (src["t.hds"], "DATA(BINARY) 60 ff.hds\n"),
            "ffc.con": (src["t.con"], "DATA(BINARY) 61 ffc.con\n"),
        }
    src = _source(ws / "src", ats="0.1 1.0E-5 0.25 1.5 2.0")
    return {"t.hds": (src["t.hds"], None)}


@requires_usgt
@pytest.mark.parametrize("case", [k for k in RECORDS if k not in _STEPS_UNCHECKED])
def test_oc_numeric_records_engine(function_tmpdir, case):
    """USG-T gives the same time steps, heads, concentrations, budget and
    output files for the hand-written file and for the file FloPy writes,
    with time steps in every stress period and the outputs of the model
    type not empty."""
    c = RECORDS[case]
    extra = _extra(function_tmpdir, c["extra"])
    a, _ = _pair(function_tmpdir, c["kind"], c["text"], c["periods"], c["fixed"], extra)
    assert {int(p) for p, _ in a["steps"]} == set(range(1, _nper(c) + 1))
    assert _records(a["t.hds"])
    for name in _KIND_OUT.get(c["kind"], ()):
        assert _records(a[name]), name


@requires_usgt
@pytest.mark.parametrize("case", list(_STEPS_UNCHECKED))
def test_oc_numeric_records_steps_unchecked_engine(function_tmpdir, case):
    """USG-T gives the same results for the hand-written file and for the
    file FloPy writes: how the runs end, the time steps, the budget and the
    output files (not how far the runs go)."""
    c = RECORDS[case]
    extra = _extra(function_tmpdir, c["extra"])
    hand = _model(function_tmpdir / "hand", c["text"], c["kind"], extra=extra)
    oc = MfUsgOc.load(str(hand / "t.oc"), _ml(hand, c["kind"]))
    assert oc.ats_records is not None
    out = _model(function_tmpdir / "flopy", c["text"], c["kind"], extra=extra)
    oc.fn_path = str(out / "t.oc")
    oc.write_file()
    a, b = _run(hand), _run(out)
    assert a["steps"]
    for key in ("normal", "steps", "budget") + _OUT:
        assert a[key] == b[key], key


# outputs of each model type besides the heads
_KIND_OUT = {
    "transport": ("t.con",),
    "itrnsp2": ("t.con",),
    "itrnsp4": ("t.con",),
    "cln": ("t.clnhd",),
}


@requires_usgt
@pytest.mark.parametrize(
    "case, control",
    [
        ("comment_before_record", "npstps_varies"),
        ("comments_before_record", "npstps_varies"),
        ("comment_after_timot", "nptimes_mixed"),
        ("comment_fixed", "fixed_deltat_not_real"),
        ("record_nine_then_comment", "npstps_varies"),
    ],
)
def test_oc_numeric_records_comment_engine(function_tmpdir, case, control):
    """USG-T skips a comment line before an ATS record, and the rest of a
    record line after its 9 values: the same results as the file without
    the comment."""
    a, b = RECORDS[case], RECORDS[control]
    x = _run(
        _model(function_tmpdir / "a", a["text"], a["kind"], a["periods"], a["fixed"])
    )
    y = _run(
        _model(function_tmpdir / "b", b["text"], b["kind"], b["periods"], b["fixed"])
    )
    assert x["normal"] and y["normal"]
    assert x["steps"] and x["budget"] and _records(x["t.hds"])
    for key in ("steps", "budget", "t.hds", "t.cbc"):
        assert x[key] == y[key], key


@requires_usgt
def test_oc_numeric_records_fifth_value_next_line_engine(function_tmpdir):
    """USG-T reads the fifth flag from the next line: the same results as
    with the five flags on one line (FloPy rejects it, a FloPy limit)."""
    split = _short(" 0 1 1 1\n 1\n 0 0 1 0 0 1\n")
    joined = _short(" 0 1 1 1 1\n 0 0 1 0 0 1\n")
    a = _run(_model(function_tmpdir / "split", split, "transport"))
    b = _run(_model(function_tmpdir / "joined", joined, "transport"))
    assert b["normal"] and b["steps"] and _records(b["t.con"])
    for key in ("steps", "budget", "t.hds", "t.con"):
        assert a[key] == b[key], key


@requires_usgt
def test_oc_numeric_records_timot_commas_engine(function_tmpdir):
    """TIMOT separated by commas: FloPy reads the same values, and USG-T
    gives the same results as with blanks."""
    recs = [f"{ATS} 3 2 0 0"] * 3
    blanks = num(" NPTIMES 3", TIMOT3, recs)
    commas = num(" NPTIMES 3", "2.0, 13.0,25.0\n", recs)
    assert _load(function_tmpdir / "l", commas).timot == [2.0, 13.0, 25.0]
    a = _run(_model(function_tmpdir / "a", commas))
    b = _run(_model(function_tmpdir / "b", blanks))
    assert b["normal"] and b["steps"] and _records(b["t.hds"])
    for key in ("steps", "budget", "t.hds", "t.cbc"):
        assert a[key] == b[key], key


@requires_usgt
def test_oc_numeric_records_itrnsp2_smaller_engine(function_tmpdir):
    """ITRNSP 2 with a record NPTIMES smaller than the one of the first line
    (rejected): USG-T does not give the results of the first-line NPTIMES.
    Compared on what the runs write, not on how they end."""
    extra = _extra(function_tmpdir, "heads")
    runs = {}
    for n in (5, 1):
        ws = _model(
            function_tmpdir / str(n), _itrnsp("itrnsp2", n), "itrnsp2", extra=extra
        )
        runs[n] = _run(ws)
    same, smaller = runs[5], runs[1]
    assert same["steps"] and _records(same["t.con"])
    assert (smaller["steps"], smaller["t.con"]) != (same["steps"], same["t.con"])


@requires_usgt
def test_oc_numeric_records_rts_engine(function_tmpdir):
    """With an RCH series of RTS and TIMOT within TMAXAT of the end of a
    period with NPTIMES off, the word form would cap a time step that USG-T
    does not cap; the records give the same results and the same number of
    RTS reads as the hand-written file."""
    from autotest.test_usgt_oc_numeric import _rts_model
    from autotest.test_usgt_oc_numeric import _run as _run_rts

    text = num(
        " NPTIMES 9",
        "12.900750006 12.901000025 14.80002 25.400750006 25.401000044 "
        "31.450000054 31.450050007 31.462500007 41.400750006\n",
        [
            "0.05000000074505806 1e-05 2.0 9.0 2.0 0 7 0 0",
            "0.3995000123977661 0.001 2.0 1.2 2.0 9 7 0 0",
            "1.0 0.001 4.0 1.2 2.0 9 7 0 0",
            "5.820000171661377 0.05 4.0 1.5 2.0 9 7 0 0",
            "20.0 0.001 40.0 1.2 2.0 9 2 0 0",
        ],
    )
    periods = [(12.5, False), (0.4, True), (12.5, False), (6.0, False), (10.0, True)]
    hand = _rts_model(function_tmpdir / "hand", text, periods)
    ml = MfUsg.load("t.nam", model_ws=str(hand), check=False, load_only=["DIS"])
    oc = MfUsgOc.load(str(hand / "t.oc"), ml)
    assert oc.ats_records is not None
    out = _rts_model(function_tmpdir / "out", "", periods)
    oc.fn_path = str(out / "t.oc")
    oc.write_file()
    a, b = _run_rts(hand), _run_rts(out)
    assert a["normal"] and b["normal"] and a["hds"] and a["steps"]
    for key in ("steps", "hds", "cbc", "saved"):
        assert a[key] == b[key], key
    reads = [(ws / "t.list").read_text().count("RTS read") for ws in (hand, out)]
    assert reads[0] > 0 and reads[0] == reads[1], reads
