"""Per-period records of the CLN OPTIONS TRANSIENT option (MfUsgCln).

With OPTIONS TRANSIENT, USG-T 2.8.1 calls CLN1RP (cln2basu1.f :742-978) in
every stress period, the first one included (mfusg.f :203), and reads from the
CLN file, after the CLN IBOUND, STRT and transport data:

- the counters NIB0 NIB1 NIBM1, with a plain READ (no comment lines, :766);
  fixed format (3I10), free format URWORD (:767-775); end of file stops
  (:970-972);
- NIB0 > 0: the CLN nodes made inactive, one U1DINT array (:787);
- NIB1 > 0: one line per node made active, ``node [HEAD h | AVHEAD]``
  (comment lines skipped, :815-846);
- NIBM1 > 0: the same lines for the nodes made prescribed head (:897-928).

A count <= 0 means none (:778, :805, :887); IBOUND and heads persist between
periods. Engine tests (requires_usgt) compare FloPy files with hand-written
files and check that the results depend on the data; they use a one-layer
DISU grid without transport.
"""

import builtins
import struct
from pathlib import Path

import numpy as np
import pytest

from autotest.usgt_exe import USGT_EXE, requires_usgt
from flopy.mfusg import (
    MfUsg,
    MfUsgBas,
    MfUsgBct,
    MfUsgCln,
    MfUsgDisU,
    MfUsgLpf,
    MfUsgOc,
    MfUsgSms,
    MfUsgTib,
)
from flopy.modflow import ModflowChd

NPER = 6
NGW = 7  # groundwater nodes
HNOFLO = -999.99

# E1: node 2 made inactive in period 2 and active again in period 3; node 1
# prescribed in period 4 and active again in period 5; node 3 prescribed with
# its own head in period 3, made inactive in period 5 and active in period 6.
E1 = {
    1: {"ib0": [2]},
    2: {"ib1": [(2, 7.0)], "ibm1": [(3, None)]},
    3: {"ibm1": [(1, 6.0)]},
    4: {"ib0": [3], "ib1": [(1, None)]},
    5: {"ib1": [(3, "AVHEAD")], "ibm1": [(2, "AVHEAD")]},
}
# the same records, as FloPy writes them (free and fixed format)
U1D = "INTERNAL  1  (FREE)  -1\n"  # U1DINT control record
E1_TEXT = (
    "         0         0         0\n"
    "         1         0         0\n" + U1D + " 2\n"
    "         0         1         1\n"
    "         2 HEAD 7.0\n"
    "         3\n"
    "         0         0         1\n"
    "         1 HEAD 6.0\n"
    "         1         1         0\n" + U1D + " 3\n"
    "         1\n"
    "         0         1         1\n"
    "         3 AVHEAD\n"
    "         2 AVHEAD\n"
)
# the same records written by hand in other forms the engine reads the same
E1_HAND_FREE = (
    "0 0 0\n"
    "1,\t0\n"
    "CONSTANT 2\n"
    "0 1 1\n"
    "# comment lines are skipped before a node line\n"
    "2 head 7\n"
    "3 other words\n"
    "-1 0 1\n"
    "1 HEAD 0.6D1 extra words are not read\n"
    "1 1 0\n"
    "INTERNAL 0 (FREE) -1\n"
    "3\n"
    "1\n"
    "0 1 1\n"
    "3 avhead\n"
    "2 AVHEAD\n"
)
E1_HAND_FIXED = (
    "\n"
    "         1\n" + f"{71:10d}{1:10d}{'(10I10)':20s}{-1:10d}\n"
    "         2\n"
    "         0         1         1\n"
    "         2 HEAD 7.0\n"
    "         3\n"
    "         0         0         1\n"
    "         1 HEAD 6.0\n"
    "         1         1        -3\n"
    "INTERNAL 1 (FREE) -1\n"
    "3\n"
    "         1\n"
    "         0         1         1\n"
    "         3 AVHEAD\n"
    "         2 AVHEAD\n"
)


def _norm(spd):
    """Expected normalized form: only non-empty keys and periods."""
    return {
        k: {key: list(v) for key, v in d.items() if len(v)}
        for k, d in spd.items()
        if any(len(v) for v in d.values())
    }


def _model(ws, free=True, exe=None, nper=NPER, steady=True, dis=True):
    """Line of NGW DISU nodes (one layer), CHD at both ends; dis=False gives
    a model without any package."""
    ml = MfUsg(
        modelname="m", model_ws=str(ws), structured=False, exe_name=exe or "mfusgt"
    )
    if not dis:
        return ml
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
        steady=steady,
    )
    MfUsgBas(ml, ibound=1, strt=5.0, ifrefm=free)
    MfUsgLpf(ml, laytyp=0, hk=1.0, ss=1.0e-3)
    MfUsgSms(ml, linmeth=1)
    ModflowChd(ml, stress_period_data={0: [[0, 10.0, 10.0], [NGW - 1, 0.0, 0.0]]})
    MfUsgOc(ml, stress_period_data={(k, 0): ["save head"] for k in range(nper)})
    return ml


def _cln(ml, ibound=1, hd=False, **kw):
    """Three CLN nodes in one segment, linked to groundwater nodes 2, 4, 6;
    hd=True saves the CLN heads on unit 72."""
    return MfUsgCln(
        ml,
        ncln=1,
        iclnnds=-1,
        nndcln=3,
        nclngwc=3,
        node_prop=[[i, 1, 0, 10.0, 0.5, 1.57, 0, 0] for i in (1, 2, 3)],
        cln_gwc=[[c, g, 0, 0.0, 10.0, 1.0, 0] for c, g in ((1, 2), (2, 4), (3, 6))],
        cln_circ=[[1, 0.5, 3.23e10]],
        ibound=ibound,
        strt=5.0,
        unitnumber=[71, 0, 72 if hd else 0, 0, 0, 0, 0, 0],
        **kw,
    )


def _flow_text(ws, free=True, hd=False):
    """CLN file written by FloPy without the option and with the option line
    added by hand: the part before the per-period records."""
    ws = Path(ws) / "flow_part"
    cln = _cln(_model(ws, free=free), hd=hd)
    cln.write_file()
    lines = Path(cln.fn_path).read_text().splitlines(keepends=True)
    assert lines[0].startswith("#") and not lines[1].startswith("OPTIONS")
    return lines[0] + "OPTIONS   TRANSIENT \n" + "".join(lines[1:])


def _load(path, free=True, ws=None):
    ml = _model(ws or Path(path).parent / "load", free=free)
    return MfUsgCln.load(str(path), ml)


def _write(cln):
    cln.write_file()
    return Path(cln.fn_path).read_text()


# ------------------------------------------------------------ no engine


@pytest.mark.parametrize("free", [True, False], ids=["free", "fixed"])
def test_cln_transient_written_as_engine_reads(function_tmpdir, free):
    """FloPy writes the counters and records of every period after STRT."""
    cln = _cln(_model(function_tmpdir, free=free), transient=True, transient_ibound=E1)
    assert _write(cln) == _flow_text(function_tmpdir, free) + E1_TEXT


@pytest.mark.parametrize("free", [True, False], ids=["free", "fixed"])
def test_cln_transient_flopy_form_loads_and_rewrites(function_tmpdir, free):
    """The file in the form FloPy writes loads and rewrites byte for byte."""
    text = _flow_text(function_tmpdir, free) + E1_TEXT
    path = function_tmpdir / "hand.cln"
    path.write_text(text)
    cln = _load(path, free)
    assert cln.transient
    assert cln.transient_ibound == _norm(E1)
    assert _write(cln) == text
    assert _load(cln.fn_path, free, ws=function_tmpdir / "re").transient_ibound == (
        _norm(E1)
    )


def test_cln_transient_hand_free_forms(function_tmpdir):
    """Other free forms the engine reads the same: CONSTANT, a missing
    counter (0), commas and tabs, comment lines before a node line, lower
    case keywords, a negative count (none), INTERNAL with ICNSTNT=0 (no
    multiplier, utl7u1.f :1018) and words after the HEAD value."""
    path = function_tmpdir / "hand.cln"
    path.write_text(_flow_text(function_tmpdir) + E1_HAND_FREE)
    cln = _load(path)
    assert cln.transient_ibound == _norm(E1)
    assert _write(cln) == _flow_text(function_tmpdir) + E1_TEXT


def test_cln_transient_hand_fixed_forms(function_tmpdir):
    """Fixed format through MfUsg.load: a blank counter line, blank fields
    (0), a fixed U1DINT control record on the CLN unit and a negative
    count."""
    ml = _model(function_tmpdir, free=False)
    _cln(ml)
    ml.write_input()
    (function_tmpdir / "m.cln").write_text(
        _flow_text(function_tmpdir, free=False) + E1_HAND_FIXED
    )
    m2 = MfUsg.load("m.nam", model_ws=str(function_tmpdir), check=False)
    cln = m2.get_package("CLN")
    assert cln.transient_ibound == _norm(E1)
    m2.change_model_ws(str(function_tmpdir / "re"))
    assert _write(cln) == _flow_text(function_tmpdir, free=False) + E1_TEXT


def test_cln_transient_api_forms_and_missing_periods(function_tmpdir):
    """Periods not given or empty are written as 0 0 0 (no change) and not
    kept; entries may be tuples or lists with numpy numbers; AVHEAD is case
    insensitive."""
    spd = {
        np.int64(2): {"ib0": np.array([3, 1]), "ib1": [], "ibm1": None},
        3: {"ib0": [], "ib1": None},
        4: {"ib1": [[np.int32(3), "avhead"], (1, np.float32(2.5))]},
    }
    cln = _cln(_model(function_tmpdir), transient=True, transient_ibound=spd)
    expected = {2: {"ib0": [3, 1]}, 4: {"ib1": [(3, "AVHEAD"), (1, 2.5)]}}
    assert cln.transient_ibound == expected
    assert isinstance(next(iter(cln.transient_ibound)), int)
    text = _write(cln)
    records = text[len(_flow_text(function_tmpdir)) :]
    assert records == (
        "         0         0         0\n"
        "         0         0         0\n"
        "         2         0         0\n"
        "INTERNAL  1  (FREE)  -1\n"
        " 3 1\n"
        "         0         0         0\n"
        "         0         2         0\n"
        "         3 AVHEAD\n"
        "         1 HEAD 2.5\n"
        "         0         0         0\n"
    )
    assert _load(cln.fn_path, ws=function_tmpdir / "re").transient_ibound == expected


def test_cln_transient_empty_dict_writes_no_change(function_tmpdir):
    cln = _cln(_model(function_tmpdir), transient=True, transient_ibound={})
    assert _write(cln) == _flow_text(function_tmpdir) + (
        "         0         0         0\n" * NPER
    )


def test_cln_no_option_unchanged(function_tmpdir):
    """Without the option nothing is written after STRT and nothing is read."""
    cln = _cln(_model(function_tmpdir))
    text = _write(cln)
    assert "TRANSIENT" not in text
    assert text.endswith(cln.strt.get_file_entry())
    assert cln.transient_ibound is None
    assert _load(cln.fn_path, ws=function_tmpdir / "re").transient_ibound is None


def test_cln_transient_after_transport_data(function_tmpdir):
    """With BCT, the records follow the CLN transport data (mfusg.f :85
    before the stress-period loop)."""
    ml = _model(function_tmpdir)
    MfUsgBct(ml, itrnsp=1, mcomp=1, idisp=0, prsity=0.2, conc=1.0)
    cln = _cln(ml, transient=True, transient_ibound={1: {"ib0": [2]}}, conc=[3.0])
    text = _write(cln)
    tail = (
        cln.conc[0].get_file_entry()
        + "         0         0         0\n"
        + "         1         0         0\n"
        + U1D
        + " 2\n"
        + "         0         0         0\n" * (NPER - 2)
    )
    assert text.endswith(tail)
    ml2 = _model(function_tmpdir / "re")
    MfUsgBct(ml2, itrnsp=1, mcomp=1, idisp=0, prsity=0.2, conc=1.0)
    cln2 = MfUsgCln.load(cln.fn_path, ml2)
    assert cln2.transient_ibound == {1: {"ib0": [2]}}
    assert cln2.conc[0].array[0] == 3.0


# write_file: ValueError before the file is opened
WRITE_ERRORS = {
    "data_without_option": (
        {"transient": False, "transient_ibound": {0: {"ib0": [1]}}},
        "TRANSIENT",
    ),
    "option_without_data": ({"transient": True}, "transient_ibound"),
    "period_after_last": (
        {"transient": True, "transient_ibound": {NPER: {"ib0": [1]}}},
        "stress period",
    ),
    "negative_period": (
        {"transient": True, "transient_ibound": {-1: {"ib0": [1]}}},
        "stress period",
    ),
    "ib0_node_0": ({"transient": True, "transient_ibound": {0: {"ib0": [0]}}}, "1"),
    "ib0_node_4": ({"transient": True, "transient_ibound": {0: {"ib0": [4]}}}, "3"),
    "ib1_node_4": (
        {"transient": True, "transient_ibound": {0: {"ib1": [(4, 1.0)]}}},
        "3",
    ),
    "ibm1_node_0": (
        {"transient": True, "transient_ibound": {0: {"ibm1": [(0, 1.0)]}}},
        "1",
    ),
    "ib1_inactive_no_head": (
        {
            "transient": True,
            "transient_ibound": {0: {"ib0": [2]}, 2: {"ib1": [(2, None)]}},
        },
        "HEAD",
    ),
    "ibm1_inactive_no_head": (
        {
            "transient": True,
            "transient_ibound": {0: {"ib0": [2]}, 2: {"ibm1": [(2, None)]}},
        },
        "HEAD",
    ),
    "same_period_no_head": (
        {"transient": True, "transient_ibound": {1: {"ib0": [3], "ib1": [(3, None)]}}},
        "HEAD",
    ),
    "initial_ibound_0_no_head": (
        {
            "ibound": [1, 0, 1],
            "transient": True,
            "transient_ibound": {0: {"ibm1": [(2, None)]}},
        },
        "HEAD",
    ),
}


@pytest.mark.parametrize("case", list(WRITE_ERRORS))
def test_cln_transient_write_errors_before_opening(function_tmpdir, case):
    kw, match = WRITE_ERRORS[case]
    cln = _cln(_model(function_tmpdir), **kw)
    Path(cln.fn_path).write_text("SENTINEL\n")
    with pytest.raises(ValueError, match=match):
        cln.write_file()
    assert Path(cln.fn_path).read_text() == "SENTINEL\n"


def test_cln_transient_write_without_dis(function_tmpdir):
    ml = _model(function_tmpdir, dis=False)
    cln = _cln(ml, transient=True, transient_ibound={})
    Path(cln.fn_path).write_text("SENTINEL\n")
    with pytest.raises(ValueError, match="DIS"):
        cln.write_file()
    assert Path(cln.fn_path).read_text() == "SENTINEL\n"


def test_cln_transient_allowed_states(function_tmpdir):
    """No keyword is valid for a node that is active or prescribed head
    (IBOUNDKP not 0, cln2basu1.f :876, :958), including after an inactive
    node was given a head in an earlier period."""
    spd = {
        0: {"ibm1": [(1, None)]},
        1: {"ib1": [(1, None)], "ib0": [2]},
        2: {"ib1": [(2, "AVHEAD")]},
        3: {"ibm1": [(2, None)], "ib1": [(3, None)]},
    }
    cln = _cln(_model(function_tmpdir), transient=True, transient_ibound=spd)
    cln.write_file()


def test_cln_transient_tib_skips_state_check(function_tmpdir):
    """With a TIB package the engine may change CLN IBOUND too (GWF2TIB1RP
    uses global node numbers, glo2basu1.f :3777-3778, :3821-3823, called
    before CLN1RP, mfusg.f :156 and :203): the inactive-node check is not
    applied, the node range check is."""
    ml = _model(function_tmpdir)
    MfUsgTib(ml)
    spd = {0: {"ib0": [2]}, 2: {"ib1": [(2, None)]}}
    cln = _cln(ml, transient=True, transient_ibound=spd)
    cln.write_file()
    cln2 = _cln(ml, transient=True, transient_ibound={0: {"ib0": [4]}})
    with pytest.raises(ValueError, match="3"):
        cln2.write_file()


# CLN IBOUND read with INTERNAL ICNSTNT=0: U1DINT does not multiply
# (utl7u1.f 2.8.1:1018-1020; CLN IBOUND, cln2basu1.f :688), all nodes active;
# node 2 made active with no keyword in period 1, then the E1 records
IB_F0 = "INTERNAL 0 (FREE) -1\n1 1 1\n"
IB_F0_RECORDS = "0 1 0\n2\n" + E1_HAND_FREE[len("0 0 0\n") :]


def _ibound_f0_text(ws, hd=False):
    flow = _flow_text(ws, hd=hd)
    ib = [ln for ln in flow.splitlines(keepends=True) if "#ibound" in ln]
    assert len(ib) == 1
    return flow.replace(ib[0], IB_F0) + IB_F0_RECORDS


def test_cln_transient_ibound_factor0_load_rewrite(function_tmpdir):
    """A CLN IBOUND read with INTERNAL and factor 0 is the values as read:
    the inactive-node check passes and the IBOUND is rewritten with factor 0
    and the same values, which USG-T reads the same."""
    path = function_tmpdir / "hand.cln"
    path.write_text(_ibound_f0_text(function_tmpdir))
    cln = _load(path)
    expected = {0: {"ib1": [(2, None)]}, **_norm(E1)}
    assert cln.transient_ibound == expected
    lines = _write(cln).splitlines()
    i = [n for n, ln in enumerate(lines) if "#ibound" in ln]
    assert len(i) == 1
    assert lines[i[0]].split()[:4] == ["INTERNAL", "0", "(FREE)", "-1"]
    assert [ln.strip() for ln in lines[i[0] + 1 : i[0] + 4]] == ["1", "1", "1"]
    again = _load(cln.fn_path, ws=function_tmpdir / "again")
    assert again.transient_ibound == expected


CONSTRUCT_ERRORS = {
    "not_a_dict": ([{"ib0": [1]}], "dict"),
    "period_not_dict": ({0: [1]}, "dict"),
    "unknown_key": ({0: {"icb0": [1]}}, "icb0"),
    "bad_head_word": ({0: {"ib1": [(1, "HEADS")]}}, "AVHEAD"),
    "entry_not_pair": ({0: {"ib1": [(1, "HEAD", 2.0)]}}, "node, head"),
    "bad_head_value": ({0: {"ibm1": [(1, "x")]}}, "AVHEAD"),
    "period_not_integer": ({1.5: {"ib0": [1]}}, "integer"),
    "node_not_integer": ({0: {"ib0": [1.5]}}, "integer"),
    "node_bool": ({0: {"ib1": [(True, 1.0)]}}, "integer"),
    "head_bool": ({0: {"ib1": [(1, True)]}}, "AVHEAD"),
}


@pytest.mark.parametrize("case", list(CONSTRUCT_ERRORS))
def test_cln_transient_construction_errors(function_tmpdir, case):
    spd, match = CONSTRUCT_ERRORS[case]
    with pytest.raises(ValueError, match=match):
        _cln(_model(function_tmpdir), transient=True, transient_ibound=spd)


LOAD_ERRORS = {
    # the record of the last period is missing (cln2basu1.f :766, :970-972)
    "missing_period": (
        True,
        E1_TEXT.rsplit("         0         1         1\n", 1)[0],
        "6",
    ),
    "not_integer": (True, "0 0 x\n" + "0 0 0\n" * 5, "integer"),
    "comment_as_counters": (True, "# comment\n" + "0 0 0\n" * 6, "integer"),
    "eof_in_node_lines": (True, "0 0 0\n" * 5 + "0 2 0\n1 HEAD 1.0\n", "6"),
    # URDCOM skips a line only with '#' in column 1 (utl7u1.f 2.8.1:338)
    "comment_not_in_column_1": (
        True,
        "0 1 0\n  # not a comment\n2 HEAD 7.5\n" + "0 0 0\n" * 5,
        "integer",
    ),
    # fixed format: '2 HEAD 7.0' is not an I10 node field
    "fixed_free_node_line": (
        False,
        "         0         1         0\n2 HEAD 7.0\n" + "\n" * 5,
        "integer",
    ),
}


@pytest.mark.parametrize("case", list(LOAD_ERRORS))
def test_cln_transient_load_errors(function_tmpdir, case):
    free, records, match = LOAD_ERRORS[case]
    path = function_tmpdir / "hand.cln"
    path.write_text(_flow_text(function_tmpdir, free) + records)
    with pytest.raises(ValueError, match=match):
        _load(path, free)


@pytest.mark.parametrize("case", ["missing_period", "not_integer"])
def test_cln_transient_load_error_closes_file(function_tmpdir, case, monkeypatch):
    """A load that fails in the records closes the file it opened."""
    free, records, match = LOAD_ERRORS[case]
    path = function_tmpdir / "hand.cln"
    path.write_text(_flow_text(function_tmpdir, free) + records)
    ml = _model(function_tmpdir / "load", free=free)
    opened = []
    real_open = builtins.open

    def tracking_open(file, *args, **kwargs):
        handle = real_open(file, *args, **kwargs)
        opened.append(handle)
        return handle

    monkeypatch.setattr(builtins, "open", tracking_open)
    with pytest.raises(ValueError, match=match):
        MfUsgCln.load(str(path), ml)
    monkeypatch.undo()
    assert opened and all(handle.closed for handle in opened)


def test_cln_transient_load_error_keeps_caller_handle(function_tmpdir):
    """A load from a file handle of the caller that fails in the records
    does not close that handle."""
    free, records, match = LOAD_ERRORS["missing_period"]
    path = function_tmpdir / "hand.cln"
    path.write_text(_flow_text(function_tmpdir, free) + records)
    ml = _model(function_tmpdir / "load", free=free)
    with open(path) as handle:
        with pytest.raises(ValueError, match=match):
            MfUsgCln.load(handle, ml)
        assert not handle.closed


def test_cln_transient_head_without_value(function_tmpdir):
    """HEAD without a value is HEAD 0: URWORD reads a blank word as 0
    (utl7u1.f 2.8.1:100-106)."""
    path = function_tmpdir / "hand.cln"
    records = "0 1 0\n1 HEAD\n" + "0 0 0\n" * 5
    path.write_text(_flow_text(function_tmpdir) + records)
    assert _load(path).transient_ibound == {0: {"ib1": [(1, 0.0)]}}


@pytest.mark.parametrize(
    "control, value", [("INTERNAL 2", "1"), ("INTERNAL -1", "-2")], ids=["2", "-1"]
)
def test_cln_transient_nib0_factor(function_tmpdir, control, value):
    """U1DINT multiplies the inactive node list by a factor other than 0
    (utl7u1.f 2.8.1:1018-1020): node 2 in both cases."""
    path = function_tmpdir / "hand.cln"
    records = f"1 0 0\n{control} (FREE) -1\n{value}\n" + "0 0 0\n" * 5
    path.write_text(_flow_text(function_tmpdir) + records)
    assert _load(path).transient_ibound == {0: {"ib0": [2]}}


def test_cln_transient_counters_extra_words(function_tmpdir):
    """Free format: words after the three counters are not read (URWORD
    reads three words)."""
    path = function_tmpdir / "hand.cln"
    records = "0 1 0 these words are not read\n2 HEAD 7.5\n" + "0 0 0\n" * 5
    path.write_text(_flow_text(function_tmpdir) + records)
    assert _load(path).transient_ibound == {0: {"ib1": [(2, 7.5)]}}


def test_cln_transient_open_close_written_inline(function_tmpdir):
    """An inactive node list read with OPEN/CLOSE is written inline."""
    (function_tmpdir / "ib0.txt").write_text("3 2\n")
    records = "2 0 0\nOPEN/CLOSE ib0.txt 1 (FREE) -1\n" + "0 0 0\n" * 5
    path = function_tmpdir / "hand.cln"
    path.write_text(_flow_text(function_tmpdir) + records)
    ml = _model(function_tmpdir, free=True)
    cln = MfUsgCln.load(str(path), ml)
    assert cln.transient_ibound == {0: {"ib0": [3, 2]}}
    text = _write(cln)
    assert text.endswith(
        "         2         0         0\n"
        + U1D
        + " 3 2\n"
        + "         0         0         0\n" * 5
    )


def test_cln_transient_external_written_inline(function_tmpdir):
    """Inactive node lists read with EXTERNAL from a DATA unit of the name
    file, in two periods: each record reads the next lines of the unit, as
    U1DINT does; the lists are written inline."""
    ml = _model(function_tmpdir, free=True)
    _cln(ml)
    ml.write_input()
    ext = "EXTERNAL 80 1 (FREE) -1\n"
    records = "0 0 0\n1 0 0\n" + ext + "0 0 0\n" * 2 + "2 0 0\n" + ext + "0 0 0\n"
    (function_tmpdir / "m.cln").write_text(_flow_text(function_tmpdir) + records)
    (function_tmpdir / "ib0.dat").write_text("2\n3 1\n")
    nam = function_tmpdir / "m.nam"
    nam.write_text(nam.read_text() + "DATA  80  ib0.dat\n")
    m2 = MfUsg.load("m.nam", model_ws=str(function_tmpdir), check=False)
    cln = m2.get_package("CLN")
    assert cln.transient_ibound == {1: {"ib0": [2]}, 4: {"ib0": [3, 1]}}
    m2.change_model_ws(str(function_tmpdir / "re"))
    text = _write(cln)
    none = "         0         0         0\n"
    assert text.endswith(
        none
        + "         1         0         0\n"
        + U1D
        + " 2\n"
        + none * 2
        + "         2         0         0\n"
        + U1D
        + " 3 1\n"
        + none
    )
    assert "EXTERNAL" not in text
    reloaded = _load(Path(cln.fn_path), ws=function_tmpdir / "again")
    assert reloaded.transient_ibound == cln.transient_ibound


def test_cln_transient_fixed_blanks_ignored(function_tmpdir):
    """Fixed format reads I10 fields with blanks ignored, as USG-T does:
    '1 0 0' in the first field is NIB0 = 100 (with CONSTANT 2, node 2 a
    hundred times), a node field '    2     ' is 2."""
    records = "1 0 0\nCONSTANT 2\n" + "\n" + "         0         1\n    2     \n"
    path = function_tmpdir / "hand.cln"
    path.write_text(_flow_text(function_tmpdir, False) + records + "\n" * 3)
    cln = _load(path, free=False)
    assert cln.transient_ibound == {0: {"ib0": [2] * 100}, 2: {"ib1": [(2, None)]}}


def test_cln_transient_load_without_dis(function_tmpdir):
    path = function_tmpdir / "hand.cln"
    path.write_text(_flow_text(function_tmpdir) + E1_TEXT)
    ml = _model(function_tmpdir / "load", dis=False)
    with pytest.raises(ValueError, match="DIS"):
        MfUsgCln.load(str(path), ml)


# ------------------------------------------------------ engine (requires_usgt)


def _heads(data, cln):
    """(kper, values) of the head records: GW (unstructured header: first
    node, last node, layer) or CLN (NCLNNDS, 1, 1)."""
    out, off = [], 0
    while off < len(data):
        kper = struct.unpack_from("<i", data, off + 4)[0]
        a, b = struct.unpack_from("<ii", data, off + 32)
        n = a * b if cln else b - a + 1
        out.append((kper, np.array(struct.unpack_from(f"<{n}f", data, off + 44))))
        off += 44 + 4 * n
    return out


def _run(ml, cln_text=None):
    skip = ("CLN",) if cln_text is not None else ()
    ml.write_input(
        SelPackList=[p.name[0] for p in ml.packagelist if p.name[0] not in skip]
    )
    ws = Path(ml.model_ws)
    if cln_text is not None:
        (ws / "m.cln").write_text(cln_text)
    success, buff = ml.run_model(silent=True, report=True)
    assert success and any("normal termination" in str(b).lower() for b in buff)
    cln = _heads((ws / "m.clnhd").read_bytes(), cln=True)
    gw = _heads((ws / "m.hds").read_bytes(), cln=False)
    assert [k for k, _ in cln] == [k for k, _ in gw] == list(range(1, NPER + 1))
    return [c for _, c in cln], [g for _, g in gw]


def _flopy_run(ws, spd, free=True):
    ml = _model(ws, free=free, exe=USGT_EXE)
    _cln(ml, hd=True, transient=True, transient_ibound=spd)
    return _run(ml)


def _hand_run(ws, free=True):
    ml = _model(ws, free=free, exe=USGT_EXE)
    _cln(ml, hd=True)
    text = _flow_text(ws, free, hd=True) + (E1_HAND_FREE if free else E1_HAND_FIXED)
    return _run(ml, cln_text=text)


@requires_usgt
@pytest.mark.parametrize("free", [True, False], ids=["free", "fixed"])
def test_cln_transient_engine_flopy_equals_hand(function_tmpdir, free):
    """The FloPy file and the hand-written file give the same CLN and GW
    heads in every period; the records act as the data say."""
    cln, gw = _flopy_run(function_tmpdir / "flopy", E1, free)
    cln_h, gw_h = _hand_run(function_tmpdir / "hand", free)
    for a, b in zip(cln + gw, cln_h + gw_h):
        np.testing.assert_array_equal(a, b)
    # period 2: node 2 inactive (HNOFLO); period 5: node 3 inactive
    assert cln[1][1] == pytest.approx(HNOFLO) and cln[1][0] != pytest.approx(HNOFLO)
    assert cln[4][2] == pytest.approx(HNOFLO)
    # period 4: node 1 prescribed at 6.0
    assert cln[3][0] == pytest.approx(6.0)
    # period 6 differs from period 1 (node 2 prescribed with AVHEAD)
    assert not np.allclose(cln[5], cln[0])


@requires_usgt
def test_cln_transient_engine_sensitivity(function_tmpdir):
    """Making node 2 inactive in period 3 instead of period 2 changes the
    heads of period 2 and 3."""
    sens = dict(E1)
    sens[1] = {}
    sens[2] = {"ib0": [2], "ibm1": [(3, None)]}
    sens[3] = {"ib1": [(2, 7.0)], "ibm1": [(1, 6.0)]}
    cln, gw = _flopy_run(function_tmpdir / "e1", E1)
    cln_s, gw_s = _flopy_run(function_tmpdir / "sens", sens)
    assert not np.allclose(gw[1], gw_s[1]) and not np.allclose(cln[1], cln_s[1])
    assert cln_s[2][1] == pytest.approx(HNOFLO)
    np.testing.assert_array_equal(gw[0], gw_s[0])


@requires_usgt
def test_cln_transient_engine_ibound_factor0(function_tmpdir):
    """A hand-written file with the CLN IBOUND read with INTERNAL and factor
    0 runs; the file FloPy loads (with the name file, which keeps the CLN
    head unit) and rewrites gives the same heads."""
    ml = _model(function_tmpdir / "hand", exe=USGT_EXE)
    _cln(ml, hd=True)
    text = _ibound_f0_text(function_tmpdir / "hand", hd=True)
    cln_h, gw_h = _run(ml, cln_text=text)
    m2 = MfUsg.load("m.nam", model_ws=str(function_tmpdir / "hand"), check=False)
    m2.change_model_ws(str(function_tmpdir / "load"))
    rewritten = _write(m2.get_package("CLN"))
    ml2 = _model(function_tmpdir / "flopy", exe=USGT_EXE)
    _cln(ml2, hd=True)
    cln, gw = _run(ml2, cln_text=rewritten)
    for a, b in zip(cln + gw, cln_h + gw_h):
        np.testing.assert_array_equal(a, b)
    assert cln[1][1] == pytest.approx(HNOFLO)
