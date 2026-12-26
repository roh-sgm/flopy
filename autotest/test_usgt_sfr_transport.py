"""SFR data set 4g (CONCQ, CONCRUN, CONCPPT) as USG-Transport 2.8.1 reads it
(gwf2sfr7u1.f SGWF2SFR7RDSEG, mfusg.f).

- With BCT in the name file Iunitgwt = IUNIT(15) > 0 and NSOL = 1
  (mfusg.f:68, :107-108). For each segment, after data sets 6a-6c, 6d
  (ICALC 2, read when Kkper = 1 or ISFROPT <= 1) and 6e (ICALC 4), the
  engine reads one list-directed record: CONCQ CONCRUN CONCPPT when
  IUPSEG = 0, CONCRUN CONCPPT otherwise (gwf2sfr7u1.f:5691-5701), also with
  MCOMP = 2. Without BCT the record is not read.
- The TABFILES rows are read in period 1 after all the segments and their
  4g records (gwf2sfr7u1.f:1878-1882).
- The values are only echoed in the listing (SGWF2SFR7PRSEG,
  gwf2sfr7u1.f:6236-6262); with USG-T 2.8.1 and 2.7.0 (macOS arm64) they
  did not change heads or concentrations.

The SFR files are written by hand from the Fortran. The class under test is
the one of the MfUsg registry (``MfUsg().mfnam_packages["sfr"]``). The
executable tests compare the FloPy file with the hand-written file under the
same executable and assert only whether the run ended normally, never the
text of a read error.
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
    MfUsgDisU,
    MfUsgLpf,
    MfUsgOc,
    MfUsgSms,
)
from flopy.modflow import ModflowChd, ModflowSfr2

NPER = 3

# ---------------------------------------------------------------------------
# hand-written SFR files (gwf2sfr7u1.f SGWF2SFR7RDSEG, :5407-5720)
# ---------------------------------------------------------------------------

_HEAD = "# hand-written SFR (gwf2sfr7u1.f SGWF2SFR7RDSEG, USG-T 2.8.1)"
_C1 = "3 2 0 0 86400.0 0.0001 0 0"
_REACHES = ("1 2 2 1 1 100.0", "1 3 2 1 2 100.0", "1 3 3 2 1 100.0")
# DISU, 5x5 cells in one layer: node = 5 * (row - 1) + column
_REACHES_NODE = ("7 1 1 100.0", "12 1 2 100.0", "13 2 1 100.0")
# data sets 6a, 6b, 6c (ISFROPT 0, ICALC 1); segment 2 is a diversion of 1
_SEG1 = ("1 1 0 0 500.0 0.0 0.0 0.0 0.03", "1.0 1.0 6.0 5.0", "1.0 1.0 5.5 5.0")
_SEG2 = ("2 1 0 1 0 50.0 0.0 0.0 0.0 0.03", "1.0 1.0 5.8 3.0", "1.0 1.0 5.4 3.0")
# data set 6d (8-point cross section)
_XSEC = (
    "0.0 10.0 20.0 30.0 40.0 50.0 60.0 70.0",
    "3.0 2.0 1.0 0.0 0.0 1.0 2.0 3.0",
)
# segment 1 under ISFROPT 0 for each ICALC: 6a, 6b, 6c, then 6d or 6e
_SEG1_ICALC = {
    0: ("1 0 0 0 500.0 0.0 0.0 0.0", "1.0 1.0 6.0 5.0 0.5", "1.0 1.0 5.5 5.0 0.5"),
    1: _SEG1,
    2: ("1 2 0 0 500.0 0.0 0.0 0.0 0.03 0.05", "1.0 1.0 6.0", "1.0 1.0 5.5", *_XSEC),
    3: ("1 3 0 0 500.0 0.0 0.0 0.0 0.3 0.25 5.0 0.5", "1.0 1.0 6.0", "1.0 1.0 5.5"),
    4: (
        "1 4 0 0 3 500.0 0.0 0.0 0.0",
        "1.0 1.0 6.0",
        "1.0 1.0 5.5",
        "10.0 100.0 1000.0",
        "0.5 1.0 2.0",
        "3.0 5.0 8.0",
    ),
}
# RUNOFF and PPTSW > 0
_SEG1_RP = ("1 1 0 0 500.0 200.0 0.0 0.01 0.03", "1.0 1.0 6.0 5.0", "1.0 1.0 5.5 5.0")
_SEG2_RP = (
    "2 1 0 1 0 50.0 100.0 0.0 0.01 0.03",
    "1.0 1.0 5.8 3.0",
    "1.0 1.0 5.4 3.0",
)
# 4g records of segments 1 and 2 in periods 1 and 3
_G = ("10.0 2.0 3.0", "4.0 5.0")
_GB = ("99.0 77.0 55.0", "88.0 66.0")


def _sfr(
    seg1=_SEG1,
    seg2=_SEG2,
    g=_G,
    g3=_GB,
    *,
    seg1_p3=None,
    seg2_p3=None,
    opts=(),
    c1=_C1,
    reaches=_REACHES,
    tab=(),
    ds5_np=True,
):
    """SFR written by hand from SGWF2SFR7RDSEG: NSTRM = 3, NSS = 2. Period 1
    gives both segments, period 2 reuses them (ITMP = -1), period 3 gives
    them again (records seg1_p3 / seg2_p3, default seg1 / seg2). g / g3 are
    the 4g records of segments 1 and 2 in periods 1 and 3 (None: no 4g
    record). tab: TABFILES rows, after the segments of period 1. ds5_np adds
    a fourth field to data set 5 (not read with NSFRPAR = 0; FloPy writes
    four fields)."""
    seg1_p3 = seg1 if seg1_p3 is None else seg1_p3
    seg2_p3 = seg2 if seg2_p3 is None else seg2_p3
    tail = " 0" if ds5_np else ""
    lines = [_HEAD, *opts, c1, *reaches, "2 0 0" + tail]
    for rec, g4 in ((seg1, g[0]), (seg2, g[1])):
        lines += [*rec, *([] if g4 is None else [g4])]
    lines += [*tab, "-1 0 0" + tail, "2 0 0" + tail]
    for rec, g4 in ((seg1_p3, g3[0]), (seg2_p3, g3[1])):
        lines += [*rec, *([] if g4 is None else [g4])]
    return "\n".join(lines) + "\n"


def _vals(rec, diversion):
    """conc_data entry of a 4g record: CONCQ is 0.0 for IUPSEG != 0."""
    values = [float(x) for x in rec.split()]
    return [0.0, *values] if diversion else values


def _expected(g=_G, g3=_GB):
    return {
        0: {1: _vals(g[0], False), 2: _vals(g[1], True)},
        2: {1: _vals(g3[0], False), 2: _vals(g3[1], True)},
    }


def _reaches(isfropt):
    """Data set 2 with REACHINPUT: STRTOP SLOPE STRTHICK STRHC1 for ISFROPT
    1-3, THTS THTI EPS for 2-3, UHC for 3; ISFROPT 4-5 as ISFROPT 0."""
    extra = {1: "", 2: " 0.3 0.2 3.5", 3: " 0.3 0.2 3.5 0.1"}.get(isfropt)
    if extra is None:
        return _REACHES
    tops = ("5.9", "5.7", "5.6")
    return tuple(f"{r} {t} 0.001 1.0 1.0{extra}" for r, t in zip(_REACHES, tops))


def _seg_icalc1(head, up, dn, width, isfropt, first):
    """6a, 6b, 6c of an ICALC 1 segment under ISFROPT 1-5 in period 1
    (first) or in a later period (RDSEG: ISFROPT 1 WIDTH; 2-3 WIDTH in
    period 1 only; 4-5 HCOND THICKM ELEVUPDN WIDTH THTS THTI EPS [UHC] in
    period 1, HCOND later)."""
    if isfropt == 1:
        return (head, width, width)
    if isfropt in (2, 3):
        return (head, width, width) if first else (head,)
    if not first:
        return (head, "1.0", "1.0")
    uz = " 0.3 0.2 3.5" + (" 0.1" if isfropt == 5 else "")
    return (head, f"1.0 1.0 {up} {width}{uz}", f"1.0 1.0 {dn} {width}{uz}")


def _isfropt_case(isfropt, seg1=None, seg1_p3=None):
    """REACHINPUT with ISFROPT 1-5; ICALC 1 unless seg1 says otherwise."""
    c1 = _C1 + f" {isfropt}" + (" 10 1 30" if isfropt > 1 else "")

    def segs(first):
        return (
            _seg_icalc1(_SEG1[0], "6.0", "5.5", "5.0", isfropt, first),
            _seg_icalc1(_SEG2[0], "5.8", "5.4", "3.0", isfropt, first),
        )

    s1, s2 = segs(True)
    s1_p3, s2_p3 = segs(False)
    return {
        "opts": ("REACHINPUT",),
        "c1": c1,
        "reaches": _reaches(isfropt),
        "seg1": s1 if seg1 is None else seg1,
        "seg2": s2,
        "seg1_p3": s1_p3 if seg1_p3 is None else seg1_p3,
        "seg2_p3": s2_p3,
    }


_H2 = _SEG1_ICALC[2][0]
_ROUNDTRIP = {f"icalc{c}": {"seg1": _SEG1_ICALC[c]} for c in range(5)}
_ROUNDTRIP.update(
    {
        "tabfiles": {
            "opts": ("REACHINPUT", "TABFILES 1 2"),
            "c1": _C1 + " 0",
            "tab": ("1 2 55",),
        },
        "iupseg_lake": {
            "seg2": ("2 1 0 -1 50.0 0.0 0.0 0.0 0.03", _SEG2[1], _SEG2[2]),
        },
        **{f"isfropt{k}": _isfropt_case(k) for k in range(1, 6)},
        # ISFROPT 2, ICALC 2: no 6b/6c, 6d in period 1 only
        "isfropt2_icalc2": _isfropt_case(2, seg1=(_H2, *_XSEC), seg1_p3=(_H2,)),
        # ISFROPT 5, ICALC 2: 6d in period 1 only, HCOND only later
        "isfropt5_icalc2": _isfropt_case(
            5,
            seg1=(
                _H2,
                "1.0 1.0 6.0 0.3 0.2 3.5 0.1",
                "1.0 1.0 5.5 0.3 0.2 3.5 0.1",
                *_XSEC,
            ),
            seg1_p3=(_H2, "1.0", "1.0"),
        ),
        "transroute": {"opts": ("TRANSROUTE",), "c1": _C1 + " 1 2 0.75 0.0001"},
        # NSTRM < 0 without keyword: ISFROPT 1 and IRTFLG in data set 1c
        "nstrm_negative": {
            **_isfropt_case(1),
            "opts": (),
            "c1": "-3 2 0 0 86400.0 0.0001 0 0 1 0",
        },
        "mcomp2": {},
    }
)


def _sfr_par():
    """NSFRPAR = 1, NPARSEG = 2: parameter P1 defines both
    segments with their 4g records; every period ITMP = 0 and NP = 1."""
    lines = [_HEAD, "3 2 1 2 86400.0 0.0001 0 0", *_REACHES, "P1 SFR 1.0 2"]
    lines += [*_SEG1, _G[0], *_SEG2, _G[1]]
    lines += ["0 0 0 1", "P1"] * NPER
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# data set 4g placement after SGWF2SFR7RDSEG (independent of mfsfr2.py)
# ---------------------------------------------------------------------------


def _numbers(line):
    """Leading numeric fields of a list-directed record (commas as blanks;
    the text after them is not read)."""
    out = []
    for tok in line.replace(",", " ").split():
        try:
            out.append(float(tok))
        except ValueError:
            break
    return out


def _reads_6bc(isfropt, icalc, kper):
    """Whether RDSEG reads data sets 6b and 6c of a segment (one record
    each, or none); kper is the zero-based period (Kkper - 1)."""
    if isfropt == 1:
        return icalc <= 1
    if isfropt in (2, 3):
        return icalc <= 0 or (icalc == 1 and kper == 0)
    return True  # ISFROPT 0, 4 and 5 read a record for every ICALC


def _walk(lines, nper, has_4g):
    """Follow the records of an SFR file as USG-T reads them with BCT and
    NSFRPAR = 0: options, 1c, NSTRM reaches, then per period data set 5 and
    ITMP segments (6a, 6b/6c, 6d when Kkper = 1 or ISFROPT <= 1, 6e, 4g),
    and the TABFILES rows after period 1. ITMP segments are read in period 1
    as FloPy does. Returns ([(kper, nseg, iupseg, line index of the 4g
    record)], index after the last record read); has_4g says whether the
    lines hold the 4g records or not."""
    i = 0
    while lines[i].lstrip().startswith("#"):
        i += 1
    words = []
    while not _numbers(lines[i]):
        words += lines[i].upper().split()
        i += 1
    numtab = int(words[words.index("TABFILES") + 1]) if "TABFILES" in words else 0
    c1 = _numbers(lines[i])
    i += 1
    nstrm = int(c1[0])
    isfropt = int(c1[8]) if ("REACHINPUT" in words or nstrm < 0) else 0
    i += abs(nstrm)
    spots = []
    for kper in range(nper):
        itmp = int(_numbers(lines[i])[0])
        i += 1
        for _ in range(max(itmp, 0)):
            a = _numbers(lines[i])
            i += 1
            nseg, icalc, iupseg = abs(int(a[0])), int(a[1]), int(a[3])
            if _reads_6bc(isfropt, icalc, kper):
                i += 2
            if icalc == 2 and (kper == 0 or isfropt <= 1):
                i += 2
            if icalc == 4:
                i += 3
            spots.append((kper, nseg, iupseg, i))
            if has_4g:
                i += 1
        if kper == 0:
            i += numtab
    return spots, i


def _g_values(kper, nseg, iupseg):
    base = 1000.0 * kper + 10.0 * nseg
    values = [base + 0.25, base + 0.5, base + 0.75]
    return values if iupseg == 0 else values[1:]


def _insert_4g(text, nper):
    """Text with a 4g record after the last record of every segment, and
    the conc_data that it gives ({kper: {nseg: [concq, concrun, concppt]}},
    CONCQ = 0.0 for IUPSEG != 0)."""
    lines = text.splitlines()
    spots, _ = _walk(lines, nper, has_4g=False)
    out = list(lines)
    inserted = {}
    for kper, nseg, iupseg, pos in reversed(spots):
        values = _g_values(kper, nseg, iupseg)
        out.insert(pos, " ".join(repr(v) for v in values))
        inserted.setdefault(kper, {})[nseg] = [0.0, *values] if iupseg != 0 else values
    return "\n".join(out) + "\n", inserted


def _read_4g(text, nper):
    """4g records of a file that has them: ({kper: {nseg: values}}, index
    after the last record read, number of lines)."""
    lines = text.splitlines()
    spots, end = _walk(lines, nper, has_4g=True)
    found = {}
    for kper, nseg, _, pos in spots:
        found.setdefault(kper, {})[nseg] = [float(x) for x in lines[pos].split()]
    return found, end, len(lines)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _sfr_cls():
    """The SFR class of the MfUsg registry (the base keeps ModflowSfr2)."""
    return MfUsg().mfnam_packages["sfr"]


def _quiet(func, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return func(*args, **kwargs)


def _write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="ascii")
    return path


def _model(ws, bct=True, mcomp=1, nlay=1, nrow=5, ncol=5, nper=NPER):
    """Structured MfUsg with MfUsgDis only, and BCT (IDISP = 1 with
    MCOMP = 2) when bct."""
    ws = Path(ws)
    ws.mkdir(parents=True, exist_ok=True)
    m = MfUsg(modelname="p", model_ws=str(ws), structured=True)
    MfUsgDis(
        m,
        nlay=nlay,
        nrow=nrow,
        ncol=ncol,
        delr=100.0,
        delc=100.0,
        top=10.0,
        botm=[0.0 - k for k in range(nlay)],
        nper=nper,
        perlen=100.0,
        nstp=5,
        steady=False,
    )
    if bct:
        _quiet(MfUsgBct, m, mcomp=mcomp, itvd=0, idisp=int(mcomp > 1), prsity=0.2)
    return m


def _conc(sfr):
    return {
        int(k): {int(s): [float(x) for x in v] for s, v in d.items()}
        for k, d in sfr.conc_data.items()
    }


def _segment_data(cls, icalc1):
    """Segment 1 (ICALC icalc1, IUPSEG 0) and segment 2 (ICALC 1, diversion
    of segment 1), as _SEG1 / _SEG2."""
    sd = cls.get_empty_segment_data(2)
    sd["nseg"] = [1, 2]
    sd["icalc"] = [icalc1, 1]
    sd["outseg"] = 0
    sd["iupseg"] = [0, 1]
    sd["flow"] = [500.0, 50.0]
    sd["roughch"] = 0.03
    if icalc1 == 2:
        sd["roughbk"] = [0.05, 0.0]
    sd["hcond1"] = 1.0
    sd["thickm1"] = 1.0
    sd["elevup"] = [6.0, 5.8]
    sd["width1"] = [5.0, 3.0]
    sd["hcond2"] = 1.0
    sd["thickm2"] = 1.0
    sd["elevdn"] = [5.5, 5.4]
    sd["width2"] = [5.0, 3.0]
    return sd


def _authored(m, icalc1=2, conc=None):
    """SFR built with the registry class: the reaches and segments of the
    hand-written files, periods 1 and 3 given, period 2 reused. conc is
    assigned to conc_data after construction."""
    cls = _sfr_cls()
    rd = cls.get_empty_reach_data(3)
    rd["k"] = 0
    rd["i"] = [1, 2, 2]
    rd["j"] = [1, 1, 2]
    rd["iseg"] = [1, 1, 2]
    rd["ireach"] = [1, 2, 1]
    rd["rchlen"] = 100.0
    xsec = [[float(x) for x in s.split()] for s in _XSEC]
    sfr = cls(
        m,
        nstrm=3,
        nss=2,
        const=86400.0,
        dleak=0.0001,
        reach_data=rd,
        segment_data={k: _segment_data(cls, icalc1) for k in (0, 2)},
        channel_geometry_data={k: {1: xsec} for k in (0, 2)} if icalc1 == 2 else None,
        dataset_5={0: [2, 0, 0, 0], 1: [-1, 0, 0, 0], 2: [2, 0, 0, 0]},
    )
    if conc is not None:
        sfr.conc_data = conc
    return sfr


_SCALARS = (
    "nstrm",
    "nss",
    "nsfrpar",
    "nparseg",
    "const",
    "dleak",
    "ipakcb",
    "istcb2",
    "isfropt",
    "nstrail",
    "isuzn",
    "nsfrsets",
    "irtflg",
    "numtim",
    "weight",
    "flwtol",
    "reachinput",
    "transroute",
    "tabfiles",
)


def _same_rec(a, b, what):
    assert a.dtype.names == b.dtype.names, what
    for name in b.dtype.names:
        np.testing.assert_array_equal(a[name], b[name], err_msg=f"{what}.{name}")


def _assert_same(a, b):
    """The two SFR packages hold the same data, field by field."""
    for name in _SCALARS:
        assert getattr(a, name) == getattr(b, name), name
    _same_rec(a.reach_data, b.reach_data, "reach_data")
    assert sorted(a.segment_data) == sorted(b.segment_data)
    for k in b.segment_data:
        _same_rec(a.segment_data[k], b.segment_data[k], f"segment_data[{k}]")
    assert {k: list(v) for k, v in a.dataset_5.items()} == {
        k: list(v) for k, v in b.dataset_5.items()
    }
    assert a.channel_geometry_data == b.channel_geometry_data
    assert a.channel_flow_data == b.channel_flow_data
    assert a.tabfiles_dict == b.tabfiles_dict


def _pairs(sfr):
    """(kper, nseg) of the segments that segment_data holds."""
    return {
        (int(k), int(s))
        for k, sd in sfr.segment_data.items()
        if sfr.dataset_5[k][0] > 0
        for s in sd.nseg
    }


def _restrict(conc, pairs):
    out = {}
    for k, d in conc.items():
        kept = {s: v for s, v in d.items() if (k, s) in pairs}
        if kept:
            out[k] = kept
    return out


def _records(text):
    """(sorted option words, numeric records) of an SFR file: comment lines
    left out, the option lines (first field not a number) as lowercase
    words, every other line as a list of numbers."""
    opts, rows = [], []
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        toks = s.split()
        if not rows and not _numbers(s):
            opts += [t.lower() for t in toks]
            continue
        rows.append([float(t) for t in toks])
    return sorted(opts), rows


def _dis_dims(path):
    """NLAY NROW NCOL NPER of a DIS file."""
    for ln in Path(path).read_text(encoding="ascii").splitlines():
        if ln.strip() and not ln.lstrip().startswith("#"):
            return [int(x) for x in ln.split()[:4]]
    raise AssertionError(f"no data in {path}")


# upstream SFR files: id -> (folder in examples/data, SFR file, DIS file)
_UPSTREAM = {
    f"sfrtest{i}{c}": ("sfr_test", f"sfrtest{i}{c}.sfr", "sfrtest.dis")
    for i in range(6)
    for c in range(5)
}
_UPSTREAM.update(
    {
        "test1ss": ("mf2005_test", "test1ss.sfr", "test1ss.dis"),
        "test1tr": ("mf2005_test", "test1tr.sfr", "test1tr.dis"),
        "testsfr2": ("mf2005_test", "testsfr2.sfr", "testsfr2.dis"),
        "testsfr2_tab_icalc1": (
            "mf2005_test",
            "testsfr2_tab_ICALC1.sfr",
            "testsfr2_tab.dis",
        ),
        "testsfr2_tab_icalc2": (
            "mf2005_test",
            "testsfr2_tab_ICALC2.sfr",
            "testsfr2_tab.dis",
        ),
        "l2a_2k": ("mf2005_test", "l2a_2k.sfr", "l2a_2k.dis"),
    }
)
# ISFROPT 2-3, ICALC 1, more than two periods: upstream ModflowSfr2.load
# reads 6b/6c in period 2 (mfsfr2.py:942) and keeps fewer periods
_H1 = ("sfrtest21", "sfrtest31")


def _freyberg(example_data_path, bct):
    """freyberg_usg (DISU) with only the DISU loaded; BCT added when bct."""
    m = _quiet(
        MfUsg.load,
        "freyberg.usg.nam",
        model_ws=str(example_data_path / "freyberg_usg"),
        load_only=["DISU"],
        check=False,
    )
    if bct:
        _quiet(MfUsgBct, m, mcomp=1, itvd=0, idisp=0, prsity=0.2)
    return m


def _upstream_model(example_data_path, ws, case, bct):
    """(model, SFR file) of an upstream case: an MfUsg with an MfUsgDis of
    the dimensions and periods of the original DIS, or freyberg_usg."""
    if case == "freyberg_usg":
        src = example_data_path / "freyberg_usg" / "freyberg.usg.sfr"
        return _freyberg(example_data_path, bct), src
    folder, sfr, dis = _UPSTREAM[case]
    nlay, nrow, ncol, nper = _dis_dims(example_data_path / folder / dis)
    m = _model(ws, bct=bct, nlay=nlay, nrow=nrow, ncol=ncol, nper=nper)
    return m, example_data_path / folder / sfr


def _nam_units(m):
    """Unit numbers of the name file that the model writes."""
    m.write_name_file()
    text = (Path(m.model_ws) / m.namefile).read_text(encoding="ascii")
    units = set()
    for ln in text.splitlines():
        t = ln.split()
        if len(t) >= 2 and not t[0].startswith("#") and t[1].lstrip("-").isdigit():
            units.add(abs(int(t[1])))
    return units


# ---------------------------------------------------------------------------
# registry, load and write without executable
# ---------------------------------------------------------------------------


def test_sfr_registry_class():
    cls = _sfr_cls()
    assert issubclass(cls, ModflowSfr2)
    assert cls is not ModflowSfr2
    assert cls.__name__ == "MfUsgSfr"


def test_sfr_4g_load_hand(function_tmpdir):
    """A file by hand (segment 2 a diversion, period 2 reused, period 3 with
    other values) loaded by MfUsg.load with BCT: conc_data as in the file;
    the other data as the file without 4g loaded by ModflowSfr2 without
    BCT."""
    ws = Path(function_tmpdir)
    _full_model(ws / "bct")
    _set_sfr(ws / "bct", _sfr())
    m = _quiet(MfUsg.load, "p.nam", model_ws=str(ws / "bct"), check=False)
    sfr = m.get_package("SFR")
    assert _conc(sfr) == _expected()
    m_ref = _model(ws / "ref", bct=False)
    path = _write(ws / "ref" / "no4g.sfr", _sfr(g=(None, None), g3=(None, None)))
    ref = _quiet(ModflowSfr2.load, str(path), m_ref)
    _assert_same(sfr, ref)


@pytest.mark.parametrize("case", list(_ROUNDTRIP))
def test_sfr_4g_roundtrip(function_tmpdir, case):
    """Load with BCT and write: the written file has the records of the
    hand-written file, value by value, with the 4g records in place."""
    ws = Path(function_tmpdir)
    text = _sfr(**_ROUNDTRIP[case])
    path = _write(ws / "hand.sfr", text)
    m = _model(ws / "m", bct=True, mcomp=2 if case == "mcomp2" else 1)
    sfr = _quiet(_sfr_cls().load, str(path), m)
    assert _conc(sfr) == _expected()
    out = ws / "out" / "p.sfr"
    out.parent.mkdir()
    _quiet(sfr.write_file, filename=str(out))
    opts_h, rows_h = _records(text)
    opts_w, rows_w = _records(out.read_text(encoding="ascii"))
    assert opts_w == opts_h
    assert len(rows_w) == len(rows_h), (len(rows_w), len(rows_h))
    for n, (rw, rh) in enumerate(zip(rows_w, rows_h)):
        assert rw == pytest.approx(rh, rel=1e-6, abs=1e-12), (n, rw, rh)


@pytest.mark.parametrize("case", [*_UPSTREAM, "freyberg_usg"])
def test_sfr_4g_differential(function_tmpdir, example_data_path, case):
    """With BCT: an upstream SFR file with 4g records inserted after
    SGWF2SFR7RDSEG loads with BCT into the same package as the original
    loaded by ModflowSfr2 without BCT; conc_data holds the inserted values
    (for sfrtest21 and sfrtest31, those of the periods that ModflowSfr2
    keeps)."""
    ws = Path(function_tmpdir)
    m_bct, src = _upstream_model(example_data_path, ws / "bct", case, bct=True)
    m_ref, _ = _upstream_model(example_data_path, ws / "ref", case, bct=False)
    text, inserted = _insert_4g(src.read_text(encoding="ascii"), m_ref.nper)
    assert inserted
    path = _write(ws / "with4g.sfr", text)
    got = _quiet(_sfr_cls().load, str(path), m_bct)
    ref = _quiet(ModflowSfr2.load, str(src), m_ref)
    _assert_same(got, ref)
    expected = _restrict(inserted, _pairs(ref))
    if case not in _H1:
        assert expected == inserted
    assert _conc(got) == expected


def test_sfr_4g_upstream_period_limit(function_tmpdir, example_data_path):
    """sfrtest21 (ISFROPT 2, ICALC 1, three periods) with 4g records and
    BCT loads without error; conc_data keeps only the pairs of
    segment_data, which upstream reads for periods 1 and 2; it writes."""
    ws = Path(function_tmpdir)
    m_bct, src = _upstream_model(example_data_path, ws / "bct", "sfrtest21", True)
    m_ref, _ = _upstream_model(example_data_path, ws / "ref", "sfrtest21", False)
    text, inserted = _insert_4g(src.read_text(encoding="ascii"), NPER)
    assert sorted(inserted) == [0, 1, 2]
    path = _write(ws / "with4g.sfr", text)
    got = _quiet(_sfr_cls().load, str(path), m_bct)
    ref = _quiet(ModflowSfr2.load, str(src), m_ref)
    _assert_same(got, ref)
    assert sorted(ref.segment_data) == [0, 1]
    assert _conc(got) == {k: inserted[k] for k in (0, 1)}
    out = ws / "out" / "p.sfr"
    out.parent.mkdir()
    _quiet(got.write_file, filename=str(out))
    assert out.exists()


_NO_BCT_HAND = {
    "p1": _sfr(g=(None, None), g3=(None, None)),
    "p1_units": _sfr(
        g=(None, None), g3=(None, None), c1="3 2 0 0 86400.0 0.0001 50 60"
    ),
}


@pytest.mark.parametrize("case", ["freyberg_usg", *_NO_BCT_HAND, *_UPSTREAM])
def test_sfr_no_bct_bytes(function_tmpdir, example_data_path, case):
    """Control (green in the base): without BCT the registry class and
    ModflowSfr2 load and write the same bytes (line ends normalized); the
    units that the SFR file names (ISTCB1 > 0, |ISTCB2| > 0) are in the
    name file."""
    ws = Path(function_tmpdir)
    cls = _sfr_cls()
    if case == "freyberg_usg":
        src_ws = example_data_path / "freyberg_usg"
        src = src_ws / "freyberg.usg.sfr"
        m_a = _quiet(MfUsg.load, "freyberg.usg.nam", model_ws=str(src_ws), check=False)
        sfr_a = m_a.get_package("SFR")
        assert type(sfr_a) is cls
        m_b = _freyberg(example_data_path, bct=False)
        m_a.change_model_ws(str(ws / "a"))
    else:
        if case in _NO_BCT_HAND:
            src = _write(ws / "hand.sfr", _NO_BCT_HAND[case])
            m_a, m_b = _model(ws / "a", bct=False), _model(ws / "b", bct=False)
        else:
            m_a, src = _upstream_model(example_data_path, ws / "a", case, bct=False)
            m_b, _ = _upstream_model(example_data_path, ws / "b", case, bct=False)
        sfr_a = _quiet(cls.load, str(src), m_a)
    sfr_b = _quiet(ModflowSfr2.load, str(src), m_b)
    out_a, out_b = ws / "out_a.sfr", ws / "out_b.sfr"
    _quiet(sfr_a.write_file, filename=str(out_a))
    _quiet(sfr_b.write_file, filename=str(out_b))
    text_a = out_a.read_text(encoding="ascii")
    assert text_a == out_b.read_text(encoding="ascii")
    cited = {abs(sfr_a.istcb2)} | ({sfr_a.ipakcb} if sfr_a.ipakcb > 0 else set())
    cited.discard(0)
    if case in ("freyberg_usg", "p1_units"):
        assert cited == {50, 60}
    assert cited <= _quiet(_nam_units, m_a), cited


@pytest.mark.parametrize("conc", [None, "values"], ids=["zeros", "values"])
def test_sfr_4g_authored(function_tmpdir, conc):
    """Registry class built in a model with BCT (segment 1 ICALC 2 with 6d,
    segment 2 a diversion): one 4g record per segment in each period with
    ITMP > 0, zeros without conc_data (3 or 2 values), else its values."""
    values = {
        0: {1: [1.5, 2.5, 3.5], 2: [0.0, 4.5, 5.5]},
        2: {1: [6.5, 7.5, 8.5], 2: [0.0, 9.5, 10.5]},
    }
    m = _model(function_tmpdir, bct=True)
    sfr = _authored(m, icalc1=2, conc=values if conc else None)
    _quiet(sfr.write_file)
    text = Path(sfr.fn_path).read_text(encoding="ascii")
    # heading, 1c, 3 reaches; per given period: data set 5, segment 1
    # (6a, 6b, 6c, two 6d, 4g) and segment 2 (6a, 6b, 6c, 4g); period 2: 5
    assert len(text.splitlines()) == 28
    found, end, nlines = _read_4g(text, NPER)
    assert end == nlines
    if conc:
        expected = {k: {1: d[1], 2: d[2][1:]} for k, d in values.items()}
    else:
        expected = {k: {1: [0.0] * 3, 2: [0.0] * 2} for k in (0, 2)}
    assert found == expected


_INVALID = {
    "length": {0: {1: [1.0, 2.0]}},
    "length_diversion": {0: {2: [4.0, 5.0]}},
    "length_long": {0: {1: [1.0, 2.0, 3.0, 4.0]}},
    "text": {0: {1: [1.0, "a", 3.0]}},
    "none": {0: {1: None}},
    "nan": {0: {1: [1.0, float("nan"), 3.0]}},
    "inf": {2: {2: [0.0, float("inf"), 1.0]}},
    "segment": {0: {3: [1.0, 2.0, 3.0]}},
    "period": {1: {1: [1.0, 2.0, 3.0]}},
}


@pytest.mark.parametrize("case", list(_INVALID))
def test_sfr_conc_data_invalid(function_tmpdir, case):
    """Each invalid conc_data raises ValueError before the file is opened:
    a new file is not created and an existing file keeps its bytes."""
    ws = Path(function_tmpdir)
    sfr = _authored(_model(ws / "m", bct=True), icalc1=2, conc=_INVALID[case])
    new = ws / "new"
    new.mkdir()
    target = new / "p.sfr"
    with pytest.raises(ValueError):
        _quiet(sfr.write_file, filename=str(target))
    assert not target.exists()
    old = _write(ws / "old" / "p.sfr", "# existing file\n")
    before = old.read_bytes()
    with pytest.raises(ValueError):
        _quiet(sfr.write_file, filename=str(old))
    assert old.read_bytes() == before


@pytest.mark.parametrize(
    "text",
    [
        _sfr(g=(None, None), g3=(None, None)),
        _sfr(g=("10.0", _G[1])),
        _sfr(g=(_G[0], None)),
        _sfr(g=(None, _G[1])),
    ],
    ids=["no_4g", "one_value", "no_4g_last_p1", "no_4g_first_p1"],
)
def test_sfr_4g_missing_rejected(function_tmpdir, text):
    """With BCT a file without its 4g records (USG-T 2.8.1 and 2.7.0 stop),
    with a 4g record of one value, or without the 4g record of one segment
    of period 1 (for the last one, data set 5 of the reused period 2 would
    be read as that record) is rejected with a ValueError that names the
    segment and the period."""
    ws = Path(function_tmpdir)
    path = _write(ws / "p.sfr", text)
    m = _model(ws / "m", bct=True)
    with pytest.raises(ValueError) as excinfo:
        _quiet(_sfr_cls().load, str(path), m)
    msg = str(excinfo.value)
    assert re.search(r"(?i)segment\D{0,20}\d+", msg), msg
    assert re.search(r"(?i)period\D{0,20}\d+", msg), msg


def test_sfr_4g_extra_numbers(function_tmpdir):
    """Numbers after those USG-T reads are not kept: a fourth number for
    IUPSEG = 0 and a third for a diversion."""
    ws = Path(function_tmpdir)
    path = _write(ws / "p.sfr", _sfr(g=("10.0 2.0 3.0 9.0", "4.0 5.0 6.0")))
    sfr = _quiet(_sfr_cls().load, str(path), _model(ws / "m", bct=True))
    assert _conc(sfr) == _expected()


def test_sfr_4g_digits(function_tmpdir):
    """Values with more than three significant digits keep every digit
    through write and load."""
    ws = Path(function_tmpdir)
    g = ("1.234567890123 2.5e-07 3.0", "4.000000001 123456.789")
    path = _write(ws / "p.sfr", _sfr(g=g))
    sfr = _quiet(_sfr_cls().load, str(path), _model(ws / "m", bct=True))
    assert _conc(sfr) == _expected(g=g)
    out = ws / "out" / "p.sfr"
    out.parent.mkdir()
    _quiet(sfr.write_file, filename=str(out))
    again = _quiet(_sfr_cls().load, str(out), _model(ws / "m2", bct=True))
    assert _conc(again) == _expected(g=g)


def test_sfr_bct_nsfrpar_rejected(function_tmpdir):
    """NSFRPAR > 0 with BCT is not supported."""
    ws = Path(function_tmpdir)
    path = _write(ws / "p.sfr", _sfr_par())
    m = _model(ws / "m", bct=True)
    with pytest.raises(NotImplementedError):
        _quiet(_sfr_cls().load, str(path), m)


def test_sfr_4g_load_misaligned(function_tmpdir):
    """ISFROPT 2, ICALC 1 and ITMP > 0 in period 2: ModflowSfr2.load reads
    6b and 6c there (upstream limit), so its segments do not line up with the 4g
    records; with BCT this is a ValueError, not a silent misread."""
    ws = Path(function_tmpdir)
    case = _isfropt_case(2)
    text = _sfr(**case)
    p2 = ["2 0 0 0", *case["seg1_p3"], _GB[0], *case["seg2_p3"], _GB[1]]
    assert text.count("-1 0 0 0\n") == 1
    path = _write(ws / "p.sfr", text.replace("-1 0 0 0", "\n".join(p2)))
    m = _model(ws / "m", bct=True)
    with pytest.raises(ValueError, match="do not line up"):
        _quiet(_sfr_cls().load, str(path), m)


def test_sfr_4g_write_misaligned(function_tmpdir):
    """ISFROPT 2 without REACHINPUT: ModflowSfr2.write_file leaves out 6b
    and 6c but data set 1c has no ISFROPT, so the file does not follow
    the SFR input; with BCT write_file raises ValueError."""
    ws = Path(function_tmpdir)
    sfr = _authored(_model(ws / "m", bct=True), icalc1=1)
    assert not sfr.reachinput
    sfr.isfropt = 2
    with pytest.raises(ValueError, match="does not line up"):
        _quiet(sfr.write_file, filename=str(ws / "p.sfr"))


def test_sfr_4g_load_no_dis(function_tmpdir):
    """With BCT and no DIS (model.nper == 0) load reads one stress period,
    as ModflowSfr2.load does."""
    ws = Path(function_tmpdir)
    path = _write(ws / "p.sfr", _sfr())
    m = _model(ws / "m", bct=True)
    m.remove_package("DIS")
    assert m.nper == 0
    sfr = _quiet(_sfr_cls().load, str(path), m)
    assert sfr.nper == 1
    assert sfr.conc_data == {0: _expected()[0]}


def test_sfr_conc_data_no_bct_warns(function_tmpdir):
    """Without BCT, conc_data gives a UserWarning when writing and no 4g
    record is written (the engine would not read it)."""
    ws = Path(function_tmpdir)
    sfr = _authored(_model(ws / "m", bct=False), icalc1=2)
    plain = ws / "plain.sfr"
    _quiet(sfr.write_file, filename=str(plain))
    sfr.conc_data = _expected()
    with_conc = ws / "with_conc.sfr"
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sfr.write_file(filename=str(with_conc))
    msgs = [str(x.message) for x in w if issubclass(x.category, UserWarning)]
    assert any("BCT" in s for s in msgs), msgs
    assert with_conc.read_text(encoding="ascii") == plain.read_text(encoding="ascii")


def test_sfr_renumber_conc_data(function_tmpdir):
    """renumber_segments() moves the conc_data keys with their segments."""
    m = _model(function_tmpdir, bct=True, nper=1)
    cls = _sfr_cls()
    rd = cls.get_empty_reach_data(3)
    rd["k"] = 0
    rd["i"] = 0
    rd["j"] = [0, 1, 2]
    rd["iseg"] = [1, 2, 3]
    rd["ireach"] = 1
    rd["rchlen"] = 100.0
    sd = cls.get_empty_segment_data(3)
    sd["nseg"] = [1, 2, 3]
    sd["icalc"] = 1
    sd["outseg"] = [0, 1, 2]  # 3 -> 2 -> 1 -> outlet: numbered upstream first
    sd["flow"] = [0.0, 0.0, 10.0]
    sd["roughch"] = 0.03
    sd["hcond1"] = sd["hcond2"] = 1.0
    sd["thickm1"] = sd["thickm2"] = 1.0
    sd["elevup"] = [6.0, 7.0, 8.0]
    sd["elevdn"] = [5.5, 6.5, 7.5]
    sd["width1"] = sd["width2"] = 5.0
    sfr = cls(m, nstrm=3, nss=3, reach_data=rd, segment_data={0: sd})
    original = {1: [1.0, 1.5, 1.75], 2: [2.0, 2.5, 2.75], 3: [3.0, 3.5, 3.75]}
    sfr.conc_data = {0: {s: list(v) for s, v in original.items()}}
    r = sfr.renumber_segments()
    assert r[1] != 1 and r[3] != 3
    assert _conc(sfr) == {0: {r[s]: v for s, v in original.items()}}
    # a conc_data segment that is not in the network: ValueError, and
    # neither segment_data nor conc_data changes
    sfr.conc_data[0][9] = [9.0, 9.5, 9.75]
    before = sfr.segment_data[0].copy()
    conc_before = _conc(sfr)
    with pytest.raises(ValueError, match="segment 9"):
        sfr.renumber_segments()
    assert np.array_equal(sfr.segment_data[0], before)
    assert _conc(sfr) == conc_before


def test_sfr_handles(function_tmpdir):
    """With BCT the handle of the caller stays open after load; load by path
    and write leave no SFR file open (only the ResourceWarnings that name
    these files are counted)."""
    ws = Path(function_tmpdir)
    cls = _sfr_cls()
    path = _write(ws / "p.sfr", _sfr())
    with open(path, encoding="ascii") as f:
        sfr = _quiet(cls.load, f, _model(ws / "m1", bct=True))
        assert not f.closed
    assert _conc(sfr) == _expected()
    out = ws / "out" / "q.sfr"
    out.parent.mkdir()
    m2 = _model(ws / "m2", bct=True)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ResourceWarning)
        sfr2 = cls.load(str(path), m2)
        sfr2.write_file(filename=str(out))
        del sfr2
        gc.collect()
    assert out.exists()
    names = (str(path), str(out))
    own = [
        str(x.message)
        for x in w
        if issubclass(x.category, ResourceWarning)
        and any(n in str(x.message) for n in names)
    ]
    assert not own, own


# ---------------------------------------------------------------------------
# executable tests (5x5 one-layer model)
# ---------------------------------------------------------------------------


def _disu_connections():
    """IAC and zero-based JA of 5x5 cells in one layer (node, then its
    neighbours in increasing order)."""
    iac, ja = [], []
    for r in range(5):
        for c in range(5):
            nbr = [(r - 1, c), (r, c - 1), (r, c + 1), (r + 1, c)]
            nodes = [5 * r + c]
            nodes += [5 * rr + cc for rr, cc in nbr if 0 <= rr < 5 and 0 <= cc < 5]
            iac.append(len(nodes))
            ja += nodes
    return np.array(iac), np.array(ja)


def _full_model(ws, mcomp=1, conc0=0.0, disu=False, sfr=None):
    """5x5 one-layer model, CHD h = 5 on the edges, three transient periods
    (perlen 100, nstp 5), BCT with MCOMP = mcomp (IDISP = 1 with MCOMP = 2)
    and initial concentration conc0, OC saving heads and concentrations.
    sfr(model) adds an SFR package before the files are written."""
    ws = Path(ws)
    ws.mkdir(parents=True)
    m = MfUsg(
        modelname="p",
        model_ws=str(ws),
        structured=not disu,
        exe_name=USGT_EXE or "mfusg",
    )
    tdis = {
        "nper": NPER,
        "perlen": [100.0] * NPER,
        "nstp": [5] * NPER,
        "steady": [False] * NPER,
    }
    cells = [(r, c) for r in range(5) for c in range(5) if r in (0, 4) or c in (0, 4)]
    if disu:
        iac, ja = _disu_connections()
        MfUsgDisU(
            m,
            nodes=25,
            nlay=1,
            njag=len(ja),
            iac=iac,
            ja=ja,
            ivsd=0,
            cl12=50.0,
            fahl=100.0,
            area=1.0e4,
            top=10.0,
            bot=0.0,
            **tdis,
        )
        ibound = np.ones(25, dtype=int)
        edge = [[5 * r + c, 5.0, 5.0] for r, c in cells]
    else:
        MfUsgDis(
            m,
            nlay=1,
            nrow=5,
            ncol=5,
            delr=100.0,
            delc=100.0,
            top=10.0,
            botm=0.0,
            **tdis,
        )
        ibound = np.ones((1, 5, 5), dtype=int)
        edge = [[0, r, c, 5.0, 5.0] for r, c in cells]
    MfUsgBas(m, ibound=ibound, strt=5.0)
    MfUsgLpf(m, laytyp=0, hk=1.0, ss=1.0e-4, sy=0.1)
    MfUsgSms(m, linmeth=1, mxiter=2000)
    ModflowChd(m, stress_period_data=dict.fromkeys(range(NPER), edge))
    MfUsgBct(m, mcomp=mcomp, itvd=0, idisp=int(mcomp > 1), prsity=0.2, conc=conc0)
    words = ["save head", "print budget", "save concentration"]
    MfUsgOc(m, stress_period_data={(k, 4): list(words) for k in range(NPER)})
    if sfr is not None:
        sfr(m)
    _quiet(m.write_input)
    return m


def _set_sfr(ws, text):
    """The hand-written SFR file as p.sfr, unit 40 in the name file."""
    _write(Path(ws) / "p.sfr", text)
    with open(Path(ws) / "p.nam", "a", encoding="ascii") as f:
        f.write("SFR 40 p.sfr\n")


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


def _rewrite(src, dst, conc=None):
    """MfUsg.load of src and write_input to dst; conc replaces conc_data."""
    m = _quiet(MfUsg.load, "p.nam", model_ws=str(src), check=False, exe_name=USGT_EXE)
    if conc is not None:
        m.get_package("SFR").conc_data = conc
    m.change_model_ws(str(dst))
    _quiet(m.write_input)
    return m


_ECHO_ROW = re.compile(r"^\s*(\d+)\s+(N/A|\S+)\s+(\S+)\s+(\S+)\s*$")


def _echo_4g(lst):
    """Rows of the solute block that SGWF2SFR7PRSEG writes after the segment
    data (gwf2sfr7u1.f:6236-6262), by stress period (one-based):
    [(segment, CONCQ or None for N/A, CONCRUN, CONCPPT)]."""
    parts = re.split(r"STRESS PERIOD NO\.\s+(\d+)", lst)
    echo = {}
    for num, text in zip(parts[1::2], parts[2::2]):
        start = text.find("SOLUTE No.")
        if start < 0:
            continue
        rows = []
        for ln in text[start:].splitlines()[1:]:
            if ln.strip().startswith("-"):
                break
            m = _ECHO_ROW.match(ln)
            if m:
                seg, q, r, p = m.groups()
                rows.append(
                    (int(seg), None if q == "N/A" else float(q), float(r), float(p))
                )
        echo[int(num)] = rows
    return echo


def _echo_expected(conc):
    """Echo rows of conc_data (segment 2 is a diversion: CONCQ N/A)."""
    return {
        k + 1: [(s, None if s == 2 else v[0], v[1], v[2]) for s, v in sorted(d.items())]
        for k, d in conc.items()
    }


def _check_echo(echo):
    """The echo holds periods 1 and 3 with two segments each."""
    assert sorted(echo) == [1, 3], echo
    assert [len(echo[k]) for k in (1, 3)] == [2, 2], echo


_ENGINE = {
    "p3": ({}, {}),
    "icalc2": ({"seg1": _SEG1_ICALC[2]}, {}),
    "mcomp2": ({}, {"mcomp": 2}),
    "runoff_pptsw": ({"seg1": _SEG1_RP, "seg2": _SEG2_RP}, {}),
    "disu": ({"reaches": _REACHES_NODE}, {"disu": True}),
}


@requires_usgt
@pytest.mark.parametrize("case", list(_ENGINE))
def test_sfr_4g_engine_rewrite(function_tmpdir, case):
    """Hand-written file (initial concentration 1.0) and its FloPy
    load + rewrite: same heads and concentration bytes and the same 4g echo
    per period and segment."""
    ws = Path(function_tmpdir)
    text_kw, model_kw = _ENGINE[case]
    _full_model(ws / "hand", conc0=1.0, **model_kw)
    _set_sfr(ws / "hand", _sfr(ds5_np=False, **text_kw))
    _rewrite(ws / "hand", ws / "rewritten")
    lst, h, c = _run(ws / "hand")
    lst_r, h_r, c_r = _run(ws / "rewritten")
    assert c
    echo, echo_r = _echo_4g(lst), _echo_4g(lst_r)
    _check_echo(echo)
    _check_echo(echo_r)
    assert echo == _echo_expected(_expected())
    assert echo_r == echo
    assert (h_r, c_r) == (h, c)


@requires_usgt
def test_sfr_4g_engine_sensitivity(function_tmpdir):
    """Other conc_data written by FloPy change the 4g echo and neither the
    heads nor the concentrations."""
    ws = Path(function_tmpdir)
    other = {
        0: {1: [7.0, 8.0, 9.0], 2: [0.0, 6.0, 4.0]},
        2: {1: [1.25, 2.5, 3.75], 2: [0.0, 5.25, 6.5]},
    }
    _full_model(ws / "hand", conc0=1.0)
    _set_sfr(ws / "hand", _sfr(ds5_np=False))
    _rewrite(ws / "hand", ws / "other", conc=other)
    lst, h, c = _run(ws / "hand")
    lst_o, h_o, c_o = _run(ws / "other")
    assert c
    echo, echo_o = _echo_4g(lst), _echo_4g(lst_o)
    _check_echo(echo)
    _check_echo(echo_o)
    assert echo_o == _echo_expected(other)
    assert echo_o != echo
    assert (h_o, c_o) == (h, c)


@requires_usgt
def test_sfr_4g_engine_authored(function_tmpdir):
    """SFR built with the registry class in the model with BCT ends normally
    and gives the heads and the 4g echo of the equivalent hand-written
    file."""
    ws = Path(function_tmpdir)
    _full_model(ws / "hand", conc0=1.0)
    _set_sfr(ws / "hand", _sfr(ds5_np=False))
    _full_model(
        ws / "flopy",
        conc0=1.0,
        sfr=lambda m: _authored(m, icalc1=1, conc=_expected()),
    )
    lst, h, _ = _run(ws / "hand")
    lst_f, h_f, _ = _run(ws / "flopy")
    echo, echo_f = _echo_4g(lst), _echo_4g(lst_f)
    _check_echo(echo)
    _check_echo(echo_f)
    assert echo_f == echo
    assert h_f == h
