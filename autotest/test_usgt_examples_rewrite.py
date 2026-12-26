"""USG-T examples run as given and as rewritten by FloPy.

Each example of examples/data/mfusg_transport is copied and run, loaded with
``MfUsg.load``, written to a new folder with ``write_input`` and run again
with the same engine on the same machine. The outputs of the two runs are
compared to each other; no output values are stored in the tests. Binary
layer records are compared header by header and value by value, other files
byte by byte. Exact equality was measured on macOS arm64 with USG-T 2.8.1
and 2.7.0: two runs of the same engine on the same data give the same REAL
values.

PENDING files must exist in both runs, but their values are not compared
until the writer keeps the digits it now drops. The examples in EXPOSED are
structured DIS grids with more than one layer and dispersion (on Windows the
official 2.8.1 binary may stop with "forrtl: error (65): floating invalid" in
GWT2BCT1VELCALC; that is an engine problem, not a regression); they are
compared but not used to show that a changed input changes the outputs.

The engine opens each name file entry with the name as written, so the copy of
an example takes the letter case of its name file (see _copy_example).

Without USGT_EXE only the tests of the comparison and of the version reader
run.
"""

import hashlib
import os
import re
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest

from autotest.conftest import get_example_data_path
from autotest.test_usg_transport_exe import _nam_listing, _usgt_run_report
from autotest.usgt_exe import USGT_EXE, requires_usgt
from flopy.mbase import run_model
from flopy.mfusg import MfUsg
from flopy.utils import Util2d

EXAMPLES = get_example_data_path() / "mfusg_transport"

# (id, example folder, name file). Ex4_Dual_Domain is left out: DPT writes the
# immobile concentration on its IDPTCON unit (33), FloPy does not claim that
# unit, so the rewritten name file keeps it with the path of the source folder
# and the rewritten run writes there. Claiming the unit is not enough to add
# the case back: the example folder ships DualDomain.CIM, and a file that is
# there before the run is not counted as an output.
CASES = [
    ("ex1-test1", "Ex1_1D", "BTN_Test1.nam"),
    ("ex1-test1-cn", "Ex1_1D", "BTN_Test1_C-N.nam"),
    ("ex1-test1-ups", "Ex1_1D", "BTN_Test1_UPS.nam"),
    ("ex1-test2", "Ex1_1D", "BTN_Test2.nam"),
    ("ex1-test3", "Ex1_1D", "BTN_Test3.nam"),
    ("ex1-test4", "Ex1_1D", "BTN_Test4.nam"),
    ("ex1-test5", "Ex1_1D", "BTN_Test5.nam"),
    ("ex2-adv", "Ex2_Radial_2D", "Radial_adv.nam"),
    ("ex2-dis", "Ex2_Radial_2D", "Radial_dis.nam"),
    ("ex3-conduit", "Ex3_CLN_Conduit/Conduit", "Conduit.nam"),
    ("ex3-dispersion", "Ex3_CLN_Conduit/Dispersion", "Conduit_Dispersion.nam"),
    ("ex3-nest", "Ex3_CLN_Conduit/Nest", "Conduit_Nest.nam"),
    ("ex5-henry", "Ex5_Henry", "Henry.nam"),
    ("ex6-heat", "Ex6_Stallman/Heat", "Stallman_Heat.nam"),
    ("ex6-solute", "Ex6_Stallman/Solute", "Stallman_Solute.nam"),
    ("ex6-solute-heat", "Ex6_Stallman/Solute_Heat", "Stallman.nam"),
    (
        "ex7-fracture",
        "Ex7_Matrix_Diffusion/DiscreteFracture",
        "USG_discrete_fracture.nam",
    ),
    ("ex7-multispecies", "Ex7_Matrix_Diffusion/Multispecies", "USG_Multispecies.nam"),
    ("ex7-sandtank", "Ex7_Matrix_Diffusion/SandTank", "usg_sand_tank.nam"),
    ("ex8-lake", "Ex8_Lake", "lak_usg_01.nam"),
    ("ex9-c1", "Ex9_PFAS/C1", "PFAS_C1.nam"),
    ("ex9-cp01", "Ex9_PFAS/Cp01", "PFAS_Cp01.nam"),
    ("ex9-cp1", "Ex9_PFAS/Cp1", "PFAS_Cp1.nam"),
    ("ex9-kd", "Ex9_PFAS/Kd", "PFAS_Kd.nam"),
    ("ex9-tracer", "Ex9_PFAS/Tracer", "PFAS.nam"),
]
CASE_IDS = [c[0] for c in CASES]

# Structured DIS grids with more than one layer and dispersion.
EXPOSED = {c for c in CASE_IDS if c.startswith("ex1-")} | {
    "ex3-conduit",
    "ex3-dispersion",
}

# Outputs of the original run only: FloPy writes ICLNCB -35 as 0 and keeps the
# unit 35 entry with the absolute path of the source folder; the file stays
# empty.
ONLY_ORIGINAL = {"ex3-dispersion": {"Conduit_Dispersion_CLN.CBB"}}

# Outputs of the rewritten run only: units FloPy adds.
ONLY_REWRITTEN = {
    "ex8-lake": {"lak_usg_01.con"},
    "ex7-sandtank": {"usg_sand_tank.cbc", "usg_sand_tank.afr"},
}

# Units of the rewritten name file whose path resolves outside its folder: the
# absolute path of the source folder. ex3: FloPy writes ICLNCB -35 as 0 and
# keeps unit 35; the engine leaves the file empty. A sentinel is written to
# each of them before the rewritten run.
OUTSIDE = {"ex3-conduit": {35}, "ex3-dispersion": {35}}

# Paired but not compared.
# ex6: BCT writes HTCONDW, RHOW and HTCAPW with three significant digits
# (mfusgbct.py, 4174 written 4.17e+03).
# ex7: the DISU TOP, read in double precision by the engine, is written with
# E15.6 (0.0000999999975 -> 1.000000E-04, 0.839999973774 -> 8.400000E-01).
PENDING = {
    "ex6-heat": {
        "Stallman_Heat.con",
    },
    "ex6-solute-heat": {
        "STALL TMPR.CON",
    },
    "ex7-fracture": {
        "USG_discrete_fracture001.con",
        "USG_discrete_fracture.bct_ccm",
    },
    "ex7-sandtank": {
        "usg_sand_tank001.con",
    },
}

# Compared files that the changed input does not alter: Stallman.con is empty
# in both runs (MULTIFILE writes the values elsewhere); the drawdown of Kd and
# Tracer is 1.0 everywhere and did not change with any change tried; the WEL
# budget of ex2 holds the given well rates.
UNCHANGED = {
    "ex2-adv": {"Radial_adv.cbw"},
    "ex2-dis": {"Radial_dis.cbw"},
    "ex6-solute-heat": {"Stallman.con"},
    "ex9-kd": {"PFAS_Kd.ddn"},
    "ex9-tracer": {"PFAS.ddn"},
}

SENTINEL = b"SENTINEL"


def _fold(names):
    return {n.casefold() for n in names}


# ------------------------------------------------------------ binary records

# KSTP, KPER, PERTIM, TOTIM, TEXT, N1, N2, ILAY (utl7u1.f ULASAV :2225-2251,
# ULASAVU :2879-2905)
_HEADER = struct.Struct("<2i2f16s3i")
_INT = struct.Struct("<i")


def _parse(data, layout, mode):
    """Records of the whole file, or None if it is not one of this kind."""
    marks = layout == "marks"
    pos, records = 0, []
    while pos < len(data):
        if marks:
            if data[pos : pos + 4] != _INT.pack(44):
                return None
            pos += 4
        if pos + 44 > len(data):
            return None
        kstp, kper, pertim, totim, text, n1, n2, ilay = _HEADER.unpack_from(data, pos)
        pos += 44
        n = n1 * n2 if mode == "S" else n2 - n1 + 1
        if n <= 0 or pos + 4 * n + (12 if marks else 0) > len(data):
            return None
        if marks:
            if data[pos : pos + 8] != _INT.pack(44) + _INT.pack(4 * n):
                return None
            pos += 8
        values = np.frombuffer(data, "<f4", n, pos)
        pos += 4 * n
        if marks:
            if data[pos : pos + 4] != _INT.pack(4 * n):
                return None
            pos += 4
        text = text.decode("ascii", "replace").rstrip()
        records.append((kstp, kper, text, n1, n2, ilay, pertim, totim, values))
    return records


def _read_records(path):
    """(layout, mode, records) of a binary layer-array file, or None.

    layout is "stream" or "marks" (4-byte record marks), mode "U" (N1 to N2)
    or "S" (N1 x N2); the first combination that reads the whole file wins.
    """
    data = Path(path).read_bytes()
    if not data:
        return None
    for layout in ("stream", "marks"):
        for mode in ("U", "S"):
            records = _parse(data, layout, mode)
            if records is not None:
                return layout, mode, records
    return None


def _write_records(path, records, layout, mode):
    """Write records (kstp, kper, text, n1, n2, ilay, pertim, totim, values)."""
    out = b""
    for kstp, kper, text, n1, n2, ilay, pertim, totim, values in records:
        assert len(values) == (n1 * n2 if mode == "S" else n2 - n1 + 1)
        head = _HEADER.pack(
            kstp, kper, pertim, totim, text.ljust(16).encode(), n1, n2, ilay
        )
        body = np.asarray(values, "<f4").tobytes()
        if layout == "marks":
            head = _INT.pack(44) + head + _INT.pack(44)
            body = _INT.pack(len(body)) + body + _INT.pack(len(body))
        out += head + body
    Path(path).write_bytes(out)


def _compare_file(a, b):
    """None if the two files are the same, else a short reason."""
    ra, rb = _read_records(a), _read_records(b)
    name = Path(a).name
    if ra is None or rb is None:
        if Path(a).read_bytes() == Path(b).read_bytes():
            return None
        return f"{name}: bytes differ"
    if ra[:2] != rb[:2]:
        return f"{name}: layout {ra[0]}/{ra[1]} vs {rb[0]}/{rb[1]}"
    if len(ra[2]) != len(rb[2]):
        return f"{name}: {len(ra[2])} records vs {len(rb[2])}"
    for i, (x, y) in enumerate(zip(ra[2], rb[2])):
        if x[:6] != y[:6]:
            return f"{name}: record {i} header {x[:6]} vs {y[:6]}"
        if x[6] != y[6]:
            return f"{name}: record {i} pertim {x[6]} vs {y[6]}"
        if x[7] != y[7]:
            return f"{name}: record {i} totim {x[7]} vs {y[7]}"
        if not np.array_equal(x[8], y[8], equal_nan=True):
            return f"{name}: record {i} values differ"
    return None


# ------------------------------------------------------------ two runs


def _entries(ws, nam):
    """(file type, unit, file name) of each entry of the name file."""
    for line in (Path(ws) / nam).read_text(errors="replace").splitlines():
        items = line.split(None, 2)
        if len(items) < 3 or items[0].startswith("#"):
            continue
        rest = items[2].strip()
        if rest[0] in "'\"":
            fname = rest[1 : rest.index(rest[0], 1)]
        else:
            fname = rest.split()[0]
        yield items[0], items[1], fname


def _data_entries(ws, nam):
    """({unit: name} inside ws, {unit: path} outside ws) of the DATA entries."""
    root = Path(ws).resolve()
    inside, outside = {}, {}
    for ftype, unit, fname in _entries(ws, nam):
        if not ftype.upper().startswith("DATA"):
            continue
        path = (root / fname).resolve()
        if path.is_relative_to(root):
            inside[int(unit)] = path.relative_to(root).as_posix()
        else:
            outside[int(unit)] = path
    return inside, outside


def _outputs(ws, nam, before):
    """{casefolded name: name} of the files written by the run, without LIST."""
    names = {p.name for p in Path(ws).iterdir() if p.is_file()} - set(before)
    out = {n.casefold(): n for n in names}
    listing = _nam_listing(ws, nam)
    if listing is not None:
        out.pop(listing.name.casefold(), None)
    return out


def _compare_runs(case_id, orig_ws, orig_nam, orig_before, rw_ws, rw_nam, rw_before):
    """(problems, compared): problems is empty when the runs agree; compared
    lists (original name, rewritten name, reason or None) of the pairs whose
    values are compared (not PENDING)."""
    problems, compared = [], []
    orig_out = _outputs(orig_ws, orig_nam, orig_before)
    rw_out = _outputs(rw_ws, rw_nam, rw_before)
    orig_data, _ = _data_entries(orig_ws, orig_nam)
    rw_data, rw_outside = _data_entries(rw_ws, rw_nam)
    expected = OUTSIDE.get(case_id, set())
    if set(rw_outside) != expected:
        problems.append(
            f"outside entries of the rewritten name file: units "
            f"{sorted(rw_outside)}, expected {sorted(expected)}"
        )

    pairs = []
    for unit in sorted(orig_data.keys() & rw_data.keys()):
        ka, kb = orig_data[unit].casefold(), rw_data[unit].casefold()
        if ka in orig_out and kb in rw_out:
            pairs.append((orig_out.pop(ka), rw_out.pop(kb)))
    for key in sorted(orig_out.keys() & rw_out.keys()):
        pairs.append((orig_out.pop(key), rw_out.pop(key)))

    for label, left, declared in (
        ("only in original", orig_out, ONLY_ORIGINAL),
        ("only in rewritten", rw_out, ONLY_REWRITTEN),
    ):
        expected = _fold(declared.get(case_id, set()))
        if set(left) != expected:
            problems.append(
                f"{label}: {sorted(left.values())}, expected {sorted(expected)}"
            )

    pending = _fold(PENDING.get(case_id, set()))
    for a, b in pairs:
        if a.casefold() in pending:
            continue
        why = _compare_file(Path(orig_ws) / a, Path(rw_ws) / b)
        compared.append((a, b, why))
        if why is not None:
            problems.append(why)
    return problems, compared


# ------------------------------------------------------------ comparison tests

_NAM = "LIST 7 t.lst\nDATA(BINARY) 30 t.hds\nDATA(BINARY) 40 t.cbc\n"
_CBC = b"not a record file\n"


def _records_u():
    v = np.arange(4, dtype=np.float32)
    return [
        [1, 1, "HEADU", 1, 4, 1, 1.0, 1.0, v],
        [1, 2, "HEADU", 1, 4, 1, 2.0, 2.0, v + 1],
    ]


def _records_s():
    v = np.arange(6, dtype=np.float32)
    return [
        [1, 1, "HEAD", 3, 2, 1, 1.0, 1.0, v],
        [1, 1, "HEAD", 3, 2, 2, 1.0, 1.0, v + 1],
    ]


def _synthetic(ws, records, layout="stream", mode="U", nam=_NAM, files=None):
    """A folder as after a run: name file, t.hds, t.cbc and other files
    (None leaves a file out). Returns (folder, names before the run)."""
    ws.mkdir()
    (ws / "t.nam").write_text(nam)
    _write_records(ws / "t.hds", records, layout, mode)
    for name, data in {"t.cbc": _CBC, **(files or {})}.items():
        if data is not None:
            (ws / name).write_bytes(data)
    return ws, {"t.nam"}


def _set(i, changes):
    """Edit that sets fields of record i."""

    def edit(records):
        for field, value in changes.items():
            records[i][field] = value

    return edit


# branch: (reason fragment, edit of the rewritten records)
_DETECT_RECORDS = {
    "kstp": ("header", _set(0, {0: 2})),
    "kper": ("header", _set(0, {1: 3})),
    "text": ("header", _set(1, {2: "CONCU"})),
    "dims": ("header", _set(0, {3: 2, 4: 5})),
    "ilay": ("header", _set(0, {5: 2})),
    "pertim": ("pertim", _set(1, {6: 2.5})),
    "totim": ("totim", _set(1, {7: 2.5})),
    "value": ("values", _set(1, {8: np.array([1, 2, 3, 9], np.float32)})),
    "missing-record": ("records", lambda r: r.pop()),
    "extra-record": ("records", lambda r: r.append(r[-1])),
}

# branch: (reason fragment, extra files of the original, rewritten arguments)
_DETECT_FILES = {
    "layout": ("layout", {}, {"layout": "marks"}),
    "missing-file": ("only in original", {}, {"files": {"t.cbc": None}}),
    "extra-file": ("only in rewritten", {}, {"files": {"t.extra": b"x"}}),
    "data-byte": ("bytes differ", {}, {"files": {"t.cbc": _CBC[:-1] + b"?"}}),
    "species-name": (
        "only in original",
        {"t CONC01.CON": b"c"},
        {"files": {"t CONC02.CON": b"c"}},
    ),
    "outside": ("outside", {}, {"nam": _NAM + "DATA 50 '{other}'\n"}),
}


@pytest.mark.parametrize("branch", [*_DETECT_RECORDS, *_DETECT_FILES])
def test_usgt_example_compare_detects(function_tmpdir, branch):
    records = _records_u()
    if branch in _DETECT_RECORDS:
        fragment, edit = _DETECT_RECORDS[branch]
        edit(records)
        orig_files, kwargs = {}, {}
    else:
        fragment, orig_files, kwargs = _DETECT_FILES[branch]
    if "nam" in kwargs:
        other = function_tmpdir / "other" / "x.dat"
        kwargs = {"nam": kwargs["nam"].format(other=other)}
    a, a_before = _synthetic(function_tmpdir / "a", _records_u(), files=orig_files)
    b, b_before = _synthetic(function_tmpdir / "b", records, **kwargs)
    problems, _ = _compare_runs("synthetic", a, "t.nam", a_before, b, "t.nam", b_before)
    assert any(fragment in p for p in problems), problems


# form: (layout, mode) of t.hds, or None for an empty t.hds
_ACCEPTS = {
    "stream-u": ("stream", "U"),
    "stream-s": ("stream", "S"),
    "marks-u": ("marks", "U"),
    "marks-s": ("marks", "S"),
    "empty": None,
    "unit-pair": ("stream", "U"),
}


@pytest.mark.parametrize("form", list(_ACCEPTS))
def test_usgt_example_compare_accepts(function_tmpdir, form):
    kinds = _ACCEPTS[form]
    if kinds is None:
        records, kinds = [], ("stream", "U")
    else:
        records = _records_s() if kinds[1] == "S" else _records_u()
    rw = {}
    if form == "unit-pair":  # same unit, different names
        rw = {
            "nam": _NAM.replace("t.cbc", "t.cbb"),
            "files": {"t.cbc": None, "t.cbb": _CBC},
        }
    a, a_before = _synthetic(function_tmpdir / "a", records, *kinds)
    b, b_before = _synthetic(function_tmpdir / "b", records, *kinds, **rw)
    found = _read_records(a / "t.hds")
    assert (found[:2] if found else None) == _ACCEPTS[form]
    problems, compared = _compare_runs(
        "synthetic", a, "t.nam", a_before, b, "t.nam", b_before
    )
    assert problems == []
    assert len(compared) == 2


# ------------------------------------------------------------ engine version

_VERSION = re.compile(r"Version\s+USG-TRANSPORT\s+VERSION\s+(\d+\.\d+\.\d+)")


def _engine_version(lines):
    """x.y.z of the USG-T banner (mfusg.f:44-47) in the engine output, or None."""
    for line in lines:
        match = _VERSION.search(line)
        if match:
            return match.group(1)
    return None


_BANNER = "                MODFLOW-USG GROUNDWATER FLOW AND TRANSPORT MODEL"


@pytest.mark.parametrize(
    "lines, expected",
    [
        pytest.param(
            [_BANNER, "            Version USG-TRANSPORT VERSION 2.8.1"],
            "2.8.1",
            id="usgt-2.8.1",
        ),
        pytest.param(
            [_BANNER, "            Version USG-TRANSPORT VERSION 2.7.0"],
            "2.7.0",
            id="usgt-2.7.0",
        ),
        pytest.param([_BANNER, "", " Normal termination"], None, id="no-version"),
        pytest.param(
            ["                                  MODFLOW-USG      ", "Version 1.4.00"],
            None,
            id="usg-1.4.00",
        ),
    ],
)
def test_usgt_engine_version_from_banner(lines, expected):
    assert _engine_version(lines) == expected


# ------------------------------------------------------------ engine runs


def _run(ws, nam):
    success, buff = run_model(USGT_EXE, nam, model_ws=str(ws), silent=True, report=True)
    assert success and any("normal termination" in b.lower() for b in buff), (
        _usgt_run_report(
            f"{nam}: no normal termination",
            ws,
            success,
            buff,
            _nam_listing(ws, nam),
        )
    )
    return buff


def _snapshot(folder):
    """{relative name: (size, sha256)} of all files in folder."""
    return {
        p.relative_to(folder).as_posix(): (
            p.stat().st_size,
            hashlib.sha256(p.read_bytes()).hexdigest(),
        )
        for p in sorted(Path(folder).rglob("*"))
        if p.is_file()
    }


def _names(folder):
    return {p.name for p in Path(folder).iterdir() if p.is_file()}


def _copy_example(sub, ws, nam):
    """Copy an example folder to ws. A file that the name file cites with
    another letter case than the one in the folder is copied under the cited
    name only: the engine opens the name as written, and on a file system that
    tells case apart it would not find the file. (Where case is ignored, both
    names are the same file.)"""
    source = EXAMPLES / sub
    cited = {}  # file of the folder: name as the name file cites it
    for _, _, fname in _entries(source, nam):
        folder = (source / fname).parent
        names = os.listdir(folder) if folder.is_dir() else []
        if Path(fname).name in names:
            continue
        for name in names:
            if name.casefold() == Path(fname).name.casefold():
                cited[folder / name] = fname
    shutil.copytree(
        source, ws, ignore=lambda d, names: [n for n in names if Path(d) / n in cited]
    )
    for path, fname in cited.items():
        shutil.copy2(path, ws / fname)
    return ws


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_usgt_example_copy_has_cited_names(function_tmpdir, case):
    """Each file of the example that the name file cites is in the copy with
    the letter case of the name file. Checked with os.listdir: os.path.exists
    ignores case on macOS and Windows."""
    case_id, sub, nam = case
    ws = _copy_example(sub, function_tmpdir / case_id, nam)
    assert _fold(os.listdir(ws)) == _fold(os.listdir(EXAMPLES / sub))
    for _, _, fname in _entries(ws, nam):
        source = EXAMPLES / sub / fname
        if source.parent.is_dir() and Path(fname).name.casefold() in _fold(
            os.listdir(source.parent)
        ):
            assert Path(fname).name in os.listdir((ws / fname).parent), fname


def _copy_and_run(tmp, case_id):
    """Copy one example to tmp/<id>, run it; (folder, name file, before, buff)."""
    _, sub, nam = next(c for c in CASES if c[0] == case_id)
    ws = _copy_example(sub, tmp / case_id, nam)
    before = _names(ws)
    return ws, nam, before, _run(ws, nam)


def _original_and_rewrite(tmp, case, mutate=None):
    """Run the example and its FloPy rewrite; the arguments of _compare_runs
    after the case id."""
    case_id, sub, nam = case
    original = _copy_example(sub, tmp / "original", nam)
    orig_before = _names(original)
    _run(original, nam)
    snap = _snapshot(original)

    ml = MfUsg.load(nam, model_ws=str(original), check=False)
    if mutate is not None:
        mutate(ml)
    rewritten = tmp / "rewritten"
    ml.change_model_ws(str(rewritten))
    ml.write_input()
    rw_before = _names(rewritten)
    assert _snapshot(original) == snap, "FloPy wrote into the original folder"

    _, outside = _data_entries(rewritten, ml.namefile)
    for unit in OUTSIDE.get(case_id, set()):
        assert outside[unit].is_relative_to(original.resolve()), outside[unit]
        outside[unit].write_bytes(SENTINEL)
    snap = _snapshot(original)

    _run(rewritten, ml.namefile)
    assert _snapshot(original) == snap, "the rewritten run wrote into the original"
    return original, nam, orig_before, rewritten, ml.namefile, rw_before


@requires_usgt
@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_usgt_example_rewrite_same_outputs(function_tmpdir, case):
    problems, _ = _compare_runs(case[0], *_original_and_rewrite(function_tmpdir, case))
    assert problems == [], "\n".join(problems)


def _scale_every_other(model, u3d, factor):
    """Multiply every other node of each layer of a Util3d by factor."""
    for k, u in enumerate(u3d.util_2ds):
        values = np.array(u.array, dtype=float).reshape(-1)
        values[::2] *= factor
        u3d.util_2ds[k] = Util2d(
            model, u.shape, u.dtype, values.reshape(u.shape), u.name
        )


def _mutate(ml):
    """CHD heads +1 (heads), K x2 on every other node (flows), porosity x1.5
    (concentrations). A uniform CHD shift alone leaves the flows unchanged."""
    chd = ml.get_package("CHD")
    if chd is not None:
        for ra in chd.stress_period_data.data.values():
            if hasattr(ra, "dtype"):
                ra["shead"] += 1.0
                ra["ehead"] += 1.0
    if ml.get_package("LPF") is not None:
        _scale_every_other(ml, ml.lpf.hk, 2.0)
        _scale_every_other(ml, ml.lpf.vka, 2.0)
    else:
        bcf = ml.get_package("BCF6")
        _scale_every_other(ml, bcf.hy, 2.0)
        _scale_every_other(ml, bcf.tran, 2.0)
        if bcf.vcont is not None:
            _scale_every_other(ml, bcf.vcont, 2.0)
    bct = ml.get_package("BCT")
    if bct is not None and bct.prsity is not None:
        for k, u in enumerate(bct.prsity):
            bct.prsity[k] = Util2d(
                ml, u.shape, u.dtype, np.array(u.array) * 1.5, u.name
            )


@requires_usgt
@pytest.mark.parametrize(
    "case",
    [c for c in CASES if c[0] not in EXPOSED],
    ids=[c for c in CASE_IDS if c not in EXPOSED],
)
def test_usgt_example_rewrite_detects_change(function_tmpdir, case):
    """Every file that same_outputs compares changes with the changed input,
    except the files declared in UNCHANGED."""
    runs = _original_and_rewrite(function_tmpdir, case, _mutate)
    _, compared = _compare_runs(case[0], *runs)
    same = {a.casefold() for a, _, why in compared if why is None}
    assert same == _fold(UNCHANGED.get(case[0], set())), compared
    assert any(why is not None for _, _, why in compared), compared


@requires_usgt
def test_usgt_engine_version_reported(function_tmpdir):
    """The version asked for by the kit is not available without a new
    variable, so only check that the banner is one of the two known ones."""
    *_, buff = _copy_and_run(function_tmpdir, "ex9-tracer")
    v = _engine_version(buff)
    print(f"\nUSGT_EXE={USGT_EXE} version={v}")
    assert v in {"2.7.0", "2.8.1"}, buff


@requires_usgt
def test_usgt_example_multifile_names_by_version(function_tmpdir):
    """Concentration files MULTIFILE writes beside the name file entries."""
    ws, nam, before, buff = _copy_and_run(function_tmpdir, "ex6-solute-heat")
    v = _engine_version(buff)
    expected = {
        # glo2btnu1.f:4600-4640: " CONC01" when NTCOMP > 1
        "2.8.1": {"stall conc01.con", "stall tmpr.con"},
        # measured with a local 2.7.0 build; no 2.7.0 source
        "2.7.0": {"stall conc.con", "stall tmpr.con"},
    }
    if v not in expected:
        pytest.fail(f"no MULTIFILE names known for engine version {v!r}")
    named = _fold(_data_entries(ws, nam)[0].values())
    new = {n.casefold() for n in _names(ws) - before}
    found = {n for n in new if n.endswith(".con") and n not in named}
    assert found == expected[v]
