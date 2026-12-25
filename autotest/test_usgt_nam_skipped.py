"""Name-file entries of packages that MfUsg.load skips with load_only.

USG-T 2.8.1 opens every package file of the name file with STATUS='OLD' and
stops when it is missing ("ERROR OPENING FILE", glo2basu1.f:413-432, :478,
:531-541). A package skipped by load_only is not loaded, so FloPy cannot
rewrite it: write_input writes its name-file line back and, like the EVS/RTS
entries, keeps the path as written in the original workspace, copies a file
inside the original workspace to the same relative path in a new workspace
(never replacing a different file) and refers to a file outside it by its
absolute path. The skipped entries are checked before any file is written
(see the Notes of MfUsg).
Models are written by hand: a 3-node DISU model in free format and a
one-row DIS model in fixed format (BAS without FREE).
"""

import os
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from autotest.usgt_exe import USGT_EXE, requires_usgt
from flopy.mbase import run_model
from flopy.mfusg import MfUsg, MfUsgOc, MfUsgSms
from flopy.modflow import Modflow
from flopy.utils import HeadFile, HeadUFile

_SMS = (
    "# SMS\n  1.00e-09  1.00e-11       100       100         2         1"
    "         1\n  7.00e-01  1.00e-01  2.00e-01  1.00e-03        20  1.00e+04"
    "  2.00e-01  1.00e+02\n         2         0         7         2         0"
    "  0.00e+00         0  1.00e-03\n"
)
_OC = (
    "# OC\nATSA NPSTPS 1\nHEAD PRINT FORMAT 0\nHEAD SAVE UNIT 51\n"
    "COMPACT BUDGET AUX\nperiod 1 step 1\n  save head\n  print budget\n"
)
_FILES = {
    # 3 nodes in one layer, 1-2-3 connected, area 100, top 30, bottom 0
    "disu": {
        "t.disu": "# DISU by hand\n3 1 7 0 1 4 2 0\n  0\n"
        "INTERNAL 1 (FREE) -1 #nodelay\n 3\n"
        "INTERNAL 1 (FREE) -1 #top\n 30.0 30.0 30.0\n"
        "INTERNAL 1 (FREE) -1 #bot\n 0.0 0.0 0.0\n"
        "CONSTANT 100.0 #area\n"
        "INTERNAL 1 (FREE) -1 #iac\n 2 3 2\n"
        "INTERNAL 1 (FREE) -1 #ja\n 1 2 2 1 3 3 2\n"
        "CONSTANT 5.0 #cl12\nCONSTANT 10.0 #fahl\n"
        " 10.0 1 1.0 TR\n",
        "t.bas": "# BAS6\nUNSTRUCTURED FREE\nCONSTANT 1 #ibound\n -999.99\n"
        "CONSTANT 10.0 #strt\n",
        "t.lpf": "# LPF\n 0 -1E+30 0 0\n 0\n 0\n 1.0\n 0\n 0\n"
        "CONSTANT 1.0 #hk\nCONSTANT 1.0 #vka\nCONSTANT 1.0E-3 #ss\n",
        "t.sms": _SMS,
        "t.chd": "# CHD\n 2\n 2 0\n 1 10.0 10.0\n 3 5.0 5.0\n",
        "t.oc": _OC,
    },
    # 1 layer, 1 row, 3 columns of 10 x 10, fixed format (BAS without FREE)
    "dis": {
        "t.dis": "# DIS by hand, fixed format\n"
        "         1         1         3         1         4         2\n"
        "  0\n"
        "CONSTANT    1.000000E+01  #delr\nCONSTANT    1.000000E+01  #delc\n"
        "CONSTANT    3.000000E+01  #top\nCONSTANT    0.000000E+00  #botm\n"
        "     10.000000         1  1.000000  TR\n",
        "t.bas": "# BAS6 fixed format\n\nCONSTANT          1  #ibound\n"
        "   -999.99\nCONSTANT    1.000000E+01  #strt\n",
        "t.lpf": "# LPF fixed format\n         0    -1E+30         0\n"
        "         0\n         0\n   1.000000E+00\n         0\n         0\n"
        "CONSTANT    1.000000E+00  #hk\nCONSTANT    1.000000E+00  #vka\n"
        "CONSTANT    1.000000E-03  #ss\n",
        "t.sms": _SMS,
        "t.chd": "# CHD fixed format\n         2\n         2         0\n"
        "         1         1         1  10.0      10.0\n"
        "         1         1         3   5.0       5.0\n",
        "t.oc": _OC,
    },
}
_DISNAME = {"disu": "DISU 11 t.disu\n", "dis": "DIS 11 t.dis\n"}
_RCH = (
    "# RCH\n 1 0 RTS 2\n 0 INRCHZONES 2\nCONSTANT 1.0e-3\n"
    "INTERNAL 1 (FREE) -1\n 0 1 2\n"
)
_RTS = "0.0 10.0 1.0 1.0e-3 2.0e-3\n10.0 1.0e6 1.0 0.0 0.0\n"


def _nam(grid, sms="t.sms", chd="t.chd", extra=""):
    return (
        "LIST 2 t.list\n" + _DISNAME[grid] + "BAS6 13 t.bas\nLPF 15 t.lpf\n"
        f"SMS 32 {sms}\nCHD 24 {chd}\nOC 14 t.oc\nDATA(BINARY) 51 t.hds\n" + extra
    )


def _write(ws, files, nam):
    ws.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        p = ws / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    (ws / "t.nam").write_text(nam)
    return ws


def _case(ws, grid, case):
    """Hand-written model of a case and the load_only that skips packages.
    Returns (workspace, load_only, {skipped name-file line: file path})."""
    files = dict(_FILES[grid])
    dis = "disu" if grid == "disu" else "dis"
    if case == "root":  # SMS and CHD skipped, files at the root (a skipped
        # OC is rejected in a new workspace: test_nam_skipped_oc_new_ws_rejected)
        _write(ws, files, _nam(grid))
        skipped = {
            "SMS               32  t.sms": "t.sms",
            "CHD               24  t.chd": "t.chd",
        }
        return ws, [dis, "bas6", "lpf", "oc"], skipped
    if case == "subdir":  # SMS skipped, in a folder
        files["in/t.sms"] = files.pop("t.sms")
        _write(ws, files, _nam(grid, sms="in/t.sms"))
        return (
            ws,
            [dis, "bas6", "lpf", "chd", "oc"],
            {"SMS               32  in/t.sms": "in/t.sms"},
        )
    if case == "data_in":  # LPF skipped; it reads HK from a DATA unit
        files["t.lpf"] = files["t.lpf"].replace(
            files["t.lpf"].splitlines()[7], "EXTERNAL 60 1.0 (FREE) -1 #hk"
        )
        files["hk.dat"] = "1.0 1.0 1.0\n"
        _write(ws, files, _nam(grid, extra="DATA 60 hk.dat\n"))
        return (
            ws,
            [dis, "bas6", "sms", "chd", "oc"],
            {"LPF               15  t.lpf": "t.lpf"},
        )
    if case == "rts_owner":  # RCH (with RTS) skipped; RTS stays opaque
        files["t.rch"] = _RCH
        files["t.rts"] = _RTS
        _write(ws, files, _nam(grid, extra="RCH 18 t.rch\nRTS 40 t.rts\n"))
        return (
            ws,
            [dis, "bas6", "lpf", "sms", "chd", "oc"],
            {"RCH               18  t.rch": "t.rch"},
        )
    raise ValueError(case)


def _entries(ws):
    lines = (Path(ws) / "t.nam").read_text().splitlines()
    return [ln for ln in lines if ln.strip() and not ln.startswith("#")]


def _tree(ws):
    """{relative path: (bytes, mtime_ns)} of the files under ws."""
    return {
        p.relative_to(ws).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in Path(ws).rglob("*")
        if p.is_file()
    }


def _load(ws, load_only):
    return MfUsg.load("t.nam", model_ws=str(ws), load_only=list(load_only), check=False)


_CASES = [
    ("disu", "root"),
    ("disu", "subdir"),
    ("disu", "data_in"),
    ("disu", "rts_owner"),
    ("dis", "root"),
    ("dis", "subdir"),
    ("dis", "data_in"),
]


@pytest.mark.parametrize("grid, case", _CASES, ids=[f"{g}-{c}" for g, c in _CASES])
def test_nam_skipped_copied_new_ws(function_tmpdir, grid, case):
    """New workspace: the skipped entries keep their path and the files are
    copied byte for byte to the same relative path; the source is untouched."""
    src, load_only, skipped = _case(function_tmpdir / "src", grid, case)
    before = _tree(src)
    ml = _load(src, load_only)
    new = function_tmpdir / "new"
    ml.change_model_ws(str(new))
    ml.write_input()
    entries = _entries(new)
    for line, rel in skipped.items():
        assert entries.count(line) == 1
        assert (new / rel).read_bytes() == (src / rel).read_bytes()
    if case == "rts_owner":  # the opaque RTS entry is copied as before
        assert "RTS               40  t.rts" in entries
        assert (new / "t.rts").read_bytes() == (src / "t.rts").read_bytes()
    assert _tree(src) == before


@pytest.mark.parametrize("grid", ["disu", "dis"])
def test_nam_skipped_subdir_same_ws(function_tmpdir, grid):
    """Same workspace: the folder of the path is kept (it was dropped) and
    the skipped file is not touched; a second write gives the same name file."""
    ws, load_only, skipped = _case(function_tmpdir, grid, "subdir")
    before = _tree(ws)["in/t.sms"]
    ml = _load(ws, load_only)
    ml.write_input()
    assert "SMS               32  in/t.sms" in _entries(ws)
    assert not (ws / "t.sms").exists()
    assert _tree(ws)["in/t.sms"] == before
    first = (ws / "t.nam").read_bytes()
    ml.write_input()
    assert (ws / "t.nam").read_bytes() == first


def _absolute_case(function_tmpdir, grid):
    outside = function_tmpdir / "outside"
    outside.mkdir(parents=True)
    (outside / "t.chd").write_text(_FILES[grid]["t.chd"])
    files = {k: v for k, v in _FILES[grid].items() if k != "t.chd"}
    path = os.path.normpath(str(outside / "t.chd"))
    src = _write(function_tmpdir / "src", files, _nam(grid, chd=path))
    dis = "disu" if grid == "disu" else "dis"
    return src, [dis, "bas6", "lpf", "sms", "oc"], path


@pytest.mark.parametrize("target", ["same_ws", "new_ws"])
def test_nam_skipped_absolute_reference(function_tmpdir, target):
    """A skipped file outside the workspace (absolute path) keeps its
    absolute path in both workspaces and is not copied; in a new workspace
    a UserWarning says the model still depends on it."""
    src, load_only, path = _absolute_case(function_tmpdir, "disu")
    ml = _load(src, load_only)
    line = f"CHD               24  {path}"
    if target == "same_ws":
        ml.write_input()
        assert line in _entries(src)
        assert not (src / "t.chd").exists()
    else:
        new = function_tmpdir / "new"
        ml.change_model_ws(str(new))
        with pytest.warns(UserWarning, match="outside the model workspace"):
            ml.write_input()
        assert line in _entries(new)
        assert not (new / "t.chd").exists()


def test_nam_skipped_relative_outside_ws(function_tmpdir):
    """A relative path that leaves the workspace (../) is kept as written in
    the same workspace and becomes the absolute path in a new one."""
    out = function_tmpdir / "out"
    out.mkdir()
    (out / "t.chd").write_text(_FILES["disu"]["t.chd"])
    files = {k: v for k, v in _FILES["disu"].items() if k != "t.chd"}
    src = _write(function_tmpdir / "src", files, _nam("disu", chd="../out/t.chd"))
    load_only = ["disu", "bas6", "lpf", "sms", "oc"]
    ml = _load(src, load_only)
    ml.write_input()
    assert "CHD               24  ../out/t.chd" in _entries(src)
    new = function_tmpdir / "new"
    ml.change_model_ws(str(new))
    with pytest.warns(UserWarning, match="outside the model workspace"):
        ml.write_input()
    path = os.path.normpath(str(out / "t.chd"))
    assert f"CHD               24  {path}" in _entries(new)
    assert not (function_tmpdir / "out" / "out").exists()


def test_nam_skipped_dest_identical_kept(function_tmpdir):
    """An identical file at the destination is left as it is (same mtime)."""
    src, load_only, _ = _case(function_tmpdir / "src", "disu", "subdir")
    new = function_tmpdir / "new"
    (new / "in").mkdir(parents=True)
    shutil.copy2(src / "in" / "t.sms", new / "in" / "t.sms")
    kept = _tree(new)["in/t.sms"]
    ml = _load(src, load_only)
    ml.change_model_ws(str(new))
    ml.write_input()
    assert _tree(new)["in/t.sms"] == kept
    assert "SMS               32  in/t.sms" in _entries(new)


def test_nam_skipped_dest_different_rejected(function_tmpdir):
    """A different file at the destination is not replaced and nothing is
    written: no package file, no name file."""
    src, load_only, _ = _case(function_tmpdir / "src", "disu", "root")
    new = function_tmpdir / "new"
    new.mkdir()
    (new / "t.chd").write_text("# CHD of another model\n 0\n 0 0\n")
    before = _tree(new)
    ml = _load(src, load_only)
    ml.change_model_ws(str(new))
    with pytest.raises(FileExistsError, match=r"t\.chd"):
        ml.write_input()
    assert _tree(new) == before


@pytest.mark.parametrize("where", ["inside", "absolute"])
def test_nam_skipped_missing_source_rejected(function_tmpdir, where):
    """Writing to a new workspace a skipped entry whose file does not exist
    raises FileNotFoundError before any file is written (USG-T stops on the
    missing file: probe H of O14-B)."""
    files = {k: v for k, v in _FILES["disu"].items() if k != "t.chd"}
    chd = "t.chd"
    if where == "absolute":
        chd = os.path.normpath(str(function_tmpdir / "outside" / "t.chd"))
    src = _write(function_tmpdir / "src", files, _nam("disu", chd=chd))
    ml = _load(src, ["disu", "bas6", "lpf", "sms", "oc"])
    new = function_tmpdir / "new"
    ml.change_model_ws(str(new))
    with pytest.raises(FileNotFoundError, match=r"t\.chd"):
        ml.write_input()
    assert not new.exists() or not any(new.iterdir())


def test_nam_skipped_missing_source_same_ws_unchanged(function_tmpdir):
    """Same workspace: the entry of a missing skipped file is written back
    as before (the original model has the same missing file)."""
    files = {k: v for k, v in _FILES["disu"].items() if k != "t.chd"}
    src = _write(function_tmpdir, files, _nam("disu"))
    ml = _load(src, ["disu", "bas6", "lpf", "sms", "oc"])
    ml.write_input()
    assert "CHD               24  t.chd" in _entries(src)
    assert not (src / "t.chd").exists()


@pytest.mark.parametrize(
    "target",
    [
        "same_ws",
        pytest.param(
            "new_ws",
            marks=pytest.mark.skipif(
                sys.platform == "win32",
                reason="needs a path longer than MAX_PATH (260 characters) on Windows",
            ),
        ),
    ],
)
def test_nam_skipped_line_too_long_rejected(function_tmpdir, target):
    """A name-file line longer than USG-T reads (CHARACTER*300 LINE), as
    FloPy writes it (type and unit padded), raises ValueError before any
    file is written. same_ws: a relative path of 278 characters (no file is
    needed in the original workspace; the original line, 285 characters, is
    rejected because the padded line is longer: a declared limit). new_ws: a
    file outside the workspace whose absolute path makes the line long."""
    files = {k: v for k, v in _FILES["disu"].items() if k != "t.chd"}
    load_only = ["disu", "bas6", "lpf", "sms", "oc"]
    if target == "same_ws":
        name = "/".join(["c" * 90] * 3) + "/t.chd"
        src = _write(function_tmpdir / "src", files, _nam("disu", chd=name))
        ml = _load(src, load_only)
        assert len("CHD               24  " + name) > 299
        before = _tree(src)
        with pytest.raises(ValueError, match="longer than"):
            ml.write_input()
        assert _tree(src) == before
        return
    deep = function_tmpdir / ("d" * 90) / ("e" * 90) / ("f" * 90)
    (deep / "out").mkdir(parents=True)
    (deep / "out" / "t.chd").write_text(_FILES["disu"]["t.chd"])
    src = _write(deep / "src", files, _nam("disu", chd="../out/t.chd"))
    ml = _load(src, load_only)
    assert len("CHD               24  " + str(deep / "out" / "t.chd")) > 299
    new = function_tmpdir / "new"
    ml.change_model_ws(str(new))
    with pytest.raises(ValueError, match="longer than"):
        ml.write_input()
    assert not new.exists() or not any(new.iterdir())


@pytest.mark.parametrize("grid", ["disu", "dis"])
def test_nam_skipped_units_match_nam(function_tmpdir, grid):
    """R-017: in the new workspace every relative file of the name file
    exists, units are unique, and the units the OC file cites are in the
    name file."""
    src, load_only, _ = _case(function_tmpdir / "src", grid, "root")
    ml = _load(src, load_only)
    new = function_tmpdir / "new"
    ml.change_model_ws(str(new))
    ml.write_input()
    units = {}
    for ln in _entries(new):
        ftype, unit, path = ln.split()[:3]
        assert unit not in units
        units[unit] = (ftype, path)
        if ftype != "LIST" and not ftype.startswith("DATA"):
            assert (new / path).is_file() or Path(path).is_file(), ln
    oc = (new / "t.oc").read_text()
    assert "HEAD SAVE UNIT 51" in " ".join(oc.split()) and "51" in units


def test_nam_skipped_repeated_write_keeps_copies(function_tmpdir):
    """Writing again to the new workspace keeps the copies (same mtime) and
    gives the same name file."""
    src, load_only, skipped = _case(function_tmpdir / "src", "disu", "root")
    ml = _load(src, load_only)
    new = function_tmpdir / "new"
    ml.change_model_ws(str(new))
    ml.write_input()
    copied = {k: v for k, v in _tree(new).items() if k in skipped.values()}
    assert set(copied) == set(skipped.values())
    first = (new / "t.nam").read_bytes()
    ml.write_input()
    after = _tree(new)
    assert {k: after[k] for k in copied} == copied
    assert (new / "t.nam").read_bytes() == first


@pytest.mark.parametrize(
    "rel, nam",
    [
        ("mfusg_transport/Ex8_Lake", "lak_usg_01.nam"),
        ("freyberg_usg", "freyberg.usg.nam"),
    ],
    ids=["ex8", "freyberg_usg"],
)
def test_nam_skipped_full_load_unchanged(function_tmpdir, example_data_path, rel, nam):
    """A model loaded whole has no skipped entries: nothing is copied and
    the new workspace holds only the files FloPy writes."""
    src = function_tmpdir / "src"
    shutil.copytree(example_data_path / rel, src)
    ml = MfUsg.load(nam, model_ws=str(src), check=False)
    assert ml._skipped_nam_entries == {}
    new = function_tmpdir / "new"
    ml.change_model_ws(str(new))
    ml.write_input()
    written = {p.name for p in new.iterdir()}
    lines = [
        ln.split()
        for ln in (new / nam).read_text().splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    packages = {w[2] for w in lines if not w[0].startswith("DATA") and w[0] != "LIST"}
    assert written == packages | {nam}


# ---------------------------------------------- outputs of skipped packages

_OC_BUD = _OC.replace("  save head\n", "  save head\n  save budget\n")
_GHB50 = "# GHB\n 1 50\n 1 0\n 2 9.0 1.0\n"


def _files(folder):
    """Every file under folder, by relative path, with its bytes."""
    folder = Path(folder)
    return {
        str(p.relative_to(folder)): p.read_bytes()
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


_OC_REJECTED = r"OC was skipped by load_only.*unit 51 at"


@pytest.mark.parametrize("grid", ["disu", "dis"])
def test_nam_skipped_oc_new_ws_rejected(function_tmpdir, grid):
    """A skipped OC leaves its head output (DATA(BINARY) 51) at the path of
    the original workspace, where USG-T writes it over the output of the
    original model (probe H1 of O14-B gate 4, 2.8.1 and 2.7.0): in a new
    workspace ValueError that names the unit, the path and the ways to go
    on, raised before any file is written (the new folder stays empty)."""
    dis = "disu" if grid == "disu" else "dis"
    src = _write(function_tmpdir / "src", _FILES[grid], _nam(grid))
    before = _files(src)
    ml = _load(src, [dis, "bas6", "lpf", "sms", "chd"])
    new = function_tmpdir / "new"
    ml.change_model_ws(str(new))
    hds = os.path.normpath(str(src / "t.hds"))
    with pytest.raises(ValueError, match=_OC_REJECTED) as e:
        ml.write_input()
    msg = str(e.value)
    assert hds in msg
    for way in ("Load the OC", "add an OC", "remove_external", "fort.<unit>"):
        assert way in msg
    assert "original workspace" in msg
    assert _files(new) == {}
    assert _files(src) == before


def test_nam_skipped_oc_same_ws_unchanged(function_tmpdir):
    """Same workspace: a skipped OC and its output entry are written back."""
    src = _write(function_tmpdir, _FILES["disu"], _nam("disu"))
    ml = _load(src, ["disu", "bas6", "lpf", "sms", "chd"])
    ml.write_input()
    entries = _entries(src)
    assert "OC                14  t.oc" in entries
    assert any(ln.split()[:2] == ["DATA(BINARY)", "51"] for ln in entries)


def test_nam_skipped_oc_new_ws_no_output_kept(function_tmpdir):
    """A skipped OC without a DATA entry left in the original workspace is
    copied to a new workspace like any skipped entry, without a warning."""
    files = dict(_FILES["disu"])
    files["t.oc"] = "# OC\nATSA NPSTPS 1\nperiod 1 step 1\n  print budget\n"
    nam = _nam("disu").replace("DATA(BINARY) 51 t.hds\n", "")
    src = _write(function_tmpdir / "src", files, nam)
    ml = _load(src, ["disu", "bas6", "lpf", "sms", "chd"])
    new = function_tmpdir / "new"
    ml.change_model_ws(str(new))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ml.write_input()
    assert not [x for x in w if "skipped by load_only" in str(x.message)]
    assert "OC                14  t.oc" in _entries(new)
    assert (new / "t.oc").read_bytes() == (src / "t.oc").read_bytes()


@pytest.mark.parametrize("case", ["ghb_skipped", "none_skipped", "same_ws"])
def test_nam_skipped_data_outside_warns(function_tmpdir, case):
    """With a package skipped by load_only, a DATA entry left at the path of
    the original workspace gives a UserWarning in a new workspace: GHB with
    IGHBCB=50 writes its budget there (probe H1). No warning without skipped
    packages or in the original workspace."""
    files = {**_FILES["disu"], "t.oc": _OC_BUD, "t.ghb": _GHB50}
    extra = "GHB 23 t.ghb\nDATA(BINARY) 50 t.cbc\n"
    src = _write(function_tmpdir / "src", files, _nam("disu", extra=extra))
    load_only = ["disu", "bas6", "lpf", "sms", "chd", "oc"]
    if case == "none_skipped":
        load_only.append("ghb")
    ml = _load(src, load_only)
    if case != "same_ws":
        ml.change_model_ws(str(function_tmpdir / "new"))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ml.write_input()
    msgs = [str(x.message) for x in w if "skipped by load_only" in str(x.message)]
    if case == "ghb_skipped":
        assert len(msgs) == 1 and "unit 50 at" in msgs[0] and "t.cbc" in msgs[0]
    else:
        assert msgs == []


def _load_oc_skipped(function_tmpdir, monkeypatch, how):
    """Load the disu model of src without OC; the folder to write it to."""
    src = _write(function_tmpdir / "src", _FILES["disu"], _nam("disu"))
    load_only = ["disu", "bas6", "lpf", "sms", "chd"]
    if how in ("relative", "relative_moved"):
        monkeypatch.chdir(function_tmpdir)
        ml = MfUsg.load("t.nam", model_ws="src", check=False, load_only=load_only)
        return src, ml, "." if how == "relative" else "new"
    if how == "none_skipped":
        load_only.append("oc")
    ml = _load(src, load_only)
    return src, ml, str(src if how == "same_ws" else function_tmpdir)


@pytest.mark.parametrize("how", ["absolute", "relative"])
def test_nam_skipped_oc_parent_ws_rejected(function_tmpdir, monkeypatch, how):
    """Written to the folder that holds the original workspace (an absolute
    path, or '.' after a load with a relative model_ws), the DATA entry of a
    skipped OC is still the file of the original model, where USG-T writes
    the heads (probe D1 of the O14-B verifier, 2.8.1 and 2.7.0): ValueError
    before any file is written."""
    src, ml, ws = _load_oc_skipped(function_tmpdir, monkeypatch, how)
    before = _files(function_tmpdir)
    ml.change_model_ws(ws)
    with pytest.raises(ValueError, match=_OC_REJECTED) as e:
        ml.write_input()
    assert "t.hds" in str(e.value)
    assert _files(function_tmpdir) == before


@pytest.mark.parametrize("how", ["cwd_changed", "case", "case_hds", "linked_file"])
def test_nam_skipped_oc_moved_ws_rejected(function_tmpdir, monkeypatch, how):
    """Loaded with model_ws "src" from T, the DATA entry of a skipped OC
    (src/t.hds) is still the file of the original model, where USG-T writes
    the heads (probes E1 and E2 of the O14-B verifier), when the model is
    written to T after the current folder changed (cwd_changed), to T with
    other letter case on a file system that does not tell case apart
    (case, case_hds: without and with t.hds present), or to a folder whose
    src/t.hds is a link to the original file (linked_file): ValueError."""
    tmp = function_tmpdir
    src = _write(tmp / "src", _FILES["disu"], _nam("disu"))
    if how in ("case_hds", "linked_file"):
        (src / "t.hds").write_bytes(b"heads of the original model")
    monkeypatch.chdir(tmp)
    load_only = ["disu", "bas6", "lpf", "sms", "chd"]
    ml = MfUsg.load("t.nam", model_ws="src", check=False, load_only=load_only)
    ws = str(tmp)
    if how == "cwd_changed":
        (tmp / "other").mkdir()
        monkeypatch.chdir(tmp / "other")
    elif how in ("case", "case_hds"):
        alt = tmp.parent / tmp.name.swapcase()
        if alt.name == tmp.name or not alt.is_dir() or not alt.samefile(tmp):
            pytest.skip("the file system tells letter case apart")
        ws = str(alt)
    else:
        (tmp / "new" / "src").mkdir(parents=True)
        try:
            os.symlink(src / "t.hds", tmp / "new" / "src" / "t.hds")
        except OSError as e:
            pytest.skip(f"no file links here: {e}")
        ws = "new"
    ml.change_model_ws(ws)
    with pytest.raises(ValueError, match=_OC_REJECTED) as e:
        ml.write_input()
    assert "t.hds" in str(e.value)


@pytest.mark.parametrize("how", ["case", "link", "other"])
def test_nam_skipped_source_ws_same_folder(function_tmpdir, how):
    """The original folder written with other letter case (on a file system
    that does not tell case apart) or reached through a folder link is the
    original workspace: with OC skipped, no error, no copy, the skipped
    entries written with their path as written and the DATA entry with the
    path FloPy read (probe g71_h8 of O14-B gate 7 gave ValueError). A copy
    of the folder (other) is a new workspace: ValueError."""
    src = _write(function_tmpdir / "src", _FILES["disu"], _nam("disu"))
    if how == "case":
        ws = src.parent / "SRC"
        if not ws.is_dir() or not ws.samefile(src):
            pytest.skip("the file system tells letter case apart")
    elif how == "link":
        ws = function_tmpdir / "link"
        try:
            os.symlink(src, ws, target_is_directory=True)
        except OSError as e:
            pytest.skip(f"no folder links here: {e}")
    else:
        ws = function_tmpdir / "copy"
        shutil.copytree(src, ws)
    ml = _load(src, ["disu", "bas6", "lpf", "sms", "chd"])
    ml.change_model_ws(str(ws))
    if how == "other":
        with pytest.raises(ValueError, match=_OC_REJECTED):
            ml.write_input()
        return
    before = sorted(p.name for p in src.iterdir())
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ml.write_input()
    assert not [x for x in w if "MfUsg" in str(x.message)]
    entries = _entries(src)
    for line in ("CHD               24  t.chd", "OC                14  t.oc"):
        assert line in entries
    # the DATA entry keeps the path FloPy read, as in the original folder
    data = [ln.split()[2] for ln in entries if ln.split()[:2] == ["DATA(BINARY)", "51"]]
    assert data == [os.path.normpath(str(src / "t.hds"))]
    assert sorted(p.name for p in src.iterdir()) == before


@pytest.mark.parametrize("how", ["same_ws", "none_skipped", "relative_moved"])
def test_nam_skipped_parent_ws_no_warning(function_tmpdir, monkeypatch, how):
    """No warning in the original workspace, without skipped packages (OC
    loaded, written to the folder that holds the original), or when the
    relative path of the DATA entry, read from the new workspace, leads to
    another file than the original one."""
    _, ml, ws = _load_oc_skipped(function_tmpdir, monkeypatch, how)
    ml.change_model_ws(ws)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ml.write_input()
    assert not [x for x in w if "skipped by load_only" in str(x.message)]


# ------------------------------------------------- name-file forms and checks


@pytest.mark.parametrize("target", ["same_ws", "new_ws"])
def test_nam_skipped_form_feed(function_tmpdir, target):
    """A form feed between unit and path is a blank for the name-file reader
    (lines split on new lines, words on blanks): the skipped entry loads and
    is written like any other (KeyError at load before)."""
    nam = _nam("disu").replace("CHD 24 t.chd", "CHD 24\x0ct.chd")
    src = _write(function_tmpdir / "src", _FILES["disu"], nam)
    ml = _load(src, ["disu", "bas6", "lpf", "sms", "oc"])
    ws = src
    if target == "new_ws":
        ws = function_tmpdir / "new"
        ml.change_model_ws(str(ws))
    ml.write_input()
    assert "CHD               24  t.chd" in _entries(ws)
    assert (ws / "t.chd").read_bytes() == (src / "t.chd").read_bytes()


def test_nam_skipped_dest_parent_is_file_rejected(function_tmpdir):
    """A file where the copy needs a folder raises NotADirectoryError before
    any file is written."""
    src, load_only, _ = _case(function_tmpdir / "src", "disu", "subdir")
    new = function_tmpdir / "new"
    new.mkdir()
    (new / "in").write_text("a file where the copy needs a folder\n")
    before = _tree(new)
    ml = _load(src, load_only)
    ml.change_model_ws(str(new))
    with pytest.raises(NotADirectoryError, match="is not a folder"):
        ml.write_input()
    assert _tree(new) == before


def test_nam_skipped_same_file_twice_rejected(function_tmpdir):
    """Two skipped entries with the same file raise ValueError in a new
    workspace before any file is written."""
    nam = _nam("disu", extra="GHB 23 t.chd\n")
    src = _write(function_tmpdir / "src", _FILES["disu"], nam)
    ml = _load(src, ["disu", "bas6", "lpf", "sms", "oc"])
    new = function_tmpdir / "new"
    ml.change_model_ws(str(new))
    with pytest.raises(ValueError, match="also the file of another"):
        ml.write_input()
    assert not new.exists() or not any(new.iterdir())


@pytest.mark.parametrize("quote", ["single", "double"])
def test_nam_skipped_quoted_path(function_tmpdir, quote):
    """A quoted path is read without its quotes (like the name-file reader):
    written as in/t.chd and copied to in/ in a new workspace."""
    q = "'" if quote == "single" else '"'
    files = dict(_FILES["disu"])
    files["in/t.chd"] = files.pop("t.chd")
    src = _write(function_tmpdir / "src", files, _nam("disu", chd=f"{q}in/t.chd{q}"))
    ml = _load(src, ["disu", "bas6", "lpf", "sms", "oc"])
    ml.write_input()
    assert "CHD               24  in/t.chd" in _entries(src)
    new = function_tmpdir / "new"
    ml.change_model_ws(str(new))
    ml.write_input()
    assert "CHD               24  in/t.chd" in _entries(new)
    assert (new / "in" / "t.chd").read_bytes() == (src / "in" / "t.chd").read_bytes()


@pytest.mark.filterwarnings("ignore:MfUsg")
def test_nam_skipped_restored_after_failed_write(function_tmpdir, monkeypatch):
    """The skipped entries keep their path as written when writing the name
    file fails (they are replaced only while it is written)."""
    out = function_tmpdir / "out"
    out.mkdir()
    (out / "t.chd").write_text(_FILES["disu"]["t.chd"])
    files = {k: v for k, v in _FILES["disu"].items() if k != "t.chd"}
    src = _write(function_tmpdir / "src", files, _nam("disu", chd="../out/t.chd"))
    ml = _load(src, ["disu", "bas6", "lpf", "sms", "oc"])
    before = dict(ml._skipped_nam_entries)
    assert before[24] == ("CHD", "../out/t.chd")

    def fail(self):
        raise OSError("name file not written")

    monkeypatch.setattr(Modflow, "write_name_file", fail)
    ml.change_model_ws(str(function_tmpdir / "new"))
    with pytest.raises(OSError, match="name file not written"):
        ml.write_name_file()
    assert ml._skipped_nam_entries == before


_SPECIAL = {"space": "a b", "comma": "a,b", "tab": "a\tb"}


def _special_case(function_tmpdir, name):
    top = function_tmpdir / _SPECIAL[name]
    (top / "out").mkdir(parents=True)
    (top / "out" / "t.chd").write_text(_FILES["disu"]["t.chd"])
    files = {k: v for k, v in _FILES["disu"].items() if k != "t.chd"}
    src = _write(top / "src", files, _nam("disu", chd="../out/t.chd"))
    return src, os.path.normpath(str(top / "out" / "t.chd"))


@pytest.mark.parametrize(
    "name",
    [
        "space",
        "comma",
        pytest.param(
            "tab",
            marks=pytest.mark.skipif(
                sys.platform == "win32", reason="Windows does not allow a tab in a name"
            ),
        ),
    ],
)
def test_nam_skipped_special_chars_absolute(function_tmpdir, name):
    """A skipped file outside the workspace under a folder with a blank, a
    comma or a tab: in a new workspace its absolute path is written between
    single quotes (an unquoted name ends there for USG-T's URWORD)."""
    src, path = _special_case(function_tmpdir, name)
    ml = _load(src, ["disu", "bas6", "lpf", "sms", "oc"])
    new = function_tmpdir / "new"
    ml.change_model_ws(str(new))
    with pytest.warns(UserWarning, match="outside the model workspace"):
        ml.write_input()
    assert f"CHD               24  '{path}'" in _entries(new)


# ---------------------------------------------------------------- engine


def _run_ok(ws):
    """Run USG-T in ws and require a normal termination."""
    ok, buff = run_model(USGT_EXE, "t.nam", model_ws=str(ws), silent=True, report=True)
    text = "\n".join(buff)
    assert ok and "normal termination" in text.lower(), text[-800:]


def _run(ws, grid):
    """Normal termination and the heads of the last saved time."""
    _run_ok(ws)
    cls = HeadUFile if grid == "disu" else HeadFile
    with cls(str(Path(ws) / "t.hds")) as hf:
        return np.asarray(hf.get_data(idx=len(hf.get_times()) - 1), float).ravel()


_ENGINE_CASES = [
    ("disu", "root"),
    ("disu", "subdir"),
    ("disu", "absolute"),
    ("disu", "data_in"),
    ("disu", "data_files"),
    ("disu", "rts_owner"),
    ("dis", "root"),
    ("dis", "subdir"),
]


def _engine_src(ws, grid, case):
    """Hand-written model and load_only for the engine runs. OC is loaded
    (in a new workspace a skipped OC that would leave its output in the
    original workspace is rejected: test_nam_skipped_oc_new_ws_rejected)."""
    dis = "disu" if grid == "disu" else "dis"
    if case == "root":  # SMS and CHD skipped
        return _write(ws, _FILES[grid], _nam(grid)), [dis, "bas6", "lpf", "oc"]
    if case == "absolute":  # CHD skipped, absolute path outside
        src, load_only, _ = _absolute_case(ws, grid)
        return src, load_only
    if case == "data_files":  # DATA inputs and outputs, CHD skipped
        files = dict(_FILES[grid])
        files["in.txt"] = "text input\n"
        files["in.bin"] = "binary input"
        files["sub/in2.txt"] = "text input in a folder\n"
        extra = (
            "DATA 61 in.txt\nDATA(BINARY) 62 in.bin\nDATA 63 sub/in2.txt\n"
            "DATA 64 out.txt\nDATA(BINARY) 65 out.bin REPLACE\n"
        )
        src = _write(ws, files, _nam(grid, extra=extra))
        return src, [dis, "bas6", "lpf", "sms", "oc"]
    src, load_only, _ = _case(ws, grid, case)
    if case == "subdir":  # SMS (in a folder) and CHD skipped
        load_only = [dis, "bas6", "lpf", "oc"]
    return src, load_only


@requires_usgt
@pytest.mark.parametrize(
    "grid, case", _ENGINE_CASES, ids=[f"{g}-{c}" for g, c in _ENGINE_CASES]
)
def test_usgt_nam_skipped_new_ws_engine(function_tmpdir, grid, case):
    """The model loaded with load_only and written to a new workspace runs
    like the hand-written model (it stopped on the skipped file before)."""
    ref_ws, _ = _engine_src(function_tmpdir / "ref", grid, case)
    ref = _run(ref_ws, grid)
    src, load_only = _engine_src(function_tmpdir / "a", grid, case)
    ml = _load(src, load_only)
    new = function_tmpdir / "new"
    ml.change_model_ws(str(new))
    ml.write_input()
    np.testing.assert_allclose(_run(new, grid), ref, rtol=0, atol=1e-10)


@requires_usgt
def test_usgt_nam_skipped_sensitivity(function_tmpdir):
    """Changing the skipped CHD in the original workspace changes the heads
    of the model written to the new workspace."""
    heads = []
    for name, h3 in (("a", "5.0"), ("b", "7.0")):
        files = dict(_FILES["disu"])
        files["t.chd"] = f"# CHD\n 2\n 2 0\n 1 10.0 10.0\n 3 {h3} {h3}\n"
        src = _write(function_tmpdir / name / "src", files, _nam("disu"))
        ml = _load(src, ["disu", "bas6", "lpf", "sms", "oc"])
        ml.change_model_ws(str(function_tmpdir / name / "new"))
        ml.write_input()
        heads.append(_run(function_tmpdir / name / "new", "disu"))
    assert heads[0][2] == pytest.approx(5.0) and heads[1][2] == pytest.approx(7.0)
    assert not np.allclose(heads[0], heads[1])


@requires_usgt
def test_usgt_nam_skipped_oc_same_ws_engine(function_tmpdir):
    """Same workspace: a skipped OC is written back and the model runs like
    the hand-written one, writing its heads there."""
    ref = _run(_write(function_tmpdir / "ref", _FILES["disu"], _nam("disu")), "disu")
    src = _write(function_tmpdir / "src", _FILES["disu"], _nam("disu"))
    ml = _load(src, ["disu", "bas6", "lpf", "sms", "chd"])
    ml.write_input()
    np.testing.assert_allclose(_run(src, "disu"), ref, rtol=0, atol=1e-10)


_SENTINEL = b"heads of the original model"


def _way_out(ml, way):
    """Apply a way out of the error of a skipped OC (see Notes of MfUsg)."""
    if way == "new_oc":
        MfUsgOc(ml, stress_period_data={(0, 0): ["save head"]})
    elif way == "remove_external":
        ml.remove_external(unit=51)


@requires_usgt
@pytest.mark.parametrize("way", ["load_oc", "new_oc", "remove_external"])
def test_usgt_nam_skipped_oc_new_ws_way_out(function_tmpdir, way):
    """The ways out of the error of a skipped OC: loading the OC, adding an
    OC or removing the DATA entry; written to a new workspace and run there,
    USG-T leaves the file of the original model untouched (with
    remove_external the copied OC writes unit 51 to fort.51)."""
    src = _write(function_tmpdir / "src", _FILES["disu"], _nam("disu"))
    (src / "t.hds").write_bytes(_SENTINEL)
    load_only = ["disu", "bas6", "lpf", "sms", "chd"]
    ml = _load(src, load_only + (["oc"] if way == "load_oc" else []))
    _way_out(ml, way)
    new = function_tmpdir / "new"
    ml.change_model_ws(str(new))
    ml.write_input()
    _run_ok(new)
    assert (src / "t.hds").read_bytes() == _SENTINEL
    out = "fort.51" if way == "remove_external" else "t.hds"
    assert (new / out).stat().st_size > 0


@requires_usgt
def test_usgt_nam_skipped_oc_parent_ws_way_out(function_tmpdir):
    """Written to the folder that holds the original workspace with OC
    skipped and an OC added: run there, USG-T writes its heads in that
    folder and leaves the file of the original model untouched."""
    src = _write(function_tmpdir / "src", _FILES["disu"], _nam("disu"))
    (src / "t.hds").write_bytes(_SENTINEL)
    ml = _load(src, ["disu", "bas6", "lpf", "sms", "chd"])
    _way_out(ml, "new_oc")
    ml.change_model_ws(str(function_tmpdir))
    ml.write_input()
    _run_ok(function_tmpdir)
    assert (src / "t.hds").read_bytes() == _SENTINEL
    assert (function_tmpdir / "t.hds").stat().st_size > 0


@requires_usgt
@pytest.mark.parametrize("target", ["same_ws", "new_ws"])
def test_usgt_nam_skipped_new_package_replaces_entry(function_tmpdir, target):
    """A package added after load (MfUsgSms in a model loaded without SMS)
    takes the place of the skipped entry of its type: one SMS line, the old
    file is not copied, and the model runs like the hand-written one."""
    ref = _run(_write(function_tmpdir / "ref", _FILES["disu"], _nam("disu")), "disu")
    files = dict(_FILES["disu"])
    files["in/t.sms"] = files.pop("t.sms")
    src = _write(function_tmpdir / "src", files, _nam("disu", sms="in/t.sms"))
    ml = _load(src, ["disu", "bas6", "lpf", "chd", "oc"])
    # the solver of the hand-written t.sms
    MfUsgSms(ml, hclose=1e-9, hiclose=1e-11, iter1=100, nonlinmeth=1, linmeth=1)
    ws = src
    if target == "new_ws":
        ws = function_tmpdir / "new"
        ml.change_model_ws(str(ws))
    ml.write_input()
    sms = [ln for ln in _entries(ws) if ln.split()[0] == "SMS"]
    assert sms == ["SMS               32  t.sms"]
    if target == "new_ws":
        assert not (ws / "in").exists()
    np.testing.assert_allclose(_run(ws, "disu"), ref, rtol=0, atol=1e-6)


@requires_usgt
@pytest.mark.filterwarnings("ignore:MfUsg")
@pytest.mark.parametrize("name", ["space", "comma"])
def test_usgt_nam_skipped_special_chars_engine(function_tmpdir, name):
    """USG-T reads the quoted absolute path with a blank or a comma: the
    model written to a new workspace runs like the hand-written one."""
    ref = _run(_write(function_tmpdir / "ref", _FILES["disu"], _nam("disu")), "disu")
    src, _ = _special_case(function_tmpdir, name)
    ml = _load(src, ["disu", "bas6", "lpf", "sms", "oc"])
    new = function_tmpdir / "new"
    ml.change_model_ws(str(new))
    ml.write_input()
    np.testing.assert_allclose(_run(new, "disu"), ref, rtol=0, atol=1e-10)
