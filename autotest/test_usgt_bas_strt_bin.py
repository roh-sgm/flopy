"""Binary starting heads (STRT) of MfUsgBas on unstructured grids in single
precision (BAS without DPIN or DPIO), and the file MfUsgBas.load opens.

Without DPIN or DPIO, USG-T reads the STRT of an unstructured grid layer by
layer with U1DREL (gwf2basu1.f :318). U1DREL reads binary data only on a
negative unit: OPEN/CLOSE is always opened as a formatted file and a
positive unit is read with FMTIN (utl7u1.f :692, :706). The binary record
is a 44-byte header (KSTP, KPER, PERTIM and TOTIM as REAL, TEXT, NSTRT,
NNDLAY, ILAY; :731) and the values, and U1DREL returns before applying the
multiplier (:733). The engines read the record as a stream of bytes, with
no Fortran record markers (openspec.inc: FORM='BINARY').

The hand-written models have three cells per layer, cells 1 and 3 fixed
(IBOUND -1, so their head is STRT) and heads saved in REAL*8 (DPOUT).
"""

import re
import warnings
from pathlib import Path

import numpy as np
import pytest

import flopy.mfusg.mfusgbas as mfusgbas_module
from autotest.usgt_exe import USGT_EXE, requires_usgt
from flopy.mbase import run_model
from flopy.mfusg import MfUsg, MfUsgBas, MfUsgDisU
from flopy.modflow import ModflowDis
from flopy.utils import Util2d

STRT = np.array([1234.56789012, 1200.0, 1234.56789112])
STRT2 = np.array([[1234.56789012, 1200.0, 1234.56789112], [1230.5, 1210.0, 1231.25]])
FMTS = ["free", "fixed"]

DISU1 = """# DISU 3 nodes
3 1 7 0 1 4 2 0
0
CONSTANT 3
CONSTANT 2000.0
CONSTANT 0.0
CONSTANT 100.0
INTERNAL 1 (FREE) -1
2 3 2
INTERNAL 1 (FREE) -1
1 2 2 1 3 3 2
CONSTANT 5.0
CONSTANT 10.0
1.0 1 1.0 SS
"""
DISU2 = """# DISU 6 nodes, 2 layers of 3 nodes, layers not connected
6 2 14 0 1 4 2 0
0 0
INTERNAL 1 (FREE) -1
3 3
CONSTANT 30.0
CONSTANT 20.0
CONSTANT 20.0
CONSTANT 10.0
CONSTANT 100.0
CONSTANT 100.0
INTERNAL 1 (FREE) -1
2 3 2 2 3 2
INTERNAL 1 (FREE) -1
1 2 2 1 3 3 2 4 5 5 4 6 6 5
CONSTANT 5.0
CONSTANT 10.0
1.0 1 1.0 SS
"""
LPF1 = """# LPF
0 -1E+30 0 0
0
0
1.0
0
0
CONSTANT 1.0
CONSTANT 1.0
"""
LPF2 = """# LPF 2 layers
0 -1E+30 0 0
0 0
0 0
1.0 1.0
0 0
0 0
CONSTANT 1.0
CONSTANT 1.0
CONSTANT 1.0
CONSTANT 1.0
"""
SMS = """# SMS
  1.00e-09  1.00e-11       100       100         2         1         1
  7.00e-01  1.00e-01  2.00e-01  1.00e-03        20  1.00e+04  2.00e-01  1.00e+02
         2         0         7         2         0  0.00e+00         0  1.00e-03
"""
OC = "HEAD SAVE UNIT 51\nPERIOD 1 STEP 1\n  SAVE HEAD\n"
HAND_NAM = [
    "LIST 7 m.lst",
    "DISU 11 m.disu",
    "BAS6 13 m.bas",
    "LPF 15 m.lpf",
    "SMS 32 m.sms",
    "OC 14 m.oc",
    "DATA(BINARY) 51 m.hds",
]

HDR44 = np.dtype(
    [
        ("kstp", "<i4"),
        ("kper", "<i4"),
        ("pertim", "<f4"),
        ("totim", "<f4"),
        ("text", "S16"),
        ("n1", "<i4"),
        ("n2", "<i4"),
        ("ilay", "<i4"),
    ]
)


def _bin4(path, values, ilay=1):
    """REAL*4 record as U1DREL reads it: 44-byte header, then the values."""
    rec = np.zeros(1, dtype=HDR44)
    rec["kstp"], rec["kper"], rec["ilay"] = 1, 1, ilay
    rec["text"] = b"    INITIAL HEAD"
    rec["n1"], rec["n2"] = len(values), 1
    with open(path, "wb") as f:
        rec.tofile(f)
        np.asarray(values, dtype="<f4").tofile(f)


def _ib(nlay, fixed):
    if fixed:
        rec = f"{13:10d}{1:10d}{'(3I3)':>20s}{-1:10d}\n -1  1 -1\n"
    else:
        rec = "INTERNAL 1 (FREE) -1\n-1 1 -1\n"
    return rec * nlay


def _hand(ws, strt_records, nlay=1, fixed=False, options="DPOUT", extra_nam=()):
    """Hand-written model files (no FloPy); returns the folder."""
    ws = Path(ws)
    ws.mkdir(parents=True)
    opts = ("" if fixed else "FREE ") + options + " UNSTRUCTURED"
    hnoflo = f"{-999.99:10.2f}\n" if fixed else "-999.99\n"
    (ws / "m.bas").write_text(
        f"# BAS6 hand\n{opts}\n{_ib(nlay, fixed)}{hnoflo}{strt_records}"
    )
    (ws / "m.disu").write_text(DISU1 if nlay == 1 else DISU2)
    (ws / "m.lpf").write_text(LPF1 if nlay == 1 else LPF2)
    (ws / "m.sms").write_text(SMS)
    (ws / "m.oc").write_text(OC)
    (ws / "m.nam").write_text("\n".join([*HAND_NAM, *extra_nam]) + "\n")
    return ws


def _bin_record(fixed, unit, cnstnt):
    """Control record of a binary layer on a unit (negative: binary)."""
    if fixed:
        return f"{unit:10d}{cnstnt:>10s}{'(BINARY)':>20s}{-1:10d}\n"
    return f"EXTERNAL {unit} {cnstnt} (BINARY) -1\n"


def _hand_bin(ws, fixed, cnstnt="1.0", values=STRT, unit=-60):
    """One layer read by U1DREL from strt.bin (DATA(BINARY) 60)."""
    ws = _hand(
        ws,
        _bin_record(fixed, unit, cnstnt),
        fixed=fixed,
        extra_nam=("DATA(BINARY) 60 strt.bin",),
    )
    _bin4(ws / "strt.bin", values)
    return ws


def _hand_text(ws, fixed, values=STRT):
    if fixed:
        rec = f"{13:10d}{'1.0':>10s}{'(3F20.8)':>20s}{-1:10d}\n" + "".join(
            f"{v:20.8f}" for v in values
        )
        return _hand(ws, rec + "\n", fixed=True)
    rec = "INTERNAL 1.0 (FREE) -1\n" + " ".join(f"{v:.12f}" for v in values) + "\n"
    return _hand(ws, rec)


def _e15(values):
    """Values as the base writes single-precision text (E15.6)."""
    return np.array([f"{v:15.6E}" for v in values], dtype=np.float32)


def _load(ws):
    return MfUsg.load(
        "m.nam", model_ws=str(ws), check=False, load_only=["disu", "bas6"]
    )


def _flopy_model(ws, nlay=1, fixed=False):
    m = MfUsg(modelname="m", model_ws=str(ws), structured=False)
    m.array_free_format = not fixed
    if nlay == 1:
        MfUsgDisU(
            m,
            nodes=3,
            nlay=1,
            njag=7,
            iac=np.array([2, 3, 2]),
            ja=np.array([0, 1, 1, 0, 2, 2, 1]),
            cl12=5.0,
            fahl=10.0,
            area=100.0,
            top=2000.0,
            bot=0.0,
        )
    else:
        MfUsgDisU(
            m,
            nodes=6,
            nlay=2,
            njag=14,
            iac=np.array([2, 3, 2, 2, 3, 2]),
            ja=np.array([0, 1, 1, 0, 2, 2, 1, 3, 4, 4, 3, 5, 5, 4]),
            cl12=5.0,
            fahl=10.0,
            area=100.0,
            top=np.array([30.0] * 3 + [20.0] * 3),
            bot=np.array([20.0] * 3 + [10.0] * 3),
        )
    return m


def _bas(m, values, fixed=False, **kw):
    """BAS6 built from 1-D layer arrays (shape (3,))."""
    return MfUsgBas(
        m,
        ibound=[np.array([-1, 1, -1])] * len(values),
        strt=[np.asarray(v) for v in values],
        ifrefm=not fixed,
        structured=False,
        double_out=True,
        **kw,
    )


def _write(m):
    """Write the DISU, BAS6 and the name file (with the DATA(BINARY)
    entries of BAS6)."""
    m.write_input(SelPackList=["DISU", "BAS6"])


def _strt_records(ws):
    """The STRT control records of m.bas (one per layer)."""
    return [
        ln
        for ln in (Path(ws) / "m.bas").read_text().splitlines()
        if "strt" in ln.lower() and not ln.startswith("#")
    ]


def _record_unit(line):
    """Unit of a STRT control record (EXTERNAL or fixed LOCAT); None for
    other records."""
    if line.startswith("EXTERNAL"):
        return int(line.split()[1])
    if line.split()[0].upper() in ("INTERNAL", "CONSTANT", "OPEN/CLOSE"):
        return None
    return int(line[:10])


def _strt_data_lines(ws):
    return [
        ln
        for ln in (Path(ws) / "m.nam").read_text().splitlines()
        if ln.upper().startswith("DATA")
        and Path(ln.split()[-1]).name.startswith("strt")
    ]


def _assert_nam_matches_bas(ws, binary_layers):
    """R-017: the units the .bas reads for STRT are exactly the STRT
    DATA(BINARY) units of the name file, one per binary layer, each read
    as binary (negative unit), with no repeated unit or file."""
    records = _strt_records(ws)
    units = [_record_unit(r) for r in records]
    for k, (rec, unit) in enumerate(zip(records, units)):
        if k in binary_layers:
            assert unit is not None and unit < 0, rec
        else:
            assert unit is None or unit == 13, rec
    bas_units = sorted(-u for u in units if u is not None and u < 0)
    lines = _strt_data_lines(ws)
    assert all(ln.split()[0].upper() == "DATA(BINARY)" for ln in lines), lines
    nam_units = sorted(int(ln.split()[1]) for ln in lines)
    nam_files = [ln.split()[2] for ln in lines]
    assert nam_units == bas_units, (lines, records)
    assert len(set(nam_units)) == len(nam_units), lines
    assert len(set(nam_files)) == len(nam_files), lines
    return dict(zip((ln.split()[2] for ln in lines), nam_units))


def _read_record(path, double=False):
    """Header and values of one STRT record written by FloPy."""
    raw = Path(path).read_bytes()
    if double:
        return None, np.frombuffer(raw[52:], dtype="<f8")
    hdr = np.frombuffer(raw[:44], dtype=HDR44)[0]
    return hdr, np.frombuffer(raw[44:], dtype="<f4")


# ------------------------------------------------- T1 write (P1)


def _layer(m, shape, fixed):
    """The STRT layer to write: built from a 1-D array, or loaded (shape
    (1, 3)) from a hand-written text model."""
    if shape == "1d":
        bas = _bas(m, [STRT], fixed=fixed)
        return m, bas.strt.util_2ds[0]
    m = _load(_hand_text(Path(m.model_ws) / "hand", fixed))
    # OC is not loaded: its outputs must not keep the original files
    m.remove_external(unit=51)
    m.change_model_ws(str(Path(m.model_ws).parent))
    return m, m.bas6.strt.util_2ds[0]


@pytest.mark.parametrize("shape", ["1d", "1n"])
@pytest.mark.parametrize("cnstnt", [1.0, 2.0], ids=["c1", "c2"])
@pytest.mark.parametrize("fmt", FMTS)
def test_bas_strt_disu_real4_binary_write(function_tmpdir, fmt, cnstnt, shape):
    """A binary layer of an unstructured grid without DPIN or DPIO is
    written as a REAL*4 record with the 44-byte header Util2d writes,
    read through a
    negative unit registered as DATA(BINARY), with the multiplier applied
    to the values (U1DREL does not apply it)."""
    fixed = fmt == "fixed"
    m, u2d = _layer(_flopy_model(function_tmpdir, fixed=fixed), shape, fixed)
    u2d.format.binary = True
    u2d.cnstnt = cnstnt
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        _write(m)
    files = _assert_nam_matches_bas(function_tmpdir, binary_layers={0})
    assert len(files) == 1
    (fname,) = files
    path = Path(function_tmpdir) / fname
    assert path.stat().st_size == 44 + 3 * 4
    hdr, values = _read_record(path)
    # the header Util2d writes for a single-precision binary array (the
    # header values are not used by U1DREL)
    assert (hdr["kstp"], hdr["kper"], hdr["pertim"], hdr["totim"]) == (1, 1, 1, 1)
    assert hdr["text"] == b"DUMMY TEXT"
    assert (hdr["n1"], hdr["n2"], hdr["ilay"]) == (3, 1, 1)
    np.testing.assert_array_equal(values, STRT.astype(np.float32) * np.float32(cnstnt))
    record = _strt_records(function_tmpdir)[0]
    cnst = record.split()[2] if record.startswith("EXTERNAL") else record[10:20]
    assert float(cnst) == 1.0, record


@pytest.mark.parametrize("dpin", [False, True], ids=["real4", "real8"])
@pytest.mark.parametrize("how", ["openclose", "external"])
def test_bas_strt_disu_binary_how_warns(function_tmpdir, how, dpin):
    """Decision (b): a binary layer of an unstructured grid is always
    written on a negative unit; a how the user set that USG-T does not
    read as binary is reported with a UserWarning."""
    m = _flopy_model(function_tmpdir)
    bas = _bas(m, [STRT], double_prec=dpin)
    u2d = bas.strt.util_2ds[0]
    u2d.format.binary = True
    u2d.how = how
    with pytest.warns(UserWarning, match="negative unit"):
        _write(m)
    files = _assert_nam_matches_bas(function_tmpdir, binary_layers={0})
    (fname,) = files
    size = (Path(function_tmpdir) / fname).stat().st_size
    assert size == (52 + 3 * 8 if dpin else 44 + 3 * 4)


@pytest.mark.parametrize("source", ["external_path", "file"])
def test_bas_strt_disu_binary_how_not_set_no_warning(function_tmpdir, source):
    """Decision (b): no warning when Util2d chose ``how`` itself
    (model external_path, or a layer given as a file name)."""
    if source == "external_path":
        m = _flopy_model(function_tmpdir / "out")
        m.external_path = "ext"
        (function_tmpdir / "out" / "ext").mkdir()
        bas = _bas(m, [STRT])
    else:
        src = function_tmpdir / "strt_src.bin"
        _bin4(src, STRT)
        m = _flopy_model(function_tmpdir / "out")
        bas = _bas(m, [STRT])
        bas.strt[0] = Util2d(
            m, (1, 3), np.float32, str(src), name="strt layer 1", bin=True
        )
    u2d = bas.strt.util_2ds[0]
    u2d.format.binary = True
    assert u2d.how in ("external", "openclose")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        _write(m)
    files = _assert_nam_matches_bas(function_tmpdir / "out", binary_layers={0})
    (fname,) = files
    _, values = _read_record(function_tmpdir / "out" / fname)
    np.testing.assert_array_equal(values, STRT.astype(np.float32))


# ------------------------------------------------- T2 load (P2)


@pytest.mark.parametrize("cnstnt", ["1.0", "2.0"], ids=["c1", "c2"])
@pytest.mark.parametrize("fmt", FMTS)
def test_bas_strt_disu_real4_binary_load(function_tmpdir, fmt, cnstnt):
    """A REAL*4 record on a negative unit is loaded as U1DREL reads it:
    without the multiplier (with a warning naming it), and written back
    (as text, and as binary) to the same values."""
    fixed = fmt == "fixed"
    hand = _hand_bin(function_tmpdir / "hand", fixed, cnstnt)
    if cnstnt == "1.0":
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            m = _load(hand)
    else:
        with pytest.warns(UserWarning, match="multiplier 2.0 is not applied"):
            m = _load(hand)
    expected = STRT.astype(np.float32)
    assert m.bas6.strt.dtype == np.float32
    np.testing.assert_array_equal(np.ravel(m.bas6.strt.array), expected)
    # written back as text, multiplier 1, with the default single-precision
    # text format of the base (E15.6)
    # OC is not loaded: its outputs must not keep the original files
    m.remove_external(unit=51)
    m.change_model_ws(str(function_tmpdir / "text"))
    _write(m)
    m2 = _load(function_tmpdir / "text")
    np.testing.assert_array_equal(np.ravel(m2.bas6.strt.array), _e15(expected))
    # written back as binary: the same record as the hand file
    m.change_model_ws(str(function_tmpdir / "bin"))
    m.bas6.strt.util_2ds[0].format.binary = True
    _write(m)
    files = _assert_nam_matches_bas(function_tmpdir / "bin", binary_layers={0})
    (fname,) = files
    written = (function_tmpdir / "bin" / fname).read_bytes()
    original = (hand / "strt.bin").read_bytes()
    assert len(written) == len(original) == 44 + 3 * 4
    assert written[44:] == original[44:]


# The recovery message of a rejected binary STRT layer (H2): the record and
# the name-file entry to write, and the call that reads the file.
RECIPE = re.compile(
    r"control record of layer (\d+) \(strt_Layer_(\d+) above\) as '([^']+)' "
    r"\(fixed format: LOCAT -u in columns 1-10 \(I10\) and multiplier 1 in "
    r"columns 11-20 \(F10\.0\)\) and have '([^']+)' in the name file, u being "
    r"a unit not used there or the unit of an entry the name file already "
    r"has for <file>, made DATA\(BINARY\)\. "
)
LOAD_BIN = re.compile(
    r"flopy\.utils\.Util2d\.load_bin\(\((\d+), (\d+)\), <file>, np\.(\w+), "
    r'bintype="head"\)\[1\] returns the values in the file'
)


def _recipe_load_bin(msg, path):
    """The load_bin call of the message, as it is written there."""
    nrow, ncol, dtype = LOAD_BIN.search(msg).groups()
    return Util2d.load_bin(
        (int(nrow), int(ncol)), str(path), getattr(np, dtype), bintype="head"
    )[1]


def _follow_recipe(ws, msg, fixed, fname, unit=60):
    """Do what the message says, in the hand-written files of ws: the STRT
    record (the last line of m.bas, one layer) and the name-file entry."""
    layer, name_k, record, entry = RECIPE.search(msg).groups()
    assert (layer, name_k) == ("1", "0"), msg
    if fixed:
        record = f"{-unit:10d}{'1.0':>10s}{'':>20s}{-1:10d}"
    else:
        record = record.replace("-u", f"-{unit}")
    entry = entry.replace(" u ", f" {unit} ").replace("<file>", fname)
    bas = (Path(ws) / "m.bas").read_text().splitlines()
    (Path(ws) / "m.bas").write_text("\n".join([*bas[:-1], record]) + "\n")
    nam = (Path(ws) / "m.nam").read_text().splitlines()
    used = {int(ln.split()[1]) for ln in nam if ln.split()}
    if entry.split() not in [ln.split() for ln in nam]:
        assert unit not in used, nam
        nam.append(entry)
    (Path(ws) / "m.nam").write_text("\n".join(nam) + "\n")


@pytest.mark.parametrize(
    "fmt, record, nam, match",
    [
        ("free", "EXTERNAL 60 2.0 (BINARY) -1\n", True, "positive unit"),
        ("free", "OPEN/CLOSE strt.bin 2.0 (BINARY) -1\n", False, "OPEN/CLOSE"),
        ("fixed", _bin_record(True, 60, "2.0"), True, "positive unit"),
    ],
    ids=["free-positive", "free-openclose", "fixed-positive"],
)
def test_bas_strt_disu_real4_binary_form_rejected(
    function_tmpdir, fmt, record, nam, match
):
    """Binary forms U1DREL does not read as binary (the engines stop with
    a format error) are rejected when loading."""
    ws = _hand(
        function_tmpdir / "hand",
        record,
        fixed=(fmt == "fixed"),
        extra_nam=("DATA(BINARY) 60 strt.bin",) if nam else (),
    )
    _bin4(ws / "strt.bin", STRT)
    with pytest.raises(ValueError, match=match) as err:
        _load(ws)
    msg = str(err.value)
    assert RECIPE.search(msg) and LOAD_BIN.search(msg), msg
    # H3: the shape in the message is that of the layer, (1, ncol)
    assert LOAD_BIN.search(msg).group(1, 2) == ("1", "3"), msg


def test_bas_strt_disu_text_error_not_rewritten(function_tmpdir):
    """Only the binary forms U1DREL does not read get the recovery
    message; another error of an unstructured STRT layer is raised as it
    is."""
    ws = _hand(function_tmpdir / "hand", "INTERNAL 1.0 (FREE) -1\n1.0 abc 3.0\n")
    with pytest.raises(ValueError) as err:
        _load(ws)
    assert "load_bin" not in str(err.value), str(err.value)


@pytest.mark.parametrize("fmt", FMTS)
def test_bas_strt_disu_constant_loaded_written_as_base(function_tmpdir, fmt):
    """Point 7: a loaded single-precision STRT of an unstructured grid is
    given to MfUsgBas as a Util3d, as the base does (Util3d.load), so a
    CONSTANT layer is written again as the base writes it: an INTERNAL
    record with the values (EVID probes/v10_*.out)."""
    fixed = fmt == "fixed"
    rec = f"{0:10d}{'25.0':>10s}{'':>20s}{-1:10d}\n" if fixed else "CONSTANT 25.0\n"
    ws = _hand(function_tmpdir / "hand", rec, fixed=fixed)
    m = _load(ws)
    # OC is not loaded: its outputs must not keep the original files
    m.remove_external(unit=51)
    m.change_model_ws(str(function_tmpdir / "out"))
    m.write_input(SelPackList=["DISU", "BAS6"])
    lines = _strt_records(function_tmpdir / "out")
    assert lines[0].split()[0] == "INTERNAL", lines
    text = (function_tmpdir / "out" / "m.bas").read_text().splitlines()
    i = next(k for k, ln in enumerate(text) if "strt" in ln.lower())
    np.testing.assert_array_equal(np.array(text[i + 1].split(), dtype=float), 25.0)


# ------------------------------------------------- conditions 6 and 7

# What the base (4a143142) writes for a binary layer of shape (1, 3), first
# write, multiplier 1, no DPIN (EVID probes/base_writes*.out): in fixed
# format a negative unit and Util2d's 44-byte header; in free format
# OPEN/CLOSE (BINARY), which U1DREL does not read.
BASE_REF = bytes.fromhex(
    "01000000010000000000803f0000803f44554d4d5920544558540000000000000300"
    "0000010000000100000"
    "02c529a44000096442c529a44"
)
BASE_FIXED_RECORD = "     -1001         1           (BINARY)        -1 #strt layer 1"
BASE_FIXED_NAM = "DATA(BINARY)    1001  strt_layer_1.ref"
BASE_FREE_RECORD = (
    "OPEN/CLOSE                strt_layer_1.ref               1   (BINARY) -1 "
    "strt_layer_0                  "
)


def test_bas_strt_disu_real4_fixed_1n_same_as_base(function_tmpdir):
    """Condition 6: the case the base already wrote so that USG-T reads it
    (fixed format, layer of shape (1, 3), multiplier 1) gives the same
    .bas record, name-file entry and binary file on the first write. On a
    second write the unit is kept (the base took a new unit on every
    write): declared change."""
    m = _flopy_model(function_tmpdir, fixed=True)
    bas = _bas(m, [STRT], fixed=True)
    bas.strt[0] = Util2d(m, (1, 3), np.float32, STRT.reshape(1, 3), name="strt layer 1")
    bas.strt.util_2ds[0].format.binary = True
    _write(m)
    assert _strt_records(function_tmpdir) == [BASE_FIXED_RECORD]
    assert _strt_data_lines(function_tmpdir) == [BASE_FIXED_NAM]
    assert (function_tmpdir / "strt_layer_1.ref").read_bytes() == BASE_REF
    _write(m)
    assert _strt_records(function_tmpdir) == [BASE_FIXED_RECORD]
    assert _strt_data_lines(function_tmpdir) == [BASE_FIXED_NAM]
    # loaded and written again: text, as in the base
    m2 = _load(function_tmpdir)
    np.testing.assert_array_equal(m2.bas6.strt.array.ravel(), STRT.astype(np.float32))
    m2.change_model_ws(str(function_tmpdir / "rewritten"))
    _write(m2)
    lines = (function_tmpdir / "rewritten" / "m.bas").read_text().splitlines()
    i = next(k for k, ln in enumerate(lines) if "strt" in ln.lower())
    assert lines[i].split() == ["INTERNAL", "1", "(FREE)", "-1", "#strt_layer_0"]
    assert lines[i + 1].split() == [f"{v:.6E}" for v in STRT.astype(np.float32)]
    assert _strt_data_lines(function_tmpdir / "rewritten") == []


def test_bas_strt_disu_real4_base_openclose_rejected(function_tmpdir):
    """Condition 7: a free-format BAS6 the base writes for a binary layer
    without DPIN (OPEN/CLOSE (BINARY)) is rejected when loading, and the
    message says how to load the file; following it (record, name-file
    entry, the load_bin call it gives) gives the values."""
    ws = _hand(function_tmpdir / "base", BASE_FREE_RECORD + "\n")
    (ws / "strt_layer_1.ref").write_bytes(BASE_REF)
    with pytest.raises(ValueError, match="OPEN/CLOSE") as err:
        _load(ws)
    msg = str(err.value)
    assert LOAD_BIN.search(msg).group(1, 2) == ("1", "3"), msg
    np.testing.assert_array_equal(
        _recipe_load_bin(msg, ws / "strt_layer_1.ref").ravel(),
        STRT.astype(np.float32),
    )
    _follow_recipe(ws, msg, fixed=False, fname="strt_layer_1.ref")
    m = _load(ws)
    np.testing.assert_array_equal(np.ravel(m.bas6.strt.array), STRT.astype(np.float32))


# ------------------------------------------------- T5 sequence (R-017)

# (DPIN, binary layer 1, binary layer 2) after each write
SEQUENCE = [
    (False, True, False),
    (True, True, False),
    (False, True, False),
    (False, True, True),
    (False, False, True),
    (True, False, True),
    (True, True, True),
    (False, True, True),
    (False, False, False),
]


def _apply_step(bas, step):
    dpin, b1, b2 = step
    bas.double_prec = dpin
    for u2d, b in zip(bas.strt.util_2ds, (b1, b2)):
        u2d.format.binary = b


def _check_step(ws, step):
    dpin, b1, b2 = step
    binary = {k for k, b in enumerate((b1, b2)) if b}
    files = _assert_nam_matches_bas(ws, binary)
    assert len(files) == len(binary)
    for fname in files:
        k = int(Path(fname).stem.split("_")[-1]) - 1
        assert k in binary, (fname, binary)
        size = (Path(ws) / fname).stat().st_size
        assert size == (52 + 3 * 8 if dpin else 44 + 3 * 4), fname
        _, values = _read_record(Path(ws) / fname, dpin)
        dtype = np.float64 if dpin else np.float32
        # stored as float32 (built without DPIN): the REAL*8 record holds
        # the float32 values
        np.testing.assert_array_equal(values, STRT2[k].astype(np.float32).astype(dtype))


@pytest.mark.parametrize("fmt", FMTS)
def test_bas_strt_disu_binary_sequence(function_tmpdir, fmt):
    """Two layers, DPIN on and off and layers moved between text and
    binary: after every write the .bas reads exactly the STRT units of the
    name file, each binary layer has one record in the precision USG-T
    reads, and no unit or file is repeated."""
    fixed = fmt == "fixed"
    m = _flopy_model(function_tmpdir, nlay=2, fixed=fixed)
    bas = _bas(m, STRT2, fixed=fixed)
    for i, step in enumerate(SEQUENCE):
        _apply_step(bas, step)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            _write(m)
        try:
            _check_step(function_tmpdir, step)
        except AssertionError as e:
            raise AssertionError(f"step {i} {step}: {e}") from e
    assert _strt_data_lines(function_tmpdir) == []


def _nam_entries(ws):
    """(type, unit) of the STRT entries of the name file, by file name."""
    out = {}
    for ln in (Path(ws) / "m.nam").read_text().splitlines():
        parts = ln.split()
        if (
            parts
            and parts[0].upper().startswith("DATA")
            and parts[-1].startswith("strt")
        ):
            out[parts[-1]] = (parts[0].upper(), int(parts[1]))
    return out


@pytest.mark.parametrize("first", ["real4", "dpin"])
@pytest.mark.parametrize("fmt", FMTS)
def test_bas_strt_disu_binary_then_text_entry_restored(function_tmpdir, fmt, first):
    """H1 (R-017): a layer written as external text (the name-file entry is
    made by Util2d), then as binary without DPIN (that entry is used, as
    DATA(BINARY)), then as text again: the name file has no DATA(BINARY)
    entry the .bas does not read; the entry is given back as it was."""
    fixed = fmt == "fixed"
    m = _flopy_model(function_tmpdir, fixed=fixed)
    bas = _bas(m, [STRT], fixed=fixed)
    u2d = bas.strt.util_2ds[0]
    bas.double_prec = first == "dpin"
    u2d.how = "external"
    _write(m)
    before = _nam_entries(function_tmpdir)
    assert [v[0] for v in before.values()] == ["DATA"], before
    bas.double_prec = False
    u2d.format.binary = True
    for _ in range(2):  # the entry as it was before the first binary write
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            _write(m)
        _assert_nam_matches_bas(function_tmpdir, binary_layers={0})
    bas.double_prec = first == "dpin"
    u2d.format.binary = False
    u2d.how = "internal"
    _write(m)
    after = _nam_entries(function_tmpdir)
    binary = [f for f, (kind, _) in after.items() if kind == "DATA(BINARY)"]
    assert binary == [], (
        (function_tmpdir / "m.nam").read_text(),
        _strt_records(function_tmpdir),
    )
    assert after == before


def test_bas_strt_dis_fixed_util2d_entry_kept(function_tmpdir):
    """H1 on a structured grid: the entry Util2d makes for a fixed-format
    binary layer without DPIN, used by the package with DPIN and made again
    by Util2d, is not removed when the layer is then written as text; the
    name file is the base's (4a143142) after every write (EVID
    probes/g4_dis_seq_*.out)."""
    m = MfUsg(modelname="m", model_ws=str(function_tmpdir), structured=True)
    m.array_free_format = False
    ModflowDis(m, nlay=1, nrow=1, ncol=3, top=30.0, botm=[20.0])
    bas = MfUsgBas(
        m,
        ibound=1,
        strt=np.array([[[1.5, 2.5, 3.5]]]),
        ifrefm=False,
        structured=True,
        double_out=True,
    )
    u2d = bas.strt.util_2ds[0]
    expected = [
        (False, True, ("DATA(BINARY)", 1001)),
        (True, True, ("DATA(BINARY)", 1001)),
        (False, True, ("DATA(BINARY)", 1002)),
        (False, False, ("DATA(BINARY)", 1002)),
    ]
    for dpin, binary, entry in expected:
        bas.double_prec, u2d.format.binary = dpin, binary
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            m.write_input(SelPackList=["DIS", "BAS6"])
        assert _nam_entries(function_tmpdir) == {"strt_layer_1.ref": entry}, (
            dpin,
            binary,
        )


def _data_lines(ws):
    """(type, unit, file) of every DATA entry of the name file, in order."""
    out = []
    for ln in (Path(ws) / "m.nam").read_text().splitlines():
        parts = ln.split()
        if parts and parts[0].upper().startswith("DATA"):
            out.append((parts[0].upper(), int(parts[1]), Path(parts[-1]).name))
    return out


def _one_layer(ws, grid, fixed, ibound=1):
    """One layer of 3 cells, DIS or DISU; STRT 1.5, 2.5, 3.5."""
    m = MfUsg(modelname="m", model_ws=str(ws), structured=(grid == "dis"))
    m.array_free_format = not fixed
    if grid == "dis":
        ModflowDis(m, nlay=1, nrow=1, ncol=3, top=30.0, botm=[20.0])
        strt = np.array([[[1.5, 2.5, 3.5]]])
    else:
        MfUsgDisU(
            m,
            nodes=3,
            nlay=1,
            njag=7,
            iac=np.array([2, 3, 2]),
            ja=np.array([0, 1, 1, 0, 2, 2, 1]),
            cl12=5.0,
            fahl=10.0,
            area=100.0,
            top=30.0,
            bot=20.0,
        )
        strt = [np.array([1.5, 2.5, 3.5])]
    bas = MfUsgBas(
        m,
        ibound=ibound,
        strt=strt,
        ifrefm=not fixed,
        structured=(grid == "dis"),
        double_out=True,
    )
    return m, bas, bas.strt.util_2ds[0]


def _step(m, bas, u2d, dpin, binary, how, cnstnt=1.0):
    bas.double_prec = dpin
    u2d.format.binary, u2d.how, u2d.cnstnt = binary, how, cnstnt
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        m.write_input(SelPackList=["DIS" if m.structured else "DISU", "BAS6"])


@pytest.mark.parametrize("grid", ["dis", "disu"])
def test_bas_strt_entry_given_back_in_place(function_tmpdir, grid):
    """Mutation D2: an entry a binary layer used is given back in its
    place in the name file, not moved after entries added since."""
    m, bas, u2d = _one_layer(function_tmpdir, grid, fixed=False)
    _step(m, bas, u2d, False, False, "external")
    _step(m, bas, u2d, True, True, "internal")
    m.add_external("other.dat", 77)
    _step(m, bas, u2d, False, False, "internal")
    assert _data_lines(function_tmpdir) == [
        ("DATA", 1001, "strt_layer_1.ref"),
        ("DATA", 77, "other.dat"),
    ]


def test_bas_strt_entry_replaced_not_given_back(function_tmpdir):
    """Mutation D9: an entry a binary layer used is given back only if the
    model still has it with the same unit. Here Util2d replaces it (new
    unit, text) in the write that leaves the binary form; that entry is
    left as Util2d made it."""
    m, bas, u2d = _one_layer(function_tmpdir, "dis", fixed=False)
    _step(m, bas, u2d, False, True, "external")
    assert _data_lines(function_tmpdir) == [("DATA(BINARY)", 1001, "strt_layer_1.ref")]
    _step(m, bas, u2d, True, True, "internal")
    _step(m, bas, u2d, True, False, "external")
    assert _data_lines(function_tmpdir) == [("DATA", 1002, "strt_layer_1.ref")]
    assert _record_unit(_strt_records(function_tmpdir)[0]) == 1002


def test_bas_strt_entry_record_cleared_after_giving_back(function_tmpdir):
    """Mutation D8: once an entry is given back its record is cleared, so a
    later entry of the same file (another unit, made by Util2d) is the
    one recorded and given back when the layer leaves the binary form
    again."""
    m, bas, u2d = _one_layer(function_tmpdir, "disu", fixed=False)
    _step(m, bas, u2d, False, False, "external")
    _step(m, bas, u2d, False, True, "internal")
    _step(m, bas, u2d, False, False, "external")
    assert _data_lines(function_tmpdir) == [("DATA", 1002, "strt_layer_1.ref")]
    _step(m, bas, u2d, False, True, "internal")
    _assert_nam_matches_bas(function_tmpdir, binary_layers={0})
    _step(m, bas, u2d, False, False, "internal")
    assert _data_lines(function_tmpdir) == [("DATA", 1002, "strt_layer_1.ref")]


def _dis_dpin_sequence(ws, fixed, last):
    """H-D: one DIS layer (cells 1 and 3 fixed): external text without
    DPIN, binary with DPIN, then text (CNSTNT 2) as last = (DPIN, how).
    Checks the name file after each write; returns the model."""
    m, bas, u2d = _one_layer(ws, "dis", fixed, ibound=np.array([[[-1, 1, -1]]]))
    _step(m, bas, u2d, False, False, "external")
    (entry,) = _data_lines(ws)
    assert entry[0] == "DATA", entry
    _step(m, bas, u2d, True, True, "internal")
    unit = _record_unit(_strt_records(ws)[0])
    assert _data_lines(ws) == [("DATA(BINARY)", -unit, entry[2])], _strt_records(ws)
    assert -unit == entry[1]
    _step(m, bas, u2d, last[0], False, last[1], cnstnt=2.0)
    assert _data_lines(ws) == [entry], (_strt_records(ws), _data_lines(ws))
    return m


# (format, last write as (DPIN, how)); OPEN/CLOSE is a free-format record
DIS_DPIN_CASES = [
    pytest.param("free", (True, "internal"), id="free-dpin-internal"),
    pytest.param("free", (False, "internal"), id="free-internal"),
    pytest.param("free", (False, "openclose"), id="free-openclose"),
    pytest.param("fixed", (True, "internal"), id="fixed-dpin-internal"),
    pytest.param("fixed", (False, "internal"), id="fixed-internal"),
]


@pytest.mark.parametrize("fmt, last", DIS_DPIN_CASES)
def test_bas_strt_dis_dpin_entry_given_back(function_tmpdir, fmt, last):
    """H-D (O7C-G4-1): on a structured grid with DPIN the entry Util2d made
    for external text is used as DATA(BINARY), with the unit the .bas
    reads, and then given back as DATA with the same unit and place; no
    entry is added or removed. The base (4a143142) and 83ded4c5 leave it
    as DATA(BINARY)."""
    _dis_dpin_sequence(function_tmpdir, fmt == "fixed", last)


# ------------------------------------------------- T9 P4: file closed


def test_bas_load_closes_own_file(function_tmpdir, monkeypatch):
    """MfUsgBas.load closes the file it opened from a file name when the
    STRT record is rejected (DPIN, OPEN/CLOSE (BINARY), which U1DREL8 does
    not read), and also without error. Checked on the file objects
    themselves, not through garbage-collector warnings."""
    opened = []

    def recording_open(*args, **kwargs):
        fh = open(*args, **kwargs)
        opened.append(fh)
        return fh

    monkeypatch.setattr(mfusgbas_module, "open", recording_open, raising=False)
    bad = _hand(
        function_tmpdir / "bad",
        "OPEN/CLOSE strt.bin 1.0 (BINARY) -1\n",
        options="DPIN DPOUT",
    )
    _bin4(bad / "strt.bin", STRT)
    m = _flopy_model(function_tmpdir / "bad")
    with pytest.raises(ValueError, match="OPEN/CLOSE"):
        MfUsgBas.load(str(bad / "m.bas"), m, check=False)
    assert opened and all(fh.closed for fh in opened), opened
    opened.clear()
    good = _hand_text(function_tmpdir / "good", fixed=False)
    m = _flopy_model(function_tmpdir / "good")
    bas = MfUsgBas.load(str(good / "m.bas"), m, check=False)
    np.testing.assert_array_equal(np.ravel(bas.strt.array), STRT.astype(np.float32))
    assert opened and all(fh.closed for fh in opened), opened


@pytest.mark.parametrize(
    "options, records",
    [
        ("DPOUT", "INTERNAL 1.0 (FREE) -1\n1.0 2.0\n"),
        ("DPOUT", "INTERNAL 1.0 (FREE) -1\n1.0 abc 3.0\n"),
        ("DPOUT", ""),
        ("DPOUT STOPERROR", "INTERNAL 1.0 (FREE) -1\n1.0 2.0 3.0\n"),
    ],
    ids=["few-values", "not-a-number", "truncated", "stoperror-no-value"],
)
def test_bas_load_closes_own_file_on_errors(
    function_tmpdir, monkeypatch, options, records
):
    """H4: MfUsgBas.load closes the file it opened from a file name on the
    other error paths of the BAS6 file, and the error is the one of the
    file. Checked on the file objects themselves."""
    opened = []

    def recording_open(*args, **kwargs):
        fh = open(*args, **kwargs)
        opened.append(fh)
        return fh

    monkeypatch.setattr(mfusgbas_module, "open", recording_open, raising=False)
    ws = _hand(function_tmpdir / "bad", records, options=options)
    m = _flopy_model(function_tmpdir / "bad")
    with pytest.raises(Exception):
        MfUsgBas.load(str(ws / "m.bas"), m, check=False)
    assert opened and all(fh.closed for fh in opened), opened


def test_bas_load_closes_own_file_hnoflo(function_tmpdir, monkeypatch):
    """H4: the same with HNOFLO not a number."""
    opened = []

    def recording_open(*args, **kwargs):
        fh = open(*args, **kwargs)
        opened.append(fh)
        return fh

    monkeypatch.setattr(mfusgbas_module, "open", recording_open, raising=False)
    ws = _hand_text(function_tmpdir / "bad", fixed=False)
    bas = (ws / "m.bas").read_text().replace("-999.99\n", "abc\n")
    (ws / "m.bas").write_text(bas)
    m = _flopy_model(function_tmpdir / "bad")
    with pytest.raises(ValueError):
        MfUsgBas.load(str(ws / "m.bas"), m, check=False)
    assert opened and all(fh.closed for fh in opened), opened


@pytest.mark.parametrize("bad", [False, True], ids=["good", "rejected"])
def test_bas_load_leaves_caller_handle_open(function_tmpdir, bad):
    """H4: a file handle the caller passes is not closed by MfUsgBas.load,
    with or without an error."""
    if bad:
        ws = _hand(function_tmpdir / "h", "OPEN/CLOSE strt.bin 1.0 (BINARY) -1\n")
        _bin4(ws / "strt.bin", STRT)
    else:
        ws = _hand_text(function_tmpdir / "h", fixed=False)
    m = _flopy_model(function_tmpdir / "h")
    with open(ws / "m.bas") as fh:
        if bad:
            with pytest.raises(ValueError, match="OPEN/CLOSE"):
                MfUsgBas.load(fh, m, check=False)
        else:
            MfUsgBas.load(fh, m, check=False)
        assert not fh.closed
        fh.seek(0)
        assert fh.readline().startswith("# BAS6 hand")


# ------------------------------------------------- engine (T4, T5)


def _run_heads(ws, ncell=3):
    success, buff = run_model(
        USGT_EXE, "m.nam", model_ws=str(ws), silent=True, report=True
    )
    assert success and any("normal termination" in b.lower() for b in buff), buff
    raw = (Path(ws) / "m.hds").read_bytes()
    nlay = ncell // 3
    assert len(raw) == nlay * (52 + 3 * 8), len(raw)  # REAL*8 records (DPOUT)
    return np.concatenate(
        [
            np.frombuffer(raw[k * 76 + 52 : (k + 1) * 76], dtype="<f8")
            for k in range(nlay)
        ]
    )


def _with_hand_files(m, hand, dst, nlay=1):
    """Write BAS6 of m into dst, next to copies of the other hand files,
    and a name file with the STRT entries FloPy registered."""
    dst = Path(dst)
    dst.mkdir(exist_ok=True)
    for name in ("m.disu", "m.lpf", "m.sms", "m.oc"):
        (dst / name).write_text((Path(hand) / name).read_text())
    m.change_model_ws(str(dst))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        m.bas6.write_file(check=False)
    nam = list(HAND_NAM)
    for unit, fname, binflag in zip(
        m.external_units, m.external_fnames, m.external_binflag
    ):
        if Path(fname).name.startswith("strt"):
            nam.append(f"{'DATA(BINARY)' if binflag else 'DATA'} {unit} {fname}")
    (dst / "m.nam").write_text("\n".join(nam) + "\n")
    return dst


@requires_usgt
@pytest.mark.parametrize("cnstnt", ["1.0", "2.0"], ids=["c1", "c2"])
@pytest.mark.parametrize("fmt", FMTS)
def test_usgt_exe_bas_strt_disu_real4_binary(function_tmpdir, fmt, cnstnt):
    """Hand-written REAL*4 STRT on a negative unit, and the same passed
    through FloPy (loaded and written as text, loaded and written as
    binary, built from scratch as a binary layer): the engine gives the
    same heads. With a multiplier of 2 the engine ignores it, and so does
    the loaded array; the multiplied values would give other heads."""
    fixed = fmt == "fixed"
    hand = _hand_bin(function_tmpdir / "hand", fixed, cnstnt)
    heads = _run_heads(hand)
    np.testing.assert_array_equal(heads[[0, 2]], STRT.astype(np.float32)[[0, 2]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        m = _load(hand)
    np.testing.assert_array_equal(np.ravel(m.bas6.strt.array)[[0, 2]], heads[[0, 2]])
    # as text (E15.6): the loaded values, not the multiplied ones
    text_heads = _run_heads(_with_hand_files(m, hand, function_tmpdir / "text"))
    np.testing.assert_array_equal(text_heads[[0, 2]], _e15(heads[[0, 2]]))
    m.bas6.strt.util_2ds[0].format.binary = True
    np.testing.assert_array_equal(
        _run_heads(_with_hand_files(m, hand, function_tmpdir / "bin")), heads
    )
    m3 = _flopy_model(function_tmpdir / "new", fixed=fixed)
    _bas(m3, [STRT], fixed=fixed).strt.util_2ds[0].format.binary = True
    np.testing.assert_array_equal(
        _run_heads(_with_hand_files(m3, hand, function_tmpdir / "new")), heads
    )
    # sensitivity: other values in the record give other heads
    other = _hand_bin(function_tmpdir / "other", fixed, cnstnt, values=STRT * 2)
    assert not np.array_equal(_run_heads(other), heads)


@requires_usgt
@pytest.mark.parametrize("fmt", FMTS)
def test_usgt_exe_bas_strt_disu_binary_sequence(function_tmpdir, fmt):
    """The two-layer sequence of test_bas_strt_disu_binary_sequence run by
    the engine after every write: the fixed cells keep STRT in the
    precision USG-T reads, so every write is read as intended."""
    fixed = fmt == "fixed"
    text = "".join(
        "INTERNAL 1.0 (FREE) -1\n" + " ".join(f"{v:.12f}" for v in row) + "\n"
        for row in STRT2
    )
    if fixed:
        text = "".join(
            f"{13:10d}{'1.0':>10s}{'(3F20.8)':>20s}{-1:10d}\n"
            + "".join(f"{v:20.8f}" for v in row)
            + "\n"
            for row in STRT2
        )
    hand = _hand(function_tmpdir / "hand", text, nlay=2, fixed=fixed)
    heads = _run_heads(hand, ncell=6)
    np.testing.assert_array_equal(
        heads[[0, 2, 3, 5]], STRT2.astype(np.float32).ravel()[[0, 2, 3, 5]]
    )
    m = _flopy_model(function_tmpdir / "out", nlay=2, fixed=fixed)
    bas = _bas(m, STRT2, fixed=fixed)
    for i, step in enumerate(SEQUENCE):
        _apply_step(bas, step)
        out = _with_hand_files(m, hand, function_tmpdir / "out")
        # stored as float32 (built without DPIN); without DPIN a text layer
        # is written in E15.6, as in the base
        expected = [
            row.astype(np.float32).astype(np.float64)
            if step[0] or binary
            else _e15(row.astype(np.float32))
            for row, binary in zip(STRT2, step[1:])
        ]
        got = _run_heads(out, ncell=6)
        np.testing.assert_array_equal(
            got[[0, 2, 3, 5]],
            np.ravel(expected)[[0, 2, 3, 5]],
            err_msg=f"step {i} {step}",
        )


@requires_usgt
@pytest.mark.parametrize("case", ["free-base", "fixed-positive"])
def test_usgt_exe_bas_strt_disu_recovery_recipe(function_tmpdir, case):
    """H2: the recovery message followed as it is written, from a rejected
    file to a model that FloPy loads in full, writes and the engine runs,
    with the heads of the values in the binary file."""
    if case == "free-base":
        ws = _hand(function_tmpdir / "m", BASE_FREE_RECORD + "\n")
        (ws / "strt_layer_1.ref").write_bytes(BASE_REF)
        fixed, fname = False, "strt_layer_1.ref"
    else:
        ws = _hand(
            function_tmpdir / "m",
            _bin_record(True, 60, "2.0"),
            fixed=True,
            extra_nam=("DATA(BINARY) 60 strt.bin",),
        )
        _bin4(ws / "strt.bin", STRT)
        fixed, fname = True, "strt.bin"
    with pytest.raises(ValueError) as err:
        MfUsg.load("m.nam", model_ws=str(ws), check=False)
    _follow_recipe(ws, str(err.value), fixed=fixed, fname=fname)
    m = MfUsg.load("m.nam", model_ws=str(ws), check=False)
    np.testing.assert_array_equal(np.ravel(m.bas6.strt.array), STRT.astype(np.float32))
    # FloPy writes the loaded layer as text (E15.6), as for any loaded layer
    m.write_input()
    heads = _run_heads(ws)
    np.testing.assert_array_equal(heads[[0, 2]], _e15(STRT)[[0, 2]])


@requires_usgt
@pytest.mark.parametrize("fmt, last", DIS_DPIN_CASES)
def test_usgt_exe_bas_strt_dis_dpin_entry_given_back(function_tmpdir, fmt, last):
    """H-D with the engine: after the sequence, the model (the DATA entry
    given back included) runs and the fixed cells have STRT x 2."""
    ws = Path(function_tmpdir)
    m = _dis_dpin_sequence(ws, fmt == "fixed", last)
    (ws / "m.lpf").write_text(LPF1)
    (ws / "m.sms").write_text(SMS)
    (ws / "m.oc").write_text(OC)
    nam = [ln.replace("DISU 11 m.disu", "DIS 11 m.dis") for ln in HAND_NAM]
    nam += [f"{kind} {unit} {fname}" for kind, unit, fname in _data_lines(ws)]
    (ws / "m.nam").write_text("\n".join(nam) + "\n")
    heads = _run_heads(ws)
    np.testing.assert_array_equal(heads[[0, 2]], [3.0, 7.0])
