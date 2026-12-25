"""Starting heads (STRT) of MfUsgBas in double precision with BAS DPIN/DPIO.

USG-T reads STRT with U2DREL8 (structured, gwf2basu1.f :236) or U1DREL8 by
layer (unstructured, :331) when DPIN or DPIO is set (IDPIN=1, glo2basu1.f
:167-181), and with U2DREL/U1DREL otherwise (:214, :318). The arrays go to
HNEW (DOUBLE PRECISION). U2DREL8 reads binary records on a negative unit or
with (BINARY) and applies CNSTNT to them; U1DREL8 reads binary records only
on a negative unit and does not apply CNSTNT (utl7u1.f :786-869,
:1429-1553). Both binary records start with a 52-byte header (REAL*8 PERTIM
and TOTIM). CNSTNT is REAL in both readers.

The hand-written models have one layer of three cells, cells 1 and 3 fixed
(IBOUND -1, so their head is STRT) and heads saved in REAL*8 (DPOUT).
"""

import hashlib
import warnings
from pathlib import Path

import numpy as np
import pytest

from autotest.usgt_exe import USGT_EXE, requires_usgt
from flopy.mbase import run_model
from flopy.mfusg import MfUsg, MfUsgBas, MfUsgDisU
from flopy.modflow import ModflowDis
from flopy.utils import HeadFile, Util3d

STRT = np.array([1234.56789012, 1200.0, 1234.56789112])
GRIDS = ["dis", "disu"]

DIS = """# DIS 1x1x3
1 1 3 1 4 2
0
CONSTANT 10.0
CONSTANT 10.0
CONSTANT 2000.0
CONSTANT 0.0
1.0 1 1.0 SS
"""
DISU = """# DISU 3 nodes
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
LPF = """# LPF
0 -1E+30 0 0
0
0
1.0
0
0
CONSTANT 1.0
CONSTANT 1.0
"""
SMS = """# SMS
  1.00e-09  1.00e-11       100       100         2         1         1
  7.00e-01  1.00e-01  2.00e-01  1.00e-03        20  1.00e+04  2.00e-01  1.00e+02
         2         0         7         2         0  0.00e+00         0  1.00e-03
"""
OC = "HEAD SAVE UNIT 51\nPERIOD 1 STEP 1\n  SAVE HEAD\n"


def _dis_name(grid):
    return "m.dis" if grid == "dis" else "m.disu"


def _bin8(path, values, grid):
    """REAL*8 array record of U2DREL8 (NCOL, NROW, ILAY) or U1DREL8 (NSTRT,
    NNDLAY, ILAY): 52-byte header, then the values."""
    dt = np.dtype(
        [
            ("kstp", "<i4"),
            ("kper", "<i4"),
            ("pertim", "<f8"),
            ("totim", "<f8"),
            ("text", "S16"),
            ("n1", "<i4"),
            ("n2", "<i4"),
            ("ilay", "<i4"),
        ]
    )
    rec = np.zeros(1, dtype=dt)
    rec["kstp"], rec["kper"], rec["ilay"] = 1, 1, 1
    rec["text"] = b"    INITIAL HEAD"
    rec["n1"], rec["n2"] = (3, 1) if grid == "dis" else (1, 3)
    with open(path, "wb") as f:
        rec.tofile(f)
        np.asarray(values, dtype="<f8").tofile(f)


def _free_values(values):
    return "INTERNAL 1.0 (FREE) -1\n" + " ".join(f"{v:.12f}" for v in values) + "\n"


def _hand(ws, grid, options, strt_record, extra_nam=(), fixed=False):
    """Hand-written model files (no FloPy); returns the folder."""
    ws = Path(ws)
    ws.mkdir(parents=True)
    opts = options + ("" if grid == "dis" else " UNSTRUCTURED")
    if fixed:
        ib = f"{13:10d}{1:10d}{'(3I3)':>20s}{-1:10d}\n -1  1 -1\n"
        hnoflo = f"{-999.99:10.2f}\n"
    else:
        ib = "INTERNAL 1 (FREE) -1\n-1 1 -1\n"
        hnoflo = "-999.99\n"
    (ws / "m.bas").write_text(f"# BAS6 hand\n{opts}\n{ib}{hnoflo}{strt_record}")
    (ws / _dis_name(grid)).write_text(DIS if grid == "dis" else DISU)
    (ws / "m.lpf").write_text(LPF)
    (ws / "m.sms").write_text(SMS)
    (ws / "m.oc").write_text(OC)
    nam = [
        "LIST 7 m.lst",
        f"{'DIS' if grid == 'dis' else 'DISU'} 11 {_dis_name(grid)}",
        "BAS6 13 m.bas",
        "LPF 15 m.lpf",
        "SMS 32 m.sms",
        "OC 14 m.oc",
        "DATA(BINARY) 51 m.hds",
        *extra_nam,
    ]
    (ws / "m.nam").write_text("\n".join(nam) + "\n")
    return ws


def _hand_text(ws, grid, dpin=True, fixed=False, values=STRT, double="DPIN DPOUT"):
    options = ("" if fixed else "FREE ") + (double if dpin else "DPOUT")
    if fixed:
        rec = f"{13:10d}{'1.0':>10s}{'(3F20.8)':>20s}{-1:10d}\n" + "".join(
            f"{v:20.8f}" for v in values
        )
        return _hand(ws, grid, options, rec + "\n", fixed=True)
    return _hand(ws, grid, options, _free_values(values))


def _load(ws, grid):
    return MfUsg.load(
        "m.nam",
        model_ws=str(ws),
        check=False,
        load_only=["dis" if grid == "dis" else "disu", "bas6"],
    )


def _flopy_model(ws, grid, nlay=1):
    m = MfUsg(modelname="m", model_ws=str(ws), structured=(grid == "dis"))
    if grid == "dis":
        botm = [20.0, 10.0][:nlay] if nlay == 2 else [0.0]
        ModflowDis(
            m, nlay=nlay, nrow=1, ncol=3, top=30.0 if nlay == 2 else 2000.0, botm=botm
        )
    elif nlay == 1:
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


def _layer_value(grid, values):
    return np.reshape(values, (1, 1, 3)) if grid == "dis" else [np.asarray(values)]


def _bas(m, grid, strt=STRT, **kw):
    kw.setdefault("ibound", 1)
    if isinstance(strt, np.ndarray):
        strt = _layer_value(grid, strt)
    return MfUsgBas(m, strt=strt, structured=(grid == "dis"), **kw)


def _strt(bas):
    return np.ravel(bas.strt.array)


def _write_nam_and_bas(m):
    """Write the discretization, BAS6 and the name file (with the
    DATA(BINARY) entries of BAS6)."""
    dis = "DIS" if m.structured else "DISU"
    m.write_input(SelPackList=[dis, "BAS6"])


# ------------------------------------------------------------------ T1


@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("flag", ["none", "double_prec", "double_io"])
def test_bas_strt_dtype_follows_dpin(function_tmpdir, grid, flag):
    m = _flopy_model(function_tmpdir, grid)
    kw = {} if flag == "none" else {flag: True}
    bas = _bas(m, grid, **kw)
    if flag == "none":
        assert bas.strt.dtype == np.float32
        np.testing.assert_array_equal(_strt(bas), STRT.astype(np.float32))
        return
    assert bas.strt.dtype == np.float64
    assert all(u2d.dtype == np.float64 for u2d in bas.strt.util_2ds)
    np.testing.assert_array_equal(_strt(bas), STRT)
    # a scalar that is not exact as REAL is written as an array, not CONSTANT
    bas2 = _bas(_flopy_model(function_tmpdir / "s", grid), grid, strt=STRT[0], **kw)
    entry = bas2.strt.get_file_entry()
    assert "CONSTANT" not in entry and "INTERNAL" in entry
    _write_nam_and_bas(bas2.parent)
    m3 = _load(function_tmpdir / "s", grid)
    np.testing.assert_array_equal(_strt(m3.bas6), STRT[0])


# ------------------------------------------------------------------ T2


@pytest.mark.parametrize("fmt", ["free", "fixed"])
@pytest.mark.parametrize("grid", GRIDS)
def test_bas_strt_dpin_text_roundtrip(function_tmpdir, grid, fmt):
    """A hand-written BAS with DPIN loads without losing digits; FloPy
    rewrites it and the rewritten file gives the hand values again."""
    ws = _hand_text(function_tmpdir / "hand", grid, fixed=(fmt == "fixed"))
    m = _load(ws, grid)
    assert m.bas6.double_prec and m.bas6.strt.dtype == np.float64
    np.testing.assert_array_equal(_strt(m.bas6), STRT)

    # OC is not loaded: its outputs must not keep the original files
    m.remove_external(unit=51)
    m.change_model_ws(str(function_tmpdir / "out"))
    _write_nam_and_bas(m)
    text = (function_tmpdir / "out" / "m.bas").read_text()
    m2 = _load(function_tmpdir / "out", grid)
    assert m2.bas6.strt.dtype == np.float64
    np.testing.assert_array_equal(_strt(m2.bas6), STRT)
    # the written record holds every hand-written value exactly
    tokens = [float(t.replace("D", "E")) for t in text.split()[-3:]]
    assert tokens == list(STRT)


# ------------------------------------------------------------------ T3


BINARY_FORMS = {
    # form: (BAS record, extra name-file line, fixed format)
    "neg_c2": ("EXTERNAL -60 2.0 (BINARY) -1\n", "DATA(BINARY) 60 strt.bin", False),
    "neg_fixed": (
        f"{-60:10d}{'1.0':>10s}{'':>20s}{-1:10d}\n",
        "DATA(BINARY) 60 strt.bin",
        True,
    ),
    "openclose_c2": ("OPEN/CLOSE strt.bin 2.0 (BINARY) -1\n", None, False),
    "posunit": ("EXTERNAL 60 1.0 (BINARY) -1\n", "DATA(BINARY) 60 strt.bin", False),
}


def _hand_binary(ws, grid, form):
    record, nam, fixed = BINARY_FORMS[form]
    ws = _hand(
        ws,
        grid,
        "DPIN DPOUT" if fixed else "FREE DPIN DPOUT",
        record,
        extra_nam=(nam,) if nam else (),
        fixed=fixed,
    )
    _bin8(ws / "strt.bin", STRT, grid)
    return ws


@pytest.mark.parametrize(
    "grid,form,factor",
    [
        ("dis", "neg_c2", 2.0),  # U2DREL8 applies CNSTNT to binary records
        ("dis", "neg_fixed", 1.0),
        ("dis", "openclose_c2", 2.0),
        ("dis", "posunit", 1.0),
        ("disu", "neg_c2", 1.0),  # U1DREL8 does not
        ("disu", "neg_fixed", 1.0),
    ],
)
def test_bas_strt_dpin_binary_load(function_tmpdir, grid, form, factor):
    ws = _hand_binary(function_tmpdir / "hand", grid, form)
    m = _load(ws, grid)
    assert m.bas6.strt.dtype == np.float64
    np.testing.assert_array_equal(_strt(m.bas6), STRT * factor)


# ------------------------------------------------------------------ T4


@pytest.mark.parametrize("form", ["openclose_c2", "posunit"])
def test_bas_strt_dpin_disu_binary_form_rejected(function_tmpdir, form):
    """U1DREL8 reads binary records only on a negative unit: both engines
    stop with a Fortran runtime error on these forms (O7-B probe P2)."""
    ws = _hand_binary(function_tmpdir / "hand", "disu", form)
    with pytest.raises(ValueError, match="1-D array readers"):
        _load(ws, "disu")


# ------------------------------------------------------------------ T5


def _read_bin8(path):
    raw = Path(path).read_bytes()
    assert len(raw) == 52 + 3 * 8, len(raw)
    assert raw[24:40].strip() != b""  # TEXT
    return np.frombuffer(raw[52:], dtype="<f8")


@pytest.mark.parametrize("cnstnt", [1.0, 2.0], ids=["c1", "c2"])
@pytest.mark.parametrize("fmt", ["free", "fixed"])
@pytest.mark.parametrize("flag", ["double_prec", "double_io"])
@pytest.mark.parametrize("grid", GRIDS)
def test_bas_strt_dpin_binary_write(function_tmpdir, grid, flag, fmt, cnstnt):
    m = _flopy_model(function_tmpdir, grid)
    # Util2d writes fixed control records only when the model's
    # array_free_format is off when the array is built
    m.array_free_format = fmt == "free"
    bas = _bas(m, grid, ifrefm=(fmt == "free"), **{flag: True})
    u2d = bas.strt.util_2ds[0]
    u2d.cnstnt = cnstnt
    u2d.format.binary = True
    written = []
    for _ in range(2):  # written twice: same name file, .bas and .ref
        _write_nam_and_bas(m)
        _assert_nam_matches_bas(function_tmpdir)
        written.append(
            [
                (function_tmpdir / f).read_bytes()
                for f in ("m.nam", "m.bas", "strt_layer_1.ref")
            ]
        )
    assert written[0] == written[1]
    expected = STRT * cnstnt
    text = (function_tmpdir / "m.bas").read_text().splitlines()
    record = text[-1]
    nam = (function_tmpdir / "m.nam").read_text().splitlines()
    data = [ln.split() for ln in nam if ln.upper().startswith("DATA(BINARY)")]
    assert len(data) == 1, nam
    unit, fname = int(data[0][1]), data[0][2]
    if fmt == "free":
        assert record.split()[:4] == ["EXTERNAL", str(-unit), "1.0", "(BINARY)"]
    else:  # fixed form: negative LOCAT, CNSTNT 1.0, blank FMTIN, IPRN -1
        assert int(record[:10]) == -unit and float(record[10:20]) == 1.0
        assert record[20:40].strip() == "" and int(record[40:50]) == -1
    # REAL*8 values with the multiplier applied (U1DREL8 does not apply it)
    np.testing.assert_array_equal(_read_bin8(function_tmpdir / fname), expected)
    m2 = _load(function_tmpdir, grid)
    np.testing.assert_array_equal(_strt(m2.bas6), expected)


@pytest.mark.parametrize("grid", GRIDS)
def test_bas_strt_dpin_constant_not_real_rejected(function_tmpdir, grid):
    """CONSTANT is read as REAL: a value that is not exact in single
    precision is refused before the file is opened."""
    m = _flopy_model(function_tmpdir, grid)
    bas = _bas(m, grid, strt=STRT[0], double_prec=True)
    bas.strt.how = "constant"
    with pytest.raises(ValueError, match="REAL"):
        bas.write_file(check=False)
    assert not Path(bas.fn_path).exists()


@pytest.mark.parametrize("grid", GRIDS)
def test_bas_strt_dpin_constant_not_real_rejected_after_binary_layer(
    function_tmpdir, grid
):
    """All layers are checked before anything is written: a binary first
    layer leaves no file when a later CONSTANT is not exact as REAL."""
    m = _flopy_model(function_tmpdir, grid, nlay=2)
    bas = _bas(m, grid, strt=STRT[0], double_prec=True)
    bas.strt.util_2ds[0].format.binary = True
    bas.strt.util_2ds[1].how = "constant"
    with pytest.raises(ValueError, match="REAL"):
        bas.write_file(check=False)
    assert not Path(bas.fn_path).exists()
    assert not list(Path(function_tmpdir).glob("strt*"))


# ------------------------------------------------------------------ T6

# sha256 of the BAS files (heading line removed, line ends as LF) and of the
# binary layer written by the base 92227d17 without DPIN/DPIO
# (USGT_repro/o7_b_bas_strt_dpin_20261218/probes/t6_golden.py)
BASE_SHA256 = {
    "dis_array_fixed/m.bas": (
        "b6f8d6ed3ed2179a21cafbf7872bd3798641bbedb20ba305bacb109b87b07938"
    ),
    "dis_array_fixed_dpout/m.bas": (
        "1d455b7cd36989650c2fea37e55c02247e63436ff488ec0234a2d61f46c82f71"
    ),
    "dis_array_free/m.bas": (
        "678b3346e59a448541bc0e07b09285b2819cf2cfa329379ec13970b75cf4f60c"
    ),
    "dis_array_free_bin/m.bas": (
        "c64cb2790acac932a3e68af907213c846491cc744a4df83d9443c0433acf0c17"
    ),
    "dis_array_free_bin/strt_layer_2.ref": (
        "95379e3d82936d93c8db7d2eee5144742fedb6aa399d2ff090ebc817b9b47e82"
    ),
    "dis_array_free_dpout/m.bas": (
        "25640d11b9cf48ff0e6e6587eca69c80d597c724dd34e21040870eb62a7a8dc5"
    ),
    "dis_const_fixed/m.bas": (
        "cfa570b80f9b9f58188c46753e81cc93b52d1d0bc994748e5af03a4850836c70"
    ),
    "dis_const_fixed_dpout/m.bas": (
        "df4476297ef8c37e3abe744bde5ef46375f7c7af89c161b9c4109414665d2276"
    ),
    "dis_const_free/m.bas": (
        "3d72c5a973308a60dcf675d2d8db3c8813e4459a478f81792f618e02f8d29f1b"
    ),
    "dis_const_free_dpout/m.bas": (
        "9949ecc5130d51061d4b33b41b2e79e36bdb02254659618f1b9b03a6004c4a26"
    ),
    "disu_array_fixed/m.bas": (
        "bfe36f6c09504f7c2ed14250d3f7c4fe7b1afc5ceca71d86886750fd8194865a"
    ),
    "disu_array_fixed_dpout/m.bas": (
        "8be97ccc5d13fec482cc8ae10d679648d47f8d7328d5d003f2a6a9b150762bc6"
    ),
    "disu_array_free/m.bas": (
        "6e81ede046240a55458d895a48f13b1a746b60c60f0da349b2b8e644c77ae998"
    ),
    "disu_array_free_dpout/m.bas": (
        "8befddddb2253d6cc8130a07d313d142b7fa5cd81d6743f479f9ce70a0aea63e"
    ),
    "disu_const_fixed/m.bas": (
        "981a45eeefaed733036dd6b319d744d3a53b12f8c42e4909dae9f9bf955ad537"
    ),
    "disu_const_fixed_dpout/m.bas": (
        "5b825b5ac4e2ceabb7951601a69c3ae7d77b44741a98d593f08f416625b5376d"
    ),
    "disu_const_free/m.bas": (
        "812a4b32fa3a3ea3ace1f3267a3fca39f1f1a4503a586c637c95150580e1b33a"
    ),
    "disu_const_free_dpout/m.bas": (
        "b164ed88ee5ad7aa64a2c449822e0831c7c98fc6d95d9ebd51bc8d6a729feb0d"
    ),
}


def _sha(path):
    b = Path(path).read_bytes()
    if path.suffix == ".bas":
        b = b.replace(b"\r\n", b"\n").split(b"\n", 1)[1]
    return hashlib.sha256(b).hexdigest()


@pytest.mark.parametrize("case", sorted({k.split("/")[0] for k in BASE_SHA256}))
def test_bas_strt_no_dpin_bytes_equal_base(function_tmpdir, case):
    grid, kind, fmt, *rest = case.split("_")
    m = _flopy_model(function_tmpdir, grid, nlay=2)
    if kind == "const":
        strt = 25.0
    elif grid == "dis":
        strt = np.array([STRT, STRT + 1.0]).reshape(2, 1, 3)
    else:
        strt = [STRT, STRT + 1.0]
    bas = MfUsgBas(
        m,
        ibound=1,
        strt=strt,
        structured=(grid == "dis"),
        ifrefm=(fmt == "free"),
        double_out="dpout" in rest,
    )
    if "bin" in rest:
        bas.strt.util_2ds[1].format.binary = True
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        bas.write_file(check=False)
    expected = {
        k.split("/")[1]: v for k, v in BASE_SHA256.items() if k.startswith(f"{case}/")
    }
    written = {p.name: _sha(p) for p in Path(function_tmpdir).iterdir() if p.is_file()}
    assert written == expected


# ------------------------------------------------------------------ T7


@pytest.mark.parametrize("binary", [False, True], ids=["text", "binary"])
@pytest.mark.parametrize("how", ["flag_after", "assigned_single"])
@pytest.mark.parametrize("grid", GRIDS)
def test_bas_strt_single_with_dpin_written_exactly(function_tmpdir, grid, how, binary):
    """DPIN/DPIO set after the package was built, or a float32 strt assigned
    with DPIN active: the stored float32 values are written in double
    precision as they are (exact conversion), with a warning."""
    m = _flopy_model(function_tmpdir, grid)
    if how == "flag_after":
        bas = _bas(m, grid)
        bas.double_prec = True
    else:
        bas = _bas(m, grid, double_io=True)
        shape = (1, 1, 3) if grid == "dis" else bas.strt.shape
        bas.strt = Util3d(
            m, shape, np.float32, _layer_value(grid, STRT), name="strt", locat=13
        )
    assert bas.strt.dtype == np.float32
    if binary:
        bas.strt.util_2ds[0].format.binary = True
    with pytest.warns(UserWarning, match="single precision"):
        _write_nam_and_bas(m)
    assert bas.strt.dtype == np.float32  # the stored array is not changed
    m2 = _load(function_tmpdir, grid)
    assert m2.bas6.strt.dtype == np.float64
    np.testing.assert_array_equal(
        _strt(m2.bas6), STRT.astype(np.float32).astype(np.float64)
    )


@pytest.mark.parametrize("binary", [False, True], ids=["text", "binary"])
@pytest.mark.parametrize("grid", GRIDS)
def test_bas_strt_double_without_dpin_written_single(function_tmpdir, grid, binary):
    """DPIN turned off with float64 strt: written in single precision, as
    USG-T reads it, with a warning when a value is not exact as REAL."""
    m = _flopy_model(function_tmpdir, grid)
    bas = _bas(m, grid, double_prec=True)
    bas.double_prec = False
    if binary:
        bas.strt.util_2ds[0].format.binary = True
    with pytest.warns(UserWarning, match="not exact"):
        _write_nam_and_bas(m)
    assert bas.strt.dtype == np.float64
    m2 = _load(function_tmpdir, grid)
    assert m2.bas6.strt.dtype == np.float32
    # as written for float32 strt today: binary REAL, or text with the
    # default (E15.6) format
    expected = STRT.astype(np.float32)
    if not binary:
        expected = np.array([f"{v:15.6E}" for v in expected], dtype=np.float32)
    np.testing.assert_array_equal(_strt(m2.bas6), expected)


@pytest.mark.parametrize("grid", GRIDS)
def test_bas_strt_double_exact_without_dpin_no_warning(function_tmpdir, grid):
    m = _flopy_model(function_tmpdir, grid)
    bas = _bas(m, grid, strt=np.array([25.0, 26.0, 27.5]), double_prec=True)
    bas.double_prec = False
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        _write_nam_and_bas(m)
    np.testing.assert_array_equal(
        _strt(_load(function_tmpdir, grid).bas6), [25.0, 26.0, 27.5]
    )


# ------------------------------------------------------------------ T8


def _run_heads(ws, ncell=3):
    success, buff = run_model(
        USGT_EXE, "m.nam", model_ws=str(ws), silent=True, report=True
    )
    assert success and any("normal termination" in b.lower() for b in buff), buff
    raw = (Path(ws) / "m.hds").read_bytes()
    assert len(raw) == 52 + ncell * 8, len(raw)  # one REAL*8 record (DPOUT)
    heads = np.frombuffer(raw[52:], dtype="<f8")
    # FloPy's reader gives the same REAL*8 values (cross-check)
    hf = HeadFile(str(Path(ws) / "m.hds"), precision="double")
    np.testing.assert_array_equal(np.ravel(hf.get_data()), heads)
    hf.close()
    return heads


def _flopy_rewrite(src, dst, grid, binary=False, toggle=False):
    """Load the hand model's DIS/DISU and BAS6 with FloPy, write BAS6 (and
    its binary layer) into dst next to copies of the other hand files."""
    m = _load(src, grid)
    dst = Path(dst)
    dst.mkdir()
    for name in (_dis_name(grid), "m.lpf", "m.sms", "m.oc"):
        (dst / name).write_text((Path(src) / name).read_text())
    m.change_model_ws(str(dst))
    if toggle:
        m.bas6.double_prec = True
    if binary:
        m.bas6.strt.util_2ds[0].format.binary = True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        m.bas6.write_file(check=False)
    nam = (Path(src) / "m.nam").read_text()
    for unit, fname, binflag in zip(
        m.external_units, m.external_fnames, m.external_binflag
    ):
        if binflag and Path(fname).name.startswith("strt"):
            nam += f"{'DATA(BINARY)' if binflag else 'DATA'} {unit} {fname}\n"
    (dst / "m.nam").write_text(nam)
    return dst


@requires_usgt
@pytest.mark.parametrize("double", ["DPIN DPOUT", "DPIO"], ids=["dpin", "dpio"])
@pytest.mark.parametrize("grid", GRIDS)
def test_usgt_exe_bas_strt_dpin(function_tmpdir, grid, double):
    hand = _hand_text(function_tmpdir / "hand", grid, double=double)
    heads = _run_heads(hand)
    # fixed cells keep STRT with every digit (HNEW is REAL*8)
    np.testing.assert_array_equal(heads[[0, 2]], STRT[[0, 2]])

    for name, binary in (("text", False), ("binary", True)):
        out = _flopy_rewrite(hand, function_tmpdir / name, grid, binary=binary)
        if binary:
            assert "EXTERNAL" in (out / "m.bas").read_text()
        np.testing.assert_array_equal(_run_heads(out), heads)

    # sensitivity: changing the 11th significant digit changes the result
    sens = STRT.copy()
    sens[0] = 1234.56789022
    hs = _run_heads(
        _hand_text(function_tmpdir / "sens", grid, values=sens, double=double)
    )
    assert hs[0] == sens[0] and hs[0] != heads[0]

    # negative control: the same model without DPIN loses the digits
    nod = _hand_text(function_tmpdir / "nodpin", grid, dpin=False)
    hn = _run_heads(nod)
    np.testing.assert_array_equal(hn[[0, 2]], STRT[[0, 2]].astype(np.float32))
    assert hn[0] != heads[0]
    # and FloPy rewrites it as today (float32 text, E15.6): the digits stay lost
    hf = _run_heads(_flopy_rewrite(nod, function_tmpdir / "nodpin_fp", grid))
    np.testing.assert_array_equal(hf[[0, 2]], np.float32(float("1.234568E+03")))


@requires_usgt
@pytest.mark.parametrize("grid", GRIDS)
def test_usgt_exe_bas_strt_dpin_set_after_load(function_tmpdir, grid):
    """Risk r1: DPIN set after a single-precision load writes the stored
    float32 values exactly; USG-T reads them as such."""
    nod = _hand_text(function_tmpdir / "nodpin", grid, dpin=False)
    out = _flopy_rewrite(nod, function_tmpdir / "toggled", grid, toggle=True)
    assert "DPIN" in (out / "m.bas").read_text().splitlines()[1]
    heads = _run_heads(out)
    np.testing.assert_array_equal(
        heads[[0, 2]], STRT[[0, 2]].astype(np.float32).astype(np.float64)
    )


# --------------------------------------------- DIS with NROW > 1, NCOL > 1

STRT23 = np.array(
    [
        [1234.56789012, 1200.0, 1234.56789112],
        [1234.56789212, 1234.56789312, 1234.56789412],
    ]
)
DIS23 = """# DIS 1x2x3
1 2 3 1 4 2
0
CONSTANT 10.0
CONSTANT 10.0
CONSTANT 2000.0
CONSTANT 0.0
1.0 1 1.0 SS
"""


def _hand_dis23(ws):
    """Hand-written DPIN model, 1 layer, 2 rows, 3 columns, distinct STRT
    in every cell; only cell (1, 2) is active."""
    ws = _hand(ws, "dis", "FREE DPIN DPOUT", "")
    (ws / "m.dis").write_text(DIS23)
    values = "\n".join(" ".join(f"{v:.12f}" for v in row) for row in STRT23)
    (ws / "m.bas").write_text(
        "# BAS6 hand 2x3\nFREE DPIN DPOUT\n"
        "INTERNAL 1 (FREE) -1\n-1 1 -1\n-1 -1 -1\n-999.99\n"
        f"INTERNAL 1.0 (FREE) -1\n{values}\n"
    )
    return ws


def _read_bin8_header(path):
    raw = Path(path).read_bytes()
    ncol, nrow, ilay = np.frombuffer(raw[40:52], dtype="<i4")
    return int(ncol), int(nrow), int(ilay), np.frombuffer(raw[52:], dtype="<f8")


def test_bas_strt_dpin_binary_dis_rows_and_columns(function_tmpdir):
    hand = _hand_dis23(function_tmpdir / "hand")
    m = _load(hand, "dis")
    np.testing.assert_array_equal(m.bas6.strt.array[0], STRT23)
    # OC is not loaded: its outputs must not keep the original files
    m.remove_external(unit=51)
    m.change_model_ws(str(function_tmpdir / "out"))
    m.bas6.strt.util_2ds[0].format.binary = True
    _write_nam_and_bas(m)
    ncol, nrow, ilay, values = _read_bin8_header(
        function_tmpdir / "out" / "strt_layer_1.ref"
    )
    # header as in a head file: NCOL, NROW and the layer; values by rows
    assert (ncol, nrow, ilay) == (3, 2, 1)
    np.testing.assert_array_equal(values, STRT23.ravel())
    m2 = _load(function_tmpdir / "out", "dis")
    np.testing.assert_array_equal(m2.bas6.strt.array[0], STRT23)


@requires_usgt
def test_usgt_exe_bas_strt_dpin_dis_rows_and_columns(function_tmpdir):
    hand = _hand_dis23(function_tmpdir / "hand")
    heads = _run_heads(hand, ncell=6).reshape(2, 3)
    fixed = np.array([[1, 0, 1], [1, 1, 1]], dtype=bool)
    np.testing.assert_array_equal(heads[fixed], STRT23[fixed])
    for name, binary in (("text", False), ("binary", True)):
        dst = function_tmpdir / name
        out = _flopy_rewrite(hand, dst, "dis", binary=binary)
        got = _run_heads(out, ncell=6).reshape(2, 3)
        np.testing.assert_array_equal(got, heads)  # cell by cell


# ---------------------- binary layer that leaves the REAL*8 path (B-G5)


def _leave_binary(m, variant):
    if variant == "dpin_off":
        m.bas6.double_prec = False
    else:
        m.bas6.strt.util_2ds[0].format.binary = False


def _strt_data_lines(ws):
    return [
        ln
        for ln in (Path(ws) / "m.nam").read_text().splitlines()
        if ln.upper().startswith("DATA") and "strt" in ln.lower()
    ]


def _bas_strt_units(ws):
    """Units the STRT control records of m.bas read (EXTERNAL, or a fixed
    record with a LOCAT other than the .bas unit 13)."""
    units = set()
    for ln in (Path(ws) / "m.bas").read_text().splitlines():
        if "strt" not in ln.lower():
            continue
        if ln.startswith("EXTERNAL"):
            units.add(abs(int(ln.split()[1])))
            continue
        try:
            locat = int(ln[:10])
        except ValueError:
            continue
        if locat != 0 and abs(locat) != 13:
            units.add(abs(locat))
    return units


def _assert_bas_units_in_nam(ws):
    """Every STRT unit the .bas reads has a name-file entry."""
    nam_units = {int(ln.split()[1]) for ln in _strt_data_lines(ws)}
    assert _bas_strt_units(ws) <= nam_units, (
        _strt_data_lines(ws),
        (Path(ws) / "m.bas").read_text().splitlines()[-1],
    )


def _assert_nam_matches_bas(ws):
    """Every STRT unit the .bas reads has its name-file entry, and the
    name file has no other STRT entry."""
    _assert_bas_units_in_nam(ws)
    nam_units = {int(ln.split()[1]) for ln in _strt_data_lines(ws)}
    assert nam_units == _bas_strt_units(ws), (
        _strt_data_lines(ws),
        (Path(ws) / "m.bas").read_text().splitlines()[-1],
    )


def _entry_removed_when_layer_leaves(ws, grid, variant, fmt):
    m = _flopy_model(ws, grid)
    m.array_free_format = fmt == "free"
    bas = _bas(m, grid, ifrefm=(fmt == "free"), double_prec=True)
    bas.strt.util_2ds[0].format.binary = True
    _write_nam_and_bas(m)
    assert len(_strt_data_lines(ws)) == 1
    _assert_nam_matches_bas(ws)
    _leave_binary(m, variant)
    if grid == "disu" and variant == "dpin_off":
        # the layer stays binary, now a REAL*4 record (U1DREL) in the same
        # file and on the same unit: the entry stays
        entries = list(zip(m.external_fnames, m.external_units))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            _write_nam_and_bas(m)
        assert list(zip(m.external_fnames, m.external_units)) == entries
        _assert_nam_matches_bas(ws)
        assert (ws / "strt_layer_1.ref").stat().st_size == 44 + 3 * 4
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        _write_nam_and_bas(m)
    _assert_nam_matches_bas(ws)
    if fmt == "free" or variant == "to_text":
        assert _strt_data_lines(ws) == []
    assert "EXTERNAL" not in (ws / "m.bas").read_text()


@pytest.mark.parametrize("variant", ["dpin_off", "to_text"])
@pytest.mark.parametrize("grid", GRIDS)
def test_bas_strt_binary_entry_removed_when_layer_leaves(
    function_tmpdir, grid, variant
):
    _entry_removed_when_layer_leaves(function_tmpdir, grid, variant, "free")


@pytest.mark.parametrize("variant", ["dpin_off", "to_text"])
@pytest.mark.parametrize("grid", GRIDS)
def test_bas_strt_binary_entry_removed_when_layer_leaves_fixed(
    function_tmpdir, grid, variant
):
    """T1: as above with fixed-format records. With DPIN off, the fixed
    single-precision binary record has its own entry (Util2d) on the
    same file: it must stay, since the .bas reads it (R1)."""
    _entry_removed_when_layer_leaves(function_tmpdir, grid, variant, "fixed")


def _fixed_bas(m, grid):
    """Build the loaded BAS6 again with fixed-format arrays (Util2d takes
    the format of the model when it is built)."""
    old = m.bas6
    m.array_free_format = False
    ibound, strt = old.ibound.array, old.strt.array
    if grid == "disu":
        ibound, strt = [np.ravel(ibound)], [np.ravel(strt)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return MfUsgBas(
            m,
            ibound=ibound,
            strt=strt,
            ifrefm=False,
            hnoflo=old.hnoflo,
            double_prec=True,
            double_out=True,
            structured=(grid == "dis"),
        )


def _engine_entry_removed(ws, grid, variant, fmt):
    hand = _hand_text(ws / "hand", grid)
    m = MfUsg.load("m.nam", model_ws=str(hand), check=False)
    out = ws / "out"
    m.change_model_ws(str(out))
    if fmt == "fixed":
        _fixed_bas(m, grid)
    m.bas6.strt.util_2ds[0].format.binary = True
    m.write_input()
    _assert_nam_matches_bas(out)
    np.testing.assert_array_equal(_run_heads(out)[[0, 2]], STRT[[0, 2]])
    _leave_binary(m, variant)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        m.write_input()
    # the engine first: it stops if the .bas reads a unit with no entry
    expected = STRT if variant == "to_text" else STRT.astype(np.float32)
    np.testing.assert_array_equal(_run_heads(out)[[0, 2]], expected[[0, 2]])
    _assert_nam_matches_bas(out)
    if fmt == "free":
        assert _strt_data_lines(out) == []


ENGINE_LEAVE = pytest.mark.parametrize(
    "grid, variant",
    [("dis", "dpin_off"), ("dis", "to_text"), ("disu", "to_text")],
    ids=["dis-dpin_off", "dis-to_text", "disu-to_text"],
)


@requires_usgt
@ENGINE_LEAVE
def test_usgt_exe_bas_strt_binary_entry_removed(function_tmpdir, grid, variant):
    """The whole hand model loaded and written by FloPy twice in the same
    folder: with DPIN and a binary layer, then with DPIN off or the layer
    as text. (DISU with DPIN off writes OPEN/CLOSE (BINARY), which U1DREL
    does not read: separate item.)"""
    _engine_entry_removed(function_tmpdir, grid, variant, "free")


@requires_usgt
@ENGINE_LEAVE
def test_usgt_exe_bas_strt_binary_entry_removed_fixed(function_tmpdir, grid, variant):
    """T1 and R1: the same with a fixed-format BAS6."""
    _engine_entry_removed(function_tmpdir, grid, variant, "fixed")


@pytest.mark.parametrize("fmt", ["free", "fixed"])
def test_bas_strt_binary_sequence_entries(function_tmpdir, fmt):
    """DIS, binary layer: DPIN, off, off again, on again, layer as text,
    binary again. After each write the name file has exactly the STRT
    entries the .bas reads; with the layer as text, none. In fixed format
    each write with DPIN off gives a new unit (Util2d)."""
    m = _flopy_model(function_tmpdir, "dis")
    m.array_free_format = fmt == "free"
    bas = _bas(m, "dis", ifrefm=(fmt == "free"), double_prec=True)
    u2d = bas.strt.util_2ds[0]
    u2d.format.binary = True
    steps = [
        ("dpin", lambda: None),
        ("off", lambda: setattr(bas, "double_prec", False)),
        ("off", lambda: None),  # off twice in a row
        ("on", lambda: setattr(bas, "double_prec", True)),
        ("text", lambda: setattr(u2d.format, "binary", False)),
        ("binary", lambda: setattr(u2d.format, "binary", True)),
    ]
    units = []
    for name, change in steps:
        change()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            _write_nam_and_bas(m)
        _assert_nam_matches_bas(function_tmpdir)
        units.append(_bas_strt_units(function_tmpdir))
        n = len(_strt_data_lines(function_tmpdir))
        if name == "text" or (name == "off" and fmt == "free"):
            assert n == 0, name
        else:
            assert n == 1, name
    if fmt == "fixed":
        # off, off: a new unit each time; on again reuses the last one
        assert units[1] != units[2]
        assert units[3] == units[2]


@pytest.mark.parametrize(
    "grid, fmt", [("dis", "free"), ("dis", "fixed"), ("disu", "free")]
)
def test_bas_strt_single_dpin_on_then_off_entries(function_tmpdir, grid, fmt):
    """T2: float32 strt, DPIN set after (REAL*8 binary layer registered),
    then DPIN off again: the name file keeps only the entries the .bas
    reads. In DISU the layer goes back to text (a 1-D single-precision
    binary layer is refused)."""
    m = _flopy_model(function_tmpdir, grid)
    m.array_free_format = fmt == "free"
    bas = _bas(m, grid, ifrefm=(fmt == "free"))
    assert bas.strt.dtype == np.float32
    bas.strt.util_2ds[0].format.binary = True
    bas.double_prec = True
    with pytest.warns(UserWarning, match="single precision"):
        _write_nam_and_bas(m)
    assert len(_strt_data_lines(function_tmpdir)) == 1
    _assert_nam_matches_bas(function_tmpdir)
    bas.double_prec = False
    if grid == "disu":
        bas.strt.util_2ds[0].format.binary = False
    _write_nam_and_bas(m)
    _assert_nam_matches_bas(function_tmpdir)
    if fmt == "free":
        assert _strt_data_lines(function_tmpdir) == []


@pytest.mark.parametrize("fmt", ["free", "fixed"])
def test_bas_strt_disu_single_binary_after_double(function_tmpdir, fmt):
    """Finding A: DISU, a binary layer written as REAL*8, then DPIN off.
    The single-precision copy is written as a REAL*4 record (U1DREL) in
    the same file, on the same unit: the name file does not change."""
    m = _flopy_model(function_tmpdir, "disu")
    m.array_free_format = fmt == "free"
    bas = _bas(m, "disu", ifrefm=(fmt == "free"), double_prec=True)
    bas.strt.util_2ds[0].format.binary = True
    _write_nam_and_bas(m)
    files = ("m.nam", "m.bas", "strt_layer_1.ref")
    before = [(function_tmpdir / f).read_bytes() for f in files]
    entries = list(zip(m.external_fnames, m.external_units))
    bas.double_prec = False
    with pytest.warns(UserWarning, match="not exact"):
        _write_nam_and_bas(m)
    after = [(function_tmpdir / f).read_bytes() for f in files]
    assert after[0] == before[0]
    assert list(zip(m.external_fnames, m.external_units)) == entries
    unit = entries[0][1]
    record = after[1].decode().splitlines()[-1]
    if fmt == "free":
        assert record.split()[:2] == ["EXTERNAL", str(-unit)], record
    else:
        assert int(record[:10]) == -unit, record
    raw = after[2]
    assert len(raw) == 44 + 3 * 4, len(raw)
    np.testing.assert_array_equal(
        np.frombuffer(raw[44:], dtype="<f4"), STRT.astype(np.float32)
    )


@pytest.mark.parametrize("binary", [False, True], ids=["text", "binary"])
@pytest.mark.parametrize("grid", GRIDS)
def test_bas_strt_single_with_dpin_keeps_multiplier(function_tmpdir, grid, binary):
    """P1: the D1 copy (float32 strt, DPIN set after) keeps the multiplier."""
    m = _flopy_model(function_tmpdir, grid)
    bas = _bas(m, grid)
    bas.strt.util_2ds[0].cnstnt = 2.0
    bas.double_prec = True
    if binary:
        bas.strt.util_2ds[0].format.binary = True
    with pytest.warns(UserWarning, match="single precision"):
        _write_nam_and_bas(m)
    m2 = _load(function_tmpdir, grid)
    np.testing.assert_array_equal(
        _strt(m2.bas6), STRT.astype(np.float32).astype(np.float64) * 2.0
    )


@pytest.mark.parametrize("grid", GRIDS)
def test_bas_strt_binary_user_entry_not_removed(function_tmpdir, grid):
    """Finding B: an entry of the same name added by the user (unit 77) is
    used for the binary layer but never removed by the package."""
    m = _flopy_model(function_tmpdir, grid)
    m.add_external("strt_layer_1.ref", 77, binflag=True)
    bas = _bas(m, grid, double_prec=True)
    bas.strt.util_2ds[0].format.binary = True
    _write_nam_and_bas(m)
    assert (function_tmpdir / "m.bas").read_text().splitlines()[-1].split()[1] == (
        "-77"
    )
    _assert_nam_matches_bas(function_tmpdir)
    bas.strt.util_2ds[0].format.binary = False
    _write_nam_and_bas(m)
    _assert_bas_units_in_nam(function_tmpdir)  # 77 stays, not read
    assert "strt_layer_1.ref" in m.external_fnames
    assert m.external_units[m.external_fnames.index("strt_layer_1.ref")] == 77
    assert len(_strt_data_lines(function_tmpdir)) == 1


@pytest.mark.parametrize("grid", GRIDS)
def test_bas_strt_replaced_bas_leaves_entries(function_tmpdir, grid):
    """Finding E (declared limit): a new MfUsgBas after a write with DPIN
    and a binary layer leaves the old DATA(BINARY) entry in the name file;
    model.remove_external removes it."""
    m = _flopy_model(function_tmpdir, grid)
    bas = _bas(m, grid, double_prec=True)
    bas.strt.util_2ds[0].format.binary = True
    _write_nam_and_bas(m)
    assert len(_strt_data_lines(function_tmpdir)) == 1
    _assert_nam_matches_bas(function_tmpdir)
    _bas(m, grid)  # replaces BAS6, no DPIN, text
    _write_nam_and_bas(m)
    _assert_bas_units_in_nam(function_tmpdir)  # the old entry is not read
    assert len(_strt_data_lines(function_tmpdir)) == 1
    assert "EXTERNAL" not in (function_tmpdir / "m.bas").read_text()
    m.remove_external(fname="strt_layer_1.ref")
    _write_nam_and_bas(m)
    assert _strt_data_lines(function_tmpdir) == []


def test_bas_strt_binary_user_entry_fixed_dpin_off(function_tmpdir):
    """Finding B in fixed format (B-G10): the user entry (unit 77) is used
    with DPIN; with DPIN off, the fixed single-precision binary record of
    Util2d replaces the entry of the same file name with its own unit (as
    without this package), and the .bas reads that unit."""
    m = _flopy_model(function_tmpdir, "dis")
    m.array_free_format = False
    m.add_external("strt_layer_1.ref", 77, binflag=True)
    bas = _bas(m, "dis", ifrefm=False, double_prec=True)
    bas.strt.util_2ds[0].format.binary = True
    _write_nam_and_bas(m)
    assert _bas_strt_units(function_tmpdir) == {77}
    _assert_nam_matches_bas(function_tmpdir)
    bas.double_prec = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        _write_nam_and_bas(m)
    _assert_nam_matches_bas(function_tmpdir)
    (unit,) = _bas_strt_units(function_tmpdir)
    assert unit != 77
    assert 77 not in m.external_units
