"""Arrays that USG-T reads in double precision (U1DREL8/U2DREL8).

TOP and BOT of DISU (U1DREL8 by layer, gwf2basu1.f :549, :558) and TOP and
BOTM of DIS (U2DREL8, :393, :419-421) are always read in double precision.
CONC and IMCONC of BCT (glo2btnu1.f :1450, :2015) and CONCIM of DPT
(U1DREL8 by layer in both grids, gwt2dptu1.f :624) are read in double
precision when BAS has DPIN or DPIO (IDPIN=1). Both readers take CONSTANT
and the multiplier as REAL (utl7u1.f :838-844, :1479-1485) and read binary
records with a 52-byte header (REAL*8 PERTIM and TOTIM); U2DREL8 also reads
(BINARY) on a positive unit and OPEN/CLOSE (BINARY) and applies the
multiplier to binary data, U1DREL8 does neither (:853-871, :1491-1558). The
heat scalars of BCT item 1c (HTCONDW, RHOW, HTCAPW) are REAL, read
list-directed.

The reference is always a model written by hand in the test. The run tests
compare two runs of the same executable on the same machine (the hand model
and the model written by FloPy), with no stored engine results; results are
read from the REAL*8 binary output (BAS DPOUT). Heads compare bit for bit;
concentrations and temperatures pass through the solver, so they compare
with an absolute tolerance of 1e-14 and a sensitivity check asks for a
difference of at least 1e-9 in every record. Records written by FloPy are
read back as USG-T reads them (_real_record).

TOP, BOTM (DIS) and TOP, BOT (DISU) keep single precision in the public
arrays, as in the official FloPy; the values written must still be
the double-precision values loaded or given, while the arrays are not
changed. CONC, IMCONC and CONCIM follow DPIN/DPIO; these tests make no
assumption on their stored dtype.
"""

import copy
import re
import struct
from pathlib import Path

import numpy as np
import pytest

from autotest.usgt_exe import USGT_EXE, requires_usgt
from flopy.mbase import run_model
from flopy.mfusg import (
    MfUsg,
    MfUsgBas,
    MfUsgBct,
    MfUsgDis,
    MfUsgDisU,
    MfUsgDpt,
    MfUsgLpf,
    MfUsgOc,
    MfUsgSms,
)
from flopy.utils import Util2d, Util3d

GRIDS = ["dis", "disu"]
ATOL = 1e-14  # solver noise on concentrations and temperatures
SENS = 1e-9  # smallest difference a sensitivity check accepts
HDR = 52  # REAL*8 record header: KSTP, KPER, PERTIM, TOTIM, TEXT, N1, N2, ILAY

# 17 significant digits; none of them is exact in single precision
TOP = np.array([100.123456789012345, 100.223456789012345, 100.323456789012345])
BOT = np.array([98.987654321098765, 98.887654321098765, 98.787654321098765])
BOT2 = np.array([78.987654321098765, 78.887654321098765, 78.787654321098765])
TOPN = np.array([100.135791357913579, 100.235791357913579, 100.335791357913579])
BOTN = np.array([98.975308641975308, 98.875308641975308, 98.775308641975308])
BOT2N = np.array([78.975308641975308, 78.875308641975308, 78.775308641975308])
TS, BS = 100.1, 98.9  # decimal scalars, not exact in single precision

_B = 0.123456789012345678
CONC = _B + 0.1 * np.arange(5)
IMCONC = 2 * _B + 0.1 * np.arange(5)
CONCIM1 = 3 * _B + 0.1 * np.arange(5)
CONCIM2 = 4 * _B + 0.1 * np.arange(5)
TR_NAMES = ("conc", "imconc", "concim1", "concim2")
TR_VALUES = dict(zip(TR_NAMES, (CONC, IMCONC, CONCIM1, CONCIM2)))
TR_CONST = dict(zip(TR_NAMES, ("0.1", "0.2", "0.3", "0.4")))
TR_UNITS = dict(zip(TR_NAMES, (61, 62, 63, 64)))

HW, RW, CW = 584700.0, 998.2, 4174.0  # HTCONDW, RHOW, HTCAPW
TEMP = np.array([10.0, 20.0, 40.0, 20.0, 10.0])


def r17(v):
    return f"{float(v):.17g}"


def f32(v):
    return np.asarray(v, dtype=np.float32).astype(np.float64)


def _free(vals, cnstnt="1.0"):
    return f"INTERNAL {cnstnt} (FREE) -1\n" + " ".join(r17(v) for v in vals) + "\n"


def _fixed(vals, locat, cnstnt="1.0"):
    """Fixed control record (LOCAT, CNSTNT, FMTIN, IPRN) with the values in
    the same file, 17 significant digits."""
    fmt = f"({len(vals)}E25.17)"
    return (
        f"{locat:10d}{cnstnt:>10s}{fmt:>20s}{-1:10d}\n"
        + "".join(f"{v:25.17E}" for v in vals)
        + "\n"
    )


def _fixed_const(value):
    return f"{0:10d}{value:>10s}{'':>20s}{-1:10d}\n"


def _record(form, vals, locat):
    return _fixed(vals, locat) if form == "fixed" else _free(vals)


# binary record forms for unit u and file f (hand files); "neg" forms are
# read by both readers, the others only by U2DREL8
BIN_FORMS = {
    "fixed_neg": lambda u, f, c="1.0": f"{-u:10d}{c:>10s}{'':>20s}{-1:10d}\n",
    "external_neg": lambda u, f, c="1.0": f"EXTERNAL {-u} {c} (BINARY) -1\n",
    "external_pos": lambda u, f, c="1.0": f"EXTERNAL {u} {c} (BINARY) -1\n",
    "openclose": lambda u, f, c="1.0": f"OPEN/CLOSE {f} {c} (BINARY) -1\n",
}


def _bin8(path, values, n1, n2, text):
    """REAL*8 array record: 52-byte header, then the values."""
    head = struct.pack("<2i2d16s3i", 1, 1, 1.0, 1.0, text, n1, n2, 1)
    assert len(head) == HDR
    Path(path).write_bytes(head + struct.pack(f"<{len(values)}d", *values))


def _read_bin8(path, n):
    """All REAL*8 records of a DPOUT output file: list of (TEXT, values)."""
    raw = Path(path).read_bytes()
    size = HDR + 8 * n
    assert raw and len(raw) % size == 0, (path, len(raw))
    out = []
    for i in range(0, len(raw), size):
        text = raw[i + 24 : i + 40].decode("ascii").strip()
        vals = np.array(struct.unpack(f"<{n}d", raw[i + HDR : i + size]))
        out.append((text, vals))
    return out


def _nam(ws, entries):
    (Path(ws) / "m.nam").write_text("\n".join(entries) + "\n")


def _nam_entries(ws):
    """(file type, unit, file name) of the name file entries."""
    out = []
    for ln in (Path(ws) / "m.nam").read_text().splitlines():
        tok = ln.split()
        if tok and not ln.startswith("#"):
            out.append((tok[0].upper(), int(tok[1]), tok[2]))
    return out


def _nam_files(ws):
    return {unit: Path(ws) / name for _, unit, name in _nam_entries(ws)}


def _copy(src, dst, names):
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for name in names:
        (dst / name).write_bytes((Path(src) / name).read_bytes())


def _run(ws):
    success, buff = run_model(
        USGT_EXE, "m.nam", model_ws=str(ws), silent=True, report=True
    )
    assert success and any("normal termination" in b.lower() for b in buff), buff
    return Path(ws)


def _assert_same_records(got, ref):
    assert [t for t, _ in got] == [t for t, _ in ref]
    for (_, g), (_, r) in zip(got, ref):
        np.testing.assert_allclose(g, r, rtol=0, atol=ATOL)


def _assert_sensitive(a, b, each=True):
    """Two runs differ by SENS or more: in every record (each), or in one
    record at least."""
    assert len(a) == len(b) and a
    diffs = [np.abs(x - y).max() for (_, x), (_, y) in zip(a, b)]
    if each:
        assert min(diffs) >= SENS, diffs
    else:
        assert max(diffs) >= SENS, diffs


# ---------------------------------------------------- engine-like reader


def _real_record(lines, pos, n, unit, files=None):
    """Read one array record from lines[pos] as USG-T does: CONSTANT and the
    multiplier as REAL, values of a text record in double precision (in the
    same file, or in a file of the name file given in files by unit).
    Return (values, record lines, next position). A binary record fails the
    test."""
    line = lines[pos]
    tok = line.split()
    word = tok[0].upper()
    if word == "CONSTANT":
        return np.full(n, float(np.float32(tok[1]))), [line], pos + 1
    source = None
    if word == "INTERNAL":
        cnstnt = tok[1]
    elif word in ("EXTERNAL", "OPEN/CLOSE"):
        raise AssertionError(f"not a text record of this file: {line!r}")
    else:
        locat = int(line[:10])
        cnstnt = line[10:20].strip()
        if locat == 0:
            return np.full(n, float(np.float32(cnstnt))), [line], pos + 1
        assert "BINARY" not in line[20:40].upper(), line
        if locat != unit:
            assert files and locat in files, f"unit not in name file: {line!r}"
            source = Path(files[locat]).read_text().splitlines()
    vals = []
    data, end = (lines, pos + 1) if source is None else (source, 0)
    while len(vals) < n:
        vals += [float(t.replace("D", "E")) for t in data[end].split()]
        end += 1
    assert len(vals) == n, data[:end]
    mult = float(np.float32(cnstnt.replace("D", "E")))
    if source is not None:
        return np.array(vals) * mult, [line], pos + 1
    return np.array(vals) * mult, lines[pos:end], end


def _body(path):
    lines = Path(path).read_text().splitlines()
    return [ln for ln in lines if not ln.startswith("#")]


def _dis_topbot(path, grid, nlay=1, ncell=3, unit=11):
    """TOP and BOT/BOTM records of a written DIS/DISU file: two lists, by
    layer, of (values as USG-T reads them, record lines)."""
    lines = _body(path)
    if grid == "dis":
        pos = _real_record(lines, 2, ncell, unit)[2]  # DELR
        pos = _real_record(lines, pos, 1, unit)[2]  # DELC
        ntop = 1
    else:
        pos = _real_record(lines, 2, nlay, unit)[2]  # NODELAY
        ntop = nlay
    out = []
    for _ in range(ntop + nlay):
        v, rec, pos = _real_record(lines, pos, ncell, unit)
        out.append((v, rec))
    return out[:ntop], out[ntop:]


def _tr_written(ws, imcomp=True):
    """CONC (and IMCONC) of the written BCT file and CONCIM of the written
    DPT file, read by position as USG-T reads them."""
    files = _nam_files(ws)
    lines = _body(Path(ws) / "m.bct")
    pos = _real_record(lines, 1, 5, 150, files)[2]  # PRSITY
    out = {}
    for name in ("conc", "imconc") if imcomp else ("conc",):
        out[name], _, pos = _real_record(lines, pos, 5, 150, files)
    lines = _body(Path(ws) / "m.dpt")
    pos = 1
    for _ in range(3):  # PHIF, PRSITYIM, DDTR
        pos = _real_record(lines, pos, 5, 158, files)[2]
    for name in ("concim1", "concim2") if imcomp else ("concim1",):
        out[name], _, pos = _real_record(lines, pos, 5, 158, files)
    return out


def _assert_arrays_exact(got, want):
    bad = {k: (got[k], want[k]) for k in want if not np.array_equal(got[k], want[k])}
    assert not bad, bad


# ------------------------------------------------- flow model (TOP/BOT)

FLOW_DIS = "# DIS 1x1x3 (hand)\n1 1 3 1 4 2\n0\nCONSTANT 10.0\nCONSTANT 10.0\n"
FLOW_DIS_END = "1.0 1 1.0 SS\n"
FLOW_DISU = "# DISU 3 nodes (hand)\n3 1 7 0 1 4 2 0\n0\nCONSTANT 3\n"
FLOW_DISU_END = (
    "CONSTANT 100.0\nINTERNAL 1 (FREE) -1\n2 3 2\nINTERNAL 1 (FREE) -1\n"
    "1 2 2 1 3 3 2\nCONSTANT 5.0\nCONSTANT 10.0\n1.0 1 1.0 SS\n"
)
FLOW_LPF = "# LPF (hand)\n0 -1E+30 0 0\n1\n0\n1.0\n0\n0\nCONSTANT 1.0\nCONSTANT 1.0\n"
SMS = """# SMS (hand)
  1.00e-12  1.00e-13       500       100         2         1         1
  7.00e-01  1.00e-01  2.00e-01  1.00e-03        20  1.00e+04  2.00e-01  1.00e+02
         2         0         7         2         0  0.00e+00         0  1.00e-03
"""
FLOW_OC = "HEAD SAVE UNIT 51\nPERIOD 1 STEP 1\n  SAVE HEAD\n"
FLOW_FILES = ["m.nam", "m.bas", "m.lpf", "m.sms", "m.oc"]


def _dis_name(grid):
    return "m.dis" if grid == "dis" else "m.disu"


def _flow_hand(ws, grid, top, bot, extra_nam=(), bins=None):
    """Hand-written model of one layer of three cells, LAYTYP 1, cells 1
    and 3 fixed: the head of cell 2 depends on TOP and BOT."""
    ws = Path(ws)
    ws.mkdir(parents=True)
    u = "" if grid == "dis" else " UNSTRUCTURED"
    (ws / "m.bas").write_text(
        f"# BAS6 (hand)\nFREE DPOUT{u}\nINTERNAL 1 (FREE) -1\n-1 1 -1\n-999.99\n"
        "INTERNAL 1.0 (FREE) -1\n100.0 99.75 99.5\n"
    )
    if grid == "dis":
        text = FLOW_DIS + top + bot + FLOW_DIS_END
    else:
        text = FLOW_DISU + top + bot + FLOW_DISU_END
    (ws / _dis_name(grid)).write_text(text)
    (ws / "m.lpf").write_text(FLOW_LPF)
    (ws / "m.sms").write_text(SMS)
    (ws / "m.oc").write_text(FLOW_OC)
    ftype = "DIS" if grid == "dis" else "DISU"
    _nam(
        ws,
        [
            "LIST 7 m.lst",
            f"{ftype} 11 {_dis_name(grid)}",
            "BAS6 13 m.bas",
            "LPF 15 m.lpf",
            "SMS 32 m.sms",
            "OC 14 m.oc",
            "DATA(BINARY) 51 m.hds",
            *extra_nam,
        ],
    )
    for name, (vals, text) in (bins or {}).items():
        n1, n2 = (len(vals), 1) if grid == "dis" else (1, len(vals))
        _bin8(ws / name, vals, n1, n2, text)
    return ws


def _heads(ws):
    (rec,) = _read_bin8(Path(ws) / "m.hds", 3)
    return rec[1]


def _flow_pkg(m, grid):
    return m.get_package("DIS" if grid == "dis" else "DISU")


def _write_dis(pkg, grid):
    if grid == "dis":
        pkg.write_file(check=False)
    else:
        pkg.write_file()


def _flow_load(src, grid):
    return MfUsg.load(
        "m.nam",
        model_ws=str(src),
        check=False,
        load_only=["dis" if grid == "dis" else "disu", "bas6"],
    )


def _flow_rewrite(src, out, grid, extra=()):
    """Load the hand DIS/DISU with FloPy, write it into out next to copies
    of the other hand files (the hand name file included)."""
    try:
        m = _flow_load(src, grid)
    except ValueError as err:
        pytest.fail(f"hand TOP/BOT records not loaded: {err}")
    pkg = _flow_pkg(m, grid)
    m.change_model_ws(str(out))
    assert Path(pkg.fn_path) == Path(out) / _dis_name(grid)
    _write_dis(pkg, grid)
    _copy(src, out, FLOW_FILES + list(extra))
    return Path(out)


def _flow_model(ws, grid, top, bot, free=True, nlay=1):
    """MfUsgDis/MfUsgDisU of the hand flow model, built with the
    constructor (array_free_format set before)."""
    m = MfUsg(modelname="m", model_ws=str(ws), structured=(grid == "dis"))
    m.array_free_format = free
    if grid == "dis":
        MfUsgDis(
            m,
            nlay=nlay,
            nrow=1,
            ncol=3,
            delr=10.0,
            delc=10.0,
            top=top,
            botm=bot,
            perlen=1.0,
            steady=True,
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
            top=top,
            bot=bot,
            perlen=1.0,
            steady=True,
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
            top=top,
            bot=bot,
            perlen=1.0,
            steady=True,
        )
    return m


def _grid_values(grid, top, bot):
    """Constructor arguments for one layer: TOP and BOT/BOTM."""
    if grid == "dis" and not np.isscalar(top):
        return np.reshape(top, (1, 3)), np.reshape(bot, (1, 1, 3))
    return top, bot


def _topbot_case(grid, case):
    """Hand TOP and BOT records of a case: (TOP record, BOT record, extra
    name-file lines, binary files, TOP and BOT as USG-T reads them)."""
    if case in ("free17", "fixed17"):
        form = case[:-2]
        return _record(form, TOP, 11), _record(form, BOT, 11), (), {}, TOP, BOT
    if case == "const_decimal":  # CONSTANT is REAL
        return (
            f"CONSTANT {TS}\n",
            f"CONSTANT {BS}\n",
            (),
            {},
            np.full(3, f32(TS)),
            np.full(3, f32(BS)),
        )
    if case == "mult_text":  # both readers apply CNSTNT (REAL) to text
        return _free(TOP / 2, "2.0"), _free(BOT / 2, "2.0"), (), {}, TOP, BOT
    if case in ("mult3", "mult01"):  # a multiplier that is not a power of 2
        cnstnt = "3.0" if case == "mult3" else "0.1"
        top, bot = TOP / float(cnstnt), BOT / float(cnstnt)
        read = [np.array([float(r17(v)) for v in a]) * f32(cnstnt) for a in (top, bot)]
        return _free(top, cnstnt), _free(bot, cnstnt), (), {}, *read
    form, cnstnt, vals = case[4:], "1.0", (TOP, BOT)
    if case == "bin_mult":  # U2DREL8 applies CNSTNT to binary, U1DREL8 not
        form, cnstnt, vals = "fixed_neg", "2.0", (TOP / 2, BOT / 2)
    rec = BIN_FORMS[form]
    nam = () if form == "openclose" else ("DATA(BINARY) 61 top.bin",)
    nam += () if form == "openclose" else ("DATA(BINARY) 62 bot.bin",)
    bins = {
        "top.bin": (vals[0], b"             TOP"),
        "bot.bin": (vals[1], b"             BOT"),
    }
    factor = 2.0 if (case == "bin_mult" and grid == "dis") else 1.0
    return (
        rec(61, "top.bin", cnstnt),
        rec(62, "bot.bin", cnstnt),
        nam,
        bins,
        vals[0] * factor,
        vals[1] * factor,
    )


def _topbot_hand(ws, grid, case):
    top, bot, nam, bins, _, _ = _topbot_case(grid, case)
    return _flow_hand(ws, grid, top, bot, extra_nam=nam, bins=bins)


def _check_topbot_written(out, grid, case):
    exp_top, exp_bot = _topbot_case(grid, case)[4:]
    (top,), (bot,) = _dis_topbot(Path(out) / _dis_name(grid), grid)
    np.testing.assert_array_equal(np.r_[top[0], bot[0]], np.r_[exp_top, exp_bot])


def _check_topbot_text(tmp, grid, case):
    hand = _topbot_hand(tmp / "hand", grid, case)
    bins = list(_topbot_case(grid, case)[3])
    out = _flow_rewrite(hand, tmp / "out", grid, bins)
    _check_topbot_written(out, grid, case)


def _check_topbot_engine(tmp, grid, case):
    hand = _topbot_hand(tmp / "hand", grid, case)
    heads = _heads(_run(hand))
    bins = list(_topbot_case(grid, case)[3])
    out = _flow_rewrite(hand, tmp / "out", grid, bins)
    # values loaded wrongly can leave a model that does not run: check the
    # written records first
    _check_topbot_written(out, grid, case)
    np.testing.assert_array_equal(_heads(_run(out)), heads)
    return heads


# ---------------------------------------- TOP/BOT loaded and rewritten


@pytest.mark.parametrize("form", ["free", "fixed"])
@pytest.mark.parametrize("grid", GRIDS)
def test_topbot_hand_rewrite_text(function_tmpdir, grid, form):
    """Without the engine: the rewritten TOP and BOT records hold the
    hand values as USG-T reads them (in double precision)."""
    _check_topbot_text(function_tmpdir, grid, form + "17")


@requires_usgt
@pytest.mark.parametrize("form", ["free", "fixed"])
@pytest.mark.parametrize("grid", GRIDS)
def test_usgt_exe_topbot_hand_rewrite(function_tmpdir, grid, form):
    """Hand TOP/BOT with 17 digits, loaded and written by FloPy: the
    same heads as the hand model, bit for bit."""
    heads = _check_topbot_engine(function_tmpdir, grid, form + "17")
    # sensitivity: the single-precision values give other heads
    single = _flow_hand(
        function_tmpdir / "single",
        grid,
        _record(form, f32(TOP), 11),
        _record(form, f32(BOT), 11),
    )
    assert _heads(_run(single))[1] != heads[1]


# ------------------------------------ TOP/BOT given to the constructor


@requires_usgt
@pytest.mark.parametrize("kind", ["array17", "scalar_decimal"])
@pytest.mark.parametrize("fmt", ["free", "fixed"])
@pytest.mark.parametrize("grid", GRIDS)
def test_usgt_exe_topbot_constructor(function_tmpdir, grid, fmt, kind):
    """TOP/BOT given to the constructor (float64 array with 17 digits,
    or a decimal scalar not exact in single precision): the heads of the
    hand model with the same values in double precision. USG-T reads
    CONSTANT as REAL, so the scalar must not be written as CONSTANT."""
    if kind == "array17":
        top, bot = TOP, BOT
    else:
        top, bot = np.full(3, TS), np.full(3, BS)
    hand = _flow_hand(function_tmpdir / "hand", grid, _free(top), _free(bot))
    heads = _heads(_run(hand))
    if kind == "scalar_decimal":
        # sensitivity: the same scalar as CONSTANT (REAL) gives other heads
        other = _flow_hand(
            function_tmpdir / "other", grid, f"CONSTANT {TS}\n", f"CONSTANT {BS}\n"
        )
        args = (TS, BS)
    else:
        # sensitivity: the single-precision values give other heads
        other = _flow_hand(
            function_tmpdir / "other", grid, _free(f32(TOP)), _free(f32(BOT))
        )
        args = _grid_values(grid, TOP, BOT)
    assert _heads(_run(other))[1] != heads[1]
    out = function_tmpdir / "out"
    m = _flow_model(out, grid, *args, free=(fmt == "free"))
    _write_dis(_flow_pkg(m, grid), grid)
    _copy(hand, out, FLOW_FILES)
    np.testing.assert_array_equal(_heads(_run(out)), heads)


# ----------------------------------------------- REAL*8 binary records

TOPBOT_BIN = [
    ("dis", "bin_fixed_neg"),
    ("dis", "bin_external_neg"),
    ("dis", "bin_external_pos"),
    ("dis", "bin_openclose"),
    ("disu", "bin_fixed_neg"),
    ("disu", "bin_external_neg"),
]
TOPBOT_BIN_IDS = [f"{g}-{c[4:]}" for g, c in TOPBOT_BIN]


@pytest.mark.parametrize("grid, case", TOPBOT_BIN, ids=TOPBOT_BIN_IDS)
def test_topbot_binary8_load_rewrites_text(function_tmpdir, grid, case):
    """Without the engine: REAL*8 binary TOP/BOT (52-byte header), in
    every form USG-T reads (DIS: also a positive unit with (BINARY) and
    OPEN/CLOSE), loads with the exact values and is written back as text."""
    _check_topbot_text(function_tmpdir, grid, case)


@requires_usgt
@pytest.mark.parametrize("grid, case", TOPBOT_BIN, ids=TOPBOT_BIN_IDS)
def test_usgt_exe_topbot_binary8(function_tmpdir, grid, case):
    """The heads of the model rewritten by FloPy are those of the hand
    REAL*8 binary model, which are those of the hand text model with 17
    digits and not those of the single-precision values."""
    heads = _check_topbot_engine(function_tmpdir, grid, case)
    text = _flow_hand(function_tmpdir / "text", grid, _free(TOP), _free(BOT))
    np.testing.assert_array_equal(_heads(_run(text)), heads)
    single = _flow_hand(
        function_tmpdir / "single", grid, _free(f32(TOP)), _free(f32(BOT))
    )
    assert _heads(_run(single))[1] != heads[1]


# ------------------------------------------------ records USG-T admits

TOPBOT_ADMITTED = ["const_decimal", "mult_text", "mult3", "mult01", "bin_mult"]


@pytest.mark.parametrize("case", TOPBOT_ADMITTED)
@pytest.mark.parametrize("grid", GRIDS)
def test_topbot_hand_admitted_rewrite_text(function_tmpdir, grid, case):
    """Hand records USG-T reads (a decimal CONSTANT, read as REAL; a
    multiplier other than 1 on text, and on binary data, which U2DREL8
    applies and U1DREL8 does not) load and are written back with the values
    USG-T read from the hand file."""
    _check_topbot_text(function_tmpdir, grid, case)


@requires_usgt
@pytest.mark.parametrize("case", TOPBOT_ADMITTED)
@pytest.mark.parametrize("grid", GRIDS)
def test_usgt_exe_topbot_hand_admitted(function_tmpdir, grid, case):
    """The same records: the heads of the model rewritten by FloPy are
    those of the hand model."""
    _check_topbot_engine(function_tmpdir, grid, case)


@pytest.mark.parametrize("cnstnt", ["2.0", "3.0", "0.1"])
def test_dis_topbot_multiplier_record_kept(function_tmpdir, cnstnt):
    """DIS: a hand record with a multiplier whose values the record of
    single-precision FloPy holds keeps that record (the multiplier
    included), and USG-T reads from it the values of the hand file."""
    # products that single-precision arithmetic rounds otherwise for 3.0, 0.1
    vals = np.array([0.9, 1.1, 1.8])
    hand = _flow_hand(
        function_tmpdir / "hand",
        "dis",
        f"INTERNAL {cnstnt} (FREE) -1\n0.9 1.1 1.8\n",
        _free(BOT),
    )
    out = _flow_rewrite(hand, function_tmpdir / "out", "dis", [])
    (top,), _ = _dis_topbot(out / _dis_name("dis"), "dis")
    np.testing.assert_array_equal(top[0], vals * f32(cnstnt))
    words = top[1][0].split()
    assert words[0] == "INTERNAL" and float(words[1]) == float(cnstnt), top[1]
    assert top[1][1].split() == ["9.000000E-01", "1.100000E+00", "1.800000E+00"]


# -------------------------------------------------------- public arrays


def _modelgrid_expected(grid):
    """modelgrid arrays of the base for TOP/BOT: the single-precision
    values (DIS: widened to float64; DISU: float32)."""
    if grid == "dis":
        top, bot = f32(TOP).reshape(1, 3), f32(BOT).reshape(1, 1, 3)
        return {
            "top": top,
            "botm": bot,
            "top_botm": np.concatenate([top[None], bot]),
            "cell_thickness": top[None] - bot,
        }
    top, bot = np.float32(TOP), np.float32(BOT)
    return {
        "top": top,
        "botm": bot,
        "top_botm": np.stack([top, bot]),
        "cell_thickness": top - bot,
    }


@pytest.mark.parametrize("source", ["constructor", "load"])
@pytest.mark.parametrize("grid", GRIDS)
def test_topbot_public_arrays_single(function_tmpdir, grid, source):
    """Control (as the base): TOP and BOTM/BOT keep single precision
    in the package arrays and in modelgrid, built or loaded from 17-digit
    values."""
    if source == "constructor":
        m = _flow_model(function_tmpdir, grid, *_grid_values(grid, TOP, BOT))
    else:
        m = _flow_load(_topbot_hand(function_tmpdir / "hand", grid, "free17"), grid)
    pkg = _flow_pkg(m, grid)
    for arr in (pkg.top, pkg.botm if grid == "dis" else pkg.bot):
        assert arr.dtype == np.float32
        assert arr.array.dtype == np.float32
    for name, want in _modelgrid_expected(grid).items():
        got = getattr(m.modelgrid, name)
        assert got.dtype == want.dtype, name
        np.testing.assert_array_equal(got, want, err_msg=name)


# ------------------------------------------------ double-precision copy

DIS2 = "# DIS 2x1x3 (hand)\n2 1 3 1 4 2\n0 0\nCONSTANT 10.0\nCONSTANT 10.0\n"
DISU2 = "# DISU 6 nodes (hand)\n6 2 14 0 1 4 2 0\n0 0\nINTERNAL 1 (FREE) -1\n3 3\n"
DISU2_END = (
    "CONSTANT 100.0\nCONSTANT 100.0\nINTERNAL 1 (FREE) -1\n2 3 2 2 3 2\n"
    "INTERNAL 1 (FREE) -1\n1 2 2 1 3 3 2 4 5 5 4 6 6 5\n"
    "CONSTANT 5.0\nCONSTANT 10.0\n1.0 1 1.0 SS\n"
)


def _layers2(grid, top, bot, bot2):
    """Records in file order of the two-layer model: DIS TOP, BOTM 1, BOTM 2;
    DISU TOP 1, TOP 2 (= BOT), BOT 1, BOT 2."""
    return [top, bot, bot2] if grid == "dis" else [top, bot, bot, bot2]


def _hand2(ws, grid):
    """Hand two-layer DIS/DISU with 17-digit TOP and BOT (load only)."""
    ws = Path(ws)
    ws.mkdir(parents=True)
    recs = "".join(_free(v) for v in _layers2(grid, TOP, BOT, BOT2))
    text = DIS2 + recs + FLOW_DIS_END if grid == "dis" else DISU2 + recs + DISU2_END
    (ws / _dis_name(grid)).write_text(text)
    ftype = "DIS" if grid == "dis" else "DISU"
    _nam(ws, ["LIST 7 m.lst", f"{ftype} 11 {_dis_name(grid)}"])
    m = MfUsg.load(
        "m.nam",
        model_ws=str(ws),
        check=False,
        load_only=["dis" if grid == "dis" else "disu"],
    )
    return m, _flow_pkg(m, grid)


def _written2(m, pkg, grid, out):
    m.change_model_ws(str(out))
    _write_dis(pkg, grid)
    tops, bots = _dis_topbot(Path(out) / _dis_name(grid), grid, nlay=2)
    return [v for v, _ in tops + bots]


def _assign(pkg, grid, top, bot, bot2):
    if grid == "dis":
        pkg.top = np.reshape(top, (1, 3))
        pkg.botm = np.reshape(np.stack([bot, bot2]), (2, 1, 3))
    else:
        pkg.top = [top, bot]
        pkg.bot = [bot, bot2]


def _assert_records(got, want):
    bad = [i for i, (g, w) in enumerate(zip(got, want)) if not np.array_equal(g, w)]
    assert len(got) == len(want) and not bad, [(i, got[i], want[i]) for i in bad]


@pytest.mark.parametrize("change", ["new_values", "same_float32"])
@pytest.mark.parametrize("grid", GRIDS)
def test_topbot_reassigned_written(function_tmpdir, grid, change):
    """TOP and BOTM/BOT loaded with 17 digits, then assigned new
    float64 arrays (also arrays with the same single-precision values as
    the loaded ones): the written records give the new values."""
    m, pkg = _hand2(function_tmpdir / "hand", grid)
    if change == "new_values":
        new = (TOPN, BOTN, BOT2N)
    else:
        new = tuple(np.nextafter(v, np.inf) for v in (TOP, BOT, BOT2))
        assert all(
            np.array_equal(np.float32(a), np.float32(b))
            for a, b in zip(new, (TOP, BOT, BOT2))
        )
    _assign(pkg, grid, *new)
    got = _written2(m, pkg, grid, function_tmpdir / "out")
    _assert_records(got, _layers2(grid, *new))


def _changed(pkg, grid, change):
    """Change one layer through the public arrays; return its index in
    file order, its Util2d and (index, value) of what was set."""
    if change == "setitem_u2d":
        if grid == "dis":
            pkg.top[0, 1] = 100.5
            return 0, pkg.top, ([1], [100.5])
        pkg.top[0][1] = 100.5
        return 0, pkg.top[0], ([1], [100.5])
    if change == "setitem_ulp":  # an element changed by less than 1e-6
        v = float(np.nextafter(np.float32(TOP[1]), np.float32(np.inf)))
        if grid == "dis":
            pkg.top[0, 1] = v
            return 0, pkg.top, ([1], [v])
        pkg.top[0][1] = v
        return 0, pkg.top[0], ([1], [v])
    if change == "setitem_u3d":
        layer = np.array([78.5, 78.25, 78.125])
        if grid == "dis":
            pkg.botm[1] = layer.reshape(1, 3)
            return 2, pkg.botm[1], ([0, 1, 2], layer)
        pkg.bot[1] = layer
        return 3, pkg.bot[1], ([0, 1, 2], layer)
    u2d = pkg.top if grid == "dis" else pkg.top[0]
    u2d.cnstnt = 2.0
    return 0, u2d, ([], [])


@pytest.mark.parametrize(
    "change", ["setitem_u2d", "setitem_ulp", "setitem_u3d", "cnstnt"]
)
@pytest.mark.parametrize("grid", GRIDS)
def test_topbot_changed_layer_written(function_tmpdir, grid, change):
    """A layer changed in place (an element, a whole layer of the
    Util3d, the multiplier) is written as the public array holds it (each
    written value reads back, in single precision, as the array value) and
    with what was set; the layers not changed keep the loaded values."""
    m, pkg = _hand2(function_tmpdir / "hand", grid)
    index, u2d, (where, values) = _changed(pkg, grid, change)
    got = _written2(m, pkg, grid, function_tmpdir / "out")
    want = _layers2(grid, TOP, BOT, BOT2)
    layer = got[index]
    np.testing.assert_array_equal(
        np.float32(layer), np.ravel(np.asarray(u2d.array, np.float32))
    )
    np.testing.assert_array_equal(layer[where], values)
    others = [i for i in range(len(want)) if i != index]
    _assert_records([got[i] for i in others], [want[i] for i in others])


def _assert_same_attributes(pkg1, pkg2):
    """Attributes compared as the official test_usg.py compares two loads
    of one DISU file."""
    for (key1, value1), (key2, value2) in zip(
        pkg1.__dict__.items(), pkg2.__dict__.items()
    ):
        assert key1 == key2
        if isinstance(value1, (Util2d, Util3d)):
            assert np.array_equal(value1.array, value2.array), key1
        elif isinstance(value1, list):
            assert np.all([np.all(v1 == v2) for v1, v2 in zip(value1, value2)]), key1
        else:
            assert value1 == value2, key1


@pytest.mark.parametrize("copy8", ["double_copy", "single_values", "copies_differ"])
@pytest.mark.parametrize("grid", GRIDS)
def test_topbot_loaded_twice_same_attributes(function_tmpdir, grid, copy8):
    """The same DIS/DISU file loaded twice gives equal attributes, with
    the double-precision copy (17-digit values) and without it (values
    exact in single precision assigned after the load). Two files whose
    TOP differs only in double precision (same single-precision values)
    give attributes that are not equal."""
    hand = _topbot_hand(function_tmpdir / "hand", grid, "free17")
    files = [hand / _dis_name(grid)] * 2
    if copy8 == "copies_differ":
        top2 = np.nextafter(TOP, np.inf)
        assert np.array_equal(np.float32(top2), np.float32(TOP))
        other = _flow_hand(function_tmpdir / "other", grid, _free(top2), _free(BOT))
        files[1] = other / _dis_name(grid)
    cls = MfUsgDis if grid == "dis" else MfUsgDisU
    m = MfUsg(modelname="m", model_ws=str(function_tmpdir), structured=grid == "dis")
    pkgs = [cls.load(str(f), m, check=False) for f in files]
    if copy8 == "single_values":
        for pkg in pkgs:
            if grid == "dis":
                pkg.top, pkg.botm = f32(TOP).reshape(1, 3), f32(BOT).reshape(1, 1, 3)
            else:
                pkg.top, pkg.bot = f32(TOP), f32(BOT)
    if copy8 == "copies_differ":
        with pytest.raises(AssertionError, match="_real8_top"):
            _assert_same_attributes(pkgs[1], pkgs[0])
    else:
        _assert_same_attributes(pkgs[1], pkgs[0])


@pytest.mark.parametrize("how", ["deepcopy", "change_model_ws"])
@pytest.mark.parametrize("grid", GRIDS)
def test_topbot_copied_model_written(function_tmpdir, grid, how):
    """A deep copy of the model, and the model moved to another
    workspace, write the loaded 17-digit values."""
    m, pkg = _hand2(function_tmpdir / "hand", grid)
    if how == "deepcopy":
        m = copy.deepcopy(m)
        pkg = _flow_pkg(m, grid)
    got = _written2(m, pkg, grid, function_tmpdir / "out")
    _assert_records(got, _layers2(grid, TOP, BOT, BOT2))


@requires_usgt
@pytest.mark.parametrize("grid", GRIDS)
def test_usgt_exe_topbot_reassigned(function_tmpdir, grid):
    """Hand TOP/BOT loaded, then assigned new 17-digit arrays: the
    heads of the hand model with the new values."""
    hand = _topbot_hand(function_tmpdir / "hand", grid, "free17")
    new = _flow_hand(function_tmpdir / "new", grid, _free(TOPN), _free(BOTN))
    heads = _heads(_run(new))
    assert _heads(_run(hand))[1] != heads[1]  # sensitivity
    m = _flow_load(hand, grid)
    pkg = _flow_pkg(m, grid)
    if grid == "dis":
        pkg.top, pkg.botm = TOPN.reshape(1, 3), BOTN.reshape(1, 1, 3)
    else:
        pkg.top, pkg.bot = TOPN, BOTN
    out = function_tmpdir / "out"
    m.change_model_ws(str(out))
    _write_dis(pkg, grid)
    _copy(hand, out, FLOW_FILES)
    (top,), (bot,) = _dis_topbot(out / _dis_name(grid), grid)
    np.testing.assert_array_equal(np.r_[top[0], bot[0]], np.r_[TOPN, BOTN])
    np.testing.assert_array_equal(_heads(_run(out)), heads)


# ----------------------------------- TOP and BOT/BOTM records by input

# Inputs (contract, table c). A, E, F (and I in free format): the base record
# is lossless for USG-T and must stay as written by the base. D, H and I in
# fixed format are exact in single precision: they keep the record of the
# base, which loses digits (as single-precision FloPy writes them). B, C, the
# limit values G and the mixed array J: the base record loses digits; the
# record written must give USG-T the input value in double precision.
_E7 = np.array([1.001235e02, 1.002235e02, 1.003235e02])
_E7B = np.array([9.912350e01, 9.922350e01, 9.932350e01])
T8_CASES = {
    "A": (110.5, 98.25),
    "B": (110.1, 98.9),
    "C": (TOP, BOT),
    "D": (
        np.array([100.123456789, 100.223456789, 100.323456789], dtype=np.float32),
        np.array([98.9876543, 98.8876543, 98.7876543], dtype=np.float32),
    ),
    "E": (_E7, _E7B),
    "F": (np.array([100.5, 100.25, 100.125]), np.array([98.5, 98.75, 98.0625])),
    # 1 ulp above a 7-digit decimal: its E15.6 text reads back 1 ulp below,
    # with the same single-precision value
    "G": (np.nextafter(_E7, np.inf), np.nextafter(_E7B, np.inf)),
    # a scalar exact in single precision that E15.6 does not hold
    "H": (float(np.float32(100.123456)), float(np.float32(98.987654))),
    # exact in single precision, held by E15.6 (free) but not by the fixed
    # CONSTANT field (10.5G: 100.12, 98.062)
    "I": (100.125, 98.0625),
    # lossless elements and one that is not
    "J": (
        np.array([100.5, 100.25, 100.123456789012345]),
        np.array([98.5, 98.75, 98.987654321098765]),
    ),
}
T8_BASE = {
    "free": ("A", "D", "E", "F", "H", "I"),
    "fixed": ("A", "D", "E", "F", "H", "I"),
}
# single-precision inputs whose base record loses digits
T8_SINGLE = {"free": ("D", "H"), "fixed": ("D", "H", "I")}


def _expected(v):
    return np.full(3, float(v)) if np.isscalar(v) else np.asarray(v, np.float64)


# Records written by the base 13d094a9 (lines of the written file)
T8_BASE_RECORDS = {
    ("dis", "free", "A", "top"): [
        (
            "CONSTANT    1.105000E+02                           #model_top             "
            "        "
        ),
    ],
    ("dis", "free", "A", "bot"): [
        (
            "CONSTANT    9.825000E+01                           #botm layer 1          "
            "        "
        ),
    ],
    ("dis", "free", "E", "top"): [
        "INTERNAL               1   (3E15.6) -1 #model_top                     ",
        "   1.001235E+02   1.002235E+02   1.003235E+02",
    ],
    ("dis", "free", "E", "bot"): [
        "INTERNAL               1   (3E15.6) -1 #botm layer 1                  ",
        "   9.912350E+01   9.922350E+01   9.932350E+01",
    ],
    ("dis", "free", "F", "top"): [
        "INTERNAL               1   (3E15.6) -1 #model_top                     ",
        "   1.005000E+02   1.002500E+02   1.001250E+02",
    ],
    ("dis", "free", "F", "bot"): [
        "INTERNAL               1   (3E15.6) -1 #botm layer 1                  ",
        "   9.850000E+01   9.875000E+01   9.806250E+01",
    ],
    ("dis", "fixed", "A", "top"): [
        "         0     110.5                           -1 #model_top",
    ],
    ("dis", "fixed", "A", "bot"): [
        "         0     98.25                           -1 #botm layer 1",
    ],
    ("dis", "fixed", "E", "top"): [
        "        11         1           (3E15.6)        -1 #model_top",
        "   1.001235E+02   1.002235E+02   1.003235E+02",
    ],
    ("dis", "fixed", "E", "bot"): [
        "        11         1           (3E15.6)        -1 #botm layer 1",
        "   9.912350E+01   9.922350E+01   9.932350E+01",
    ],
    ("dis", "fixed", "F", "top"): [
        "        11         1           (3E15.6)        -1 #model_top",
        "   1.005000E+02   1.002500E+02   1.001250E+02",
    ],
    ("dis", "fixed", "F", "bot"): [
        "        11         1           (3E15.6)        -1 #botm layer 1",
        "   9.850000E+01   9.875000E+01   9.806250E+01",
    ],
    ("disu", "free", "A", "top"): [
        (
            "CONSTANT    1.105000E+02                           #top layer 1           "
            "        "
        ),
    ],
    ("disu", "free", "A", "bot"): [
        (
            "CONSTANT    9.825000E+01                           #bot layer 1           "
            "        "
        ),
    ],
    ("disu", "free", "E", "top"): [
        "INTERNAL               1   (3E15.6) -1 #top layer 1                   ",
        "   1.001235E+02   1.002235E+02   1.003235E+02",
    ],
    ("disu", "free", "E", "bot"): [
        "INTERNAL               1   (3E15.6) -1 #bot layer 1                   ",
        "   9.912350E+01   9.922350E+01   9.932350E+01",
    ],
    ("disu", "free", "F", "top"): [
        "INTERNAL               1   (3E15.6) -1 #top layer 1                   ",
        "   1.005000E+02   1.002500E+02   1.001250E+02",
    ],
    ("disu", "free", "F", "bot"): [
        "INTERNAL               1   (3E15.6) -1 #bot layer 1                   ",
        "   9.850000E+01   9.875000E+01   9.806250E+01",
    ],
    ("disu", "fixed", "A", "top"): [
        "         0     110.5                           -1 #top layer 1",
    ],
    ("disu", "fixed", "A", "bot"): [
        "         0     98.25                           -1 #bot layer 1",
    ],
    ("disu", "fixed", "E", "top"): [
        "        11         1           (3E15.6)        -1 #top layer 1",
        "   1.001235E+02   1.002235E+02   1.003235E+02",
    ],
    ("disu", "fixed", "E", "bot"): [
        "        11         1           (3E15.6)        -1 #bot layer 1",
        "   9.912350E+01   9.922350E+01   9.932350E+01",
    ],
    ("disu", "fixed", "F", "top"): [
        "        11         1           (3E15.6)        -1 #top layer 1",
        "   1.005000E+02   1.002500E+02   1.001250E+02",
    ],
    ("disu", "fixed", "F", "bot"): [
        "        11         1           (3E15.6)        -1 #bot layer 1",
        "   9.850000E+01   9.875000E+01   9.806250E+01",
    ],
    ("dis", "layer", "botm1"): [
        (
            "CONSTANT    9.050000E+01                           #botm layer 1          "
            "        "
        ),
    ],
    ("disu", "layer", "top2"): [
        (
            "CONSTANT    9.050000E+01                           #top layer 2           "
            "        "
        ),
    ],
    ("disu", "layer", "bot1"): [
        (
            "CONSTANT    9.050000E+01                           #bot layer 1           "
            "        "
        ),
    ],
    ("dis", "free", "I", "top"): [
        (
            "CONSTANT    1.001250E+02                           #model_top           "
            "          "
        ),
    ],
    ("dis", "free", "I", "bot"): [
        (
            "CONSTANT    9.806250E+01                           #botm layer 1        "
            "          "
        ),
    ],
    ("disu", "free", "I", "top"): [
        (
            "CONSTANT    1.001250E+02                           #top layer 1         "
            "          "
        ),
    ],
    ("disu", "free", "I", "bot"): [
        (
            "CONSTANT    9.806250E+01                           #bot layer 1         "
            "          "
        ),
    ],
    ("dis", "free", "D", "top"): [
        "INTERNAL               1   (3E15.6) -1 #model_top                     ",
        "   1.001235E+02   1.002235E+02   1.003235E+02",
    ],
    ("dis", "free", "D", "bot"): [
        "INTERNAL               1   (3E15.6) -1 #botm layer 1                  ",
        "   9.898766E+01   9.888766E+01   9.878765E+01",
    ],
    ("dis", "free", "H", "top"): [
        (
            "CONSTANT    1.001235E+02                           #model_top         "
            "            "
        ),
    ],
    ("dis", "free", "H", "bot"): [
        (
            "CONSTANT    9.898766E+01                           #botm layer 1      "
            "            "
        ),
    ],
    ("dis", "fixed", "D", "top"): [
        "        11         1           (3E15.6)        -1 #model_top",
        "   1.001235E+02   1.002235E+02   1.003235E+02",
    ],
    ("dis", "fixed", "D", "bot"): [
        "        11         1           (3E15.6)        -1 #botm layer 1",
        "   9.898766E+01   9.888766E+01   9.878765E+01",
    ],
    ("dis", "fixed", "H", "top"): [
        "         0    100.12                           -1 #model_top",
    ],
    ("dis", "fixed", "H", "bot"): [
        "         0    98.988                           -1 #botm layer 1",
    ],
    ("dis", "fixed", "I", "top"): [
        "         0    100.12                           -1 #model_top",
    ],
    ("dis", "fixed", "I", "bot"): [
        "         0    98.062                           -1 #botm layer 1",
    ],
    ("disu", "free", "D", "top"): [
        "INTERNAL               1   (3E15.6) -1 #top layer 1                   ",
        "   1.001235E+02   1.002235E+02   1.003235E+02",
    ],
    ("disu", "free", "D", "bot"): [
        "INTERNAL               1   (3E15.6) -1 #bot layer 1                   ",
        "   9.898766E+01   9.888766E+01   9.878765E+01",
    ],
    ("disu", "free", "H", "top"): [
        (
            "CONSTANT    1.001235E+02                           #top layer 1       "
            "            "
        ),
    ],
    ("disu", "free", "H", "bot"): [
        (
            "CONSTANT    9.898766E+01                           #bot layer 1       "
            "            "
        ),
    ],
    ("disu", "fixed", "D", "top"): [
        "        11         1           (3E15.6)        -1 #top layer 1",
        "   1.001235E+02   1.002235E+02   1.003235E+02",
    ],
    ("disu", "fixed", "D", "bot"): [
        "        11         1           (3E15.6)        -1 #bot layer 1",
        "   9.898766E+01   9.888766E+01   9.878765E+01",
    ],
    ("disu", "fixed", "H", "top"): [
        "         0    100.12                           -1 #top layer 1",
    ],
    ("disu", "fixed", "H", "bot"): [
        "         0    98.988                           -1 #bot layer 1",
    ],
    ("disu", "fixed", "I", "top"): [
        "         0    100.12                           -1 #top layer 1",
    ],
    ("disu", "fixed", "I", "bot"): [
        "         0    98.062                           -1 #bot layer 1",
    ],
}


@pytest.mark.parametrize("fmt", ["free", "fixed"])
@pytest.mark.parametrize("grid", GRIDS)
def test_dis_topbot_written_records(function_tmpdir, grid, fmt):
    """TOP and BOT/BOTM records by input. The lossless inputs and the
    inputs exact in single precision keep the record of the base; every
    other input reaches USG-T without loss (values read back as USG-T reads
    them: CONSTANT and the multiplier as REAL, text in double precision)."""
    problems = []
    for case, (top, bot) in T8_CASES.items():
        ws = function_tmpdir / case
        m = _flow_model(ws, grid, *_grid_values(grid, top, bot), free=(fmt == "free"))
        _write_dis(_flow_pkg(m, grid), grid)
        (t,), (b,) = _dis_topbot(ws / _dis_name(grid), grid)
        for name, (got, rec), want in (("top", t, top), ("bot", b, bot)):
            if case not in T8_SINGLE[fmt] and not np.array_equal(got, _expected(want)):
                problems.append((case, name, "value", rec))
            if case in T8_BASE[fmt]:
                base = T8_BASE_RECORDS[grid, fmt, case, name]
                if rec != base:
                    problems.append((case, name, "text", rec, base))
    assert not problems, problems


@pytest.mark.parametrize("grid", GRIDS)
def test_dis_topbot_written_records_by_layer(function_tmpdir, grid):
    """With two layers: each layer record follows its own input (a
    lossless constant keeps the base record, a 17-digit array does not
    lose digits)."""
    low = BOT - 20.0
    if grid == "dis":
        top, bot = np.reshape(TOP, (1, 3)), [90.5, np.reshape(low, (1, 3))]
        # (record, values USG-T must read, base record or None)
        want = [("top", TOP, None), ("bot1", 90.5, "botm1"), ("bot2", low, None)]
    else:
        top, bot = [TOP, 90.5], [90.5, low]
        want = [
            ("top1", TOP, None),
            ("top2", 90.5, "top2"),
            ("bot1", 90.5, "bot1"),
            ("bot2", low, None),
        ]
    m = _flow_model(function_tmpdir, grid, top, bot, nlay=2)
    _write_dis(_flow_pkg(m, grid), grid)
    t, b = _dis_topbot(function_tmpdir / _dis_name(grid), grid, nlay=2)
    problems = []
    for (got, rec), (name, value, base) in zip(t + b, want):
        if not np.array_equal(got, _expected(value)):
            problems.append((name, "value", rec))
        if base is not None and rec != T8_BASE_RECORDS[grid, "layer", base]:
            problems.append((name, "text", rec))
    assert not problems, problems


# ------------------------------------------ transport model (CONC/CONCIM)

TR_DIS = "# DIS 1x1x5 (hand)\n1 1 5 1 4 2\n0\n"
TR_DISU = (
    "# DISU 5 nodes (hand)\n5 1 13 0 1 4 2 0\n0\nCONSTANT 5\n"
    "CONSTANT 10.0\nCONSTANT 0.0\nCONSTANT 100.0\n"
    "INTERNAL 1 (FREE) -1\n2 3 3 3 2\n"
    "INTERNAL 1 (FREE) -1\n1 2 2 1 3 3 2 4 4 3 5 5 4\n"
    "CONSTANT 5.0\nCONSTANT 100.0\n10.0 2 1.0 TR\n"
)
TR_DISU_FIXED = (
    "# DISU 5 nodes (hand, fixed)\n5 1 13 0 1 4 2 0\n0\n"
    f"{11:10d}{1:10d}{'(1I10)':>20s}{-1:10d}\n{5:10d}\n"
    + _fixed_const("10.0")
    + _fixed_const("0.0")
    + _fixed_const("100.0")
    + f"{11:10d}{1:10d}{'(5I10)':>20s}{-1:10d}\n"
    + "".join(f"{i:10d}" for i in (2, 3, 3, 3, 2))
    + f"\n{11:10d}{1:10d}{'(13I10)':>20s}{-1:10d}\n"
    + "".join(f"{i:10d}" for i in (1, 2, 2, 1, 3, 3, 2, 4, 4, 3, 5, 5, 4))
    + "\n"
    + _fixed_const("5.0")
    + _fixed_const("100.0")
    + "     10.000000             2  1.000000  TR\n"
)
TR_LPF = (
    "# LPF (hand)\n0 -1E+30 0 0\n0\n0\n1.0\n0\n0\n"
    "CONSTANT 1.0\nCONSTANT 1.0\nCONSTANT 1.0E-3\n"
)
TR_LPF_FIXED = (
    "# LPF (hand, fixed)\n         0    -1E+30         0         0\n"
    "         0\n         0\n   1.000000E+00\n         0\n         0\n"
    + _fixed_const("1.0")
    + _fixed_const("1.0")
    + _fixed_const("0.001")
)
TR_OC = (
    "HEAD SAVE UNIT 51\nCONC SAVE UNIT 55\n"
    "period 1 step 2\n  save head\n  save concentration\n"
)
TR_FILES = ["m.nam", "m.bas", "m.lpf", "m.sms", "m.oc"]


def _tr_dis(grid, fixed):
    if grid == "dis":
        if fixed:
            return (
                "# DIS 1x1x5 (hand, fixed)\n"
                + "".join(f"{i:10d}" for i in (1, 1, 5, 1, 4, 2))
                + "\n  0\n"
                + _fixed_const("10.0") * 3
                + _fixed_const("0.0")
                + "     10.000000             2  1.000000  TR\n"
            )
        return TR_DIS + "CONSTANT 10.0\n" * 3 + "CONSTANT 0.0\n10.0 2 1.0 TR\n"
    return TR_DISU_FIXED if fixed else TR_DISU


def _bct_item1(imcomp=0, fixed=False, idisp=0, iheat=0):
    """ITRNSP IBCTCB MCOMP ICBNDFLG ITVD IADSORB ICT CINACT CICLOSE IDISP
    IXDISP DIFFNC IZOD IFOD IFMBC IHEAT IMCOMP IDISPCLN NSEQITR."""
    vals = [1, 0, 1, 1, 1, 0, 0, None, None, idisp, 0, None, 0, 0, 0, iheat]
    vals += [imcomp, 0, 0]
    if fixed:
        reals = {7: "-9.99e+02", 8: "1.00e-06", 11: "0.00e+00"}
        return (
            "".join(
                reals[i].rjust(10) if v is None else f"{v:10d}"
                for i, v in enumerate(vals)
            )
            + "\n"
        )
    reals = {7: "-999.0", 8: "1.0E-6", 11: "0.0"}
    return (
        " ".join(reals[i] if v is None else str(v) for i, v in enumerate(vals)) + "\n"
    )


def _tr_hand(
    ws,
    grid,
    records,
    imcomp=1,
    double="DPIN DPOUT",
    fixed=False,
    extra_nam=(),
    bins=None,
):
    """Hand-written 5-cell model with no flow and no reaction: the final
    concentrations are the values USG-T read. records: BCT CONC (and IMCONC)
    records and DPT CONCIM records, by component."""
    ws = Path(ws)
    ws.mkdir(parents=True)
    words = ("" if fixed else "FREE ") + double
    if grid == "disu":
        words = "UNSTRUCTURED " + words
    if fixed:
        bas = _fixed_const("1") + "   -999.99\n" + _fixed_const("9.5")
    else:
        bas = "CONSTANT 1\n-999.99\nCONSTANT 9.5\n"
    (ws / "m.bas").write_text(f"# BAS6 (hand)\n{words}\n{bas}")
    (ws / _dis_name(grid)).write_text(_tr_dis(grid, fixed))
    (ws / "m.lpf").write_text(TR_LPF_FIXED if fixed else TR_LPF)
    (ws / "m.sms").write_text(SMS)
    (ws / "m.oc").write_text(TR_OC)
    prsity = _fixed_const("0.2") if fixed else "CONSTANT 0.2\n"
    (ws / "m.bct").write_text(
        "# BCT (hand)\n" + _bct_item1(imcomp, fixed) + prsity + "".join(records["bct"])
    )
    consts = (
        [_fixed_const(v) for v in ("0.4", "0.2", "0.0")]
        if fixed
        else ["CONSTANT 0.4\n", "CONSTANT 0.2\n", "CONSTANT 0.0\n"]
    )
    (ws / "m.dpt").write_text(
        "".join(f"{i:10d}" for i in (0, 77, 1, 0, 0, 0, 0))
        + "\n"
        + "".join(consts)
        + "".join(records["dpt"])
    )
    ftype = "DIS" if grid == "dis" else "DISU"
    _nam(
        ws,
        [
            "LIST 7 m.lst",
            f"{ftype} 11 {_dis_name(grid)}",
            "BAS6 13 m.bas",
            "LPF 15 m.lpf",
            "SMS 32 m.sms",
            "BCT 150 m.bct",
            "DPT 158 m.dpt",
            "OC 14 m.oc",
            "DATA(BINARY) 77 m.cim",
            "DATA(BINARY) 51 m.hds",
            "DATA(BINARY) 55 m.con",
            *extra_nam,
        ],
    )
    for name, vals in (bins or {}).items():
        n1, n2 = (5, 1) if grid == "dis" else (1, 5)
        _bin8(ws / name, vals, n1, n2, b"            CONC")
    return ws


def _tr_text_records(form="free", values=(CONC, IMCONC, CONCIM1, CONCIM2)):
    conc, imconc, cim1, cim2 = values
    return {
        "bct": [_record(form, conc, 150), _record(form, imconc, 150)],
        "dpt": [_record(form, cim1, 158), _record(form, cim2, 158)],
    }


def _conc_case(grid, case):
    """Hand CONC, IMCONC and CONCIM records of a case: (records, extra
    name-file lines, binary files, values USG-T reads by array)."""
    if case == "free17":
        return _tr_text_records(), (), {}, dict(TR_VALUES)
    if case == "const_decimal":  # CONSTANT is REAL
        recs = {k: f"CONSTANT {v}\n" for k, v in TR_CONST.items()}
        want = {k: np.full(5, f32(float(v))) for k, v in TR_CONST.items()}
    elif case == "mult_text":  # both readers apply CNSTNT (REAL) to text
        recs = {k: _free(v / 2, "2.0") for k, v in TR_VALUES.items()}
        want = dict(TR_VALUES)
    else:
        # bin_<BCT form>; bin_mult: CNSTNT 2 on binary data, applied by
        # U2DREL8 (BCT in DIS) and not by U1DREL8 (BCT in DISU, DPT)
        form, cnstnt, div = case[4:], "1.0", 1.0
        if case == "bin_mult":
            form, cnstnt, div = "fixed_neg", "2.0", 2.0
        # DPT reads CONCIM with U1DREL8: a negative unit in both grids
        dpt_form = form if "neg" in form else "fixed_neg"
        recs, nam, bins, want = {}, [], {}, {}
        for k, v in TR_VALUES.items():
            f = form if k in ("conc", "imconc") else dpt_form
            u, fname = TR_UNITS[k], f"{k}.bin"
            recs[k] = BIN_FORMS[f](u, fname, cnstnt)
            if f != "openclose":
                nam.append(f"DATA(BINARY) {u} {fname}")
            bins[fname] = v / div
            applied = case == "bin_mult" and grid == "dis" and k in ("conc", "imconc")
            want[k] = v / div * (2.0 if applied else 1.0)
        records = {
            "bct": [recs["conc"], recs["imconc"]],
            "dpt": [recs["concim1"], recs["concim2"]],
        }
        return records, tuple(nam), bins, want
    records = {
        "bct": [recs["conc"], recs["imconc"]],
        "dpt": [recs["concim1"], recs["concim2"]],
    }
    return records, (), {}, want


def _conc_hand(ws, grid, case, double="DPIN DPOUT"):
    records, nam, bins, _ = _conc_case(grid, case)
    return _tr_hand(ws, grid, records, double=double, extra_nam=nam, bins=bins)


def _tr_results(ws):
    """(CONC file records, CIM file records) of a run."""
    ws = Path(ws)
    return _read_bin8(ws / "m.con", 5), _read_bin8(ws / "m.cim", 5)


def _tr_load(src, grid):
    return MfUsg.load(
        "m.nam",
        model_ws=str(src),
        check=False,
        load_only=["dis" if grid == "dis" else "disu", "bas6", "bct", "dpt"],
    )


def _tr_rewrite(src, out, grid, extra=()):
    """Load the hand BCT and DPT with FloPy, write them into out next to
    copies of the other hand files (the hand name file included)."""
    try:
        m = _tr_load(src, grid)
    except ValueError as err:
        pytest.fail(f"hand CONC/CONCIM records not loaded: {err}")
    m.change_model_ws(str(out))
    for ftype, name in (("BCT", "m.bct"), ("DPT", "m.dpt")):
        pkg = m.get_package(ftype)
        assert Path(pkg.fn_path) == Path(out) / name
        pkg.write_file()
    _copy(src, out, TR_FILES + [_dis_name(grid), *extra])
    return Path(out)


def _assert_tr_same(got, ref):
    """Same CONC records and same CIM records."""
    _assert_same_records(got[0], ref[0])
    _assert_same_records(got[1], ref[1])


def _assert_tr_engine(got, ref):
    """CONC and IMCONC, CONCIM of the mobile component, then CONCIM of the
    immobile component when the run of the hand model wrote it."""
    _assert_same_records(got[0], ref[0])
    assert len(got[1]) == len(ref[1])
    _assert_same_records(got[1][:1], ref[1][:1])
    if len(ref[1]) < 2:
        pytest.skip(
            "this USG-T does not write CONCIM of the immobile component to the "
            "IDPTCON file (2.7.0 writes only the mobile one)"
        )
    _assert_same_records(got[1][1:], ref[1][1:])


def _assert_tr_sensitive(a, b):
    _assert_sensitive(a[0], b[0])
    _assert_sensitive(a[1], b[1])


def _check_conc_text(tmp, grid, case):
    hand = _conc_hand(tmp / "hand", grid, case)
    out = _tr_rewrite(hand, tmp / "out", grid, list(_conc_case(grid, case)[2]))
    _assert_arrays_exact(_tr_written(out), _conc_case(grid, case)[3])


def _check_conc_engine(tmp, grid, case, double="DPIN DPOUT"):
    hand = _conc_hand(tmp / "hand", grid, case, double)
    ref = _tr_results(_run(hand))
    out = _tr_rewrite(hand, tmp / "out", grid, list(_conc_case(grid, case)[2]))
    _assert_arrays_exact(_tr_written(out), _conc_case(grid, case)[3])
    got = _tr_results(_run(out))
    return got, ref


def _single_run(tmp, grid, double="DPIN DPOUT"):
    values = [f32(v) for v in (CONC, IMCONC, CONCIM1, CONCIM2)]
    single = _tr_hand(tmp, grid, _tr_text_records(values=values), double=double)
    return _tr_results(_run(single))


def _tr_model(ws, grid, conc, concim, free=True, dpin=True, imconc=None):
    """The hand transport model built with FloPy (array_free_format set
    before the packages are built)."""
    m = MfUsg(modelname="m", model_ws=str(ws), structured=(grid == "dis"))
    m.array_free_format = free
    if grid == "dis":
        MfUsgDis(
            m,
            nlay=1,
            nrow=1,
            ncol=5,
            delr=10.0,
            delc=10.0,
            top=10.0,
            botm=0.0,
            perlen=10.0,
            nstp=2,
            steady=False,
        )
    else:
        MfUsgDisU(
            m,
            nodes=5,
            nlay=1,
            njag=13,
            iac=np.array([2, 3, 3, 3, 2]),
            ja=np.array([0, 1, 1, 0, 2, 2, 1, 3, 3, 2, 4, 4, 3]),
            cl12=5.0,
            fahl=100.0,
            top=10.0,
            bot=0.0,
            area=100.0,
            perlen=10.0,
            nstp=2,
            steady=False,
        )
    MfUsgBas(m, ibound=1, strt=9.5, ifrefm=free, double_prec=dpin, double_out=True)
    MfUsgLpf(m, laytyp=0, hk=1.0, ss=1.0e-3)
    MfUsgSms(m, linmeth=1)

    def layer(v):
        if np.isscalar(v):
            return v
        return [np.reshape(v, (1, 1, 5)) if grid == "dis" else np.asarray(v)]

    kw = {}
    if imconc is not None:
        kw = {"imcomp": 1, "imconc": layer(imconc)}
    MfUsgBct(
        m,
        itrnsp=1,
        mcomp=1,
        prsity=0.2,
        idisp=0,
        diffnc=0.0,
        conc=layer(conc),
        **kw,
    )
    MfUsgDpt(
        m,
        idptcon=77,
        unitnumber=158,
        phif=0.4,
        prsityim=0.2,
        ddtr=0.0,
        concim=[layer(c) for c in concim] if isinstance(concim, list) else concim,
    )
    m.add_output_file(77, fname="m.cim", binflag=True, package="DPT")
    MfUsgOc(m, stress_period_data={(0, 1): ["save head", "save concentration"]})
    return m


# ----------------------------------- CONC, IMCONC and CONCIM with DPIN


@pytest.mark.parametrize("grid", GRIDS)
def test_conc_dpin_hand_rewrite_text(function_tmpdir, grid):
    """Without the engine: with DPIN, the rewritten CONC, IMCONC and
    CONCIM records, read by position, give every hand value exactly."""
    _check_conc_text(function_tmpdir, grid, "free17")


@requires_usgt
@pytest.mark.parametrize("grid", GRIDS)
def test_usgt_exe_conc_dpin_hand_rewrite(function_tmpdir, grid):
    """CONC and IMCONC (BCT) and CONCIM (DPT) with DPIN, hand values
    with 17 digits, loaded and written by FloPy: the concentrations of the
    hand model; the single-precision values give other ones."""
    got, ref = _check_conc_engine(function_tmpdir, grid, "free17")
    _assert_tr_sensitive(_single_run(function_tmpdir / "single", grid), ref)
    _assert_tr_engine(got, ref)


# ---------------------------------------------------------------- DPIO


@requires_usgt
def test_usgt_exe_conc_dpio_hand_rewrite(function_tmpdir):
    """As the DPIN case with DPIO in place of DPIN (both set IDPIN=1)."""
    tmp = function_tmpdir
    got, ref = _check_conc_engine(tmp, "disu", "free17", double="DPIO")
    _assert_tr_sensitive(_single_run(tmp / "single", "disu", "DPIO"), ref)
    _assert_tr_engine(got, ref)


# -------------------------------------------------------- fixed format


def _cited_units(path):
    """Units of the array control records of a package file: EXTERNAL
    words, or a fixed record (LOCAT, CNSTNT, FMTIN, IPRN) with a format,
    the form FloPy writes for a record read from another unit."""
    units = set()
    for ln in Path(path).read_text().splitlines():
        tok = ln.split()
        if not tok or ln.startswith("#"):
            continue
        if tok[0].upper() == "EXTERNAL":
            units.add(abs(int(tok[1])))
        elif len(ln) >= 50 and ln[20:40].strip().startswith("("):
            locat = int(ln[:10])
            if locat not in (0, 150, 158):
                units.add(abs(locat))
    return units


def _fixed_format_model(out, grid):
    m = _tr_model(out, grid, CONC, [CONCIM1], free=False)
    m.write_input()
    return Path(out)


@pytest.mark.parametrize("grid", GRIDS)
def test_conc_dpin_fixed_format_written(function_tmpdir, grid):
    """Without the engine: the whole model in fixed format (no FREE in
    BAS, so no IMCOMP), CONC and CONCIM with DPIN built by FloPy. The arrays
    go to files of their own: every unit cited in the BCT and DPT files is
    in the name file, no name-file path is absolute, and the values
    read from those files are the 17-digit values."""
    out = _fixed_format_model(function_tmpdir / "out", grid)
    entries = _nam_entries(out)
    assert not [e for e in entries if Path(e[2]).is_absolute()], entries
    nam = {unit for _, unit, _ in entries}
    for name in ("m.bct", "m.dpt"):
        units = _cited_units(out / name)
        assert units, name
        assert units <= nam, (name, units, nam)
    _assert_arrays_exact(
        _tr_written(out, imcomp=False), {"conc": CONC, "concim1": CONCIM1}
    )


@requires_usgt
@pytest.mark.parametrize("grid", GRIDS)
def test_usgt_exe_conc_dpin_fixed_format(function_tmpdir, grid):
    """The same model: USG-T reads the hand values."""
    fixed = {"bct": [_fixed(CONC, 150)], "dpt": [_fixed(CONCIM1, 158)]}
    hand = _tr_hand(function_tmpdir / "hand", grid, fixed, imcomp=0, fixed=True)
    ref = _tr_results(_run(hand))
    single = {"bct": [_fixed(f32(CONC), 150)], "dpt": [_fixed(f32(CONCIM1), 158)]}
    one = _tr_hand(function_tmpdir / "single", grid, single, imcomp=0, fixed=True)
    _assert_tr_sensitive(_tr_results(_run(one)), ref)
    out = _fixed_format_model(function_tmpdir / "out", grid)
    _assert_tr_same(_tr_results(_run(out)), ref)


# ----------------------------------------------- REAL*8 binary records

CONC_BIN = [
    ("dis", "bin_fixed_neg"),
    ("dis", "bin_external_neg"),
    ("dis", "bin_external_pos"),
    ("dis", "bin_openclose"),
    ("disu", "bin_fixed_neg"),
    ("disu", "bin_external_neg"),
]
CONC_BIN_IDS = [f"{g}-{c[4:]}" for g, c in CONC_BIN]


@pytest.mark.parametrize("grid, case", CONC_BIN, ids=CONC_BIN_IDS)
def test_conc_dpin_binary8_load_rewrites_text(function_tmpdir, grid, case):
    """Without the engine: with DPIN, REAL*8 binary CONC, IMCONC and
    CONCIM (BCT in DIS: also a positive unit with (BINARY) and OPEN/CLOSE;
    DPT always on a negative unit) load with the exact values and are
    written back as text."""
    _check_conc_text(function_tmpdir, grid, case)


@requires_usgt
@pytest.mark.parametrize("grid, case", CONC_BIN, ids=CONC_BIN_IDS)
def test_usgt_exe_conc_dpin_binary8(function_tmpdir, grid, case):
    """The concentrations of the model rewritten by FloPy are those of
    the hand REAL*8 binary model, which are those of the hand text model
    with 17 digits and not those of the single-precision values."""
    tmp = function_tmpdir
    got, ref = _check_conc_engine(tmp, grid, case)
    text = _tr_results(_run(_conc_hand(tmp / "text", grid, "free17")))
    _assert_tr_same(text, ref)
    _assert_tr_sensitive(_single_run(tmp / "single", grid), ref)
    _assert_tr_engine(got, ref)


# ------------------------------------------------ records USG-T admits

CONC_ADMITTED = ["const_decimal", "mult_text", "bin_mult"]


@pytest.mark.parametrize("case", CONC_ADMITTED)
@pytest.mark.parametrize("grid", GRIDS)
def test_conc_dpin_hand_admitted_rewrite_text(function_tmpdir, grid, case):
    """With DPIN, hand records USG-T reads (a decimal CONSTANT, read as
    REAL; a multiplier other than 1 on text, and on binary data, which
    U2DREL8 applies and U1DREL8 does not) load and are written back with
    the values USG-T read from the hand file."""
    _check_conc_text(function_tmpdir, grid, case)


@requires_usgt
@pytest.mark.parametrize("case", CONC_ADMITTED)
@pytest.mark.parametrize("grid", GRIDS)
def test_usgt_exe_conc_dpin_hand_admitted(function_tmpdir, grid, case):
    """The same records: the concentrations of the model rewritten by FloPy
    are those of the hand model."""
    _assert_tr_engine(*_check_conc_engine(function_tmpdir, grid, case))


# ------------------------------------------------ without DPIN or DPIO

# BCT and DPT files written by the base 13d094a9 without DPIN (heading line
# left out)
T7_BASE = {
    ("dis", "constructor", "m.bct"): [
        (
            "   1   0   1   1   1   0   0  -9.990000e+02   1.000000e-06   0   0   0.000"
            "000e+00   0   0   0   0   1   0   0 "
        ),
        (
            "CONSTANT    2.000000E-01                           #prsity                "
            "        "
        ),
        "INTERNAL               1   (5E15.6) -1 #conc comp 1                   ",
        ("   1.234568E-01   2.234568E-01   3.234568E-01   4.234568E-01   5.234568E-01"),
        "INTERNAL               1   (5E15.6) -1 #imconc comp 1                 ",
        ("   2.469136E-01   3.469136E-01   4.469136E-01   5.469136E-01   6.469136E-01"),
    ],
    ("dis", "constructor", "m.dpt"): [
        "         0        77         1         0         0         0         0",
        (
            "CONSTANT    4.000000E-01                           #phif layer 1          "
            "        "
        ),
        (
            "CONSTANT    2.000000E-01                           #prsityim layer 1      "
            "        "
        ),
        (
            "CONSTANT    0.000000E+00                           #ddtr layer 1          "
            "        "
        ),
        "INTERNAL               1   (5E15.6) -1 #concim layer 1                ",
        ("   3.703704E-01   4.703704E-01   5.703704E-01   6.703703E-01   7.703704E-01"),
        "INTERNAL               1   (5E15.6) -1 #concim layer 1                ",
        ("   4.938272E-01   5.938271E-01   6.938272E-01   7.938272E-01   8.938271E-01"),
    ],
    ("dis", "load", "m.bct"): [
        (
            "   1   0   1   1   1   0   0  -9.990000e+02   1.000000e-06   0   0   0.000"
            "000e+00   0   0   0   0   1   0   0 "
        ),
        (
            "CONSTANT    2.000000E-01                           #prsity                "
            "        "
        ),
        "INTERNAL               1     (FREE) -1 #conc                          ",
        ("   1.234568E-01   2.234568E-01   3.234568E-01   4.234568E-01   5.234568E-01"),
        "INTERNAL               1     (FREE) -1 #imconc                        ",
        ("   2.469136E-01   3.469136E-01   4.469136E-01   5.469136E-01   6.469136E-01"),
    ],
    ("dis", "load", "m.dpt"): [
        "         0        77         1         0         0         0         0",
        (
            "CONSTANT    4.000000E-01                           #phif                  "
            "        "
        ),
        (
            "CONSTANT    2.000000E-01                           #prsityim              "
            "        "
        ),
        (
            "CONSTANT    0.000000E+00                           #ddtr                  "
            "        "
        ),
        "INTERNAL               1     (FREE) -1 #concim                        ",
        ("   3.703704E-01   4.703704E-01   5.703704E-01   6.703703E-01   7.703704E-01"),
        "INTERNAL               1     (FREE) -1 #concim                        ",
        ("   4.938272E-01   5.938271E-01   6.938272E-01   7.938272E-01   8.938271E-01"),
    ],
    ("disu", "constructor", "m.bct"): [
        (
            "   1   0   1   1   1   0   0  -9.990000e+02   1.000000e-06   0   0   0.000"
            "000e+00   0   0   0   0   1   0   0 "
        ),
        (
            "CONSTANT    2.000000E-01                           #prsity                "
            "        "
        ),
        "INTERNAL               1   (5E15.6) -1 #conc comp 1                   ",
        ("   1.234568E-01   2.234568E-01   3.234568E-01   4.234568E-01   5.234568E-01"),
        "INTERNAL               1   (5E15.6) -1 #imconc comp 1                 ",
        ("   2.469136E-01   3.469136E-01   4.469136E-01   5.469136E-01   6.469136E-01"),
    ],
    ("disu", "constructor", "m.dpt"): [
        "         0        77         1         0         0         0         0",
        (
            "CONSTANT    4.000000E-01                           #phif layer 1          "
            "        "
        ),
        (
            "CONSTANT    2.000000E-01                           #prsityim layer 1      "
            "        "
        ),
        (
            "CONSTANT    0.000000E+00                           #ddtr layer 1          "
            "        "
        ),
        "INTERNAL               1   (5E15.6) -1 #concim layer 1                ",
        ("   3.703704E-01   4.703704E-01   5.703704E-01   6.703703E-01   7.703704E-01"),
        "INTERNAL               1   (5E15.6) -1 #concim layer 1                ",
        ("   4.938272E-01   5.938271E-01   6.938272E-01   7.938272E-01   8.938271E-01"),
    ],
    ("disu", "load", "m.bct"): [
        (
            "   1   0   1   1   1   0   0  -9.990000e+02   1.000000e-06   0   0   0.000"
            "000e+00   0   0   0   0   1   0   0 "
        ),
        (
            "CONSTANT    2.000000E-01                           #prsity                "
            "        "
        ),
        "INTERNAL               1     (FREE) -1 #conc                          ",
        ("   1.234568E-01   2.234568E-01   3.234568E-01   4.234568E-01   5.234568E-01"),
        "INTERNAL               1     (FREE) -1 #imconc                        ",
        ("   2.469136E-01   3.469136E-01   4.469136E-01   5.469136E-01   6.469136E-01"),
    ],
    ("disu", "load", "m.dpt"): [
        "         0        77         1         0         0         0         0",
        (
            "CONSTANT    4.000000E-01                           #phif                  "
            "        "
        ),
        (
            "CONSTANT    2.000000E-01                           #prsityim              "
            "        "
        ),
        (
            "CONSTANT    0.000000E+00                           #ddtr                  "
            "        "
        ),
        "INTERNAL               1     (FREE) -1 #concim                        ",
        ("   3.703704E-01   4.703704E-01   5.703704E-01   6.703703E-01   7.703704E-01"),
        "INTERNAL               1     (FREE) -1 #concim                        ",
        ("   4.938272E-01   5.938271E-01   6.938272E-01   7.938272E-01   8.938271E-01"),
    ],
}


def _text_no_heading(path):
    return [ln for ln in Path(path).read_text().splitlines() if not ln.startswith("#")]


@pytest.mark.parametrize("source", ["constructor", "load"])
@pytest.mark.parametrize("grid", GRIDS)
def test_conc_no_dpin_text_equals_base(function_tmpdir, grid, source):
    """Control (as the base): without DPIN or DPIO the BCT and DPT text
    is the text of the base (CONC, IMCONC and CONCIM stay single
    precision)."""
    out = function_tmpdir / "out"
    if source == "constructor":
        m = _tr_model(out, grid, CONC, [CONCIM1, CONCIM2], dpin=False, imconc=IMCONC)
        for ftype in ("BCT", "DPT"):
            m.get_package(ftype).write_file()
    else:
        hand = _tr_hand(
            function_tmpdir / "hand", grid, _tr_text_records(), double="DPOUT"
        )
        _tr_rewrite(hand, out, grid)
    for name in ("m.bct", "m.dpt"):
        assert _text_no_heading(out / name) == T7_BASE[grid, source, name]


# ------------------------------------------------------ refused output


def _assert_refused(exc_type, write):
    """write() raises exc_type; another exception fails the check."""
    with pytest.raises(Exception) as info:
        write()
    assert info.type is exc_type, repr(info.value)


def _snapshot(ws):
    return {p.name: p.read_bytes() for p in Path(ws).iterdir() if p.is_file()}


def _topbot_u2d(pkg, grid, name):
    if grid == "dis":
        return pkg.top if name == "top" else pkg.botm[0]
    return (pkg.top if name == "top" else pkg.bot)[0]


@pytest.mark.parametrize("name", ["top", "bot"])
@pytest.mark.parametrize("grid", GRIDS)
def test_topbot_binary_write_rejected(function_tmpdir, grid, name):
    """USG-T reads TOP/BOT binary records in REAL*8; writing them in
    binary is refused before any file is written: the files of a previous
    write stay as they were and no other file appears."""
    m = _flow_model(function_tmpdir, grid, *_grid_values(grid, TOP, BOT))
    pkg = _flow_pkg(m, grid)
    _write_dis(pkg, grid)
    before = _snapshot(function_tmpdir)
    _topbot_u2d(pkg, grid, name).format.binary = True
    _assert_refused(NotImplementedError, lambda: _write_dis(pkg, grid))
    assert _snapshot(function_tmpdir) == before


def _conc_u2d(m, name):
    if name == "concim":
        return m.get_package("DPT"), m.get_package("DPT").concim[0][0]
    bct = m.get_package("BCT")
    return bct, getattr(bct, name)[0][0]


@pytest.mark.parametrize("name", ["conc", "imconc", "concim"])
@pytest.mark.parametrize("grid", GRIDS)
def test_conc_dpin_binary_write_rejected(function_tmpdir, grid, name):
    """With DPIN, binary CONC, IMCONC or CONCIM output is refused before
    any file is written."""
    m = _tr_model(function_tmpdir, grid, CONC, [CONCIM1, CONCIM2], imconc=IMCONC)
    pkg, u2d = _conc_u2d(m, name)
    pkg.write_file()
    before = _snapshot(function_tmpdir)
    u2d.format.binary = True
    _assert_refused(NotImplementedError, pkg.write_file)
    assert _snapshot(function_tmpdir) == before


@pytest.mark.parametrize("name", ["conc", "imconc", "concim"])
@pytest.mark.parametrize("grid", GRIDS)
def test_conc_dpin_constant_not_real_rejected(function_tmpdir, grid, name):
    """With DPIN, a forced CONSTANT not exact in single precision is
    refused before any file is written."""
    m = _tr_model(function_tmpdir, grid, 0.1, [0.3, 0.4], imconc=0.2)
    pkg, u2d = _conc_u2d(m, name)
    pkg.write_file()
    before = _snapshot(function_tmpdir)
    u2d.how = "constant"
    _assert_refused(ValueError, pkg.write_file)
    assert _snapshot(function_tmpdir) == before


# ----------------------------------------- binary forms refused on load

POS_FORMS = ["external_pos", "openclose"]


@pytest.mark.parametrize("form", POS_FORMS)
def test_topbot_disu_binary_form_rejected(function_tmpdir, form):
    """U1DREL8 reads binary records only on a negative unit (both
    engines stop with a Fortran runtime error on these forms): DISU TOP/BOT
    in these forms is refused on load."""
    rec = BIN_FORMS[form]
    nam = () if form == "openclose" else ("DATA(BINARY) 61 top.bin",)
    nam += () if form == "openclose" else ("DATA(BINARY) 62 bot.bin",)
    hand = _flow_hand(
        function_tmpdir / "hand",
        "disu",
        rec(61, "top.bin"),
        rec(62, "bot.bin"),
        extra_nam=nam,
        bins={
            "top.bin": (TOP, b"             TOP"),
            "bot.bin": (BOT, b"             BOT"),
        },
    )
    with pytest.raises(ValueError, match="1-D array readers"):
        MfUsg.load("m.nam", model_ws=str(hand), check=False, load_only=["disu"])


@pytest.mark.parametrize("form", POS_FORMS)
@pytest.mark.parametrize(
    "grid, package", [("disu", "bct"), ("dis", "dpt"), ("disu", "dpt")]
)
def test_conc_dpin_binary_form_rejected(function_tmpdir, grid, package, form):
    """With DPIN, CONC/IMCONC of BCT in DISU and CONCIM of DPT (in both
    grids) are read by U1DREL8: these binary forms are refused on load."""
    records = _tr_text_records()
    names = ("conc", "imconc") if package == "bct" else ("concim1", "concim2")
    recs, nam, bins = [], [], {}
    for k in names:
        u, fname = TR_UNITS[k], f"{k}.bin"
        recs.append(BIN_FORMS[form](u, fname))
        if form != "openclose":
            nam.append(f"DATA(BINARY) {u} {fname}")
        bins[fname] = TR_VALUES[k]
    records[package] = recs
    hand = _tr_hand(function_tmpdir / "hand", grid, records, extra_nam=nam, bins=bins)
    with pytest.raises(ValueError, match="1-D array readers"):
        _tr_load(hand, grid)


# --------------------------------------------------- precision warnings


@pytest.mark.parametrize("change", ["dpin_on", "dpin_off"])
@pytest.mark.parametrize("grid", GRIDS)
def test_conc_dpin_changed_after_build_warns(function_tmpdir, grid, change):
    """DPIN set or unset after BCT and DPT were built (the stored
    precision no longer follows DPIN): writing warns and names the array."""
    m = _tr_model(
        function_tmpdir,
        grid,
        CONC,
        [CONCIM1, CONCIM2],
        dpin=(change == "dpin_off"),
        imconc=IMCONC,
    )
    m.get_package("BAS6").double_prec = change == "dpin_on"
    # one write of BCT names both of its arrays
    with pytest.warns(UserWarning, match=r"(?i)\bconc\b") as record:
        m.get_package("BCT").write_file()
    messages = [str(w.message) for w in record if w.category is UserWarning]
    assert any(re.search(r"(?i)\bimconc\b", msg) for msg in messages), messages
    with pytest.warns(UserWarning, match=r"(?i)\bconcim\b"):
        m.get_package("DPT").write_file()


# -------------------------------------------------------------- item 1c


def _heat_hand(ws, line_1c, fixed=False):
    """Hand-written DISU model of 5 cells with no flow and heat transport
    (IHEAT 1, IDISP 1, zero dispersivities): conduction between cells of
    different initial temperature depends on HTCONDW/(RHOW*HTCAPW)."""
    ws = Path(ws)
    ws.mkdir(parents=True)
    words = "UNSTRUCTURED DPOUT" if fixed else "UNSTRUCTURED FREE DPOUT"
    values = ("0.2", "1.0", "0.0", "0.0", "0.0", "800.0", "500000.0", "10.0")
    if fixed:
        bas = _fixed_const("1") + "   -999.99\n" + _fixed_const("9.5")
        consts = "".join(_fixed_const(v) for v in values)
        heat = _fixed(TEMP, 150)
    else:
        bas = "CONSTANT 1\n-999.99\nCONSTANT 9.5\n"
        consts = "".join(f"CONSTANT {v}\n" for v in values)
        heat = _free(TEMP)
    (ws / "m.bas").write_text(f"# BAS6 (hand)\n{words}\n{bas}")
    (ws / "m.disu").write_text(_tr_dis("disu", fixed))
    (ws / "m.lpf").write_text(TR_LPF_FIXED if fixed else TR_LPF)
    (ws / "m.sms").write_text(SMS)
    (ws / "m.oc").write_text(TR_OC)
    # PRSITY, BULKD, ANGLEX, DL, DT, HTCAPS, HTCONDS, CONC, then the
    # initial temperature
    (ws / "m.bct").write_text(
        "# BCT (hand)\n"
        + _bct_item1(fixed=fixed, idisp=1, iheat=1)
        + line_1c
        + consts
        + heat
    )
    _nam(
        ws,
        [
            "LIST 7 m.lst",
            "DISU 11 m.disu",
            "BAS6 13 m.bas",
            "LPF 15 m.lpf",
            "SMS 32 m.sms",
            "BCT 150 m.bct",
            "OC 14 m.oc",
            "DATA(BINARY) 51 m.hds",
            "DATA(BINARY) 55 m.con",
        ],
    )
    return ws


def _heat_rewrite(src, out):
    m = MfUsg.load(
        "m.nam", model_ws=str(src), check=False, load_only=["disu", "bas6", "bct"]
    )
    m.change_model_ws(str(out))
    bct = m.get_package("BCT")
    assert Path(bct.fn_path) == Path(out) / "m.bct"
    bct.write_file()
    _copy(src, out, TR_FILES + ["m.disu"])
    return Path(out)


@requires_usgt
@pytest.mark.parametrize("fmt", ["free", "fixed"])
def test_usgt_exe_heat_scalars_hand_rewrite(function_tmpdir, fmt):
    """HTCONDW, RHOW and HTCAPW of item 1c, loaded and written by
    FloPy: the temperatures of the hand model; the same values rounded to
    3 digits give other ones (only the temperature record changes, so the
    sensitivity is asked of one record)."""
    fixed = fmt == "fixed"
    hand = _heat_hand(function_tmpdir / "hand", f" {HW} {RW} {CW}\n", fixed)
    ref = _read_bin8(_run(hand) / "m.con", 5)
    three = _heat_hand(
        function_tmpdir / "three", f" {HW:9.2e} {RW:9.2e} {CW:9.2e}\n", fixed
    )
    _assert_sensitive(_read_bin8(_run(three) / "m.con", 5), ref, each=False)
    out = _heat_rewrite(hand, function_tmpdir / "out")
    _assert_same_records(_read_bin8(_run(out) / "m.con", 5), ref)


def _heat_line(ws, fmt, values):
    """Item 1c as written by FloPy for a BCT built with these scalars."""
    free = fmt == "free"
    m = MfUsg(modelname="m", model_ws=str(ws), structured=False)
    m.array_free_format = free
    MfUsgDisU(
        m,
        nodes=5,
        nlay=1,
        njag=13,
        iac=np.array([2, 3, 3, 3, 2]),
        ja=np.array([0, 1, 1, 0, 2, 2, 1, 3, 3, 2, 4, 4, 3]),
        cl12=5.0,
        fahl=100.0,
        top=10.0,
        bot=0.0,
        area=100.0,
    )
    MfUsgBas(m, ibound=1, strt=9.5, ifrefm=free)
    hw, rw, cw = values
    bct = MfUsgBct(
        m,
        itrnsp=1,
        mcomp=1,
        prsity=0.2,
        idisp=1,
        dl=0.0,
        dt=0.0,
        diffnc=0.0,
        conc=10.0,
        iheat=1,
        htcondw=hw,
        rhow=rw,
        htcapw=cw,
        htcaps=800.0,
        htconds=500000.0,
        heat=TEMP,
    )
    bct.write_file()
    return _text_no_heading(Path(ws) / "m.bct")[1]  # item 1c follows item 1


@pytest.mark.parametrize("fmt", ["free", "fixed"])
def test_heat_scalars_written_text(function_tmpdir, fmt):
    """Without the engine: each scalar of item 1c reads back as the
    same REAL value, value by value: in a line where one scalar needs more
    than 3 digits, the others keep the text of the base."""
    for ws, values in (("a", (HW, RW, CW)), ("b", (0.58, 1000.0, 4186.0))):
        tok = _heat_line(function_tmpdir / ws, fmt, values).split()
        assert len(tok) == 3, tok
        assert [np.float32(float(t)) for t in tok] == [np.float32(v) for v in values]
    assert tok[:2] == ["5.80e-01", "1.00e+03"], tok


# item 1c written by the base 13d094a9 for 0.58, 1000 and 4200 (free and fixed)
T12_BASE_LINE = "  5.80e-01  1.00e+03  4.20e+03"


@pytest.mark.parametrize("fmt", ["free", "fixed"])
def test_heat_scalars_base_text_kept(function_tmpdir, fmt):
    """Control (as the base): scalars that 3 digits hold keep the
    text of the base."""
    line = _heat_line(function_tmpdir, fmt, (0.58, 1000.0, 4200.0))
    assert line == T12_BASE_LINE
