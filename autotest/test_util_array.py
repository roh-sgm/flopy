import warnings
from io import StringIO
from struct import pack
from tempfile import TemporaryFile
from textwrap import dedent

import numpy as np
import pytest

from flopy.utils.util_array import Util2d, Util3d


def test_load_txt_free():
    a = np.ones((10,), dtype=np.float32) * 250.0
    fp = StringIO("10*250.0")
    fa = Util2d.load_txt(a.shape, fp, a.dtype, "(FREE)")
    np.testing.assert_equal(fa, a)
    assert fa.dtype == a.dtype

    a = np.arange(10, dtype=np.int32).reshape((2, 5))
    fp = StringIO(
        dedent(
            """\
        0 1,2,3, 4
        5 6, 7,  8 9
    """
        )
    )
    fa = Util2d.load_txt(a.shape, fp, a.dtype, "(FREE)")
    np.testing.assert_equal(fa, a)
    assert fa.dtype == a.dtype

    a = np.ones((2, 5), dtype=np.float32)
    a[1, 0] = 2.2
    fp = StringIO(
        dedent(
            """\
        5*1.0
        2.2 2*1.0, +1E-00 1.0
    """
        )
    )
    fa = Util2d.load_txt(a.shape, fp, a.dtype, "(FREE)")
    np.testing.assert_equal(fa, a)
    assert fa.dtype == a.dtype


def test_load_txt_fixed():
    a = np.arange(10, dtype=np.int32).reshape((2, 5))
    fp = StringIO(
        dedent(
            """\
        01234X
        56789
    """
        )
    )
    fa = Util2d.load_txt(a.shape, fp, a.dtype, "(5I1)")
    np.testing.assert_equal(fa, a)
    assert fa.dtype == a.dtype

    fp = StringIO(
        dedent(
            """\
        0123X
        4
        5678
        9
    """
        )
    )
    fa = Util2d.load_txt(a.shape, fp, a.dtype, "(4I1)")
    np.testing.assert_equal(fa, a)
    assert fa.dtype == a.dtype

    a = np.array([[-1, 1, -2, 2, -3], [3, -4, 4, -5, 5]], np.int32)
    fp = StringIO(
        dedent(
            """\
        -1 1-2 2-3
        3 -44 -55
    """
        )
    )
    fa = Util2d.load_txt(a.shape, fp, a.dtype, "(5I2)")
    np.testing.assert_equal(fa, a)
    assert fa.dtype == a.dtype


def test_load_block():
    a = np.ones((2, 5), dtype=np.int32) * 4
    fp = StringIO(
        dedent(
            """\
        1
        1 2 1 5 4
    """
        )
    )
    fa = Util2d.load_block(a.shape, fp, a.dtype)
    np.testing.assert_equal(fa, a)
    assert fa.dtype == a.dtype

    a = np.ones((2, 5), dtype=np.float32) * 4
    a[0:2, 1:2] = 9.0
    a[0, 2:4] = 6.0
    fp = StringIO(
        dedent(
            """\
        3
        1 2 1 5 4.0
        1 2 2 2 9.0
        1 1 3 4 6.0
    """
        )
    )
    fa = Util2d.load_block(a.shape, fp, a.dtype)
    np.testing.assert_equal(fa, a)
    assert fa.dtype == a.dtype

    a = np.zeros((2, 5), dtype=np.int32)
    a[0, 2:4] = 8
    fp = StringIO(
        dedent(
            """\
        1
        1 1 3 4 8
    """
        )
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fa = Util2d.load_block(a.shape, fp, a.dtype)
        assert len(w) == 1
        assert "blocks do not cover full array" in str(w[-1].message)
        np.testing.assert_equal(fa, a)
        assert fa.dtype == a.dtype


def test_load_bin(function_tmpdir):
    def temp_file(data):
        # writable file that is destroyed as soon as it is closed
        f = TemporaryFile(dir=function_tmpdir)
        f.write(data)
        f.seek(0)
        return f

    # INTEGER
    a = np.arange(3 * 4, dtype=np.int32).reshape((3, 4)) - 1
    fp = temp_file(a.tobytes())
    fh, fa = Util2d.load_bin((3, 4), fp, np.int32)
    assert fh is None  # no header_dtype
    np.testing.assert_equal(fa, a)
    assert fa.dtype == a.dtype

    # check warning if wrong integer type is used to read 4-byte integers
    # e.g. on platforms where int -> int64
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fp.seek(0)
        fh, fa = Util2d.load_bin((3, 4), fp, np.int64)
        fp.close()
        assert len(w) == 1
        assert a.dtype == np.int32
        assert fh is None  # no header_dtype
        np.testing.assert_equal(fa, a)

    # REAL
    real_header_fmt = "2i2f16s3i"
    header_data = (1, 2, 3.5, 4.5, b"Hello", 6, 7, 8)
    real_header = pack(real_header_fmt, *header_data)
    assert len(real_header) == 44

    a = np.arange(10).reshape((2, 5))
    fp = temp_file(real_header + pack("10f", *list(range(10))))
    fh, fa = Util2d.load_bin((2, 5), fp, np.float32, "Head")
    fp.close()
    for h1, h2 in zip(fh[0], header_data):
        assert h1 == h2
    np.testing.assert_equal(a.astype(np.float32), fa)
    assert fa.dtype == np.float32

    # DOUBLE PRECISION
    dbl_header_fmt = "2i2d16s3i"
    dbl_header = pack(dbl_header_fmt, *header_data)
    assert len(dbl_header) == 52

    fp = temp_file(real_header + pack("10d", *list(range(10))))
    fh, fa = Util2d.load_bin((2, 5), fp, np.float64, "Head")
    fp.close()
    for h1, h2 in zip(fh[0], header_data):
        assert h1 == h2
    np.testing.assert_equal(a.astype(np.float64), fa)
    assert fa.dtype == np.float64


# double-precision arrays (U1DREL8/U2DREL8): values are REAL*8, while the
# control-record multiplier (CNSTNT) and CONSTANT values are REAL

DOUBLES = np.array([[23.1234567890123, 23.1234567890124, 22.75]])  # distinct
NOT_REAL = 23.1234567890123  # not exactly representable as float32


def _model(ws, external_path=None):
    from flopy.modflow import Modflow

    return Modflow(model_ws=str(ws), external_path=external_path)


def _track_open(monkeypatch):
    """Record the files opened with builtins.open; call stop() to restore it."""
    import builtins

    opened = []
    real_open = builtins.open

    def tracking_open(*args, **kwargs):
        fh = real_open(*args, **kwargs)
        opened.append(fh)
        return fh

    monkeypatch.setattr(builtins, "open", tracking_open)
    return opened, lambda: monkeypatch.setattr(builtins, "open", real_open)


def _bin_record(values, double=True, ilay=1):
    real = "d" if double else "f"
    header = pack(
        f"<ii{real}{real}16siii",
        1,
        1,
        0.0,
        0.0,
        b"  IMMOBILE HEAD ",
        1,
        len(values),
        ilay,
    )
    return header + pack(f"<{len(values)}{real}", *values)


def test_util2d_float64_keeps_values_and_writes_17_digits(function_tmpdir):
    u2d = Util2d(_model(function_tmpdir), (1, 3), np.float64, DOUBLES, "h")
    assert u2d.array.dtype == np.float64
    np.testing.assert_array_equal(u2d.array, DOUBLES)
    assert u2d.format.fortran == "(3E24.16)"
    entry = u2d.get_file_entry()
    assert entry.startswith("INTERNAL")
    values = [float(v) for v in entry.splitlines()[1].split()]
    assert values == DOUBLES[0].tolist()  # 17 significant digits round-trip
    # float32 arrays keep their defaults
    u32 = Util2d(_model(function_tmpdir), (1, 3), np.float32, DOUBLES, "h")
    assert u32.format.fortran == "(3E15.6)"
    assert u32.array[0, 0] == u32.array[0, 1]


def test_util2d_float64_custom_format_is_honored(function_tmpdir):
    u2d = Util2d(
        _model(function_tmpdir), (1, 3), np.float64, DOUBLES, "h", fmtin="(3E15.6)"
    )
    values = [float(v) for v in u2d.get_file_entry().splitlines()[1].split()]
    assert values[0] == values[1]  # fewer digits round the values written


def test_util2d_float64_constant_only_when_exact_real(function_tmpdir):
    m = _model(function_tmpdir)
    exact = Util2d(m, (1, 3), np.float64, 22.75, "h")
    assert exact.how == "constant"
    assert exact.get_file_entry().split()[:1] == ["CONSTANT"]
    not_exact = Util2d(m, (1, 3), np.float64, NOT_REAL, "h")
    assert not_exact.how == "internal"
    values = [float(v) for v in not_exact.get_file_entry().splitlines()[1].split()]
    assert values == [NOT_REAL] * 3
    not_exact.how = "constant"
    with pytest.raises(ValueError, match="REAL"):
        not_exact.check_real_fields()
    with pytest.raises(ValueError, match="REAL"):
        not_exact.get_file_entry()
    # float32 behaviour is unchanged
    assert Util2d(m, (1, 3), np.float32, NOT_REAL, "h").how == "constant"


@pytest.mark.parametrize("cnstnt, factor", [(0.0, 1.0), (1.0, 1.0), (0.1, None)])
def test_util2d_float64_multiplier_is_real(function_tmpdir, cnstnt, factor):
    """A(J)=A(J)*CNSTNT with CNSTNT REAL; CNSTNT 0 means no multiplication."""
    factor = np.float64(np.float32(cnstnt)) if factor is None else factor
    m = _model(function_tmpdir)
    built = Util2d(m, (1, 3), np.float64, DOUBLES, "h", cnstnt=cnstnt)
    assigned = Util2d(m, (1, 3), np.float64, DOUBLES, "h")
    assigned.cnstnt = cnstnt
    u3d = Util3d(m, (2, 1, 3), np.float64, np.stack([DOUBLES] * 2), "h")
    u3d.cnstnt = cnstnt
    for u2d in [built, assigned] + u3d.util_2ds:
        assert isinstance(u2d.cnstnt, np.float32)
        np.testing.assert_array_equal(u2d.array, DOUBLES * factor)
        cr = u2d.get_file_entry().splitlines()[0].split()
        assert np.float32(float(cr[1])) == np.float32(cnstnt)
    np.testing.assert_array_equal(u3d.array, np.stack([DOUBLES] * 2) * factor)


def test_util2d_float64_fixed_record_fields(function_tmpdir):
    m = _model(function_tmpdir)
    m.array_free_format = False
    u2d = Util2d(m, (1, 3), np.float64, DOUBLES, "h", cnstnt=0.1, locat=55)
    line = u2d.get_file_entry().splitlines()[0]
    # I10, F10.0, A20, I10 (U1DREL8/U2DREL8 fixed control record)
    assert int(line[0:10]) == 55
    assert np.float32(float(line[10:20])) == np.float32(0.1)
    assert line[20:40].strip() == "(3E24.16)"
    values = [float(v) for v in u2d.get_file_entry().splitlines()[1].split()]
    assert values == DOUBLES[0].tolist()
    const = Util2d(m, (1, 3), np.float64, 22.75, "h")
    line = const.get_file_entry()
    assert int(line[0:10]) == 0 and float(line[10:20]) == 22.75
    too_long = Util2d(
        m, (1, 3), np.float64, DOUBLES, "h", cnstnt=1.2345678e-05, locat=55
    )
    with pytest.raises(ValueError, match="does not fit"):
        too_long.check_real_fields()


def test_util2d_float64_binary_output_rejected(function_tmpdir):
    m = _model(function_tmpdir, external_path="ext")
    u2d = Util2d(m, (1, 3), np.float64, DOUBLES, "h")
    u2d.format.binary = True
    with pytest.raises(NotImplementedError, match="binary"):
        u2d.get_file_entry()
    assert list((function_tmpdir / "ext").iterdir()) == []  # nothing written


def test_util3d_float64_layers_structured_and_disu(function_tmpdir):
    m = _model(function_tmpdir)
    u3d = Util3d(m, (2, 1, 3), np.float64, np.stack([DOUBLES] * 2), "h")
    u3d[1] = DOUBLES[::-1] + 1.0
    assert u3d.dtype == np.float64 and u3d[1].dtype == np.float64
    np.testing.assert_array_equal(u3d.array[1], DOUBLES[::-1] + 1.0)
    from flopy.mfusg import MfUsg

    mu = MfUsg(model_ws=str(function_tmpdir), structured=False)
    flat = np.array([23.1234567890123, 23.1234567890124, 22.75, 1.1, 1.2])
    jag = Util3d(mu, (2, None, np.array([3, 2])), np.float64, flat, "h")
    assert [u.shape for u in jag.util_2ds] == [(3,), (2,)]
    np.testing.assert_array_equal(jag.array, flat)


def test_load_bin_double_header_and_shared_cursor(function_tmpdir):
    data = _bin_record(DOUBLES[0], ilay=1) + _bin_record(DOUBLES[0] + 1, ilay=2)
    path = function_tmpdir / "shared.bin"
    path.write_bytes(data + b"TRAILING")
    with open(path, "rb") as f:
        h1, a1 = Util2d.load_bin(
            (1, 3), f, np.float64, "Head", header_precision="double"
        )
        assert f.tell() == 52 + 24
        h2, a2 = Util2d.load_bin(
            (1, 3), f, np.float64, "Head", header_precision="double"
        )
        assert f.read() == b"TRAILING"  # later data is left for the caller
        assert not f.closed  # caller's handle stays open
    assert h1["ilay"][0] == 1 and h2["ilay"][0] == 2
    np.testing.assert_array_equal(a1, DOUBLES)
    np.testing.assert_array_equal(a2, DOUBLES + 1)


@pytest.mark.parametrize("cut", [8, 40])
def test_load_bin_double_truncated(function_tmpdir, cut, monkeypatch):
    """cut=8 truncates the data, cut=40 the header; own files are closed."""
    path = function_tmpdir / "short.bin"
    path.write_bytes(_bin_record(DOUBLES[0])[: -cut if cut == 8 else 52 - cut])
    opened, stop = _track_open(monkeypatch)
    with pytest.raises(ValueError, match=r"truncated|expected array size"):
        Util2d.load_bin(
            (1, 3), str(path), np.float64, "Head", header_precision="double"
        )
    stop()
    own = [fh for fh in opened if str(fh.name).endswith("short.bin")]
    assert own and all(fh.closed for fh in opened)
    with open(path, "rb") as f:
        with pytest.raises(ValueError):
            Util2d.load_bin((1, 3), f, np.float64, "Head", header_precision="double")
        assert not f.closed


@pytest.mark.parametrize(
    "line, dtype, cnstnt",
    [
        ("EXTERNAL -50 2 (FREE) 3", np.int32, 2),
        ("EXTERNAL -50 2.0 (FREE) 3", np.float32, 2.0),
        ("EXTERNAL -50 2.0 (FREE) 3", np.float64, 2.0),
        ("EXTERNAL -50 2.0", np.float64, 2.0),
        ("EXTERNAL -50", np.float32, 0.0),
        ("EXTERNAL -50 1.0 #comment", np.float64, 1.0),
    ],
)
def test_parse_control_record_negative_external_unit(line, dtype, cnstnt):
    """U1DREL*/U2DREL*: LOCAT<0 is binary and FMTIN/IPRN are not read."""
    cr = Util2d.parse_control_record(line, dtype=dtype)
    assert (cr["type"], cr["nunit"], cr["fmtin"], cr["negative_unit"]) == (
        "external",
        50,
        "(BINARY)",
        True,
    )
    assert cr["cnstnt"] == cnstnt


@pytest.mark.parametrize("dtype", [np.int32, np.float32, np.float64])
def test_parse_control_record_positive_units_unchanged(dtype):
    one = 1 if dtype == np.int32 else 1.0
    cr = Util2d.parse_control_record(f"EXTERNAL 50 {one} (BINARY) -1", dtype=dtype)
    assert (cr["type"], cr["nunit"], cr["fmtin"], cr["negative_unit"]) == (
        "external",
        50,
        "(BINARY)",
        False,
    )
    cr = Util2d.parse_control_record(f"EXTERNAL 50 {one} (FREE) 0", dtype=dtype)
    assert (cr["fmtin"], cr["iprn"], cr["negative_unit"]) == ("(FREE)", 0, False)
    cr = Util2d.parse_control_record(f"INTERNAL {one} (FREE) -1", dtype=dtype)
    assert (cr["type"], cr["cnstnt"]) == ("internal", one)
    fixed = f"{-50:10d}{one!s:>10}{'':>20}{0:10d}"
    cr = Util2d.parse_control_record(fixed, dtype=dtype)
    assert (cr["type"], cr["nunit"], cr["negative_unit"]) == ("external", 50, True)


def _load_ext(ws, line, data, dtype, **kwargs):
    from flopy.utils.mfreadnam import NamData

    (ws / "a.bin").write_bytes(data)
    fh = open(ws / "a.bin", "rb")
    try:
        ext = {50: NamData("DATA(BINARY)", str(ws / "a.bin"), fh, {})}
        rec = StringIO(line + "\n")
        rec.name = "rec.txt"
        return Util2d.load(
            rec, _model(ws), (1, 3), dtype, "h", ext_unit_dict=ext, **kwargs
        )
    finally:
        fh.close()


@pytest.mark.parametrize("double", [False, True])
def test_util2d_load_binary_multiplier_default_and_1d(function_tmpdir, double):
    dtype = np.float64 if double else np.float32
    data = _bin_record([1.0, 2.0, 3.0], double=double)
    # default (2-D readers, e.g. U2DREL8) applies the multiplier
    u2d = _load_ext(function_tmpdir, "EXTERNAL -50 2.0 (BINARY) -1", data, dtype)
    np.testing.assert_array_equal(u2d.array, [[2.0, 4.0, 6.0]])
    # the 1-D readers return before applying it
    with pytest.warns(UserWarning, match="not applied"):
        u1d = _load_ext(
            function_tmpdir,
            "EXTERNAL -50 2.0 (BINARY) -1",
            data,
            dtype,
            binary_multiplier=False,
        )
    np.testing.assert_array_equal(u1d.array, [[1.0, 2.0, 3.0]])
    assert u1d.dtype == dtype


def test_util2d_load_binary_needs_negative_unit_only_when_asked(
    function_tmpdir, monkeypatch
):
    data = _bin_record([1.0, 2.0, 3.0])
    u2d = _load_ext(function_tmpdir, "EXTERNAL 50 1.0 (BINARY) -1", data, np.float64)
    np.testing.assert_array_equal(u2d.array, [[1.0, 2.0, 3.0]])
    with pytest.raises(ValueError, match="negative unit"):
        _load_ext(
            function_tmpdir,
            "EXTERNAL 50 1.0 (BINARY) -1",
            data,
            np.float64,
            binary_negative_unit_only=True,
        )
    (function_tmpdir / "oc.bin").write_bytes(data)
    rec = StringIO("OPEN/CLOSE oc.bin 1.0 (BINARY) -1\n")
    rec.name = "rec.txt"
    m = _model(function_tmpdir)
    opened, stop = _track_open(monkeypatch)
    u2d = Util2d.load(rec, m, (1, 3), np.float64, "h")
    np.testing.assert_array_equal(u2d.array, [[1.0, 2.0, 3.0]])
    oc_files = [fh for fh in opened if str(fh.name).endswith("oc.bin")]
    assert oc_files and all(fh.closed for fh in oc_files)
    rec.seek(0)
    with pytest.raises(ValueError, match="OPEN/CLOSE"):
        Util2d.load(rec, m, (1, 3), np.float64, "h", binary_negative_unit_only=True)
    stop()
    assert all(fh.closed for fh in opened)


def test_util2d_load_constant_float64_is_real(function_tmpdir):
    rec = StringIO(f"CONSTANT {NOT_REAL!r}\n")
    rec.name = "rec.txt"
    u2d = Util2d.load(rec, _model(function_tmpdir), (1, 3), np.float64, "h")
    assert u2d.dtype == np.float64
    np.testing.assert_array_equal(u2d.array, np.float64(np.float32(NOT_REAL)))


# integer arrays: a zero multiplier (ICONST) is not applied, as in the
# MODFLOW-2005 integer array reader (U2DINT); a nonzero multiplier is
# applied

INT_VALUES = [[3, -1, 7]]


def _int_model(ws):
    from flopy.modflow import Modflow

    return Modflow(model_ws=str(ws))


def _load_int_record(ws, form, cnstnt):
    """Load a 1 x 3 integer array from a hand-written array record."""
    from flopy.utils.mfreadnam import NamData

    text = " ".join(str(v) for v in np.ravel(INT_VALUES)) + "\n"
    rec_path = str(ws / "rec.txt")
    handles = []
    ext = None
    if form == "internal":
        lines = f"INTERNAL {cnstnt} (FREE) -1\n{text}"
    elif form == "openclose":
        (ws / "a.txt").write_text(text)
        lines = f"OPEN/CLOSE a.txt {cnstnt} (FREE) -1\n"
    elif form == "external":
        (ws / "a.txt").write_text(text)
        handles.append(open(str(ws / "a.txt")))
        ext = {50: NamData("DATA", str(ws / "a.txt"), handles[-1], {})}
        lines = f"EXTERNAL 50 {cnstnt} (FREE) -1\n"
    elif form == "fixed":
        # LOCAT is the unit of the file being read, so the data follow
        lines = f"{11:10d}{cnstnt:10d}{'(FREE)':>20s}{-1:10d}\n{text}"
    elif form == "binary":
        data = np.array(INT_VALUES, dtype=np.int32).tobytes()
        (ws / "a.bin").write_bytes(data)
        handles.append(open(str(ws / "a.bin"), "rb"))
        ext = {50: NamData("DATA(BINARY)", str(ws / "a.bin"), handles[-1], {})}
        lines = f"EXTERNAL -50 {cnstnt} (BINARY) -1\n"
    with open(rec_path, "w") as f:
        f.write(lines)
    handles.append(open(rec_path))
    if form == "fixed":
        ext = {11: NamData("DATA", rec_path, handles[-1], {})}
    try:
        return Util2d.load(
            handles[-1], _int_model(ws), (1, 3), np.int32, "ia", ext_unit_dict=ext
        )
    finally:
        for fh in handles:
            fh.close()


def _check_int_rewrite(ws, u2d):
    """The rewritten INTERNAL record keeps the zero multiplier and the
    values, and reads back to the same array."""
    entry = u2d.get_file_entry(how="internal")
    lines = entry.splitlines()
    cr = Util2d.parse_control_record(lines[0], dtype=np.int32)
    assert (cr["type"], cr["cnstnt"]) == ("internal", 0)
    assert [int(v) for v in " ".join(lines[1:]).split()] == [3, -1, 7]
    rec = StringIO(entry)
    rec.name = "rewritten.txt"
    u2d = Util2d.load(rec, _int_model(ws), (1, 3), np.int32, "ia")
    assert u2d.cnstnt == 0
    np.testing.assert_array_equal(u2d.array, INT_VALUES)


@pytest.mark.parametrize("form", ["internal", "openclose", "external", "fixed"])
def test_util2d_int_zero_multiplier_not_applied(function_tmpdir, form):
    u2d = _load_int_record(function_tmpdir, form, 0)
    assert u2d.cnstnt == 0
    np.testing.assert_array_equal(u2d.array, INT_VALUES)
    assert u2d.array.dtype == np.int32
    _check_int_rewrite(function_tmpdir, u2d)


def test_util2d_int_zero_multiplier_binary(function_tmpdir):
    u2d = _load_int_record(function_tmpdir, "binary", 0)
    assert u2d.cnstnt == 0
    np.testing.assert_array_equal(u2d.array, INT_VALUES)
    _check_int_rewrite(function_tmpdir, u2d)


@pytest.mark.parametrize("cnstnt", [1, 2, -1])
@pytest.mark.parametrize("form", ["internal", "fixed"])
def test_util2d_int_multiplier(function_tmpdir, form, cnstnt):
    u2d = _load_int_record(function_tmpdir, form, cnstnt)
    np.testing.assert_array_equal(u2d.array, np.array(INT_VALUES) * cnstnt)


def test_util2d_int_zero_multiplier_in_memory(function_tmpdir):
    from flopy.utils.util_array import Transient2d

    m = _int_model(function_tmpdir)
    v = np.array(INT_VALUES, dtype=np.int32)

    u2d = Util2d(m, (1, 3), np.int32, v, "ia", cnstnt=0)
    np.testing.assert_array_equal(u2d.array, v)
    assert u2d.sum() == v.sum()
    np.testing.assert_array_equal(u2d.unique(), np.unique(v))
    assert u2d[2] == 7
    assert not u2d == Util2d(m, (1, 3), np.int32, [[1, 1, 1]], "ia", cnstnt=0)

    u2d = Util2d(m, (1, 3), np.int32, v, "ia", cnstnt=1)
    u2d.cnstnt = 0
    np.testing.assert_array_equal(u2d.array, v)

    u2d = Util2d(m, (1, 3), np.int32, 5, "ia", cnstnt=0)
    np.testing.assert_array_equal(u2d.array, [[5, 5, 5]])

    u2d = Util2d(m, (1, 3), np.int32, v, "ia", cnstnt=0)
    u2d[0, 1] = 4
    np.testing.assert_array_equal(u2d.array, [[3, 4, 7]])

    u3d = Util3d(m, (2, 1, 3), np.int32, [v, 2 * v], "ia", cnstnt=0)
    np.testing.assert_array_equal(u3d.array, [v, 2 * v])

    t2d = Transient2d(m, (1, 3), np.int32, {0: v}, "ia", cnstnt=0)
    np.testing.assert_array_equal(t2d[0].array, v)


@pytest.mark.parametrize("cnstnt", [0.0, 1.0, 2.0])
def test_util2d_real_multiplier_unchanged(function_tmpdir, cnstnt):
    v = np.array([[3.5, -1.0, 7.25]], dtype=np.float32)
    expected = v * (cnstnt if cnstnt != 0.0 else 1.0)
    u2d = Util2d(_int_model(function_tmpdir), (1, 3), np.float32, v, "a", cnstnt=cnstnt)
    np.testing.assert_array_equal(u2d.array, expected)
    rec = StringIO(f"INTERNAL {cnstnt} (FREE) -1\n3.5 -1.0 7.25\n")
    rec.name = "rec.txt"
    u2d = Util2d.load(rec, _int_model(function_tmpdir), (1, 3), np.float32, "a")
    np.testing.assert_array_equal(u2d.array, expected)


@pytest.mark.parametrize("cnstnt", [0, 1])
def test_util2d_bool_multiplier(function_tmpdir, cnstnt):
    # bool arrays take the integer branch: their multiplier is a bool
    v = [True, False, True]
    u2d = Util2d(_int_model(function_tmpdir), (3,), bool, v, "b", cnstnt=cnstnt)
    np.testing.assert_array_equal(u2d.array, v)


def _int_factor_dis_model(ws):
    from flopy.modflow import Modflow, ModflowDis

    m = Modflow(model_ws=str(ws))
    ModflowDis(m, nlay=2, nrow=1, ncol=3, nper=1, top=10.0, botm=[5.0, 0.0])
    return m


INT_FACTOR_FILES = {
    "bas": (
        "# hand-written BAS6 file\n"
        "FREE\n"
        "INTERNAL 0 (FREE) -1  IBOUND layer 1\n"
        "1 -1 2\n"
        "INTERNAL 0 (FREE) -1  IBOUND layer 2\n"
        "1 1 0\n"
        "-999.0  HNOFLO\n"
        "CONSTANT 10.0  STRT layer 1\n"
        "CONSTANT 10.0  STRT layer 2\n"
    ),
    "rch": (
        "# hand-written RCH file\n"
        "2 0  NRCHOP IRCHCB\n"
        "1 1  INRECH INIRCH\n"
        "CONSTANT 0.001  RECH\n"
        "INTERNAL 0 (FREE) -1  IRCH\n"
        "2 1 2\n"
    ),
    "evt": (
        "# hand-written EVT file\n"
        "2 0  NEVTOP IEVTCB\n"
        "1 1 1 1  INSURF INEVTR INEXDP INIEVT\n"
        "CONSTANT 10.0  SURF\n"
        "CONSTANT 0.001  EVTR\n"
        "CONSTANT 1.0  EXDP\n"
        "INTERNAL 0 (FREE) -1  IEVT\n"
        "2 1 2\n"
    ),
}


@pytest.mark.parametrize("ftype", ["bas", "rch", "evt"])
def test_modflow_int_zero_multiplier_load(function_tmpdir, ftype):
    from flopy.modflow import ModflowBas, ModflowEvt, ModflowRch

    cls = {"bas": ModflowBas, "rch": ModflowRch, "evt": ModflowEvt}[ftype]
    # IRCH and IEVT are kept zero-based
    expected = {
        "bas": [[[1, -1, 2]], [[1, 1, 0]]],
        "rch": [[1, 0, 1]],
        "evt": [[1, 0, 1]],
    }[ftype]
    hand = function_tmpdir / f"hand.{ftype}"
    hand.write_text(INT_FACTOR_FILES[ftype])
    pak = cls.load(str(hand), _int_factor_dis_model(function_tmpdir))
    attr = {"bas": "ibound", "rch": "irch", "evt": "ievt"}[ftype]
    loaded = getattr(pak, attr)
    loaded = loaded.array if ftype == "bas" else loaded[0].array
    np.testing.assert_array_equal(loaded, expected)

    out = function_tmpdir / "out"
    m = _int_factor_dis_model(out)
    pak = cls.load(str(hand), m)
    pak.write_file()
    reread = cls.load(str(out / pak.file_name[0]), _int_factor_dis_model(out))
    loaded = getattr(reread, attr)
    loaded = loaded.array if ftype == "bas" else loaded[0].array
    np.testing.assert_array_equal(loaded, expected)
