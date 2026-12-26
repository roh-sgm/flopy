"""Fixed-format input (BAS6 without FREE) of BCT, CHD, DRN, GHB, RIV, TIB, TVM
and PCB on an unstructured (DISU) MfUsg model.

Contract (USG-T 2.8.1 source, file:line):

- BCT item 1a: ``READ(LINE,2)`` glo2btnu1.f:146-149 with
  ``2 FORMAT(7I10,2F10.3,2I10,F10.3,7I10)`` :174, so CINACT is columns 71-80,
  CICLOSE 81-90 and DIFFNC 111-120; an F10.3 field without a decimal point is
  scaled by 1e-3. The option words are read from the whole line while
  LLOC < 200 (:64-141): after the 19 fields (columns 1-190) one word is read.
  IMCOMP is added to the number of components only in free format (:172,
  :176). Item 1b: ``READ(IN,2)`` :364-365 (four I10 fields).
- CHD, DRN, GHB, RIV header: ``'(I10)'`` gwf2chd7u1.f:35-36, ``'(2I10)'``
  gwf2drn7u1.f:43-44, gwf2ghb7u1.f:44-45, gwf2riv7u1.f:42-43; rows by
  ULSTRDU, ``READ(LINE,'(I10,9F10.0)')`` and ``LLOC=10*NREAD1+1``
  utl7u1.f:567-569, AUX values by URWORD from LLOC (:586-591), that is from
  column 51 (CHD, DRN, GHB) or 61 (RIV), 20 columns after the fixed fields.
- TIB: header ``'(6I10)'`` with BCT, ``'(3I10)'`` without (glo2basu1.f:3748-3753);
  rows ``'(I10)'`` and the HEAD word from column 11 (:3900-3906).
- TVM: item 1 ``'(I10,6F10.0)'`` with BCT (tvmu2.f:109-112), rows
  ``'(I10,F10.0)'`` (:346-347).
- PCB: header ``'(2I10)'`` gwt2bndsu1.f:1232-1234; rows by ULSTRDU
  (node, ISPEC, CONC).

Expected files are written by hand from these formats, never by FloPy, and
fixed fields are read back with the small readers ``_i`` and ``_f`` below.
Engine tests (requires_usgt) compare a FloPy file with a hand-written file on
the same model and check that a change of the datum changes the result.
"""

import math
import re
import struct
import warnings
from pathlib import Path

import numpy as np
import pytest

from autotest.usgt_exe import USGT_EXE, requires_usgt
from flopy.mfusg import (
    MfUsg,
    MfUsgBas,
    MfUsgBct,
    MfUsgChd,
    MfUsgDisU,
    MfUsgDrn,
    MfUsgGhb,
    MfUsgLpf,
    MfUsgOc,
    MfUsgPcb,
    MfUsgRiv,
    MfUsgSms,
    MfUsgTib,
    MfUsgTvm,
)
from flopy.utils.mfreadnam import NamData

# ------------------------------------------------------------ fixed readers

_REAL = re.compile(r"([+-]?)(\d*)(\.?)(\d*)(?:[ED]([+-]?\d+)|([+-]\d+))?")


def _i(text):
    """Fortran I field: blanks ignored, all blank = 0."""
    s = text.replace(" ", "")
    return int(s) if s else 0


def _f(text, d):
    """Fortran Fw.d field: blanks ignored, all blank = 0, without a decimal
    point the last d digits are decimals, exponent with E or D, or a signed
    exponent without a letter."""
    s = text.replace(" ", "").upper()
    if not s:
        return 0.0
    m = _REAL.fullmatch(s)
    assert m and (m.group(2) or m.group(4)), f"not a Fortran real: {text!r}"
    sign, ip, dot, fp, e1, e2 = m.groups()
    if not dot:
        digits = ip.rjust(d + 1, "0")
        ip, fp = digits[: len(digits) - d], digits[len(digits) - d :]
    return float(f"{sign}{ip or '0'}.{fp or '0'}e{int(e1 or e2 or 0)}")


def _w(text, d):
    """Real field written by FloPy: decimal point in the mantissa and no
    exponent without a letter (the writer does not emit that form)."""
    assert "." in text, text
    assert not re.search(r"\d[+-]\d", text), text
    return _f(text, d)


def _cols(fields):
    """Fields right-justified in 10 columns each."""
    return "".join(f"{v:>10}" for v in fields)


def _field(line, k):
    """Columns 10k+1 to 10k+10 of a line (blank past its end)."""
    return line.ljust(10 * (k + 1))[10 * k : 10 * (k + 1)]


def _no_user_warnings(record):
    return [w for w in record if issubclass(w.category, UserWarning)] == []


# ------------------------------------------------------------------ models


def _disu(ml, nper=1, steady=False, perlen=10.0, nstp=2):
    """5-node one-layer DISU line."""
    MfUsgDisU(
        ml,
        nodes=5,
        nlay=1,
        njag=13,
        iac=np.array([2, 3, 3, 3, 2]),
        ja=np.array([0, 1, 1, 0, 2, 2, 1, 3, 3, 2, 4, 4, 3]),
        ivsd=0,
        cl12=5.0,
        fahl=100.0,
        top=10.0,
        bot=0.0,
        area=100.0,
        nper=nper,
        perlen=perlen,
        nstp=nstp,
        steady=steady,
    )


BCT_KW = {
    "itrnsp": 1,
    "mcomp": 1,
    "idisp": 1,
    "dl": 0.0,
    "dt": 0.0,
    "prsity": 0.2,
    "conc": 10.0,
}


def _model(ws, free=False, bct=None, exe=False, ibound=1, strt=9.5):
    """Transient 5-node DISU model (BAS, LPF, SMS, OC) and, when ``bct`` is a
    dict, a BCT package with BCT_KW updated by it."""
    kw = {"exe_name": USGT_EXE} if exe else {}
    ml = MfUsg(modelname="m", model_ws=str(ws), structured=False, **kw)
    _disu(ml)
    MfUsgBas(ml, ibound=ibound, strt=strt, ifrefm=free)
    MfUsgLpf(ml, laytyp=0, hk=1.0, ss=1.0e-3)
    MfUsgSms(ml, linmeth=1)
    if bct is not None:
        MfUsgBct(ml, **{**BCT_KW, **bct})
        oc = ["save head", "save concentration"]
    else:
        oc = ["save head"]
    MfUsgOc(ml, stress_period_data={(0, 1): oc})
    return ml


def _grid_only(ws, free=False, nper=1, bct=None):
    """DISU and BAS only (for loads), with an optional BCT package."""
    ml = MfUsg(modelname="m", model_ws=str(ws), structured=False)
    _disu(ml, nper=nper)
    MfUsgBas(ml, ibound=1, strt=9.5, ifrefm=free)
    if bct is not None:
        MfUsgBct(ml, **{**BCT_KW, **bct})
    return ml


def _run(ml):
    success, buff = ml.run_model(silent=True, report=True)
    assert success and any("normal termination" in str(b).lower() for b in buff)
    return Path(ml.model_ws)


def _run_hand(ml, ftype, text):
    """Write the model without ``ftype``, put the hand file in its place, run."""
    pkg = ml.get_package(ftype)
    ml.write_input(
        SelPackList=[p.name[0] for p in ml.packagelist if p.name[0] != ftype]
    )
    Path(pkg.fn_path).write_text(text)
    return _run(ml)


def _bytes(ws, ext):
    data = (Path(ws) / f"m.{ext}").read_bytes()
    assert data
    return data


def _con_records(data):
    """Values of the unstructured single-precision concentration records."""
    out, off = [], 0
    while off < len(data):
        n1, n2 = struct.unpack_from("<ii", data, off + 32)
        n = n2 - n1 + 1
        out.append(np.array(struct.unpack_from(f"<{n}f", data, off + 44)))
        off += 44 + 4 * n
    return out


# =================================================================== BCT

# item 1a fields in FORMAT 2 order (glo2btnu1.f:174) and their columns
BCT_NAMES = (
    "itrnsp ipakcb mcomp icbndflg itvd iadsorb ict cinact ciclose idisp ixdisp "
    "diffnc izod ifod ifmbc iheat imcomp idispcln nseqitr"
).split()
REAL_COLS = {"cinact": 7, "ciclose": 8, "diffnc": 11}
BCT_FIELDS = ["1", "0", "1", "1", "1", "0", "0", "-999.", "1.E-6", "1", "0", "0."]
BCT_FIELDS += ["0"] * 7
# PRSITY, ANGLEX, DL, DT and CONC (IDISP=1, IXDISP=0, DISU)
BCT_ARRAYS = "CONSTANT 0.2\nCONSTANT 0.0\nCONSTANT 0.0\nCONSTANT 0.0\nCONSTANT 10.0\n"


def _bct_fields(**over):
    fields = list(BCT_FIELDS)
    for name, text in over.items():
        fields[BCT_NAMES.index(name)] = text
    return fields


def _hand_bct(ws, line1a, rest=BCT_ARRAYS, name="hand.bct"):
    p = Path(ws) / name
    p.write_text("# hand-written BCT\n" + line1a + "\n" + rest)
    return str(p)


def _item1a(path):
    lines = Path(path).read_text().splitlines()
    return next(ln for ln in lines if not ln.startswith("#"))


def _check_reals(line, expected):
    """CINACT, CICLOSE and DIFFNC of a fixed item 1a line, read as F10.3."""
    for name, value in expected.items():
        text = _field(line, REAL_COLS[name])
        got = _w(text, 3)
        if name == "ciclose":  # DOUBLE PRECISION in USG-T (gmodules.f:283)
            assert got == value, (name, text)
        else:  # REAL (gmodules.f:282, 284)
            assert np.float32(got) == np.float32(value), (name, text)


def test_bct_fixed_item1_reals_exact(function_tmpdir):
    vals = {"cinact": -1.234567, "ciclose": 1.5e-7, "diffnc": 2.5e-5}
    ml = _grid_only(function_tmpdir, bct=vals)
    bct = ml.get_package("BCT")
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        bct.write_file()
    assert _no_user_warnings(record)
    line = _item1a(bct.fn_path)
    # the integers keep their I10 fields
    assert [_i(_field(line, k)) for k in (0, 1, 2, 9, 12, 18)] == [1, 0, 1, 1, 0, 0]
    _check_reals(line, vals)


def test_bct_fixed_item1_reals_lossy_warns(function_tmpdir):
    # 1.2345678e-4 needs 8 digits for its float32: no 10-column text holds them
    ml = _grid_only(function_tmpdir, bct={"diffnc": 1.2345678e-4})
    bct = ml.get_package("BCT")
    with pytest.warns(UserWarning, match="(?i)diffnc"):
        bct.write_file()
    text = _field(_item1a(bct.fn_path), REAL_COLS["diffnc"])
    assert abs(_w(text, 3) / 1.2345678e-4 - 1.0) < 1e-5


@pytest.mark.parametrize(
    "name,value",
    [("cinact", math.nan), ("ciclose", math.inf)],
    ids=["cinact-nan", "ciclose-inf"],
)
def test_bct_fixed_item1_nonfinite_rejected(function_tmpdir, name, value):
    ml = _grid_only(function_tmpdir, bct={name: value})
    bct = ml.get_package("BCT")
    with pytest.raises(ValueError):
        bct.write_file()
    assert not Path(bct.fn_path).exists()


HAND_1A = {
    # F10.3 without a decimal point: -999 -> -0.999, 25 -> 0.025
    "nodot": (
        _bct_fields(cinact="-999", diffnc="25"),
        {"cinact": -0.999, "diffnc": 0.025, "ciclose": 1.0e-6},
    ),
    # fields filling their 10 columns, no blank between them
    "abut": (
        _bct_fields(cinact="-1.2345678", ciclose="1.2345E-07", diffnc="1.2345E-04"),
        {"cinact": -1.2345678, "ciclose": 1.2345e-7, "diffnc": 1.2345e-4},
    ),
    # blank fields are 0 and the line may end before column 190
    "blank": (
        _bct_fields(ipakcb="", iadsorb="", ict="", ixdisp="", diffnc="")[:12],
        {"ipakcb": 0, "iadsorb": 0, "ict": 0, "ixdisp": 0, "diffnc": 0.0, "idisp": 1},
    ),
    # exponent with a sign and no letter
    "expnoe": (
        _bct_fields(ciclose="1.5-7", diffnc="2.5-5"),
        {"ciclose": 1.5e-7, "diffnc": 2.5e-5},
    ),
}


def _check_loaded(bct, expected):
    for name, value in expected.items():
        got = getattr(bct, name)
        if isinstance(value, int):
            assert got == value, (name, got)
        elif name == "ciclose":
            assert np.float64(got) == np.float64(value), (name, got)
        else:
            assert np.float32(got) == np.float32(value), (name, got)


@pytest.mark.parametrize("case", list(HAND_1A))
def test_bct_fixed_item1_hand_loads(function_tmpdir, case):
    fields, expected = HAND_1A[case]
    path = _hand_bct(function_tmpdir, _cols(fields).rstrip())
    bct = MfUsgBct.load(path, _grid_only(function_tmpdir / "load"))
    _check_loaded(bct, expected)
    assert (bct.itrnsp, bct.mcomp, bct.icbndflg, bct.itvd) == (1, 1, 1, 1)
    assert (bct.izod, bct.ifod, bct.ifmbc, bct.iheat, bct.imcomp) == (0, 0, 0, 0, 0)
    assert float(bct.conc[0][0].array.mean()) == 10.0  # arrays read in order


def test_bct_fixed_item1_free_line_rejected(function_tmpdir):
    # columns 11-20 of this line hold " 0 0 -999.", not an I10 field
    line = " 1 0 1 1 1 0 0 -999.0 1.0e-6 1 0 0.0 0 0 0 0 0 0 0"
    path = _hand_bct(function_tmpdir, line)
    ml = _grid_only(function_tmpdir / "load")
    with pytest.raises(ValueError):
        MfUsgBct.load(path, ml)
    assert ml.get_package("BCT") is None


def test_bct_fixed_round_trip_hand(function_tmpdir):
    vals = {"cinact": -1.234567, "ciclose": 1.5e-7, "diffnc": 2.5e-5}
    fields = _bct_fields(cinact="-1.234567", ciclose="1.5E-7", diffnc="2.5E-5")
    path = _hand_bct(function_tmpdir, _cols(fields))
    first = MfUsgBct.load(path, _grid_only(function_tmpdir / "a"))
    _check_loaded(first, vals)
    first.write_file()
    line = _item1a(first.fn_path)
    _check_reals(line, vals)
    assert [_i(_field(line, k)) for k in range(7)] == [1, 0, 1, 1, 1, 0, 0]
    second = MfUsgBct.load(first.fn_path, _grid_only(function_tmpdir / "b"))
    for name in BCT_NAMES:
        assert getattr(second, name) == getattr(first, name), name


def test_bct_fixed_item1b_hand_loads(function_tmpdir):
    # four I10 fields (glo2btnu1.f:364-365): blank = 0, then two abutting
    # fields with leading zeros and a blank one
    line1b = " " * 10 + "0000000071" + "0000000072" + " " * 10
    path = _hand_bct(
        function_tmpdir, _cols(_bct_fields(ifmbc="1")), line1b + "\n" + BCT_ARRAYS
    )
    ml = _grid_only(function_tmpdir / "load")
    pk = ml.mfnam_packages
    eud = {
        150: NamData("BCT", path, None, pk),
        71: NamData("DATA", str(function_tmpdir / "m.mbt"), None, pk),
        72: NamData("DATA", str(function_tmpdir / "m.mbc"), None, pk),
    }
    bct = MfUsgBct.load(path, ml, ext_unit_dict=eud)
    assert bct.ifmbc == 1
    assert list(bct.unit_number[2:6]) == [0, 71, 72, 0]
    assert float(bct.conc[0][0].array.mean()) == 10.0


def test_bct_imcomp_fixed_guard_via_mfusg_load(function_tmpdir):
    # FloPy writes the fixed-format model (IMCOMP=0); its item 1a is then
    # replaced by hand with IMCOMP=1 and the IMCONC record is added
    ml = _model(function_tmpdir, bct={})
    ml.write_input()
    bct_path = Path(ml.get_package("BCT").fn_path)
    nam = (function_tmpdir / "m.nam").read_text()
    assert "BAS6" in nam and "FREE" not in (function_tmpdir / "m.bas").read_text()
    line = _cols(_bct_fields(imcomp="1"))
    bct_path.write_text(
        "# hand-written BCT\n" + line + "\n" + BCT_ARRAYS + "CONSTANT 3.0\n"
    )
    with pytest.raises(NotImplementedError, match="fixed format"):
        MfUsg.load("m.nam", model_ws=str(function_tmpdir), check=False, forgive=False)


def test_bct_fixed_two_option_words_rejected_on_write(function_tmpdir):
    ml = _grid_only(function_tmpdir, bct={"timeweight": 0.5, "only_satadsorb": True})
    bct = ml.get_package("BCT")
    with pytest.raises(ValueError, match="column"):
        bct.write_file()
    assert not Path(bct.fn_path).exists()


def test_bct_fixed_second_option_word_not_loaded(function_tmpdir):
    # USG-T reads TIMEWEIGHT 0.5 and stops before ONLY_SATADSORB
    # (the option loop of glo2btnu1.f:64-141 runs while LLOC < 200)
    line = _cols(BCT_FIELDS) + " TIMEWEIGHT 0.5 ONLY_SATADSORB"
    path = _hand_bct(function_tmpdir, line)
    with pytest.warns(UserWarning, match="(?i)only_satadsorb"):
        bct = MfUsgBct.load(path, _grid_only(function_tmpdir / "load"))
    assert bct.timeweight == 0.5
    assert not bct.only_satadsorb


def test_bct_free_bytes_unchanged(function_tmpdir):
    # free item 1a as the base writes it (mfusgbct.py:1177-1187)
    vals = {"cinact": -1.234567, "ciclose": 1.5e-7, "diffnc": 2.5e-5}
    ml = _grid_only(function_tmpdir, free=True, bct={**vals, "timeweight": 0.5})
    bct = ml.get_package("BCT")
    bct.write_file()
    expected = (
        "   1   0   1   1   1   0   0  -1.234567e+00   1.500000e-07   1   0"
        "   2.500000e-05   0   0   0   0   0   0   0  TIMEWEIGHT 0.5 "
    )
    assert Path(bct.fn_path).read_text().splitlines()[1] == expected


# ============================================================ DISU lists

# class, fixed real fields, values, scaled-by-parameter field
LISTS = {
    "chd": (MfUsgChd, ("shead", "ehead"), (9.5, 9.25)),
    "drn": (MfUsgDrn, ("elev", "cond"), (8.25, 0.125)),
    "ghb": (MfUsgGhb, ("bhead", "cond"), (8.25, 0.125)),
    "riv": (MfUsgRiv, ("stage", "cond", "rbot"), (9.5, 0.125, 7.5)),
}
PKGS = list(LISTS)
AUX = 12.345678


def _list_pkg(ml, p, values=None, aux=True):
    cls, names, default = LISTS[p]
    rec = cls.get_empty(1, aux_names=["c01"] if aux else None, structured=False)
    rec["node"] = 4
    for name, v in zip(names, default if values is None else values):
        rec[name] = v
    if aux:
        rec["c01"] = AUX
    kw = {} if p == "chd" else {"ipakcb": 0}
    if aux:
        kw["options"] = ["AUX C01"]
    return cls(ml, stress_period_data={0: rec}, dtype=rec.dtype, **kw)


def _n_fixed(p):
    """Fixed fields of a row, the node included."""
    return 1 + len(LISTS[p][1])


@pytest.mark.parametrize("aux", [True, False], ids=["aux", "noaux"])
@pytest.mark.parametrize("p", PKGS)
def test_disu_fixed_write(function_tmpdir, p, aux):
    ml = _grid_only(function_tmpdir, nper=2)
    pkg = _list_pkg(ml, p, aux=aux)
    pkg.write_file()
    lines = Path(pkg.fn_path).read_text().splitlines()[1:]
    n, cb = _n_fixed(p), p != "chd"
    # header: MXACT I10 (+ IxxxCB I10), then the options
    assert _field(lines[0], 0) == f"{1:10d}"
    if cb:
        assert _field(lines[0], 1) == f"{0:10d}"
    opts = lines[0][20 if cb else 10 :].split()
    assert opts == (["AUX", "C01"] if aux else [])
    # ITMP I10 (+ NP I10)
    assert _field(lines[1], 0) == f"{1:10d}"
    if cb:
        assert _field(lines[1], 1) == f"{0:10d}"
    row = lines[2]
    assert _field(row, 0) == f"{5:10d}"
    for k, v in enumerate(LISTS[p][2], start=1):
        text = _field(row, k)
        assert np.float32(_w(text, 0)) == np.float32(v), (k, text)
    assert row.ljust(10 * (n + 2))[10 * n : 10 * (n + 2)].strip() == ""
    rest = row[10 * (n + 2) :].split()
    if aux:
        assert len(rest) == 1 and np.float32(float(rest[0])) == np.float32(AUX)
    else:
        assert rest == [] and len(row.rstrip()) <= 10 * n
    # second period: reuse
    assert _field(lines[3], 0) == f"{-1:10d}"
    if cb:
        assert _field(lines[3], 1) == f"{0:10d}"
    assert len(lines) == 4


ROW_TEXT = {
    "chd": ("9.5", "9.25"),
    "drn": ("8.25", "0.125"),
    "ghb": ("8.25", "0.125"),
    "riv": ("9.5", "0.125", "7.5"),
}


def _hand_row(p, where):
    """Row with node 5, the fixed fields, and AUX 12.5 either from the column
    USG-T reads (``read``) or in the first 10 columns it skips (``unread``)."""
    base = f"{5:10d}" + _cols(ROW_TEXT[p])
    if where == "read":
        return base + " " * 20 + "12.5"
    return base + f"{'12.5':>10}"


def _hand_header(p, ipakcb="0"):
    return f"{1:10d}" + ("" if p == "chd" else f"{ipakcb:>10}") + " AUX C01"


def _check_row(rec, p, aux):
    names = rec.dtype.names
    assert names[-1].lower() == "c01"
    assert int(rec["node"]) == 4
    for name, v in zip(LISTS[p][1], LISTS[p][2]):
        assert np.float32(rec[name]) == np.float32(v), name
    assert np.float32(rec[names[-1]]) == np.float32(aux)


@pytest.mark.parametrize("p", PKGS)
def test_disu_fixed_load_aux_column(function_tmpdir, p):
    path = function_tmpdir / f"hand.{p}"
    path.write_text(
        f"# hand {p}\n"
        + _hand_header(p)
        + "\n"
        + f"{1:10d}\n"
        + _hand_row(p, "read")
        + "\n"
    )
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        pkg = LISTS[p][0].load(str(path), _grid_only(function_tmpdir / "m"), nper=1)
    assert _no_user_warnings(record)
    _check_row(pkg.stress_period_data[0][0], p, 12.5)


@pytest.mark.parametrize("p", PKGS)
def test_disu_fixed_load_aux_unread_columns_warn(function_tmpdir, p):
    path = function_tmpdir / f"hand.{p}"
    path.write_text(
        f"# hand {p}\n"
        + _hand_header(p)
        + "\n"
        + f"{1:10d}\n"
        + _hand_row(p, "unread")
        + "\n"
    )
    with pytest.warns(UserWarning):
        pkg = LISTS[p][0].load(str(path), _grid_only(function_tmpdir / "m"), nper=1)
    _check_row(pkg.stress_period_data[0][0], p, 0.0)


@pytest.mark.parametrize("p", ["drn", "ghb", "riv"])
def test_disu_fixed_load_header_blank_ipakcb(function_tmpdir, p):
    # IxxxCB blank (= 0) and the options from column 21
    path = function_tmpdir / f"hand.{p}"
    path.write_text(
        f"# hand {p}\n"
        + _hand_header(p, ipakcb="")
        + "\n"
        + f"{1:10d}\n"
        + _hand_row(p, "read")
        + "\n"
    )
    pkg = LISTS[p][0].load(str(path), _grid_only(function_tmpdir / "m"), nper=1)
    assert pkg.ipakcb == 0
    _check_row(pkg.stress_period_data[0][0], p, 12.5)


@pytest.mark.parametrize("where", ["read", "unread"])
@pytest.mark.parametrize("p", ["chd", "riv"])
def test_disu_fixed_parameters_aux(function_tmpdir, p, where):
    # parameter rows go through ULSTRDU too (parutl7.f has no IFREFM branch)
    text = (
        f"# hand {p}\nPARAMETER 1 1\n"
        + _hand_header(p)
        + "\n"
        + f"P1 {p.upper()} 1.0 1\n"
        + _hand_row(p, where)
        + "\n"
        + f"{0:10d}{1:10d}\nP1\n"
    )
    path = function_tmpdir / f"hand.{p}"
    path.write_text(text)
    model = _grid_only(function_tmpdir / "m")
    if where == "read":
        pkg = LISTS[p][0].load(str(path), model, nper=1)
        aux = 12.5
    else:
        with pytest.warns(UserWarning):
            pkg = LISTS[p][0].load(str(path), model, nper=1)
        aux = 0.0
    spd = pkg.stress_period_data[0]
    assert len(spd) == 1
    _check_row(spd[0], p, aux)


def test_disu_fixed_lossy_warns(function_tmpdir):
    # 1.2345678e-4 needs 8 digits for its float32: no 10-column text holds them
    ml = _grid_only(function_tmpdir)
    pkg = _list_pkg(ml, "drn", values=(8.25, 1.2345678e-4))
    with pytest.warns(UserWarning, match="(?i)cond"):
        pkg.write_file()
    row = Path(pkg.fn_path).read_text().splitlines()[3]
    text = _field(row, 2)
    assert abs(_w(text, 0) / 1.2345678e-4 - 1.0) < 1e-5


@pytest.mark.parametrize(
    "p,values",
    [("chd", (math.nan, 9.25)), ("riv", (9.5, math.inf, 7.5))],
    ids=["chd-nan", "riv-inf"],
)
def test_disu_fixed_nonfinite_rejected(function_tmpdir, p, values):
    ml = _grid_only(function_tmpdir)
    pkg = _list_pkg(ml, p, values=values)
    with pytest.raises(ValueError):
        pkg.write_file()
    assert not Path(pkg.fn_path).exists()


# free rows as the base writers write them (mfusgchd.py:132-163,
# mfusgdrn.py:140-170, mfusgghb.py:140-170, mfusgriv.py:229-250)
FREE_LISTS = {
    "chd": [
        "         1 AUX C01",
        " 1    Stress Period 1",
        " 5   9.500000  9.250000 1.234568e+01",
        " -1    Stress Period 2",
    ],
    "drn": [
        "         1 0 AUX C01",
        " 1 0    Stress Period 1",
        " 5  8.250000  1.250000e-01 1.234568e+01",
        " -1 0    Stress Period 2",
    ],
    "ghb": [
        "         1 0 AUX C01",
        " 1 0    Stress Period 1",
        " 5  8.250000  1.250000e-01 1.234568e+01",
        " -1 0    Stress Period 2",
    ],
    "riv": [
        " 1 0 AUX C01",
        " 1 0    Stress Period 1",
        " 5  9.500000  1.250000e-01  7.500000 1.234568e+01",
        " -1 0    Stress Period 2",
    ],
}


@pytest.mark.parametrize("p", PKGS)
def test_disu_free_bytes_unchanged(function_tmpdir, p):
    ml = _grid_only(function_tmpdir, free=True, nper=2)
    pkg = _list_pkg(ml, p)
    pkg.write_file()
    assert Path(pkg.fn_path).read_text().splitlines()[1:] == FREE_LISTS[p]


# =================================================================== TIB

TIB_SPD = {0: {"ibm1": [(4, 4.0)]}}


def test_tib_fixed_write(function_tmpdir):
    ml = _grid_only(function_tmpdir, bct={})
    tib = MfUsgTib(ml, stress_period_data=TIB_SPD)
    tib.write_file()
    lines = Path(tib.fn_path).read_text().splitlines()[1:]
    assert lines[0].rstrip() == _cols(["0", "0", "1", "0", "0", "0"])
    assert _field(lines[1], 0) == f"{5:10d}"
    word, value = lines[1][10:].split()
    assert word == "HEAD" and float(value) == 4.0
    assert len(lines) == 2


def test_tib_fixed_hand_loads_parse(function_tmpdir):
    # 6I10 header; node I10 with the HEAD word right after it (column 11)
    path = function_tmpdir / "hand.tib"
    path.write_text(
        "# hand TIB\n" + _cols(["0", "0", "1", "0", "0", "0"]) + "\n"
        "         5HEAD 4.0\n"
    )
    ml = _grid_only(function_tmpdir / "m", bct={})
    tib = MfUsgTib.load(str(path), ml, parse=True)
    assert tib.stress_period_data == TIB_SPD


def test_tib_free_bytes_unchanged(function_tmpdir):
    # mfusgtib.py:300-330
    ml = _grid_only(function_tmpdir, free=True, bct={})
    tib = MfUsgTib(ml, stress_period_data=TIB_SPD)
    tib.write_file()
    lines = Path(tib.fn_path).read_text().splitlines()[1:]
    assert lines == [" 0 0 1 0 0 0", " 5 HEAD 4.0"]


# =================================================================== TVM

TVM_ROWS = [(4, 0.0025), (3, 123.456789)]


def _tvm(ml, rows=TVM_ROWS):
    dt = MfUsgTvm.dtype()
    return MfUsgTvm(
        ml, itvmprint=1, stress_period_data={1: {"hk": np.array(rows, dtype=dt)}}
    )


def test_tvm_fixed_write(function_tmpdir):
    ml = _grid_only(function_tmpdir, bct={})
    tvm = _tvm(ml)
    tvm.write_file()
    lines = Path(tvm.fn_path).read_text().splitlines()
    rows = lines[-2:]
    for row, (node, value) in zip(rows, TVM_ROWS):
        assert _field(row, 0) == f"{node + 1:10d}"
        text = _field(row, 1)
        assert np.float32(_w(text, 0)) == np.float32(value), text
        assert len(row.rstrip()) <= 20


TVM_ITEM1 = f"{1:10d}" + _cols(["0."] * 6)  # (I10,6F10.0) with BCT
TVM_HAND = {
    # HKs count blank (= 0), one VKA value: the other counts keep their columns
    "blankcount": (
        " " * 10 + _cols(["1", "0", "0", "0", "0"]),
        f"{5:10d}" + f"{'0.0025':>10}",
        "vka",
    ),
    # value right after the node, no blank
    "abut": (_cols(["1", "0", "0", "0", "0", "0"]), "         50.00250000", "hk"),
}


@pytest.mark.parametrize("case", list(TVM_HAND))
def test_tvm_fixed_hand_loads(function_tmpdir, case):
    counts, row, prop = TVM_HAND[case]
    path = function_tmpdir / "hand.tvm"
    path.write_text(
        "# hand TVM\n"
        + TVM_ITEM1
        + "\n"
        + _cols(["0"] * 6)
        + "\n"
        + counts
        + "\n"
        + row
        + "\n"
    )
    ml = _grid_only(function_tmpdir / "m", bct={})
    tvm = MfUsgTvm.load(str(path), ml)
    sp = tvm.stress_period_data[1]
    assert set(sp) == {prop}
    assert list(sp[prop]["node"]) == [4]
    assert np.float32(sp[prop]["value"][0]) == np.float32(0.0025)


def test_tvm_free_bytes_unchanged(function_tmpdir):
    # mfusgtvm.py:224-249
    ml = _grid_only(function_tmpdir, free=True, bct={})
    tvm = _tvm(ml, rows=[(4, 0.0025)])
    tvm.write_file()
    lines = Path(tvm.fn_path).read_text().splitlines()[1:]
    assert lines == [
        "         1         0         0         0         0         0         0",
        "         0         0         0         0         0         0"
        "    Stress period number 1 start",
        "         1         0         0         0         0         0"
        "    Stress period number 1 end",
        "         5         0.0025",
    ]


# =================================================================== PCB


def _pcb(ml, conc):
    rec = MfUsgPcb.get_empty(1, structured=False)
    rec["node"], rec["iSpec"], rec["conc"] = 4, 1, conc
    return MfUsgPcb(ml, stress_period_data={0: rec})


def test_pcb_fixed_write(function_tmpdir):
    ml = _grid_only(function_tmpdir, bct={})
    pcb = _pcb(ml, 1.23456e-05)
    pcb.write_file()
    lines = Path(pcb.fn_path).read_text().splitlines()[1:]
    assert lines[0].startswith(f"{1:10d}{0:10d}")
    assert _field(lines[1], 0) == f"{1:10d}"
    row = lines[2]
    assert _field(row, 0) == f"{5:10d}" and _f(_field(row, 1), 0) == 1.0
    text = _field(row, 2)
    assert np.float32(_w(text, 0)) == np.float32(1.23456e-05), text
    assert len(row.rstrip()) <= 30


def test_pcb_fixed_load_ispec_with_point(function_tmpdir):
    path = function_tmpdir / "hand.pcb"
    path.write_text(
        "# hand PCB\n"
        + f"{1:10d}{0:10d}\n"
        + f"{1:10d}\n"
        + f"{5:10d}"
        + _cols(["1.", "2.5"])
        + "\n"
    )
    ml = _grid_only(function_tmpdir / "m", bct={})
    pcb = MfUsgPcb.load(str(path), ml, nper=1)
    rec = pcb.stress_period_data[0][0]
    assert (int(rec["node"]), int(rec["iSpec"]), float(rec["conc"])) == (4, 1, 2.5)


def test_pcb_free_bytes_unchanged(function_tmpdir):
    # mfusgpcb.py:176-180 and MfList (util_list.py:327-372, 749)
    ml = _grid_only(function_tmpdir, free=True, bct={})
    pcb = _pcb(ml, 2.5)
    pcb.write_file()
    lines = Path(pcb.fn_path).read_text().splitlines()[1:]
    assert lines == [
        "         1         0",
        "         1         0 # stress period 1",
        "         5         1             2.5",
    ]


# ------------------------------------------- load order, files and limits


def _chd_before_bas(ws):
    """Fixed-format model whose CHD row has EHEAD blank and AUX 3.5 from
    column 51: USG-T reads EHEAD 0 and C01 3.5."""
    ml = _model(ws)
    _list_pkg(ml, "chd")
    ml.write_input()
    (ws / "m.chd").write_text(
        "# hand CHD\n"
        + _hand_header("chd")
        + "\n"
        + f"{1:10d}\n"
        + f"{5:10d}{'9.5':>10}"
        + " " * 30
        + "3.5\n"
    )
    return ws / "m.nam"


@pytest.mark.parametrize("how", ["chd_first", "load_only"])
def test_disu_fixed_load_before_bas6(function_tmpdir, how):
    nam = _chd_before_bas(function_tmpdir)
    kw = {}
    if how == "chd_first":
        # the name file lists CHD before BAS6
        lines = nam.read_text().splitlines(True)
        chd = [ln for ln in lines if ln.upper().startswith("CHD")]
        assert len(chd) == 1
        rest = [ln for ln in lines if ln not in chd]
        k = next(i for i, ln in enumerate(rest) if ln.upper().startswith("BAS6"))
        nam.write_text("".join(rest[:k] + chd + rest[k:]))
    else:
        kw["load_only"] = ["disu", "chd"]
    ml = MfUsg.load("m.nam", model_ws=str(function_tmpdir), check=False, **kw)
    rec = ml.get_package("CHD").stress_period_data[0][0]
    assert int(rec["node"]) == 4
    assert float(rec["ehead"]) == 0.0
    assert np.float32(rec[rec.dtype.names[-1]]) == np.float32(3.5)


def test_pcb_fixed_load_before_bas6(function_tmpdir):
    # no BAS6 package yet: the format comes from the BAS6 file of the
    # name file (fixed, no FREE)
    bas = function_tmpdir / "m.bas"
    bas.write_text("# BAS6\n         0\n")
    path = function_tmpdir / "hand.pcb"
    path.write_text(
        "# hand PCB\n"
        + f"{1:10d}{0:10d}\n"
        + f"{1:10d}\n"
        + f"{5:10d}"
        + _cols(["1.", "2.5"])
        + "\n"
    )
    ml = MfUsg(modelname="m", model_ws=str(function_tmpdir), structured=False)
    _disu(ml)
    assert ml.get_package("BAS6") is None
    with open(bas) as fh:
        ext = {1: NamData("BAS6", str(bas), fh, ml.mfnam_packages)}
        pcb = MfUsgPcb.load(str(path), ml, nper=1, ext_unit_dict=ext)
    rec = pcb.stress_period_data[0][0]
    assert (int(rec["node"]), int(rec["iSpec"]), float(rec["conc"])) == (4, 1, 2.5)


def test_bct_fixed_write_error_leaves_no_file(function_tmpdir):
    # IPAKCB does not fit its I10 field: nothing is written
    ml = _grid_only(function_tmpdir, bct={"ipakcb": 12345678901})
    bct = ml.get_package("BCT")
    with pytest.raises(ValueError):
        bct.write_file()
    assert not Path(bct.fn_path).exists()


def _track_open(monkeypatch):
    import builtins

    opened = []
    real_open = builtins.open

    def tracked(*args, **kwargs):
        fobj = real_open(*args, **kwargs)
        opened.append(fobj)
        return fobj

    monkeypatch.setattr(builtins, "open", tracked)
    return opened


def test_disu_fixed_open_close_closed_on_error(function_tmpdir, monkeypatch):
    (function_tmpdir / "rows.txt").write_text(f"{'abc':>10}{'9.5':>10}{'9.25':>10}\n")
    path = function_tmpdir / "hand.chd"
    path.write_text(f"# hand chd\n{1:10d}\n{1:10d}\nOPEN/CLOSE rows.txt\n")
    ml = _grid_only(function_tmpdir)
    opened = _track_open(monkeypatch)
    with pytest.raises(ValueError):
        MfUsgChd.load(str(path), ml, nper=1)
    rows = [fobj for fobj in opened if Path(fobj.name).name == "rows.txt"]
    assert rows and all(fobj.closed for fobj in rows)


def test_pcb_fixed_closed_on_error(function_tmpdir, monkeypatch):
    path = function_tmpdir / "hand.pcb"
    path.write_text(f"# hand pcb\n{1:10d}{0:10d}\n{'abc':>10}\n")
    ml = _grid_only(function_tmpdir, bct={})
    opened = _track_open(monkeypatch)
    with pytest.raises(ValueError):
        MfUsgPcb.load(str(path), ml, nper=1)
    pcb = [fobj for fobj in opened if Path(fobj.name).name == "hand.pcb"]
    assert pcb and all(fobj.closed for fobj in pcb)


@pytest.mark.parametrize("value", [1.0e39, -3.5e38], ids=["1e39", "-3.5e38"])
def test_bct_fixed_beyond_single_rejected(function_tmpdir, value):
    # DIFFNC is REAL in USG-T (gmodules.f:284): it does not run with these
    ml = _grid_only(function_tmpdir, bct={"diffnc": value})
    bct = ml.get_package("BCT")
    with pytest.raises(ValueError, match="diffnc="):
        bct.write_file()
    assert not Path(bct.fn_path).exists()


def test_bct_fixed_item1_underscore_rejected(function_tmpdir):
    # Python reads 0_0 as an integer; USG-T does not
    path = _hand_bct(function_tmpdir, _cols(_bct_fields(ict="0_0")))
    ml = _grid_only(function_tmpdir / "m")
    with pytest.raises(ValueError):
        MfUsgBct.load(str(path), ml)
    assert ml.get_package("BCT") is None


@pytest.mark.parametrize("p", PKGS)
def test_disu_fixed_load_aux_second_unread_columns_warn(function_tmpdir, p):
    # AUX in the second 10 columns that USG-T skips (41-50, 51-60 in RIV)
    path = function_tmpdir / f"hand.{p}"
    row = f"{5:10d}" + _cols(ROW_TEXT[p]) + " " * 10 + f"{'12.5':>10}"
    path.write_text(f"# hand {p}\n{_hand_header(p)}\n{1:10d}\n{row}\n")
    with pytest.warns(UserWarning):
        pkg = LISTS[p][0].load(str(path), _grid_only(function_tmpdir / "m"), nper=1)
    _check_row(pkg.stress_period_data[0][0], p, 0.0)


def test_bct_fixed_ciclose_double(function_tmpdir):
    # 1.00000001 is 1.0 in single precision; CICLOSE is DOUBLE PRECISION
    ml = _grid_only(function_tmpdir, bct={"ciclose": 1.00000001})
    bct = ml.get_package("BCT")
    bct.write_file()
    text = _field(_item1a(bct.fn_path), REAL_COLS["ciclose"])
    assert _w(text, 3) == 1.00000001, text


def test_tvm_fixed_bct_sixth_fields(function_tmpdir):
    # with BCT, item 1 and the counts have a sixth field: porosity
    path = function_tmpdir / "hand.tvm"
    path.write_text(
        "# hand TVM\n"
        + f"{1:10d}"
        + _cols(["0."] * 5 + ["2.5"])
        + "\n"
        + _cols(["0"] * 6)
        + "\n"
        + _cols(["0", "0", "0", "0", "0", "1"])
        + "\n"
        + f"{5:10d}{'0.25':>10}\n"
    )
    ml = _grid_only(function_tmpdir / "m", bct={})
    tvm = MfUsgTvm.load(str(path), ml)
    assert tvm.tvmlogbasepor == 2.5
    sp = tvm.stress_period_data[1]
    assert set(sp) == {"por"}
    assert list(sp["por"]["node"]) == [4]
    assert np.float32(sp["por"]["value"][0]) == np.float32(0.25)


# ================================================== engine (requires_usgt)

# --------------------------------------------------------------------- BCT

DIFFNC = 1.2345e-2
CONC0 = "INTERNAL 1.0 (FREE) -1\n10.0 0.0 0.0 0.0 0.0\n"


def _bct_eng_hand(diffnc_text):
    line = _cols(_bct_fields(diffnc=diffnc_text))
    arrays = "CONSTANT 0.2\nCONSTANT 0.0\nCONSTANT 0.0\nCONSTANT 0.0\n" + CONC0
    return "# hand-written BCT\n" + line + "\n" + arrays


def _bct_eng(ws, diffnc):
    bct = {"diffnc": diffnc, "conc": [np.array([10.0, 0.0, 0.0, 0.0, 0.0])]}
    return _model(ws, bct=bct, exe=True)


@requires_usgt
def test_usgt_exe_bct_fixed_hand_equals_flopy(function_tmpdir):
    hand = _run_hand(
        _bct_eng(function_tmpdir / "h", DIFFNC), "BCT", _bct_eng_hand("1.2345E-2")
    )
    con_h = _bytes(hand, "con")
    assert _con_records(con_h)[-1][1] > 0.0  # mass diffused to node 2
    ml = _bct_eng(function_tmpdir / "f", DIFFNC)
    ml.write_input()
    con_f = _bytes(_run(ml), "con")
    assert con_f == con_h


@requires_usgt
def test_usgt_exe_bct_fixed_sensitivity(function_tmpdir):
    # the 5th digit of DIFFNC changes the result (hand files: control)
    a = _bytes(
        _run_hand(
            _bct_eng(function_tmpdir / "ha", DIFFNC), "BCT", _bct_eng_hand("1.2345E-2")
        ),
        "con",
    )
    b = _bytes(
        _run_hand(
            _bct_eng(function_tmpdir / "hb", DIFFNC), "BCT", _bct_eng_hand("1.2349E-2")
        ),
        "con",
    )
    assert a != b
    out = []
    for name, value in (("fa", DIFFNC), ("fb", 1.2349e-2)):
        ml = _bct_eng(function_tmpdir / name, value)
        ml.write_input()
        out.append(_bytes(_run(ml), "con"))
    assert out[0] != out[1]


# ------------------------------------------------------------ DISU lists

ENG_VALUES = {
    "chd": (
        (9.1234567, 9.1234567),
        ("9.1234567", "9.1234567"),
        (9.5, 9.5),
        ("9.5", "9.5"),
    ),
    "drn": (
        (8.1234567, 1.234567e-3),
        ("8.1234567", ".001234567"),
        (7.5, 1.234567e-3),
        ("7.5", ".001234567"),
    ),
    "ghb": (
        (8.1234567, 1.234567e-3),
        ("8.1234567", ".001234567"),
        (7.5, 1.234567e-3),
        ("7.5", ".001234567"),
    ),
    "riv": (
        (9.1234567, 1.234567e-3, 7.5),
        ("9.1234567", ".001234567", "7.5"),
        (9.5, 1.234567e-3, 7.5),
        ("9.5", ".001234567", "7.5"),
    ),
}


def _list_eng(ws, p, values):
    """Steady 5-node model, fixed head at node 1, one row at node 5."""
    ml = MfUsg(modelname="m", model_ws=str(ws), structured=False, exe_name=USGT_EXE)
    _disu(ml, steady=True, perlen=1.0, nstp=1)
    ib = np.ones(5, dtype=int)
    ib[0] = -1
    MfUsgBas(ml, ibound=ib, strt=10.0, ifrefm=False)
    MfUsgLpf(ml, laytyp=0, hk=1.0, ipakcb=0)
    MfUsgSms(ml, linmeth=1)
    _list_pkg(ml, p, values=values)
    MfUsgOc(ml, stress_period_data={(0, 0): ["save head"]})
    return ml


def _list_eng_hand(p, texts):
    n = _n_fixed(p)
    itmp = f"{1:10d}" + ("" if p == "chd" else f"{0:10d}")
    row = f"{5:10d}" + _cols(texts)
    assert len(row) == 10 * n
    return (
        f"# hand {p}\n"
        + _hand_header(p)
        + "\n"
        + itmp
        + "\n"
        + row
        + " " * 20
        + f"{AUX}\n"
    )


def _aux_echo(ws):
    lines = (Path(ws) / "m.list").read_text().splitlines()
    rows = [
        lines[i + 2].split()
        for i, ln in enumerate(lines)
        if re.search(r"NO\.\s+NODE", ln)
    ]
    assert rows, "no list echo in the listing"
    return rows[0][-1]


@requires_usgt
@pytest.mark.parametrize("p", PKGS)
def test_usgt_exe_disu_fixed_hand_equals_flopy(function_tmpdir, p):
    values, texts = ENG_VALUES[p][:2]
    hand = _run_hand(
        _list_eng(function_tmpdir / "h", p, values), p.upper(), _list_eng_hand(p, texts)
    )
    assert float(_aux_echo(hand)) == pytest.approx(AUX, rel=1e-3)
    ml = _list_eng(function_tmpdir / "f", p, values)
    ml.write_input()
    flopy = _run(ml)
    assert _aux_echo(flopy) == _aux_echo(hand)
    assert _bytes(flopy, "hds") == _bytes(hand, "hds")


@requires_usgt
@pytest.mark.parametrize("p", PKGS)
def test_usgt_exe_disu_fixed_sensitivity(function_tmpdir, p):
    v1, t1, v2, t2 = ENG_VALUES[p]
    a = _bytes(
        _run_hand(
            _list_eng(function_tmpdir / "ha", p, v1), p.upper(), _list_eng_hand(p, t1)
        ),
        "hds",
    )
    b = _bytes(
        _run_hand(
            _list_eng(function_tmpdir / "hb", p, v1), p.upper(), _list_eng_hand(p, t2)
        ),
        "hds",
    )
    assert a != b
    out = []
    for name, values in (("fa", v1), ("fb", v2)):
        ml = _list_eng(function_tmpdir / name, p, values)
        ml.write_input()
        out.append(_bytes(_run(ml), "hds"))
    assert out[0] != out[1]


# ---------------------------------------------------------- TIB, TVM, PCB


def _tib_eng(ws, head):
    ml = _model(ws, bct={}, exe=True)
    MfUsgTib(ml, stress_period_data={0: {"ibm1": [(4, head)]}})
    return ml


def _tib_hand(head_text):
    return (
        "# hand TIB\n"
        + _cols(["0", "0", "1", "0", "0", "0"])
        + "\n"
        + f"{5:10d} HEAD {head_text}\n"
    )


TVM_IBOUND = np.array([-1, 1, 1, 1, -1])
TVM_STRT = np.array([10.0, 9.5, 9.5, 9.5, 9.0])


def _tvm_eng(ws, hk):
    ml = _model(ws, bct={}, exe=True, ibound=TVM_IBOUND, strt=TVM_STRT)
    _tvm(ml, rows=[(3, hk)])
    return ml


def _tvm_hand(hk_text):
    return (
        "# hand TVM\n"
        + TVM_ITEM1
        + "\n"
        + _cols(["0"] * 6)
        + "\n"
        + _cols(["1", "0", "0", "0", "0", "0"])
        + "\n"
        + f"{4:10d}{hk_text:>10}\n"
    )


def _pcb_eng(ws, conc):
    ml = _model(ws, bct={}, exe=True)
    _pcb(ml, conc)
    return ml


def _pcb_hand(conc_text):
    return (
        "# hand PCB\n"
        + f"{1:10d}{0:10d}\n"
        + f"{1:10d}\n"
        + f"{5:10d}{1:10d}{conc_text:>10}\n"
    )


# ftype, model builder, hand file, value and text, changed value and text, output
TPT = {
    "tib": ("TIB", _tib_eng, _tib_hand, (4.0, "4.0"), (3.0, "3.0"), "hds"),
    "tvm": ("TVM", _tvm_eng, _tvm_hand, (0.0025, "0.0025"), (0.005, "0.005"), "hds"),
    "pcb": (
        "PCB",
        _pcb_eng,
        _pcb_hand,
        (1.23456e-05, "1.23456E-5"),
        (2.5e-05, "2.5E-5"),
        "con",
    ),
}


def _tpt_hand_equals_flopy(ws, p):
    ftype, build, hand, (value, text), _, out = TPT[p]
    h = _bytes(_run_hand(build(ws / "h", value), ftype, hand(text)), out)
    ml = build(ws / "f", value)
    ml.write_input()
    assert _bytes(_run(ml), out) == h


def _tpt_sensitivity(ws, p):
    ftype, build, hand, (v1, t1), (v2, t2), out = TPT[p]
    a = _bytes(_run_hand(build(ws / "ha", v1), ftype, hand(t1)), out)
    b = _bytes(_run_hand(build(ws / "hb", v1), ftype, hand(t2)), out)
    assert a != b  # control: the hand files differ in result
    res = []
    for name, value in (("fa", v1), ("fb", v2)):
        ml = build(ws / name, value)
        ml.write_input()
        res.append(_bytes(_run(ml), out))
    assert res[0] != res[1]


@requires_usgt
def test_usgt_exe_tib_fixed_hand_equals_flopy(function_tmpdir):
    _tpt_hand_equals_flopy(function_tmpdir, "tib")


@requires_usgt
def test_usgt_exe_tib_fixed_sensitivity(function_tmpdir):
    _tpt_sensitivity(function_tmpdir, "tib")


@requires_usgt
def test_usgt_exe_tvm_fixed_hand_equals_flopy(function_tmpdir):
    _tpt_hand_equals_flopy(function_tmpdir, "tvm")


@requires_usgt
def test_usgt_exe_tvm_fixed_sensitivity(function_tmpdir):
    _tpt_sensitivity(function_tmpdir, "tvm")


@requires_usgt
def test_usgt_exe_pcb_fixed_hand_equals_flopy(function_tmpdir):
    _tpt_hand_equals_flopy(function_tmpdir, "pcb")


@requires_usgt
def test_usgt_exe_pcb_fixed_sensitivity(function_tmpdir):
    _tpt_sensitivity(function_tmpdir, "pcb")
