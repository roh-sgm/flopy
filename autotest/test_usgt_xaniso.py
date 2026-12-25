"""Full horizontal anisotropy options of LPF and BCF: the option words XANISO,
XANISOIMP and ANGLEK, and the ANGLEK array of each layer.

Contract (planned USG-Transport input, which no released version has yet; the
arrays around ANGLEK are those of gwf2bcf-lpf-u1.f):

- The words are the last ones of item 1. In a fixed-format BCF file they come
  after column 70 (DIS) or 80 (DISU).
- With ANGLEK, one array per layer is read for every layer: in LPF after HK
  and HANI (CHANI <= 0) and before VKA; in BCF after TRAN or HY and before
  VCONT or KV. It is not read with IKCFLAG != 0.

`_contract` gives the arrays of each case in that order. Files written by FloPy
are read here with an independent reader that takes one array after another
with the sizes of the contract, and files built here by hand are loaded.
"""

import io
import warnings
from pathlib import Path

import numpy as np
import pytest

from flopy.mfusg import MfUsg, MfUsgBas, MfUsgBcf, MfUsgDisU, MfUsgLpf
from flopy.modflow import ModflowDis
from flopy.utils.mfreadnam import parsenamefile

NLAY = 2
SHAPE = (2, 3)  # rows and columns of a DIS layer
NODELAY = [3, 2]  # nodes of the DISU layers
NJAG = 15
WORDS = ("XANISO", "ANGLEK", "XANISOIMP")  # in the order FloPy writes them
_NAMES = ("hk", "hani", "vka", "ss", "sy", "tran", "hy", "vcont", "kv", "sf1", "sf2")
_TRPY = [0.1, 0.2]


def _sizes(case):
    return NODELAY if case.get("disu") else [SHAPE[0] * SHAPE[1]] * NLAY


def _values(name, layer, size):
    """Values that differ between arrays, layers and cells."""
    cells = 0.01 * np.arange(1, size + 1)
    if name == "anglek":
        return 0.5 + layer + cells
    if name == "anglex":
        return 4.0 + cells
    return 10.0 * (_NAMES.index(name) + 2) + layer + cells


def _contract(case):
    """(name, layer) of the arrays of a file, in the order the engine reads."""
    lpf, disu = case["pak"] == "LPF", case.get("disu", False)
    angle = "anglek" in case["words"]
    seq = []
    if not lpf:
        seq.append(("trpy", 0))
    if disu:
        seq.append(("anglex", 0))  # CHANI and TRPY are never 1 here
    for k in range(NLAY):
        if lpf:
            seq.append(("hk", k))
            if case.get("hani"):
                seq.append(("hani", k))
            if angle:
                seq.append(("anglek", k))
            seq.append(("vka", k))
            if case.get("transient"):
                seq.append(("ss", k))
                if k == 0:  # LAYTYP 1 0
                    seq.append(("sy", k))
        else:
            if case.get("transient"):
                seq.append(("sf1", k))
            seq.append(("hy" if k == 0 else "tran", k))  # LAYCON 3 0
            if angle:
                seq.append(("anglek", k))
            if case.get("kv"):
                seq.append(("kv", k))
            elif k < NLAY - 1:
                seq.append(("vcont", k))
            if case.get("transient") and k == 0:
                seq.append(("sf2", k))
    return seq


def _expected(case):
    out = []
    for name, k in _contract(case):
        if name == "trpy":
            values = np.array(_TRPY)
        elif name == "anglex":
            values = _values(name, 0, NJAG)
        else:
            values = _values(name, k, _sizes(case)[k])
        out.append(((name, k), values))
    return out


def _model(ws, case):
    """Model with the grid and BAS only."""
    disu = case.get("disu", False)
    steady = not case.get("transient", False)
    ml = MfUsg(modelname="aniso", model_ws=str(ws), structured=not disu)
    if disu:
        nbrs = {0: [1, 3], 1: [0, 2, 4], 2: [1], 3: [0, 4], 4: [1, 3]}
        ja, ivc, cl12, fahl = [], [], [], []
        for n, others in nbrs.items():
            for m in [n, *others]:
                vert = (n < 3) != (m < 3)
                ja.append(m)
                ivc.append(int(vert))
                cl12.append(0.0 if m == n else 5.0)
                fahl.append(0.0 if m == n else (100.0 if vert else 10.0))
        assert len(ja) == NJAG
        MfUsgDisU(
            ml,
            nodes=5,
            nlay=NLAY,
            njag=NJAG,
            nodelay=NODELAY,
            iac=np.array([len(others) + 1 for others in nbrs.values()]),
            ja=np.array(ja),
            ivsd=1,
            ivc=np.array(ivc),
            idsymrd=0,
            cl12=np.array(cl12),
            fahl=np.array(fahl),
            top=[30.0] * 3 + [20.0] * 2,
            bot=[20.0] * 3 + [10.0] * 2,
            area=100.0,
            steady=steady,
        )
    else:
        ModflowDis(
            ml,
            nlay=NLAY,
            nrow=SHAPE[0],
            ncol=SHAPE[1],
            nper=1,
            steady=steady,
            top=30.0,
            botm=[20.0, 10.0],
        )
    MfUsgBas(ml, ibound=1, strt=25.0, ifrefm=case.get("free", True))
    return ml


def _package(ws, case, **kwargs):
    """Package built from arrays, without loading any file."""
    ml = _model(ws, case)
    sizes = _sizes(case)

    def layered(name, nlay=NLAY):
        arrays = [_values(name, k, sizes[k]) for k in range(nlay)]
        return arrays if case.get("disu") else [a.reshape(SHAPE) for a in arrays]

    words = {
        "xaniso": "xaniso" in case["words"],
        "xanisoimp": "xanisoimp" in case["words"],
        "anglek": layered("anglek") if "anglek" in case["words"] else None,
    }
    if case.get("disu"):
        words["anglex"] = _values("anglex", 0, NJAG)
    words.update(kwargs)
    if case["pak"] == "LPF":
        return MfUsgLpf(
            ml,
            laytyp=[1, 0],
            chani=0.0 if case.get("hani") else 0.1,
            hdry=-999.0,
            ipakcb=50,
            **{n: layered(n) for n in ("hk", "hani", "vka", "ss", "sy")},
            **words,
        )
    return MfUsgBcf(
        ml,
        laycon=[3, 0],
        trpy=_TRPY,
        hdry=-999.0,
        ipakcb=50,
        ikvflag=1 if case.get("kv") else 0,
        vcont=layered("vcont", NLAY - 1),
        **{n: layered(n) for n in ("tran", "hy", "kv", "sf1", "sf2")},
        **words,
    )


def _load(path, ws, case, **kwargs):
    if case["pak"] == "LPF":
        return MfUsgLpf.load(path, _model(ws, case), check=False, **kwargs)
    return MfUsgBcf.load(path, _model(ws, case), **kwargs)


def _write(package):
    """Text of the package, written to its own file."""
    if isinstance(package, MfUsgLpf):
        package.write_file(check=False)
    else:
        package.write_file()
    return Path(package.fn_path).read_text()


def _split(text, case):
    """Item 1 and the lines of the arrays (after LAYTYP..LAYWET or LAYCON)."""
    lines = [line for line in text.splitlines() if not line.startswith("#")]
    skip = 6 if case["pak"] == "LPF" else 2
    return lines[0], lines[skip:]


def _n_numbers(case):
    return (3 if case["pak"] == "LPF" else 7) + bool(case.get("disu"))


def _read_arrays(lines, sizes):
    """Reads arrays of the given sizes one after another, as U1DREL and U2DREL
    do with CONSTANT, INTERNAL and fixed control records; no line is left."""
    lines = list(lines)
    out = []
    for size in sizes:
        control = lines.pop(0)
        first = control.split()[0].upper()
        if first == "CONSTANT":
            out.append(np.full(size, float(control.split()[1])))
            continue
        if first == "INTERNAL":
            factor = float(control.split()[1])
        else:
            locat, factor = int(control[:10]), float(control[10:20])
            if locat == 0:
                out.append(np.full(size, factor))
                continue
        values = []
        while len(values) < size:
            values += [float(v) for v in lines.pop(0).split()]
        assert len(values) == size
        out.append(factor * np.array(values))
    assert lines == []
    return out


def _check_text(text, case):
    """Words of item 1, and order and values of the arrays."""
    item1, lines = _split(text, case)
    words = [w for w in WORDS if w.lower() in case["words"]]
    assert item1.split()[_n_numbers(case) :] == words
    expected = _expected(case)
    arrays = _read_arrays(lines, [len(values) for _, values in expected])
    for (key, values), array in zip(expected, arrays):
        assert np.allclose(array, values, rtol=1e-6, atol=0), key


def _check_package(package, case):
    """Words and arrays of a loaded package."""
    assert package.xaniso == ("xaniso" in case["words"])
    assert package.xanisoimp == ("xanisoimp" in case["words"])
    assert (package.anglek is not None) == ("anglek" in case["words"])
    for (name, k), values in _expected(case):
        array = getattr(package, name)
        array = array.array if name in ("trpy", "anglex") else array[k].array
        assert np.allclose(np.ravel(array), values, rtol=1e-6, atol=0), (name, k)


def _manual_text(case, words):
    """File built by hand from the contract."""
    disu = case.get("disu", False)
    if case["pak"] == "LPF":
        chani = "0.0" if case.get("hani") else "0.1"
        lines = ["# by hand", "50 -999.0 0" + (" 0" if disu else "")]
        lines[1] += "".join(f" {w}" for w in words)
        lines += ["1 0", "0 0", f"{chani} {chani}", "0 0", "0 0"]
    else:
        ikv = 1 if case.get("kv") else 0
        if case.get("free", True):
            item1 = f"50 -999.0 0 0.1 1 0 {ikv}" + (" 0" if disu else "")
            laycon = "3 0"
        else:
            item1 = "        50    -999.0         0       0.1         1         0"
            item1 += f"{ikv:10d}" + ("         0" if disu else "")
            laycon = " 3 0"
        lines = [item1 + "".join(f" {w}" for w in words), laycon]
    for (name, _), values in _expected(case):
        lines.append("INTERNAL 1.0 (FREE) -1")
        rows = [values]
        if not disu and name != "trpy":
            rows = values.reshape(SHAPE)
        lines += [" ".join(f"{v:.7g}" for v in row) for row in rows]
    return "\n".join(lines) + "\n"


LAYOUTS = [
    pytest.param(dict(layout, words=["anglek"]), id=name)
    for name, layout in {
        "lpf-dis": {"pak": "LPF"},
        "lpf-dis-hani": {"pak": "LPF", "hani": True},
        "lpf-dis-hani-transient": {"pak": "LPF", "hani": True, "transient": True},
        "lpf-dis-fixed": {"pak": "LPF", "hani": True, "free": False},
        "lpf-disu": {"pak": "LPF", "disu": True},
        "lpf-disu-hani-transient": {
            "pak": "LPF",
            "disu": True,
            "hani": True,
            "transient": True,
        },
        "lpf-disu-fixed": {"pak": "LPF", "disu": True, "hani": True, "free": False},
        "bcf-dis-vcont": {"pak": "BCF"},
        "bcf-dis-kv-transient": {"pak": "BCF", "kv": True, "transient": True},
        "bcf-dis-fixed": {"pak": "BCF", "free": False, "transient": True},
        "bcf-disu-vcont-transient": {"pak": "BCF", "disu": True, "transient": True},
        "bcf-disu-kv": {"pak": "BCF", "disu": True, "kv": True},
        "bcf-disu-fixed": {"pak": "BCF", "disu": True, "free": False},
    }.items()
]


@pytest.mark.parametrize("case", LAYOUTS)
def test_anglek_written_in_engine_order(function_tmpdir, case):
    """Packages built from arrays: item 1, order and values of every array."""
    _check_text(_write(_package(function_tmpdir, case)), case)


@pytest.mark.parametrize("case", LAYOUTS)
def test_anglek_loaded_from_hand_written_file(function_tmpdir, case):
    """Every array gets its own values, also those after ANGLEK."""
    path = function_tmpdir / "manual.txt"
    path.write_text(_manual_text(case, ["ANGLEK"]))
    _check_package(_load(str(path), function_tmpdir, case), case)


@pytest.mark.parametrize("case", LAYOUTS)
def test_anglek_round_trip(function_tmpdir, case):
    """A written file, loaded and written again, has the same content."""
    package = _package(function_tmpdir, case)
    first = _write(package)
    loaded = _load(package.fn_path, function_tmpdir, case)
    _check_package(loaded, case)
    second = _write(loaded)
    _check_text(second, case)
    assert _split(second, case)[0] == _split(first, case)[0]


@pytest.mark.parametrize("pak", ["LPF", "BCF"])
@pytest.mark.parametrize(
    "words",
    [
        [],
        ["XANISO"],
        ["XANISOIMP"],
        ["ANGLEK"],
        ["XANISO", "ANGLEK"],
        ["ANGLEK", "XANISO"],
        ["XANISOIMP", "ANGLEK"],
        ["ANGLEK", "XANISOIMP"],
        ["xanisoimp", "AngleK"],
    ],
    ids=" ".join,
)
def test_option_words(function_tmpdir, pak, words):
    """Words in any order and case; FloPy writes ANGLEK before XANISOIMP, and
    does not add a word that was not asked for."""
    case = {"pak": pak, "words": [w.lower() for w in words]}
    _check_text(_write(_package(function_tmpdir, case)), case)

    path = function_tmpdir / "manual.txt"
    path.write_text(_manual_text(case, words))
    loaded = _load(str(path), function_tmpdir, case)
    _check_package(loaded, case)
    _check_text(_write(loaded), case)


@pytest.mark.parametrize("pak", ["LPF", "BCF"])
def test_words_after_the_other_options(function_tmpdir, pak):
    case = {"pak": pak, "words": ["anglek", "xanisoimp"]}
    package = _package(function_tmpdir, case, fullydry=True)
    text = _write(package)
    item1 = _split(text, case)[0].split()
    assert item1[_n_numbers(case) :] == ["FULLYDRY", "ANGLEK", "XANISOIMP"]
    loaded = _load(package.fn_path, function_tmpdir, case)
    assert loaded.fullydry
    _check_package(loaded, case)


@pytest.mark.parametrize("disu, width", [(False, 70), (True, 80)], ids=["dis", "disu"])
def test_fixed_format_bcf_words_after_the_fields(function_tmpdir, disu, width):
    case = {"pak": "BCF", "disu": disu, "free": False, "words": []}
    plain = _split(_write(_package(function_tmpdir, case)), case)[0]
    assert len(plain) == width
    case["words"] = ["xanisoimp", "anglek"]
    item1 = _split(_write(_package(function_tmpdir, case)), case)[0]
    assert item1[:width] == plain
    assert item1[width:] == " ANGLEK XANISOIMP"


def test_fixed_format_bcf_still_rejects_the_older_options(function_tmpdir):
    case = {"pak": "BCF", "free": False, "words": ["anglek"]}
    package = _package(function_tmpdir, case, bubblept=True)
    target = Path(package.fn_path)
    target.write_text("previous content\n")
    with pytest.raises(ValueError, match="BUBBLEPT cannot be read"):
        package.write_file()
    assert target.read_text() == "previous content\n"


@pytest.mark.parametrize("pak", ["LPF", "BCF"])
def test_anglek_constant(function_tmpdir, pak):
    """One value for the grid gives one CONSTANT record per layer."""
    case = {"pak": pak, "words": ["anglek"]}
    text = _write(_package(function_tmpdir, case, anglek=0.25))
    records = [line for line in text.splitlines() if "#anglek" in line]
    assert len(records) == NLAY
    for record in records:
        assert record.split()[0] == "CONSTANT"
        assert float(record.split()[1]) == 0.25


def _written_angles(package, case, name="anglek"):
    """REAL values of ANGLEK in the file, one array per layer, or of ANGLEX."""
    expected = _expected(case)
    arrays = _read_arrays(
        _split(_write(package), case)[1], [len(v) for _, v in expected]
    )
    return [
        a.astype(np.float32) for ((n, _), _), a in zip(expected, arrays) if n == name
    ]


@pytest.mark.parametrize("free", [True, False], ids=["free", "fixed"])
@pytest.mark.parametrize("pak", ["LPF", "BCF"])
def test_anglek_written_with_nine_digits(function_tmpdir, pak, free):
    """The file keeps the REAL values of arrays and constants, also when they
    are loaded or assigned later; the other arrays keep the default format."""
    case = {"pak": pak, "free": free, "words": ["anglek"]}
    angles = np.linspace(-6.2, 6.1, 12).reshape(NLAY, *SHAPE).astype(np.float32)
    for given in (angles, np.pi / 2, 0.25):
        package = _package(function_tmpdir, case, anglek=given)
        held = package.anglek.array.reshape(NLAY, -1)
        assert np.array_equal(_written_angles(package, case), held)
        loaded = _load(package.fn_path, function_tmpdir, case)
        assert np.array_equal(_written_angles(loaded, case), held)
        package = _package(function_tmpdir, case)
        package.anglek = given
        assert np.array_equal(_written_angles(package, case), held)
    package = _package(function_tmpdir, case, anglek=angles)
    text = _write(package)
    assert text.count("(3E16.8)") == NLAY
    assert text.count("(3E15.6)") > 0
    assert _write(package) == text
    package.anglek.fmtin = "(3E17.9)"
    text = _write(package)
    assert text.count("(3E17.9)") == NLAY
    assert text.count("(3E16.8)") == 0


@pytest.mark.parametrize("pak", ["LPF", "BCF"])
def test_perpendicular_face_stays_aligned(function_tmpdir, pak):
    """The file keeps ANGLEX and ANGLEK, so ANGLEX - ANGLEK of pi/2 stays within
    1.0E-6 in REAL. With 7 digits in both each of these angles goes over it."""
    angles = np.array([4.69907423, 4.52003540, 4.30732733, 4.52009739, 4.05867622])
    iac = [3, 4, 2, 3, 3]
    case = {"pak": pak, "disu": True, "words": ["anglek"]}
    package = _package(
        function_tmpdir,
        case,
        anglek=np.split(angles, [NODELAY[0]]),
        anglex=np.repeat(angles + np.pi / 2, iac),
    )
    for name, held in (
        ("anglek", package.anglek.util_2ds),
        ("anglex", [package.anglex]),
    ):
        written = _written_angles(package, case, name)
        assert len(written) == len(held)
        for values, u2d in zip(written, held):
            assert np.array_equal(values, np.ravel(u2d.array))
    loaded = _load(package.fn_path, function_tmpdir, case)
    anglek = np.concatenate([np.ravel(u2d.array) for u2d in loaded.anglek.util_2ds])
    anglex = np.ravel(loaded.anglex.array)
    difference = anglex - np.repeat(anglek, iac)
    assert difference.dtype == np.float32
    assert np.abs(np.cos(difference)).max() < 1.0e-6


@pytest.mark.parametrize("pak", ["LPF", "BCF"])
def test_anglex_without_a_word_keeps_the_default_format(function_tmpdir, pak):
    """With ANGLEK the longer format is used in the file only: the format of the
    array in the package does not change."""
    case = {"pak": pak, "disu": True, "words": []}
    text = _write(_package(function_tmpdir, case))
    assert text.count(f"({NJAG}E15.6)") == 1
    assert "E16.8" not in text
    with_angle = {**case, "words": ["anglek"]}
    package = _package(function_tmpdir, with_angle)
    assert _write(package).count(f"({NJAG}E16.8)") == 1
    assert package.anglex.format.fortran == f"({NJAG}E15.6)"


@pytest.mark.parametrize("pak", ["LPF", "BCF"])
@pytest.mark.parametrize("word", ["xaniso", "xanisoimp"])
def test_anglex_written_with_nine_digits_with_a_word(function_tmpdir, pak, word):
    """With XANISO or XANISOIMP and no ANGLEK the file keeps the REAL values of
    ANGLEX, also after loading. Without a word 7 digits change some of them."""
    angles = np.linspace(0.1, 6.2, NJAG).astype(np.float32)
    case = {"pak": pak, "disu": True, "words": [word]}
    package = _package(function_tmpdir, case, anglex=angles)
    text = _write(package)
    assert text.count(f"({NJAG}E16.8)") == 1
    assert package.anglex.format.fortran == f"({NJAG}E15.6)"
    assert np.array_equal(_written_angles(package, case, "anglex")[0], angles)
    loaded = _load(package.fn_path, function_tmpdir, case)
    assert np.array_equal(np.ravel(loaded.anglex.array), angles)
    assert np.array_equal(_written_angles(loaded, case, "anglex")[0], angles)
    plain = {**case, "words": []}
    package = _package(function_tmpdir, plain, anglex=angles)
    assert not np.array_equal(_written_angles(package, plain, "anglex")[0], angles)


@pytest.mark.parametrize("pak", ["LPF", "BCF"])
def test_anglek_open_close_and_external(function_tmpdir, pak):
    """ANGLEK of layer 1 in its own file; ANGLEK of layer 2 and the array after
    it from the same external unit."""
    case = {"pak": pak, "words": ["anglek"], "kv": True}
    after = "vka" if pak == "LPF" else "kv"
    lines = _manual_text(case, ["ANGLEK"]).splitlines()
    head, body = lines[: -3 * len(_contract(case))], []
    if pak == "BCF":  # TRPY takes two lines
        head = lines[:2]
    ext = []
    for (name, k), values in _expected(case):
        rows = [values] if name == "trpy" else values.reshape(SHAPE)
        data = [" ".join(f"{v:.7g}" for v in row) for row in rows]
        if (name, k) == ("anglek", 0):
            (function_tmpdir / "angle1.txt").write_text("\n".join(data) + "\n")
            body.append("OPEN/CLOSE angle1.txt 1.0 (FREE) -1")
        elif k == 1 and name in ("anglek", after):
            ext += data
            body.append("EXTERNAL 71 1.0 (FREE) -1")
        else:
            body += ["INTERNAL 1.0 (FREE) -1", *data]
    path = function_tmpdir / "manual.txt"
    path.write_text("\n".join(head + body) + "\n")
    (function_tmpdir / "ext71.dat").write_text("\n".join([*ext, "END"]) + "\n")
    nam = function_tmpdir / "manual.nam"
    nam.write_text("DATA 71 ext71.dat\n")
    units = parsenamefile(str(nam), {}, verbose=False)
    try:
        package = _load(str(path), function_tmpdir, case, ext_unit_dict=units)
        rest = units[71].filehandle.readline().strip()
    finally:
        units[71].filehandle.close()
    _check_package(package, case)
    assert rest == "END"


@pytest.mark.parametrize("pak", ["LPF", "BCF"])
def test_anglek_with_isotropic_layers(function_tmpdir, pak):
    """ANGLEK stays in the file when CHANI or TRPY is 1 in every layer."""
    case = {"pak": pak, "words": ["anglek"]}
    package = _package(function_tmpdir, case)
    ratio = "chani" if pak == "LPF" else "trpy"
    getattr(package, ratio)[:] = 1.0
    assert _write(package).count("#anglek") == NLAY


@pytest.mark.parametrize("pak", ["LPF", "BCF"])
def test_both_xaniso_words_rejected(function_tmpdir, pak):
    case = {"pak": pak, "words": ["xaniso", "xanisoimp"]}
    with pytest.raises(ValueError, match="FloPy does not accept them together"):
        _package(function_tmpdir, case)

    # set after the package was made: nothing is written
    package = _package(function_tmpdir, {"pak": pak, "words": ["xaniso"]})
    package.xanisoimp = True
    handle = io.StringIO()
    with pytest.raises(ValueError, match="FloPy does not accept them together"):
        package.write_file(f=handle)
    assert handle.getvalue() == ""

    path = function_tmpdir / "manual.txt"
    path.write_text(_manual_text(case, ["XANISOIMP", "XANISO"]))
    with open(path) as handle:
        with pytest.raises(ValueError, match="file has both XANISO and XANISOIMP"):
            _load(handle, function_tmpdir, case)
        assert handle.closed


def _connection_input(ws, pak, **kwargs):
    ml = _model(ws, {"disu": True})
    cls = MfUsgLpf if pak == "LPF" else MfUsgBcf
    return cls(ml, ikcflag=1, ksat=2.0, **kwargs)


@pytest.mark.parametrize("pak", ["LPF", "BCF"])
def test_anglek_with_connection_input_rejected(function_tmpdir, pak):
    """With IKCFLAG != 0 the arrays by node are not read: no place for ANGLEK."""
    package = _connection_input(function_tmpdir, pak, anglek=0.5)
    target = Path(package.fn_path)
    target.write_text("previous content\n")
    with pytest.raises(ValueError, match="ANGLEK cannot be used with IKCFLAG"):
        _write(package)
    assert target.read_text() == "previous content\n"

    # XANISO alone has a valid layout; the engine is the one that rejects it
    package = _connection_input(function_tmpdir, pak, xaniso=True)
    text = _write(package)
    assert "XANISO" in text
    case = {"pak": pak, "disu": True, "words": []}
    assert _load(package.fn_path, function_tmpdir, case).xaniso

    path = function_tmpdir / "manual.txt"
    path.write_text(text.replace("XANISO", "ANGLEK"))
    with open(path) as handle:
        with pytest.raises(ValueError, match="file has ANGLEK and IKCFLAG=1"):
            _load(handle, function_tmpdir, case)
        assert handle.closed


@pytest.mark.parametrize("pak", ["LPF", "BCF"])
def test_anglek_structured_ignores_ikcflag(function_tmpdir, pak):
    """IKCFLAG is not read for a structured grid."""
    case = {"pak": pak, "words": ["anglek"]}
    _check_text(_write(_package(function_tmpdir, case, ikcflag=1)), case)


@pytest.mark.parametrize("pak", ["LPF", "BCF"])
def test_anglek_in_degrees_warns(function_tmpdir, pak):
    case = {"pak": pak, "words": ["anglek"]}
    with pytest.warns(UserWarning, match="ANGLEK has absolute values above"):
        _package(function_tmpdir, case, anglek=[0.0, -30.0])
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="ANGLEK")
        _package(function_tmpdir, case, anglek=[-2.0 * np.pi, 2.0 * np.pi])


@pytest.mark.parametrize("pak", ["LPF", "BCF"])
def test_defaults_write_nothing_new(function_tmpdir, pak):
    ml = _model(function_tmpdir, {})
    package = MfUsgLpf(ml) if pak == "LPF" else MfUsgBcf(ml)
    assert (package.xaniso, package.xanisoimp, package.anglek) == (False, False, None)
    text = _write(package).upper()
    assert "XANISO" not in text and "ANGLEK" not in text
