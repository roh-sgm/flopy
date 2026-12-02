"""CHD, DRN, GHB and RIV list input on an unstructured (DISU) MfUsg model.

MfUsg registers MfUsgChd, MfUsgDrn, MfUsgGhb and MfUsgRiv for these
packages; upstream FloPy (develop 996687f3) registered ModflowChd, ModflowDrn,
ModflowGhb and ModflowRiv, which load through ``Package.load``. USG-T 2.8.1
reads the lists with ULSTRDU (utl7u1.f:486-610: EXTERNAL, OPEN/CLOSE, then
SFAC on fields ISCLOC1-ISCLOC2) and the parameters with UPARLSTAL, UPARLSTRP,
UINSRP and UPARLSTSUB (parutl7.f:523-900). SFAC scales CHD fields 4-5 (shead,
ehead) and DRN, GHB and RIV field 5 (cond), also inside a parameter
definition; a parameter value scales the same fields.

Every package file here is written by hand from that contract. The expected
values are computed from it, not from FloPy.

Rule R-001: the replacement classes must load everything the upstream classes
loaded. The comparison against ``flopy.modflow.ModflowXxx.load`` of this tree
stands for the upstream class only while flopy/modflow/mfchd.py, mfdrn.py,
mfghb.py, mfriv.py and ``Package.load`` (flopy/pakbase.py) are the upstream
ones; ``test_registry_classes_inherit_upstream`` fails if a replacement class
stops inheriting from its upstream class.
"""

import builtins
import re
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

from autotest.usgt_exe import USGT_EXE, requires_usgt
from flopy.mbase import run_model
from flopy.mfusg import (
    MfUsg,
    MfUsgBas,
    MfUsgChd,
    MfUsgDisU,
    MfUsgDrn,
    MfUsgGhb,
    MfUsgLpf,
    MfUsgOc,
    MfUsgRiv,
    MfUsgSms,
)
from flopy.modflow import ModflowChd, ModflowDrn, ModflowGhb, ModflowRiv
from flopy.utils import HeadUFile, MfusgListBudget
from flopy.utils.mfreadnam import parsenamefile

# ftype: (unit, header has IxxxCB, value fields, fields scaled by SFAC and by
# a parameter value, fork class, upstream class)
PK = {
    "chd": (24, False, ("shead", "ehead"), ("shead", "ehead"), MfUsgChd, ModflowChd),
    "drn": (21, True, ("elev", "cond"), ("cond",), MfUsgDrn, ModflowDrn),
    "ghb": (22, True, ("bhead", "cond"), ("cond",), MfUsgGhb, ModflowGhb),
    "riv": (18, True, ("stage", "cond", "rbot"), ("cond",), MfUsgRiv, ModflowRiv),
}
P4 = list(PK)
ROWS = {
    "chd": [(1, 9.0, 8.0), (3, 7.0, 6.0)],
    "drn": [(1, 4.0, 0.5), (3, 3.0, 0.25)],
    "ghb": [(1, 9.0, 0.5), (3, 8.0, 0.25)],
    "riv": [(1, 9.0, 0.5, 2.0), (3, 8.0, 0.25, 1.0)],
}
ROWS_B = {
    "chd": [(2, 5.5, 4.5)],
    "drn": [(2, 2.0, 0.125)],
    "ghb": [(2, 6.0, 0.125)],
    "riv": [(2, 7.0, 0.125, 0.5)],
}

DISU = """# hand DISU: 3 nodes in a line, 1 layer
3 1 7 0 3 4 2 0
0
CONSTANT 3
CONSTANT 10.0
CONSTANT 0.0
CONSTANT 100.0
INTERNAL 1 (FREE) -1
2 3 2
INTERNAL 1 (FREE) -1
1 2 2 1 3 3 2
CONSTANT 5.0
CONSTANT 10.0
1.0 1 1.0 SS
1.0 1 1.0 SS
1.0 1 1.0 SS
"""
DIS = """# hand DIS: 1 layer, 1 row, 3 columns
1 1 3 3 4 2
0
CONSTANT 10.0
CONSTANT 10.0
CONSTANT 10.0
CONSTANT 0.0
1.0 1 1.0 SS
1.0 1 1.0 SS
1.0 1 1.0 SS
"""
BAS_FREE = "# hand BAS\nFREE\nCONSTANT 1\n-999.0\nCONSTANT 10.0\n"
BAS_FIXED = "# hand BAS, fixed format\n\nCONSTANT 1\n    -999.0\nCONSTANT 10.0\n"


def rows_text(rows, aux=None, fixed=False, structured=False):
    out = []
    for i, r in enumerate(rows):
        vals = list(r[1:]) + ([aux[i]] if aux else [])
        if fixed:
            out.append(f"{r[0]:10d}" + "".join(f"{v:10.4f}" for v in vals))
        else:
            cell = f" 1 1 {r[0]}" if structured else f" {r[0]}"
            out.append(cell + " " + " ".join(f"{v:g}" for v in vals))
    return "\n".join(out) + "\n"


def scale(p, rows, factor):
    names = ("node",) + PK[p][2]
    return [
        tuple(
            v * factor if j > 0 and names[j] in PK[p][3] else v for j, v in enumerate(r)
        )
        for r in rows
    ]


def header(p, mxact=3, opts="", ipakcb=0, fixed=False):
    if fixed:
        h = f"{mxact:10d}" + (f"{ipakcb:10d}" if PK[p][1] else "")
    else:
        h = f" {mxact}" + (f" {ipakcb}" if PK[p][1] else "")
    return h + (f" {opts}" if opts else "") + "\n"


def itmp(n, npar=None, fixed=False):
    if fixed:
        return f"{n:10d}" + ("" if npar is None else f"{npar:10d}") + "\n"
    return f" {n}" + ("" if npar is None else f" {npar}") + "\n"


def par_header(p, npar, mxl, mxact=3):
    return f"PARAMETER {npar} {mxl}\n" + header(p, mxact=mxact)


def build(ws, p, text, files=None, nam_extra="", grid="disu", fixed=False):
    ws.mkdir(parents=True, exist_ok=True)
    if grid == "disu":
        (ws / "m.disu").write_text(DISU)
        g = "DISU 11 m.disu\n"
    else:
        (ws / "m.dis").write_text(DIS)
        g = "DIS 11 m.dis\n"
    (ws / "m.bas").write_text(BAS_FIXED if fixed else BAS_FREE)
    (ws / f"m.{p}").write_text(text)
    for name, content in (files or {}).items():
        (ws / name).write_text(content)
    (ws / "m.nam").write_text(
        "LIST 7 m.lst\nBAS6 1 m.bas\n"
        + g
        + f"{p.upper()} {PK[p][0]} m.{p}\n"
        + nam_extra
    )
    return ws / "m.nam"


def load_registry(nam, p):
    m = MfUsg.load(nam.name, model_ws=str(nam.parent), check=False, forgive=False)
    return m, m.get_package(p.upper())


def load_upstream_class(nam, p):
    """The same package file loaded by flopy.modflow.ModflowXxx.load."""
    m = MfUsg.load(
        nam.name,
        model_ws=str(nam.parent),
        check=False,
        forgive=False,
        load_only=["disu" if (nam.parent / "m.disu").exists() else "dis", "bas6"],
    )
    ext = parsenamefile(str(nam), m.mfnam_packages, verbose=False)
    try:
        item = next(v for v in ext.values() if v.filetype == p.upper())
        pkg = PK[p][5].load(item.filehandle, m, ext_unit_dict=ext, check=False)
    finally:
        for v in ext.values():
            if v.filehandle is not None and not v.filehandle.closed:
                v.filehandle.close()
    return m, pkg


def effective(pkg, nper):
    """Effective list per stress period (reuse resolved), as USG-T sees it."""
    data = pkg.stress_period_data.data
    out, last = [], None
    for k in range(nper):
        d = data.get(k, -1)
        if isinstance(d, (int, np.integer)):
            cur = (
                pkg.stress_period_data.get_empty(0) if d == 0 or last is None else last
            )
        else:
            cur = d
        out.append(cur)
        last = cur
    return out


def aux_field(names):
    return {n.casefold(): n for n in names}.get("c01")


def check(pkg, p, expected, aux=None, structured=False):
    got = effective(pkg, len(expected))
    for k, exp in enumerate(expected):
        g = got[k]
        assert len(g) == len(exp), f"SP{k + 1}: {len(g)} rows, expected {len(exp)}"
        for r, e in zip(g, exp):
            if structured:
                assert (int(r["k"]), int(r["i"]), int(r["j"])) == (0, 0, e[0] - 1)
            else:
                assert int(r["node"]) == e[0] - 1, f"SP{k + 1}"
            for name, v in zip(PK[p][2], e[1:]):
                assert np.isclose(float(r[name]), v, rtol=1e-6), (
                    f"SP{k + 1} {name}={r[name]} expected {v}"
                )
        if aux is not None:
            field = aux_field(g.dtype.names)
            assert field is not None, g.dtype.names
            np.testing.assert_allclose(g[field].astype(float), aux[k], rtol=1e-6)


def same_data(a, b, p, nper=3):
    """Two loaded packages carry the same list in every stress period."""
    for k, (x, y) in enumerate(zip(effective(a, nper), effective(b, nper))):
        assert len(x) == len(y), f"SP{k + 1}"
        cells = ("k", "i", "j") if "k" in x.dtype.names else ("node",)
        for c in cells + PK[p][2]:
            np.testing.assert_allclose(x[c].astype(float), y[c].astype(float))
        fx, fy = aux_field(x.dtype.names), aux_field(y.dtype.names)
        assert (fx is None) == (fy is None)
        if fx is not None:
            np.testing.assert_allclose(x[fx].astype(float), y[fy].astype(float))


# ---------------------------------------------------------------------------
# hand-written cases: (package text, extra files, NAM lines, fixed format,
# expected list per SP, expected AUX per SP or None)
# ---------------------------------------------------------------------------


def case(p, form):
    r, rb = ROWS[p], ROWS_B[p]
    if form == "plain":
        t = "# comment 1\n# comment 2\n" + header(p) + itmp(2) + rows_text(r)
        return t + itmp(-1) + itmp(0), {}, "", False, [r, r, []], None
    if form in ("aux", "auxiliary"):
        kw = "AUX" if form == "aux" else "AUXILIARY"
        t = header(p, opts=f"{kw} C01") + itmp(2) + rows_text(r, aux=[0.125, 0.25])
        t += itmp(-1) + itmp(1) + rows_text(rb, aux=[0.5])
        return t, {}, "", False, [r, r, rb], [[0.125, 0.25], [0.125, 0.25], [0.5]]
    if form == "noprint":
        t = header(p, opts="NOPRINT") + itmp(2) + rows_text(r) + itmp(-1) + itmp(-1)
        return t, {}, "", False, [r] * 3, None
    if form == "sfac":
        t = header(p) + itmp(2) + "SFAC 2.0\n" + rows_text(r) + itmp(-1)
        t += itmp(2) + rows_text(r)
        s = scale(p, r, 2.0)
        return t, {}, "", False, [s, s, r], None
    if form == "openclose":
        t = header(p) + itmp(2) + "OPEN/CLOSE rows1.dat\n" + itmp(-1)
        t += itmp(1) + "OPEN/CLOSE 'rows2.dat'\n"
        f = {"rows1.dat": rows_text(r), "rows2.dat": rows_text(rb)}
        return t, f, "", False, [r, r, rb], None
    if form == "openclose_sfac":
        t = header(p) + itmp(2) + "OPEN/CLOSE rows1.dat\n" + itmp(0)
        t += itmp(2) + "OPEN/CLOSE rows1.dat\n"
        s = scale(p, r, 0.5)
        return (
            t,
            {"rows1.dat": "SFAC 0.5\n" + rows_text(r)},
            "",
            False,
            [s, [], s],
            None,
        )
    if form == "external":
        t = header(p) + itmp(2) + "EXTERNAL 61\n" + itmp(-1) + itmp(1) + "EXTERNAL 61\n"
        f = {"ext.dat": "SFAC 2.0\n" + rows_text(r) + rows_text(rb)}
        s = scale(p, r, 2.0)
        return t, f, "DATA 61 ext.dat\n", False, [s, s, rb], None
    if form == "fixed":
        t = header(p, fixed=True) + itmp(2, fixed=True) + rows_text(r, fixed=True)
        return (
            t + itmp(-1, fixed=True) + itmp(0, fixed=True),
            {},
            "",
            True,
            [r, r, []],
            None,
        )
    if form == "parameter":
        # non-parameter rows and the parameter in the same period (SP3)
        t = par_header(p, 1, 2) + f"P1 {p.upper()} 3.0 2\n" + rows_text(r)
        t += itmp(0, 1) + "P1\n" + itmp(-1, 1) + "p1\n"
        t += itmp(1, 1) + rows_text(rb) + "P1\n"
        s = scale(p, r, 3.0)
        return t, {}, "", False, [s, s, rb + s], None
    if form == "parameter_instances":
        t = par_header(p, 1, 4) + f"P1 {p.upper()} 2.0 2 INSTANCES 2\n"
        t += "ia\n" + rows_text(r) + "ib\n" + rows_text(r[::-1])
        t += itmp(0, 1) + "P1 ia\n" + itmp(0, 1) + "P1 IB\n" + itmp(0, 1) + "p1 ia\n"
        a, b = scale(p, r, 2.0), scale(p, r[::-1], 2.0)
        return t, {}, "", False, [a, b, a], None
    if form == "parameter_sfac_definition":
        t = (
            par_header(p, 1, 2)
            + f"P1 {p.upper()} 1.5 2\n"
            + "SFAC 2.0\n"
            + rows_text(r)
        )
        t += itmp(0, 1) + "P1\n" + itmp(-1, 1) + "P1\n" + itmp(0, 0)
        s = scale(p, r, 3.0)
        return t, {}, "", False, [s, s, []], None
    if form == "parameter_openclose_definition":
        t = par_header(p, 1, 2) + f"P1 {p.upper()} 1.5 2\n" + "OPEN/CLOSE pdef.dat\n"
        t += itmp(0, 1) + "P1\n" + itmp(-1, 1) + "P1\n" + itmp(-1, 1) + "P1\n"
        s = scale(p, r, 1.5)
        return t, {"pdef.dat": rows_text(r)}, "", False, [s, s, s], None
    if form == "parameter_pval":
        t = par_header(p, 1, 2) + f"P1 {p.upper()} 3.0 2\n" + rows_text(r)
        t += itmp(0, 1) + "P1\n" + itmp(0, 1) + "P1\n" + itmp(-1, 1) + "P1\n"
        s = scale(p, r, 5.0)
        files = {"m.pval": "1\nP1 5.0\n"}
        return t, files, "PVAL 23 m.pval\n", False, [s, s, s], None
    raise ValueError(form)


# forms that the upstream class loads on DISU (probe of Gate 1, upstream tree)
R001_DIRECT = [
    (p, form)
    for p in P4
    for form in (
        "plain",
        "sfac",
        "openclose",
        "openclose_sfac",
        "external",
        "fixed",
        "aux",
        "auxiliary",
        "noprint",
    )
    if not (p == "chd" and form in ("aux", "auxiliary", "noprint"))
]
# forms that USG-T reads and the upstream class does not load on DISU
PARAMETER_FORMS = [
    "parameter",
    "parameter_instances",
    "parameter_sfac_definition",
    "parameter_openclose_definition",
    "parameter_pval",
]


def test_registry_classes_inherit_upstream():
    m = MfUsg(structured=False)
    for p, spec in PK.items():
        assert m.mfnam_packages[p] is spec[4]
        assert issubclass(spec[4], spec[5]), f"{spec[4]} must inherit {spec[5]}"
        assert spec[4]._get_sfac_columns() == list(spec[3])


@pytest.mark.parametrize(
    "p, form", R001_DIRECT, ids=[f"{p}-{f}" for p, f in R001_DIRECT]
)
def test_r001_disu_loads_what_upstream_class_loads(function_tmpdir, p, form):
    text, files, nam_extra, fixed, expected, aux = case(p, form)
    nam_r = build(function_tmpdir / "r", p, text, files, nam_extra, fixed=fixed)
    nam_u = build(function_tmpdir / "u", p, text, files, nam_extra, fixed=fixed)
    m, pkg = load_registry(nam_r, p)
    assert type(pkg) is PK[p][4]
    _, upkg = load_upstream_class(nam_u, p)
    check(pkg, p, expected, aux=aux)
    check(upkg, p, expected, aux=aux)
    same_data(pkg, upkg, p)
    assert {str(o).casefold() for o in pkg.options} == {
        str(o).casefold() for o in upkg.options
    }


@pytest.mark.parametrize("p", ["drn", "ghb", "riv"])
def test_r001_disu_cbc_file_name_from_nam(function_tmpdir, p):
    text = header(p, ipakcb=50) + itmp(2) + rows_text(ROWS[p]) + itmp(-1) + itmp(-1)
    extra = "DATA(BINARY) 50 m_own.cbc REPLACE\n"
    m, pkg = load_registry(build(function_tmpdir / "r", p, text, nam_extra=extra), p)
    mu, upkg = load_upstream_class(
        build(function_tmpdir / "u", p, text, nam_extra=extra), p
    )
    for model, package in ((m, pkg), (mu, upkg)):
        assert package.ipakcb == 50
        assert model.output_fnames[model.output_units.index(50)] == "m_own.cbc"
    same_data(pkg, upkg, p)


@pytest.mark.parametrize("form", PARAMETER_FORMS)
@pytest.mark.parametrize("p", P4)
def test_disu_parameters(function_tmpdir, p, form):
    """PARAMETER on DISU (the upstream class fails here: pakbase.py:1197-1199
    builds the parameter list with a structured dtype)."""
    text, files, nam_extra, fixed, expected, aux = case(p, form)
    _, pkg = load_registry(build(function_tmpdir, p, text, files, nam_extra), p)
    check(pkg, p, expected, aux=aux)
    assert pkg.np == 0  # the lists are kept expanded


@pytest.mark.parametrize("word", ["parameter", "Parameter"])
@pytest.mark.parametrize("p", P4)
def test_disu_parameter_record_any_case(function_tmpdir, p, word):
    """UPARLSTAL reads the PARAMETER record without regard to case (URWORD
    with NCODE 1 converts the word to upper case, parutl7.f:538-539)."""
    text, files, nam_extra, fixed, expected, aux = case(p, "parameter")
    assert text.startswith("PARAMETER ")
    text = word + text[len("PARAMETER") :]
    _, pkg = load_registry(build(function_tmpdir, p, text, files, nam_extra), p)
    check(pkg, p, expected, aux=aux)


@pytest.mark.parametrize("p", P4)
def test_disu_parameter_definition_not_modified(function_tmpdir, p):
    """A parameter activated in several periods, and a PVAL value, scale the
    stored definition once per activation; the definition is not changed."""
    r = ROWS[p]
    text = par_header(p, 2, 4, mxact=4) + f"P1 {p.upper()} 3.0 2\n" + rows_text(r)
    text += f"P2 {p.upper()} 7.0 2\n" + rows_text(r)
    text += itmp(0, 2) + "P1\nP2\n" + itmp(0, 1) + "P1\n" + itmp(0, 2) + "P2\nP1\n"
    nam = build(function_tmpdir, p, text, {"m.pval": "1\nP2 2.0\n"}, "PVAL 23 m.pval\n")
    _, pkg = load_registry(nam, p)
    s1, s2 = scale(p, r, 3.0), scale(p, r, 2.0)
    check(pkg, p, [s1 + s2, s1, s2 + s1])


@pytest.mark.parametrize("p", P4)
def test_disu_parameter_names_as_usgt_reads_them(function_tmpdir, p):
    """URWORD drops the quotes of a name (utl7u1.f:61-65; a quoted name may
    hold a blank) and UPARLSTRP, UINSRP and UPARLSTSUB compare names without
    regard to case as CHARACTER*10 (parutl7.f:566-569, 727-731, 818-832)."""
    r = ROWS[p]
    text = par_header(p, 2, 6, mxact=4)
    text += f"'My P1' {p.upper()} 3.0 2 INSTANCES 2\n"
    text += "'ia'\n" + rows_text(r) + "ib\n" + rows_text(r[::-1])
    text += f"Q123456789A {p.upper()} 2.0 2\n" + rows_text(r)
    text += itmp(0, 2) + "'MY P1' 'IA'\nQ123456789B\n"
    text += itmp(0, 1) + "'my p1' IB\n"
    text += itmp(0, 1) + "'Q123456789' # same first 10 characters\n"
    _, pkg = load_registry(build(function_tmpdir, p, text), p)
    a, b, q = scale(p, r, 3.0), scale(p, r[::-1], 3.0), scale(p, r, 2.0)
    check(pkg, p, [a + q, b, q])


@pytest.mark.parametrize("kw", ["AUX", "AUXILIARY"])
@pytest.mark.parametrize("p", P4)
def test_disu_aux_keywords(function_tmpdir, p, kw):
    """AUX and AUXILIARY declare an auxiliary variable (GWF2xxx7U1AR)."""
    text, files, nam_extra, fixed, expected, aux = case(p, kw.lower())
    _, pkg = load_registry(build(function_tmpdir, p, text), p)
    check(pkg, p, expected, aux=aux)


# ---------------------------------------------------------------------------
# what the fork base loads and the upstream class does not (Gate 1 probe):
# these keep the replacement from going back
# ---------------------------------------------------------------------------


def test_base_only_chd_aux(function_tmpdir):
    text, files, nam_extra, fixed, expected, aux = case("chd", "aux")
    _, pkg = load_registry(build(function_tmpdir, "chd", text), "chd")
    check(pkg, "chd", expected, aux=aux)
    assert "C01" in pkg.dtype.names


def test_base_only_chd_noprint(function_tmpdir):
    text, files, nam_extra, fixed, expected, aux = case("chd", "noprint")
    _, pkg = load_registry(build(function_tmpdir, "chd", text), "chd")
    check(pkg, "chd", expected)
    assert pkg.options == ["NOPRINT"]


def test_base_only_riv_merge_bed_k1(function_tmpdir):
    text = header("riv", opts="MERGE_BED_K1") + itmp(2) + rows_text(ROWS["riv"])
    text += itmp(-1) + itmp(-1)
    _, pkg = load_registry(build(function_tmpdir, "riv", text), "riv")
    check(pkg, "riv", [ROWS["riv"]] * 3)
    assert pkg.options == ["MERGE_BED_K1"]


@pytest.mark.parametrize("p", ["drn", "ghb", "riv"])
def test_base_only_aux_name_case(function_tmpdir, p):
    text, files, nam_extra, fixed, expected, aux = case(p, "aux")
    _, pkg = load_registry(build(function_tmpdir, p, text), p)
    assert pkg.dtype.names[len(PK[p][2]) + 1 :] == ("C01",)
    assert pkg.options == ["AUX C01"]


EXAMPLES = [
    "mfusg_transport/Ex5_Henry/Henry.nam",
    "mfusg_transport/Ex9_PFAS/Tracer/PFAS.nam",
    "mfusg_transport/Ex7_Matrix_Diffusion/Multispecies/USG_Multispecies.nam",
    "mfusg_transport/Ex7_Matrix_Diffusion/SandTank/usg_sand_tank.nam",
]


@pytest.mark.parametrize("nam", EXAMPLES, ids=[Path(n).stem for n in EXAMPLES])
def test_base_only_example_chd_aux(function_tmpdir, example_data_path, nam):
    """CHD with AUX in the DISU transport examples, read independently of
    FloPy (whitespace split of each row)."""
    src = example_data_path / nam
    ws = function_tmpdir / "ws"
    shutil.copytree(src.parent, ws)
    m = MfUsg.load(
        src.name,
        model_ws=str(ws),
        check=False,
        forgive=False,
        load_only=["disu", "bas6", "chd"],
    )
    pkg = m.get_package("CHD")
    entry = next(
        ln.split()
        for ln in (ws / src.name).read_text().splitlines()
        if ln.split() and ln.split()[0].upper() == "CHD"
    )
    lines = [
        ln for ln in (ws / entry[2]).read_text().splitlines() if not ln.startswith("#")
    ]
    hdr = lines[0].split()
    aux = [hdr[i + 1] for i, w in enumerate(hdr) if w.upper() == "AUX"]
    assert aux and pkg.dtype.names[3:] == tuple(aux)
    got = effective(pkg, m.nper)
    i, kper = 1, 0
    while kper < m.nper and i < len(lines):
        n = int(lines[i].split()[0])
        i += 1
        if n >= 0:
            rows = [lines[i + j].split() for j in range(n)]
            i += n
            g = got[kper]
            assert len(g) == n
            for rec, row in zip(g, rows):
                assert int(rec["node"]) == int(row[0]) - 1
                vals = [float(v) for v in row[1 : 3 + len(aux)]]
                got_vals = [float(rec[f]) for f in pkg.dtype.names[1:]]
                np.testing.assert_allclose(got_vals, vals, rtol=1e-6)
        kper += 1


# ---------------------------------------------------------------------------
# structured grid: the replacement classes delegate to the upstream class
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("form", ["parameter", "sfac", "openclose"])
@pytest.mark.parametrize("p", P4)
def test_r001_structured_same_as_upstream_class(function_tmpdir, p, form):
    rows = rows_text(ROWS[p], structured=True)
    files = {}
    if form == "parameter":
        text = par_header(p, 1, 2) + f"P1 {p.upper()} 3.0 2\n" + rows
        text += itmp(0, 1) + "P1\n" + itmp(-1, 1) + "P1\n" + itmp(-1, 1) + "P1\n"
        expected = [scale(p, ROWS[p], 3.0)] * 3
    elif form == "sfac":
        text = header(p) + itmp(2) + "SFAC 2.0\n" + rows + itmp(-1) + itmp(-1)
        expected = [scale(p, ROWS[p], 2.0)] * 3
    else:
        text = header(p) + itmp(2) + "OPEN/CLOSE r.dat\n" + itmp(-1) + itmp(-1)
        files = {"r.dat": rows}
        expected = [ROWS[p]] * 3
    _, pkg = load_registry(build(function_tmpdir / "r", p, text, files, grid="dis"), p)
    nam_u = build(function_tmpdir / "u", p, text, files, grid="dis")
    _, upkg = load_upstream_class(nam_u, p)
    check(pkg, p, expected, structured=True)
    same_data(pkg, upkg, p)


# ---------------------------------------------------------------------------
# round trip, handles, declared limits
# ---------------------------------------------------------------------------

# rows for the four-word file (1-based nodes of a 5-node line)
FW = {
    # CHD cells are not neighbors: flow between two CHD cells is not in the
    # CONSTANT HEAD budget term
    "chd": {"a": [(2, 6.0, 6.0), (5, 5.0, 5.0)], "b": [(5, 16.0, 16.0)],
            "c": [(1, 4.0, 4.0)], "d": [(3, 4.5, 4.5)]},
    "drn": {"a": [(4, 3.0, 0.25), (5, 2.0, 0.5)], "b": [(5, 2.0, 2.0)],
            "c": [(4, 3.0, 0.5)], "d": [(3, 4.0, 1.0)]},
    "ghb": {"a": [(4, 6.0, 0.25), (5, 5.0, 0.5)], "b": [(5, 5.0, 2.0)],
            "c": [(4, 6.0, 0.5)], "d": [(3, 7.0, 1.0)]},
    "riv": {"a": [(4, 8.0, 0.25, 5.0), (5, 7.0, 0.5, 4.0)], "b": [(5, 7.0, 2.0, 4.0)],
            "c": [(4, 8.0, 0.5, 5.0)], "d": [(3, 9.0, 1.0, 6.0)]},
}  # fmt: skip


def four_words(p, sfac3=3.0):
    """PARAMETER (SFAC 0.5 in the definition, value 4.0), OPEN/CLOSE with
    SFAC 2.0 inside (SP1), EXTERNAL with SFAC 0.5 (SP2), inline SFAC (SP3)
    and reuse of the SP3 rows with the parameter (SP4)."""
    r = FW[p]
    cb = " 0" if PK[p][1] else ""
    t = f"# hand {p.upper()}\nPARAMETER 1 1\n 3{cb}\n"
    t += f"P1 {p.upper()} 4.0 1\nSFAC 0.5\n" + rows_text(r["d"])
    t += " 2 0\nOPEN/CLOSE sp1.dat\n"
    t += " 1 1\nEXTERNAL 61\nP1\n"
    t += f" 1 1\nSFAC {sfac3:g}\n" + rows_text(r["c"]) + "P1\n"
    t += " -1 1\nP1\n"
    files = {
        "sp1.dat": "SFAC 2.0\n" + rows_text(r["a"]),
        "ext.dat": "SFAC 0.5\n" + rows_text(r["b"]),
    }
    d = scale(p, r["d"], 2.0)
    c = scale(p, r["c"], sfac3) + d
    expected = [scale(p, r["a"], 2.0), scale(p, r["b"], 0.5) + d, c, c]
    return t, files, expected


def flow_model(ws, p, text, files):
    """DISU line of 5 nodes, 4 steady periods; the package under test is the
    hand-written file; DRN, GHB and RIV get a CHD at node 1."""
    ml = MfUsg(modelname="m", model_ws=str(ws), structured=False, exe_name=USGT_EXE)
    MfUsgDisU(
        ml,
        nodes=5,
        nlay=1,
        njag=13,
        iac=np.array([2, 3, 3, 3, 2]),
        ja=np.array([0, 1, 1, 0, 2, 2, 1, 3, 3, 2, 4, 4, 3]),
        ivsd=0,
        cl12=5.0,
        fahl=10.0,
        area=100.0,
        top=[10.0] * 5,
        bot=[0.0] * 5,
        nper=4,
        perlen=1.0,
        nstp=1,
        steady=True,
    )
    MfUsgBas(ml, ibound=1, strt=10.0)
    MfUsgLpf(ml, laytyp=0, hk=1.0, ipakcb=0)
    MfUsgSms(
        ml, hclose=1e-9, hiclose=1e-11, mxiter=100, iter1=100, nonlinmeth=1, linmeth=1
    )
    MfUsgOc(
        ml, stress_period_data={(k, 0): ["save head", "save budget"] for k in range(4)}
    )
    sel = ["DISU", "BAS6", "LPF", "SMS", "OC"]
    if p != "chd":
        MfUsgChd(ml, stress_period_data={0: [[0, 10.0, 10.0]]})
        sel.append("CHD")
    PK[p][4](ml, filenames=f"hand.{p}")  # NAM entry only
    ml.add_external("ext.dat", 61)
    ml.write_input(SelPackList=sel)
    (Path(ws) / f"hand.{p}").write_text(text)
    for name, content in files.items():
        (Path(ws) / name).write_text(content)
    return Path(ws) / "m.nam"


@pytest.mark.parametrize("p", P4)
def test_disu_four_words_round_trip(function_tmpdir, p):
    """Hand file with PARAMETER, SFAC, OPEN/CLOSE and EXTERNAL and reuse:
    load, write (expanded rows, no controls), reload: same data."""
    text, files, expected = four_words(p)
    nam = flow_model(function_tmpdir / "h", p, text, files)
    m = MfUsg.load(nam.name, model_ws=str(nam.parent), check=False, forgive=False)
    pkg = m.get_package(p.upper())
    check(pkg, p, expected)
    out = function_tmpdir / f"out.{p}"
    pkg.fn_path = str(out)
    pkg.write_file()
    written = out.read_text().upper()
    for word in ("PARAMETER", "SFAC", "OPEN/CLOSE", "EXTERNAL"):
        assert word not in written
    with open(out) as fh:
        again = PK[p][4].load(fh, m, nper=4, ext_unit_dict={})
        assert not fh.closed  # the caller's handle stays open
    check(again, p, expected)


@pytest.mark.parametrize("p", P4)
def test_disu_open_close_quoted_blank_is_a_declared_limit(
    function_tmpdir, monkeypatch, p
):
    """Declared limit D-2. In CHD, DRN, GHB and RIV an OPEN/CLOSE record with
    a quoted name that holds a blank fails with the AssertionError of upstream
    ``ulstrd`` (flopy_io.py:442-455), which cuts the name at the first blank, so
    the message names a file that is not the one in the record. DRT, HFB, QRT
    and SGB do read this form (``parse_open_close``). USG-T 2.8.1 and 2.7.0 read
    it (URWORD); FloPy never writes it. The load fails, adds no package and
    leaves no file open."""
    text = header(p) + itmp(2) + "OPEN/CLOSE 'rows 1.dat'\n" + itmp(-1) + itmp(-1)
    nam = build(function_tmpdir, p, text, {"rows 1.dat": rows_text(ROWS[p])})
    m = MfUsg.load(
        nam.name, model_ws=str(nam.parent), check=False, load_only=["disu", "bas6"]
    )
    fh = open(nam.parent / f"m.{p}")
    try:
        with pytest.raises(AssertionError, match="not found"):
            PK[p][4].load(fh, m, ext_unit_dict={})
        assert not fh.closed
    finally:
        fh.close()
    assert m.get_package(p.upper()) is None
    opened = []
    real_open = open

    def tracking_open(*args, **kwargs):
        handle = real_open(*args, **kwargs)
        opened.append(handle)
        return handle

    monkeypatch.setattr(builtins, "open", tracking_open)
    with pytest.raises(AssertionError, match="not found"):
        PK[p][4].load(str(nam.parent / f"m.{p}"), m, ext_unit_dict={})
    monkeypatch.undo()
    assert opened and all(h.closed for h in opened)
    assert m.get_package(p.upper()) is None


def test_riv_extra_values_warning_inline_rows_only(function_tmpdir):
    """Values after the AUX values are not read by USG-T (ULSTRDU): a warning
    for the stress-period rows read from the RIV file itself. Declared limit:
    the rows of a parameter definition and the rows that come from an
    OPEN/CLOSE file or an EXTERNAL unit are not inspected (no warning); their
    extra values are ignored all the same."""
    r = ROWS["riv"]
    inline = " 1 9.0 0.5 2.0 7\n 3 8.0 0.25 1.0 7\n"
    text = header("riv") + itmp(2) + "SFAC 2.0\n" + inline + itmp(-1)
    text += itmp(2) + "OPEN/CLOSE rows1.dat\n"
    nam = build(function_tmpdir / "a", "riv", text, {"rows1.dat": rows_text(r)})
    with pytest.warns(UserWarning, match="not read by USG-T"):
        _, pkg = load_registry(nam, "riv")
    s = scale("riv", r, 2.0)
    check(pkg, "riv", [s, s, r])
    assert pkg.dtype.names == ("node", "stage", "cond", "rbot")

    text = header("riv") + itmp(2) + "OPEN/CLOSE rows1.dat\n" + itmp(-1) + itmp(-1)
    nam = build(function_tmpdir / "b", "riv", text, {"rows1.dat": inline})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, pkg = load_registry(nam, "riv")
    assert not [w for w in caught if "not read by USG-T" in str(w.message)]
    check(pkg, "riv", [r] * 3)

    text = par_header("riv", 1, 2) + "P1 RIV 2.0 2\n" + inline
    text += itmp(0, 1) + "P1\n" + itmp(-1, 1) + "P1\n" + itmp(-1, 1) + "P1\n"
    nam = build(function_tmpdir / "c", "riv", text)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, pkg = load_registry(nam, "riv")
    assert not [w for w in caught if "not read by USG-T" in str(w.message)]
    check(pkg, "riv", [s] * 3)  # same rows as r, scaled 2.0 by the parameter


# ---------------------------------------------------------------------------
# USG-T runs: hand file and the same file loaded and rewritten by FloPy
# ---------------------------------------------------------------------------

BUDGET_TERM = {
    "chd": "CONSTANT_HEAD",
    "drn": "DRAINS",
    "ghb": "HEAD_DEP_BOUNDS",
    "riv": "RIVER_LEAKAGE",
}


def run_hand(nam):
    success, buff = run_model(
        USGT_EXE, nam.name, model_ws=str(nam.parent), silent=True, report=True
    )
    assert success and any("normal termination" in b.lower() for b in buff)
    return results(nam.parent)


def results(ws):
    lst = (Path(ws) / "m.list").read_text()
    assert "FAILED TO CONVERGE" not in lst.upper()
    hds = HeadUFile(str(Path(ws) / "m.hds"))
    heads = np.array(
        [np.asarray(hds.get_data(kstpkper=(0, k))[0], float) for k in range(4)]
    )
    budget = MfusgListBudget(str(Path(ws) / "m.list")).get_incremental()
    return heads, budget, lst


def rewrite_and_run(nam, ws):
    shutil.copytree(nam.parent, ws)
    m = MfUsg.load(
        nam.name,
        model_ws=str(nam.parent),
        exe_name=USGT_EXE,
        check=False,
        forgive=False,
    )
    m.model_ws = str(ws)
    m.write_input()
    success, buff = m.run_model(silent=True, report=True)
    assert success and any("normal termination" in b.lower() for b in buff)
    return results(ws)


def factors(lst):
    return [float(v) for v in re.findall(r"LIST SCALING FACTOR=\s*(\S+)", lst)]


@requires_usgt
@pytest.mark.parametrize("p", P4)
def test_usgt_exe_disu_four_words_hand_equals_flopy(function_tmpdir, p):
    text, files, _ = four_words(p)
    nam = flow_model(function_tmpdir / "h", p, text, files)
    heads_h, bud_h, lst_h = run_hand(nam)
    # the engine read the four SFAC records of the hand file
    assert sorted(factors(lst_h)) == [0.5, 0.5, 2.0, 3.0]
    heads_f, bud_f, lst_f = rewrite_and_run(nam, function_tmpdir / "f")
    assert factors(lst_f) == []  # FloPy writes expanded rows
    np.testing.assert_allclose(heads_f, heads_h, rtol=0, atol=1e-6)
    term = BUDGET_TERM[p]
    for name in (f"{term}_IN", f"{term}_OUT"):
        np.testing.assert_allclose(bud_f[name], bud_h[name], rtol=1e-6, atol=1e-6)
    assert np.any(np.abs(bud_h[f"{term}_IN"]) + np.abs(bud_h[f"{term}_OUT"]) > 0)


@requires_usgt
@pytest.mark.parametrize("p", P4)
def test_usgt_exe_disu_sfac_changes_the_result(function_tmpdir, p):
    text, files, _ = four_words(p)
    base, _, _ = run_hand(flow_model(function_tmpdir / "a", p, text, files))
    text6, files6, _ = four_words(p, sfac3=6.0)
    nam6 = flow_model(function_tmpdir / "b", p, text6, files6)
    heads6, _, lst6 = run_hand(nam6)
    assert sorted(factors(lst6)) == [0.5, 0.5, 2.0, 6.0]
    np.testing.assert_array_equal(heads6[:2], base[:2])  # SP1-SP2 unchanged
    assert np.max(np.abs(heads6[2] - base[2])) > 1e-3  # SP3 follows SFAC
    heads_f, _, _ = rewrite_and_run(nam6, function_tmpdir / "f")
    np.testing.assert_allclose(heads_f, heads6, rtol=0, atol=1e-6)
