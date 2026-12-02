"""MfUsgBct per-species data of immobile components and A-W_ADSORB block
(USG-T 2.8.1 glo2btnu1.f and gwt2aw_adsorb.f).

Contract, from the two readers SGWT2BCT1S (structured, lines 849-1469) and
SGWT2BCT1G (unstructured, lines 1471-2032); line numbers are 2.8.1
(structured / unstructured):

- The species loop runs over all NTCOMP components (1146 / 1732): the mobile
  species, the temperature (IHEAT=1; only its CONC, 1150 / 1736) and the
  immobile components. Each mobile species and each immobile component reads,
  in this order, its CHAINDECAY data (1157-1196 / 1743-1781), its A-W data
  (AW_ADSORB1RP2, 1200 / 1784), ADSORB and FLICH (1205-1234 / 1789-1814), the
  zero-order and first-order decay arrays (1262-1429 / 1840-1993) and its
  CONC (1433 / 1997), which is IMCONC for an immobile component.
- MfUsgBct keeps the per-species lists in positions 0..mcomp-1 (mobile) and
  mcomp..mcomp+imcomp-1 (immobile). JPARENT holds component numbers of the
  engine: mobile 1..mcomp, temperature mcomp+1 (IHEAT=1), immobile after it.
- USG-T 2.7.0 reads only CONC for immobile components: the per-species data
  of immobile components are 2.8.1 input (probe S3 of lane O4-C2), so the
  engine tests with them run with 2.8.1 only.

Expected files are written by hand from this contract, never by the FloPy
writer, and are read back with the small reader below. Engine tests
(requires_usgt) compare a FloPy file with a hand-written file on the same model.
"""

import io
import re
import struct
from pathlib import Path

import numpy as np
import pytest

from autotest.usgt_exe import USGT_EXE, requires_usgt
from flopy.mfusg import (
    MfUsg,
    MfUsgBas,
    MfUsgBct,
    MfUsgDisU,
    MfUsgLpf,
    MfUsgOc,
    MfUsgSms,
)
from flopy.modflow import ModflowDis

PRS, BULK, CONC, IMCONC = 0.21, 1.61, 21.0, 41.0
HEAT = {
    "iheat": 1,
    "htcondw": 0.58,
    "rhow": 1000.0,
    "htcapw": 4200.0,
    "htcaps": 51.0,
    "htconds": 52.0,
    "heat": 31.0,
}
HEAT_LINE = " 0.58 1000.0 4200.0\n"
SENTINEL = "SENTINEL BCT FILE\n"


def _model(ws, name="m", structured=True):
    """MfUsg with a 1-layer, 3-cell DIS (or DISU) grid and BAS, free format."""
    ml = MfUsg(modelname=name, model_ws=str(ws), structured=structured)
    if structured:
        ModflowDis(ml, nlay=1, nrow=1, ncol=3, nper=1, steady=True)
    else:
        MfUsgDisU(
            ml,
            nodes=3,
            nlay=1,
            njag=3,
            iac=np.ones(3, dtype=int),
            ja=np.arange(1, 4),
            cl12=np.ones(3),
            fahl=np.ones(3),
            area=1.0,
            top=[0.0] * 3,
            bot=[-1.0] * 3,
        )
    MfUsgBas(ml, ibound=1, strt=1.0)
    ml.free_format_input = True
    return ml


def _bct(ml, **kw):
    base = {"mcomp": 1, "itvd": 0, "idisp": 0, "prsity": PRS, "conc": CONC}
    return MfUsgBct(ml, **{**base, **kw})


def _head(mcomp=1, iadsorb=0, izod=0, ifod=0, iheat=0, imcomp=0, opts=""):
    """Hand-written item 1 (options on the same record)."""
    return (
        f" 1 0 {mcomp} 1 0 {iadsorb} 0 -999.0 1.0e-6 0 0 0.0"
        f" {izod} {ifod} 0 {iheat} {imcomp} 0 0{opts}\n"
    )


def _consts(*values):
    return "".join(f"CONSTANT {v}\n" for v in values)


def _parse(text):
    """Item 1 and the records that follow, in file order (no FloPy reader).

    CONSTANT records give one value, INTERNAL records the values of the next
    line (times CNSTNT; one value counts as a CONSTANT), any other record its
    numbers.
    """
    lines = [
        ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")
    ]
    t = lines[0].split()
    out = [[float(v) for v in t[:19]], [v.upper() for v in t[19:]]]
    i = 1
    while i < len(lines):
        t = lines[i].split()
        key = t[0].upper()
        if key == "CONSTANT":
            out.append(round(float(t[1]), 5))
        elif key == "INTERNAL":
            i += 1
            c = float(t[1])
            values = [round(c * float(v), 5) for v in lines[i].split()]
            out.append(values[0] if len(values) == 1 else ("internal", values))
        else:
            out.append(("record", [round(float(v), 5) for v in t]))
        i += 1
    return out


def _written(bct, ws, name="written.bct"):
    bct.fn_path = str(Path(ws) / name)
    bct.write_file()
    return Path(bct.fn_path).read_text()


def _hand(ws, text, name="hand.bct"):
    p = Path(ws) / name
    p.write_text("# hand-written BCT\n" + text)
    return str(p)


def _value(arr):
    """Values of a Util2d (JPARENT, STOTIO) or the value of a per-layer list
    of constant Util2d."""
    if isinstance(arr, list):
        return [round(float(arr[0].array.mean()), 5)]
    return [round(float(v), 5) for v in np.ravel(arr.array)]


def _state(ml):
    return (
        [type(p).__name__ for p in ml.packagelist],
        (ml.itrnsp, ml.mcomp, ml.iheat, ml.imcomp),
    )


# ------------------------------------------------- immobile per-species data

# name: (grids, FloPy arguments, hand-written records after item 1,
#        expected values {attribute: [value of each position]})
IMM = {
    "iadsorb1": (
        ("dis", "disu"),
        {"iadsorb": 1, "bulkd": BULK, "adsorb": [1.1, 1.2]},
        _head(iadsorb=1, imcomp=1) + _consts(PRS, BULK, 1.1, CONC, 1.2, IMCONC),
        {"adsorb": [1.1, 1.2]},
    ),
    "iadsorb2": (
        ("dis", "disu"),
        {"iadsorb": 2, "bulkd": BULK, "adsorb": [1.1, 1.2], "flich": [0.71, 0.72]},
        _head(iadsorb=2, imcomp=1)
        + _consts(PRS, BULK, 1.1, 0.71, CONC, 1.2, 0.72, IMCONC),
        {"adsorb": [1.1, 1.2], "flich": [0.71, 0.72]},
    ),
    "izod1": (
        ("dis", "disu"),
        {"izod": 1, "zodrw": [3.1, 3.2]},
        _head(izod=1, imcomp=1) + _consts(PRS, 3.1, CONC, 3.2, IMCONC),
        {"zodrw": [3.1, 3.2]},
    ),
    "ifod1": (
        ("dis", "disu"),
        {"ifod": 1, "fodrw": [4.1, 4.2]},
        _head(ifod=1, imcomp=1) + _consts(PRS, 4.1, CONC, 4.2, IMCONC),
        {"fodrw": [4.1, 4.2]},
    ),
    "izod3_ifod3": (
        ("dis", "disu"),
        {
            "iadsorb": 1,
            "bulkd": BULK,
            "adsorb": [1.1, 1.2],
            "izod": 3,
            "zodrw": [3.1, 3.2],
            "zodrs": [3.3, 3.4],
            "ifod": 3,
            "fodrw": [4.1, 4.2],
            "fodrs": [4.3, 4.4],
        },
        _head(iadsorb=1, izod=3, ifod=3, imcomp=1)
        + _consts(PRS, BULK)
        + _consts(1.1, 3.1, 3.3, 4.1, 4.3, CONC)
        + _consts(1.2, 3.2, 3.4, 4.2, 4.4, IMCONC),
        {"zodrs": [3.3, 3.4], "fodrs": [4.3, 4.4]},
    ),
    "izod2": (
        ("dis", "disu"),
        {
            "iadsorb": 1,
            "bulkd": BULK,
            "adsorb": [1.1, 1.2],
            "izod": 2,
            "zodrs": [3.3, 3.4],
        },
        _head(iadsorb=1, izod=2, imcomp=1)
        + _consts(PRS, BULK, 1.1, 3.3, CONC, 1.2, 3.4, IMCONC),
        {"zodrs": [3.3, 3.4]},
    ),
    "ifod2": (
        ("dis", "disu"),
        {
            "iadsorb": 1,
            "bulkd": BULK,
            "adsorb": [1.1, 1.2],
            "ifod": 2,
            "fodrs": [4.3, 4.4],
        },
        _head(iadsorb=1, ifod=2, imcomp=1)
        + _consts(PRS, BULK, 1.1, 4.3, CONC, 1.2, 4.4, IMCONC),
        {"fodrs": [4.3, 4.4]},
    ),
    "two_two": (
        ("dis", "disu"),
        {
            "mcomp": 2,
            "imcomp": 2,
            "iadsorb": 1,
            "bulkd": BULK,
            "adsorb": [1.1, 1.2, 1.3, 1.4],
            "conc": [CONC, 22.0],
            "imconc": [IMCONC, 42.0],
        },
        _head(mcomp=2, iadsorb=1, imcomp=2)
        + _consts(PRS, BULK, 1.1, CONC, 1.2, 22.0, 1.3, IMCONC, 1.4, 42.0),
        {"adsorb": [1.1, 1.2, 1.3, 1.4]},
    ),
    "heat_ifod1": (
        ("disu",),
        {**HEAT, "bulkd": BULK, "ifod": 1, "fodrw": [4.1, 4.2]},
        _head(ifod=1, iheat=1, imcomp=1)
        + HEAT_LINE
        + _consts(PRS, BULK, 51.0, 52.0, 4.1, CONC, 31.0, 4.2, IMCONC),
        {"fodrw": [4.1, 4.2]},
    ),
    "chaindecay": (
        ("disu",),
        {
            "chaindecay": True,
            "nparent": [1, 1],
            "jparent": [[2], [1]],
            "stotio": [[0.5], [0.6]],
            "ifod": 1,
            "fodrw": [4.1, 4.2],
        },
        _head(ifod=1, imcomp=1, opts=" CHAINDECAY")
        + _consts(PRS)
        + " 1\n"
        + _consts(2, 0.5, 4.1, CONC)
        + " 1\n"
        + _consts(1, 0.6, 4.2, IMCONC),
        {"nparent": [1, 1], "jparent": [[2.0], [1.0]], "stotio": [[0.5], [0.6]]},
    ),
    "chaindecay_spatialreact": (
        ("disu",),
        {
            "chaindecay": True,
            "spatialreact": True,
            "nparent": [1, 0],
            "jparent": [[2], 0],
            "sptlrct": [[0.8], 0],
        },
        _head(imcomp=1, opts=" CHAINDECAY SPATIALREACT")
        + _consts(PRS)
        + " 1\n"
        + _consts(2, 0.8, CONC)
        + " 0\n"
        + _consts(IMCONC),
        {"nparent": [1, 0], "jparent": [[2.0], None]},
    ),
    "heat_chaindecay": (
        ("disu",),
        {
            **HEAT,
            "bulkd": BULK,
            "chaindecay": True,
            "nparent": [1, 2],
            "jparent": [[3], [1, 2]],
            "stotio": [[0.5], [0.6, 0.7]],
        },
        _head(iheat=1, imcomp=1, opts=" CHAINDECAY")
        + HEAT_LINE
        + _consts(PRS, BULK, 51.0, 52.0)
        + " 1\n"
        + _consts(3, 0.5, CONC, 31.0)
        + " 2\nINTERNAL 1 (FREE) -1\n 1 2\nINTERNAL 1.0 (FREE) -1\n 0.6 0.7\n"
        + _consts(IMCONC),
        {"nparent": [1, 2], "jparent": [[3.0], [1.0, 2.0]]},
    ),
}
IMM_IDS = [(c, g) for c, v in IMM.items() for g in v[0]]


def _imm_kw(case):
    kw = dict(IMM[case][1])
    kw.setdefault("imcomp", 1)
    kw.setdefault("imconc", IMCONC)
    return kw


@pytest.mark.parametrize("case, grid", IMM_IDS, ids=[f"{c}-{g}" for c, g in IMM_IDS])
def test_b3_imcomp_species_written(function_tmpdir, case, grid):
    """FloPy writes the immobile per-species data where 2.8.1 reads them."""
    ml = _model(function_tmpdir, structured=grid == "dis")
    bct = _bct(ml, **_imm_kw(case))
    assert _parse(_written(bct, function_tmpdir)) == _parse(IMM[case][2])


@pytest.mark.parametrize("case, grid", IMM_IDS, ids=[f"{c}-{g}" for c, g in IMM_IDS])
def test_b3_imcomp_species_loaded(function_tmpdir, case, grid):
    """A hand-written 2.8.1 file loads by position and is written back unchanged."""
    ml = _model(function_tmpdir, structured=grid == "dis")
    bct = MfUsgBct.load(_hand(function_tmpdir, IMM[case][2]), ml)
    kw = _imm_kw(case)
    ns = kw.get("mcomp", 1) + kw["imcomp"]
    assert (ml.mcomp, ml.imcomp) == (kw.get("mcomp", 1), kw["imcomp"])
    for name, values in IMM[case][3].items():
        got = getattr(bct, name)
        assert len(got) == ns, name
        if name == "nparent":
            assert list(got) == values
            continue
        for pos, value in enumerate(values):
            if value is None:
                assert got[pos] == 0, (name, pos)
            elif isinstance(value, list):
                assert _value(got[pos]) == value, (name, pos)
            else:
                assert _value(got[pos]) == [value], (name, pos)
    assert _value(bct.imconc[-1]) == [42.0 if kw["imcomp"] == 2 else IMCONC]
    assert _parse(_written(bct, function_tmpdir, "rewritten.bct")) == _parse(
        IMM[case][2]
    )


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"iadsorb": 1, "bulkd": BULK, "adsorb": [1.1]}, "adsorb has 1 values"),
        ({"ifod": 1, "fodrw": [4.1]}, "fodrw has 1 values"),
        (
            {"chaindecay": True, "nparent": [0], "jparent": [0], "stotio": [0]},
            "nparent has 1 values for mcomp \\+ imcomp=2",
        ),
    ],
    ids=["adsorb", "fodrw", "nparent"],
)
def test_b3_imcomp_species_short_list_rejected(function_tmpdir, kw, match):
    """A per-species list without the immobile positions: ValueError, model kept."""
    ml = _model(function_tmpdir, structured=False)
    before = _state(ml)
    with pytest.raises(ValueError, match=match):
        _bct(ml, imcomp=1, imconc=IMCONC, **kw)
    assert _state(ml) == before


def test_b3_short_list_rejected_without_immobile(function_tmpdir):
    """The same check with imcomp=0 (formerly an IndexError)."""
    ml = _model(function_tmpdir)
    with pytest.raises(ValueError, match="adsorb has 1 values for 2 components"):
        _bct(ml, mcomp=2, conc=CONC, iadsorb=1, bulkd=BULK, adsorb=[1.1])


def _chain(nparent, jparent, **kw):
    stotio = [[0.5] * n if n else 0 for n in nparent]
    return {
        "chaindecay": True,
        "nparent": nparent,
        "jparent": jparent,
        "stotio": stotio,
        **kw,
    }


@pytest.mark.parametrize(
    "kw",
    [
        _chain([1, 0], [[2], 0]),  # immobile parent of the mobile species
        _chain([0, 1], [0, [1]]),  # mobile parent of the immobile component
        _chain([2, 0], [[1, 2], 0]),  # nparent up to NTCOMP
        _chain([1, 1], [[2], [3]], **HEAT, bulkd=BULK),  # temperature is 2
        _chain([3, 0], [[1, 2, 3], 0], **HEAT, bulkd=BULK),
    ],
    ids=["immobile_parent", "mobile_parent", "nparent_ntcomp", "heat_3", "heat_n3"],
)
def test_b3_chaindecay_parents_accepted(function_tmpdir, kw):
    """JPARENT holds engine component numbers 1..NTCOMP with imcomp > 0."""
    ml = _model(function_tmpdir, structured=False)
    bct = _bct(ml, imcomp=1, imconc=IMCONC, **kw)
    assert len(bct.nparent) == 2 and len(bct.jparent) == 2
    _written(bct, function_tmpdir)


@pytest.mark.parametrize(
    "kw, match",
    [
        (_chain([1, 0], [[3], 0]), "jparent of component 1 .* 1 to ntcomp=2"),
        (_chain([1, 0], [[0], 0]), "jparent of component 1 .* 1 to ntcomp=2"),
        (_chain([0, 3], [0, [1, 2, 2]]), "nparent of component 2 .* 0 to ntcomp=2"),
        (
            _chain([1, 0], [[4], 0], **HEAT, bulkd=BULK),
            "jparent of component 1 .* 1 to ntcomp=3",
        ),
    ],
    ids=["jparent_above", "jparent_zero", "nparent_above", "heat_jparent_above"],
)
def test_b3_chaindecay_parents_rejected(function_tmpdir, kw, match):
    ml = _model(function_tmpdir, structured=False)
    before = _state(ml)
    with pytest.raises(ValueError, match=match):
        _bct(ml, imcomp=1, imconc=IMCONC, **kw)
    assert _state(ml) == before


def test_b3_chaindecay_domain_without_immobile_unchanged(function_tmpdir):
    """With imcomp=0 the domain stays 1..mcomp, also with IHEAT=1 (control)."""
    ml = _model(function_tmpdir, structured=False)
    with pytest.raises(ValueError, match="1 to mcomp=1"):
        _bct(ml, **_chain([1], [[2]], **HEAT, bulkd=BULK))
    with pytest.raises(ValueError, match="0 to mcomp=1"):
        _bct(ml, **_chain([2], [[1, 1]]))


def test_b3_structured_chaindecay_warning_immobile(function_tmpdir):
    """The structured JPARENT warning also applies to an immobile component."""
    ml = _model(function_tmpdir)
    bct = _bct(ml, imcomp=1, imconc=IMCONC, **_chain([0, 1], [0, [1]]))
    with pytest.warns(UserWarning, match="segmentation fault"):
        _written(bct, function_tmpdir)


def _set(**values):
    def change(bct):
        for name, value in values.items():
            setattr(bct, name, value)

    return change


def _drop_immobile(name):
    def change(bct):
        setattr(bct, name, getattr(bct, name)[:1])

    return change


@pytest.mark.parametrize(
    "kw, change, exc, match",
    [
        ({}, _set(iadsorb=1), ValueError, "bulkd, adsorb not built"),
        ({}, _set(izod=1), ValueError, "zodrw not built"),
        (
            {"iadsorb": 1, "bulkd": BULK, "adsorb": [1.1, 1.2]},
            _drop_immobile("adsorb"),
            ValueError,
            "adsorb has 1 components for mcomp \\+ imcomp=2",
        ),
        (
            {"ifod": 1, "fodrw": [4.1, 4.2]},
            _drop_immobile("fodrw"),
            ValueError,
            "fodrw has 1 components for mcomp \\+ imcomp=2",
        ),
        (
            {"aw_adsorb": None},
            _set(aw_adsorb=1, iarea_fn=1, ikawi_fn=1),
            NotImplementedError,
            "A-W_ADSORB",
        ),
    ],
    ids=["iadsorb", "izod", "adsorb_short", "fodrw_short", "aw"],
)
@pytest.mark.parametrize("target", ["file", "handle"])
def test_b3_write_rejects_immobile_changes(
    function_tmpdir, target, kw, change, exc, match
):
    """Changes after construction: rejected before anything is written."""
    ml = _model(function_tmpdir, structured=False)
    bct = _bct(ml, imcomp=1, imconc=IMCONC, **kw)
    bct.fn_path = str(function_tmpdir / "keep.bct")
    Path(bct.fn_path).write_text(SENTINEL)
    change(bct)
    handle = io.StringIO() if target == "handle" else None
    with pytest.raises(exc, match=match):
        bct.write_file(f=handle)
    assert Path(bct.fn_path).read_text() == SENTINEL
    if handle is not None:
        assert handle.getvalue() == ""


# ------------------------------------- CLN + SPATIALREACT with immobile parents
# SGWT2BCT1CLN reads SPTLRCT of the CLN nodes for the first MCOMP parents only
# (glo2btnu1.f :2107-2118); GWT2BCT1GEN uses one per parent (:3932-3939) and
# SPTLRCT is not initialized (:418-422). With nparent > mcomp (immobile
# parents) the CLN results of 2.8.1 depend on the order of the parents (probe
# S5 of lane O4-C2). MfUsgBct rejects it on write, when a CLN package exists.


def _cln_bct(ws, nparent=2, spatialreact=True):
    """5-node DISU of test_usgt_cln_transport with MCOMP=1, IMCOMP=2 and the
    second component with nparent parents (the mobile 1, then the immobile 3)."""
    from autotest.test_usgt_cln_transport import BCT_KW, _model

    ml = _model(ws)
    jparent = [1, 3][:nparent]
    chain = {"chaindecay": True, "nparent": [0, nparent, 0]}
    chain["jparent"] = [0, jparent, 0]
    if spatialreact:
        chain.update(spatialreact=True, sptlrct=[0, [0.5] * nparent, 0])
    else:
        chain["stotio"] = [0, [0.5] * nparent, 0]
    bct = MfUsgBct(ml, **{**BCT_KW, "imcomp": 2, "imconc": [0.0, 7.0], **chain})
    return ml, bct


def _add_cln(ml):
    from autotest.test_usgt_cln_transport import _cln

    sptlrct = [0.0, 0.8, 0.0] if ml.get_package("BCT").spatialreact else None
    kw = {"sptlrct": sptlrct} if sptlrct else {}
    return _cln(ml, conc=[5.0, 0.0, 7.0], **kw)


@pytest.mark.parametrize("target", ["file", "handle"])
def test_b3_cln_spatialreact_immobile_parents_rejected(function_tmpdir, target):
    """Rejected on write, before the file or the handle receives anything,
    also when the CLN package is added after the BCT package was built."""
    ml, bct = _cln_bct(function_tmpdir)
    _add_cln(ml)
    bct.fn_path = str(function_tmpdir / "keep.bct")
    Path(bct.fn_path).write_text(SENTINEL)
    handle = io.StringIO() if target == "handle" else None
    with pytest.raises(NotImplementedError, match="SPTLRCT of the CLN nodes"):
        bct.write_file(f=handle)
    assert Path(bct.fn_path).read_text() == SENTINEL
    if handle is not None:
        assert handle.getvalue() == ""


@pytest.mark.parametrize(
    "case",
    ["without_cln", "nparent_le_mcomp", "stotio"],
)
def test_b3_cln_spatialreact_immobile_parents_allowed(function_tmpdir, case):
    """Not rejected: without CLN, with nparent <= mcomp, and without
    SPATIALREACT (the CLN reader reads no STOTIO)."""
    nparent = 1 if case == "nparent_le_mcomp" else 2
    ml, bct = _cln_bct(function_tmpdir, nparent, spatialreact=case != "stotio")
    if case != "without_cln":
        _add_cln(ml)
    _written(bct, function_tmpdir)


# ------------------------------- warning: immobile per-species data are 2.8.1
# USG-T 2.7.0 reads only CONC for an immobile component and reads these files
# out of order without an error (probe S3 of lane O4-C2).


def _warnings_270(bct, ws):
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _written(bct, ws)
    return [w for w in caught if "USG-T 2.7.0 reads only" in str(w.message)]


# one per-species datum alone: CHAINDECAY (NPARENT is read for the immobile
# component even when it is 0) and first-order decay in water
WARN_ONLY = {
    "chaindecay_only": {
        "chaindecay": True,
        "nparent": [0, 0],
        "jparent": [0, 0],
        "stotio": [0, 0],
    },
    "ifod1_only": {"ifod": 1, "fodrw": [4.1, 4.2]},
}


@pytest.mark.parametrize(
    "case",
    ["iadsorb1", "izod1", "ifod2", "chaindecay", "chaindecay_only", "ifod1_only"],
)
def test_b3_immobile_species_data_warn(function_tmpdir, case):
    """One UserWarning per write when immobile per-species data are written."""
    ml = _model(function_tmpdir, structured=False)
    if case in WARN_ONLY:
        kw = {**WARN_ONLY[case], "imcomp": 1, "imconc": IMCONC}
    else:
        kw = _imm_kw(case)
    bct = _bct(ml, **kw)
    got = _warnings_270(bct, function_tmpdir)
    assert len(got) == 1 and got[0].category is UserWarning


@pytest.mark.parametrize(
    "kw",
    [
        {"iadsorb": 1, "bulkd": BULK, "adsorb": 1.1, "ifod": 1, "fodrw": 4.1},
        {"imcomp": 1, "imconc": IMCONC},
        {"imcomp": 1, "imconc": IMCONC, "izod": 2, "ifod": 2},
    ],
    ids=["imcomp0", "imcomp1_no_species_data", "imcomp1_izod2_without_iadsorb"],
)
def test_b3_immobile_species_data_no_warning(function_tmpdir, kw):
    """No warning without immobile components or without per-species data
    (IZOD=2 and IFOD=2 read nothing without IADSORB)."""
    ml = _model(function_tmpdir, structured=False)
    assert _warnings_270(_bct(ml, **kw), function_tmpdir) == []


# ------------------------------------------------------------ engine (requires_usgt)


def _records(data, structured):
    """[(text, values)] of a single-precision CON file, in file order."""
    out, off = [], 0
    while off + 44 <= len(data):
        text = data[off + 16 : off + 32].decode().strip()
        a, b, _ = struct.unpack_from("<iii", data, off + 32)
        n = a * b if structured else b - a + 1
        out.append((text, np.array(struct.unpack_from(f"<{n}f", data, off + 44))))
        off += 44 + 4 * n
    return out


def _eng_run(ws, structured=False, bct_kw=None, hand=None, hand_imcomp=1):
    """Run a 5-cell, 1-layer model (DISU or DIS) without flow; BCT from FloPy
    (bct_kw) or hand-written (with hand_imcomp immobile components). Returns
    (normal termination, CON records, engine version (major, minor))."""
    ml = MfUsg(
        modelname="m", model_ws=str(ws), structured=structured, exe_name=USGT_EXE
    )
    time = {"nper": 1, "perlen": 10.0, "nstp": 2, "steady": False}
    if structured:
        ModflowDis(
            ml, nlay=1, nrow=1, ncol=5, delr=10.0, delc=10.0, top=10.0, botm=0.0, **time
        )
    else:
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
            **time,
        )
    MfUsgBas(ml, ibound=1, strt=9.5)
    MfUsgLpf(ml, laytyp=0, hk=1.0, ss=1.0e-3)
    MfUsgSms(ml, linmeth=1)
    kw = {"prsity": 0.2, "idisp": 1, "dl": 0.0, "dt": 0.0, "conc": 10.0}
    if hand is not None and hand_imcomp:
        kw.update({"imcomp": hand_imcomp, "imconc": 0.0})  # only for the counts
    bct = MfUsgBct(ml, **{**kw, **(bct_kw or {})})
    MfUsgOc(ml, stress_period_data={(0, 1): ["save head", "save concentration"]})
    if hand is None:
        ml.write_input()
    else:
        ml.write_input(
            SelPackList=[p.name[0] for p in ml.packagelist if p.name[0] != "BCT"]
        )
        Path(bct.fn_path).write_text("# hand-written BCT\n" + hand)
    success, buff = ml.run_model(silent=True, report=True)
    ok = success and any("normal termination" in b.lower() for b in buff)
    lst = (Path(ml.model_ws) / "m.list").read_text(errors="replace")
    major, minor = re.search(r"USG-TRANSPORT VERSION\s+(\d+)\.(\d+)", lst).groups()
    con = Path(ml.model_ws) / "m.con"
    recs = _records(con.read_bytes(), structured) if ok else None
    return ok, recs, (int(major), int(minor))


def _last(recs, ncomp):
    """Last record of each of the ncomp components (they are written in turn)."""
    return [values for _, values in recs[-ncomp:]]


def _skip_before_281(version):
    if version < (2, 8):
        pytest.skip(
            "USG-T before 2.8 reads only CONC for immobile components "
            "(per-species data of immobile components are 2.8.1 input)"
        )


def _eng_head(iadsorb=0, ifod=0, imcomp=1, opts=""):
    return (
        f" 1 0 1 1 1 {iadsorb} 0 -999.0 1.0e-6 1 0 0.0 0 {ifod} 0 0"
        f" {imcomp} 0 0{opts}\n"
    )


def _eng_grid(structured, iadsorb):
    # PRSITY, [BULKD], [ANGLEX on DISU], DL, DT
    values = [0.2] + ([1.6] if iadsorb else []) + ([] if structured else [0.0])
    return _consts(*values, 0.0, 0.0)


def _eng_imm(ads=0.7, fod=0.03):
    return {
        "imcomp": 1,
        "imconc": 5.0,
        "iadsorb": 1,
        "bulkd": 1.6,
        "adsorb": [0.5, ads],
        "ifod": 1,
        "fodrw": [0.05, fod],
    }


def _eng_imm_hand(structured, ads=0.7, fod=0.03):
    return (
        _eng_head(iadsorb=1, ifod=1)
        + _eng_grid(structured, 1)
        + _consts(0.5, 0.05, 10.0)
        + _consts(ads, fod, 5.0)
    )


@requires_usgt
@pytest.mark.parametrize("structured", [False, True], ids=["disu", "dis"])
def test_b3_engine_imcomp_adsorb_decay_flopy_equals_hand(function_tmpdir, structured):
    """ADSORB and FODRW of an immobile component: FloPy file = hand-written file."""
    hand = _eng_run(
        function_tmpdir / "hand", structured, hand=_eng_imm_hand(structured)
    )
    _skip_before_281(hand[2])
    flopy = _eng_run(function_tmpdir / "flopy", structured, _eng_imm())
    assert hand[0], "hand-written file did not run"
    assert flopy[0]
    for a, b in zip(_last(flopy[1], 2), _last(hand[1], 2)):
        assert np.array_equal(a, b)


@requires_usgt
@pytest.mark.parametrize("structured", [False, True], ids=["disu", "dis"])
def test_b3_engine_imcomp_adsorb_decay_sensitivity(function_tmpdir, structured):
    """The immobile ADSORB and FODRW change the immobile result only."""
    runs = {"ref": {}, "ads": {"ads": 0.1}, "fod": {"fod": 0.09}}
    out = {
        k: _eng_run(function_tmpdir / k, structured, _eng_imm(**v))
        for k, v in runs.items()
    }
    _skip_before_281(out["ref"][2])
    assert all(ok for ok, _, _ in out.values())
    last = {k: _last(v[1], 2) for k, v in out.items()}
    assert np.all(last["ref"][1] < 5.0 - 1e-3)  # the immobile component decays
    for k in ("ads", "fod"):
        assert np.array_equal(last[k][0], last["ref"][0]), k
        assert np.all(np.abs(last[k][1] - last["ref"][1]) > 1e-3), k


def _eng_chain(stotio=0.5):
    return {
        "imcomp": 1,
        "imconc": 5.0,
        "conc": 0.0,
        "ifod": 1,
        "fodrw": [0.05, 0.03],
        "chaindecay": True,
        "nparent": [1, 0],
        "jparent": [[2], 0],
        "stotio": [[stotio], 0],
    }


@requires_usgt
def test_b3_engine_imcomp_chaindecay_flopy_equals_hand(function_tmpdir):
    """Immobile parent of the mobile species (DISU; structured JPARENT stops)."""
    head = _eng_head(ifod=1, opts=" CHAINDECAY") + _eng_grid(False, 0)
    hand = head + " 1\n" + _consts(2, 0.5, 0.05, 0.0) + " 0\n" + _consts(0.03, 5.0)
    rh = _eng_run(function_tmpdir / "hand", hand=hand)
    _skip_before_281(rh[2])
    rf = _eng_run(function_tmpdir / "flopy", bct_kw=_eng_chain())
    assert rh[0], "hand-written file did not run"
    assert rf[0]
    for a, b in zip(_last(rf[1], 2), _last(rh[1], 2)):
        assert np.array_equal(a, b)
    assert np.all(_last(rh[1], 2)[0] > 1e-3)  # generated from the immobile parent


@requires_usgt
def test_b3_engine_imcomp_chaindecay_sensitivity(function_tmpdir):
    out = {
        k: _eng_run(function_tmpdir / k, bct_kw=_eng_chain(v))
        for k, v in {"ref": 0.5, "stotio": 0.9}.items()
    }
    _skip_before_281(out["ref"][2])
    assert all(ok for ok, _, _ in out.values())
    a, b = _last(out["ref"][1], 2), _last(out["stotio"][1], 2)
    assert np.all(b[0] > a[0] + 1e-3)  # more of the parent goes to the species
    assert np.array_equal(a[1], b[1])  # the parent itself is unchanged


# ----------------------------------------------------------------- A-W_ADSORB
# Contract (gwt2aw_adsorb.f 2.8.1): AW_ADSORB1AL, after the IHEAT record and
# before ICBUND: with IAREA_FN=5 or IKAWI_FN=4 a record NAZONES NATABROWS and
# the zone map IAWIZONMAP of all nodes (23-30); with IKAWI_FN=3 a record
# SIGMA_RT (61-67); with IAREA_FN=5 NAZONES tables of NATABROWS rows
# (saturation, area) (75-86). AW_ADSORB1RP1, after the heat arrays: AWAMAX
# (IAREA_FN=1), X2, X1, X0 (4) or GRAIN_DIA (2) (92-243). AW_ADSORB1RP2, per
# species: ALANG_AW and BLANG_AW unless IKAWI_FN=4 (263-310), with IKAWI_FN=4
# NAZONES tables of NATABROWS rows (concentration, K_AW) (335-346).
# IAREA_FN=3 stops USG-T (glo2btnu1.f 119-122; probe S2 of lane O4-C2).

AWV = {
    "awamax": 7.1,
    "grain_dia": 0.05,
    "awarea_x2": 0.1,
    "awarea_x1": 0.2,
    "awarea_x0": 0.3,
}
ZMAP = [1, 2, 1]
AREA_TAB = [[[0.0, 5.0], [1.0, 7.0]], [[0.0, 6.0], [1.0, 8.0]]]
KAWI = [
    [[[0.0, 0.5], [10.0, 0.25]], [[0.0, 0.6], [10.0, 0.3]]],
    [[[0.0, 1.5], [10.0, 1.25]], [[0.0, 1.6], [10.0, 1.3]]],
]
RP1 = {1: ["awamax"], 2: ["grain_dia"], 4: ["awarea_x2", "awarea_x1", "awarea_x0"]}


def _rows(tab):
    return "".join(f" {x} {y}\n" for zone in tab for x, y in zone)


def _aw_case(iarea, ikawi, mcomp=1):
    """FloPy arguments and hand-written file of one A-W_ADSORB combination."""
    kw = {"aw_adsorb": True, "iarea_fn": iarea, "ikawi_fn": ikawi, "mcomp": mcomp}
    kw["conc"] = [CONC + i for i in range(mcomp)]
    text = _head(mcomp=mcomp, opts=f" A-W_ADSORB {iarea} {ikawi}")
    if iarea == 5 or ikawi == 4:
        kw.update(nazones=2, natabrows=2, iawizonmap=np.array(ZMAP))
        text += " 2 2\nINTERNAL 1 (FREE) -1\n 1 2 1\n"
    if ikawi == 3:
        kw["sigma_rt"] = 0.072
        text += " 0.072\n"
    if iarea == 5:
        kw["awi_area_tab"] = AREA_TAB
        text += _rows(AREA_TAB)
    text += _consts(PRS)
    for name in RP1.get(iarea, []):
        kw[name] = AWV[name]
        text += _consts(AWV[name])
    ala = [8.1 + i for i in range(mcomp)]
    bla = [9.1 + i for i in range(mcomp)]
    if ikawi == 4:
        kw["awi_kawi_tab"] = KAWI[:mcomp]
    else:
        kw.update(alangaw=ala, blangaw=bla)
    for i in range(mcomp):
        text += _rows(KAWI[i]) if ikawi == 4 else _consts(ala[i], bla[i])
        text += _consts(CONC + i)
    return kw, text


AW_CASES = {
    "a1_k2": (1, 2, 1),
    "a1_k3": (1, 3, 1),
    "a1_k4": (1, 4, 1),
    "a2_k4": (2, 4, 1),
    "a4_k1": (4, 1, 1),
    "a4_k3": (4, 3, 1),
    "a4_k4": (4, 4, 1),
    "a5_k1": (5, 1, 1),
    "a5_k4": (5, 4, 1),
    "a5_k3_two": (5, 3, 2),
    "a4_k4_two": (4, 4, 2),
}
AW_IDS = [(c, g) for c in AW_CASES for g in ("dis", "disu")]


@pytest.mark.parametrize("case, grid", AW_IDS, ids=[f"{c}-{g}" for c, g in AW_IDS])
def test_b3_aw_written(function_tmpdir, case, grid):
    """FloPy writes the A-W_ADSORB data where 2.8.1 reads them."""
    kw, hand = _aw_case(*AW_CASES[case])
    ml = _model(function_tmpdir, structured=grid == "dis")
    bct = _bct(ml, **kw)
    assert _parse(_written(bct, function_tmpdir)) == _parse(hand)


@pytest.mark.parametrize("case, grid", AW_IDS, ids=[f"{c}-{g}" for c, g in AW_IDS])
def test_b3_aw_loaded(function_tmpdir, case, grid):
    """A hand-written file loads and is written back unchanged."""
    iarea, ikawi, mcomp = AW_CASES[case]
    kw, hand = _aw_case(iarea, ikawi, mcomp)
    ml = _model(function_tmpdir, structured=grid == "dis")
    bct = MfUsgBct.load(_hand(function_tmpdir, hand), ml)
    assert (bct.aw_adsorb, bct.iarea_fn, bct.ikawi_fn) == (1, iarea, ikawi)
    if iarea == 5 or ikawi == 4:
        assert (bct.nazones, bct.natabrows) == (2, 2)
        assert bct.iawizonmap.array.tolist() == ZMAP
    if ikawi == 3:
        assert bct.sigma_rt == pytest.approx(0.072)
    if iarea == 5:
        assert np.allclose(bct.awi_area_tab, AREA_TAB)
    if ikawi == 4:
        assert len(bct.awi_kawi_tab) == mcomp
        for got, want in zip(bct.awi_kawi_tab, KAWI):
            assert np.allclose(got, want)
    else:
        assert [_value(a) for a in bct.alangaw] == [[8.1 + i] for i in range(mcomp)]
        assert not hasattr(bct, "awi_kawi_tab")
    for name in RP1.get(iarea, []):
        assert _value(getattr(bct, name)) == [AWV[name]]
    assert _parse(_written(bct, function_tmpdir, "rewritten.bct")) == _parse(hand)


def test_b3_aw_load_list_directed(function_tmpdir):
    """NAZONES NATABROWS and the table rows are list-directed reads (a record
    may span lines); SIGMA_RT is read after comment lines (URDCOM)."""
    kw, hand = _aw_case(5, 3)
    split = (
        _head(opts=" A-W_ADSORB 5 3")
        + " 2\n 2\nINTERNAL 1 (FREE) -1\n 1 2 1\n# sigma\n 0.072 extra\n"
        + " 0.0\n 5.0\n 1.0 7.0 ignored\n 0.0 6.0\n 1.0\n 8.0\n"
        + _consts(PRS, 8.1, 9.1, CONC)
    )
    ml = _model(function_tmpdir, structured=False)
    bct = MfUsgBct.load(_hand(function_tmpdir, split), ml)
    assert np.allclose(bct.awi_area_tab, AREA_TAB)
    assert _parse(_written(bct, function_tmpdir)) == _parse(hand)


def _aw_kw(iarea=1, ikawi=1, **change):
    kw = _aw_case(iarea, ikawi)[0]
    kw.update(change)
    return {k: v for k, v in kw.items() if v is not None}


@pytest.mark.parametrize(
    "kw, match",
    [
        (_aw_kw(iarea_fn=3), "iarea_fn=3 is not available"),
        (_aw_kw(iarea_fn=0), "iarea_fn must be one of"),
        (_aw_kw(iarea_fn=6), "iarea_fn must be one of"),
        (_aw_kw(iarea_fn=True), "iarea_fn must be one of"),
        (_aw_kw(ikawi_fn=0), "ikawi_fn must be one of"),
        (_aw_kw(ikawi_fn=5), "ikawi_fn must be one of"),
        (_aw_kw(4, 1, awarea_x1=None), "requires awarea_x1"),
        (_aw_kw(1, 3, sigma_rt=None), "requires sigma_rt"),
        (_aw_kw(1, 1, blangaw=None), "requires blangaw"),
        (_aw_kw(5, 1, nazones=0), "nazones must be an integer >= 1"),
        (_aw_kw(5, 1, natabrows=1.5), "natabrows must be an integer >= 1"),
        (_aw_kw(5, 1, iawizonmap=np.array([1, 3, 1])), "iawizonmap must hold"),
        (_aw_kw(5, 1, iawizonmap=[1, 2]), "iawizonmap must hold"),
        (_aw_kw(5, 1, awi_area_tab=AREA_TAB[:1]), "awi_area_tab must have shape"),
        (_aw_kw(1, 4, awi_kawi_tab=[KAWI[0][:1]]), "awi_kawi_tab .*must have shape"),
    ],
    ids=[
        "iarea3",
        "iarea0",
        "iarea6",
        "iarea_bool",
        "ikawi0",
        "ikawi5",
        "x1_missing",
        "sigma_missing",
        "blang_missing",
        "nazones0",
        "natabrows_float",
        "zone_above",
        "zone_size",
        "area_tab_shape",
        "kawi_tab_shape",
    ],
)
def test_b3_aw_invalid_rejected(function_tmpdir, kw, match):
    """Rejected on construction (ValueError) before the model is changed."""
    ml = _model(function_tmpdir, structured=False)
    before = _state(ml)
    with pytest.raises(ValueError, match=match):
        _bct(ml, **kw)
    assert _state(ml) == before


@pytest.mark.parametrize(
    "opts, match",
    [
        (" A-W_ADSORB 3 1", "iarea_fn=3 is not available"),
        (" A-W_ADSORB 1 5", "ikawi_fn must be one of"),
    ],
    ids=["iarea3", "ikawi5"],
)
def test_b3_aw_invalid_load_rejected(function_tmpdir, opts, match):
    """Rejected on load before any array is read; the model is not changed."""
    p = _hand(function_tmpdir, _head(opts=opts) + " 0.5\n" + _consts(PRS, CONC))
    ml = _model(function_tmpdir, structured=False)
    before = _state(ml)
    with pytest.raises(ValueError, match=match):
        MfUsgBct.load(p, ml)
    assert _state(ml) == before


@pytest.mark.parametrize(
    "change, match",
    [
        (_set(iarea_fn=3), "iarea_fn=3 is not available"),
        (_set(ikawi_fn=0), "ikawi_fn must be one of"),
        (_set(iarea_fn=4), "awarea_x2, awarea_x1, awarea_x0 not built"),
        (_set(ikawi_fn=4), "nazones, natabrows, iawizonmap, awi_kawi_tab not built"),
        (_set(ikawi_fn=3), "sigma_rt not built"),
        (_set(iarea_fn=5, nazones=1, natabrows=1), "iawizonmap, awi_area_tab"),
    ],
    ids=["iarea3", "ikawi0", "iarea4", "ikawi4", "ikawi3", "iarea5"],
)
@pytest.mark.parametrize("target", ["file", "handle"])
def test_b3_aw_write_rejects_changes(function_tmpdir, target, change, match):
    """A-W flags changed after construction: rejected before anything is written."""
    ml = _model(function_tmpdir, structured=False)
    bct = _bct(ml, **_aw_kw())
    bct.fn_path = str(function_tmpdir / "keep.bct")
    Path(bct.fn_path).write_text(SENTINEL)
    change(bct)
    handle = io.StringIO() if target == "handle" else None
    with pytest.raises(ValueError, match=match):
        bct.write_file(f=handle)
    assert Path(bct.fn_path).read_text() == SENTINEL
    if handle is not None:
        assert handle.getvalue() == ""


@pytest.mark.parametrize(
    "change, match",
    [
        (_set(nazones=1), "iawizonmap must hold"),
        (_set(awi_area_tab=np.zeros((2, 3, 2))), "awi_area_tab must have shape"),
        (_set(awi_kawi_tab=[np.zeros((2, 2, 3))]), "awi_kawi_tab of component 1"),
    ],
    ids=["zone_above", "area_tab", "kawi_tab"],
)
def test_b3_aw_write_rechecks_tables(function_tmpdir, change, match):
    """Zones and tables changed after construction: rejected before writing."""
    ml = _model(function_tmpdir, structured=False)
    bct = _bct(ml, **_aw_case(5, 4)[0])
    bct.fn_path = str(function_tmpdir / "keep.bct")
    Path(bct.fn_path).write_text(SENTINEL)
    change(bct)
    with pytest.raises(ValueError, match=match):
        bct.write_file()
    assert Path(bct.fn_path).read_text() == SENTINEL


@pytest.mark.parametrize("ikawi", [1, 4], ids=["ikawi1", "ikawi4"])
def test_b3_aw_imcomp_guard(function_tmpdir, ikawi):
    """A-W_ADSORB with immobile components: guard (probe S1: USG-T 2.8.1 reads
    the A-W data of immobile components into arrays sized MCOMP and the mobile
    results change), on construction, also with IKAWI_FN=4, and on load."""
    ml = _model(function_tmpdir, structured=False)
    before = _state(ml)
    with pytest.raises(NotImplementedError, match="A-W_ADSORB"):
        _bct(ml, imcomp=1, imconc=IMCONC, **_aw_kw(4, ikawi))
    assert _state(ml) == before
    text = _aw_case(4, ikawi)[1].replace(" 0 0 0 A-W", " 1 0 0 A-W")
    text += _consts(IMCONC)
    with pytest.raises(NotImplementedError, match="A-W_ADSORB"):
        MfUsgBct.load(_hand(function_tmpdir, text), ml)
    assert _state(ml) == before


# -------------------------------------------------- A-W engine (requires_usgt)
# One case per new reader branch (IAREA_FN 4 and 5, IKAWI_FN 3 and 4) on a
# saturated 5-node DISU model: the A-W area is not zero at Sw=1 for IAREA_FN 4
# (X0) and 5 (table), so the A-W storage slows the first-order decay.

ENG_ALA = {1: (0.01, 0.1), 3: (10.0, 0.5)}  # IKAWI_FN 3 reads A_AW and B_AW


def _eng_aw(iarea, ikawi, x0=50.0, area=50.0, sigma=0.2, k0=0.01):
    """FloPy arguments and hand-written file (mobile species only)."""
    kw = {"aw_adsorb": True, "iarea_fn": iarea, "ikawi_fn": ikawi}
    kw.update(ifod=1, fodrw=0.05)
    text = _eng_head(ifod=1, imcomp=0, opts=f" A-W_ADSORB {iarea} {ikawi}")
    if iarea == 5 or ikawi == 4:
        kw.update(nazones=1, natabrows=2, iawizonmap=1)
        text += " 1 2\nCONSTANT 1\n"
    if ikawi == 3:
        kw["sigma_rt"] = sigma
        text += f" {sigma}\n"
    if iarea == 5:
        kw["awi_area_tab"] = [[[0.0, 80.0], [1.0, area]]]
        text += f" 0.0 80.0\n 1.0 {area}\n"
    text += _eng_grid(False, 0)
    if iarea == 4:
        kw.update(awarea_x2=0.0, awarea_x1=0.0, awarea_x0=x0)
        text += _consts(0.0, 0.0, x0)
    if ikawi == 4:
        kw["awi_kawi_tab"] = [[[0.0, k0], [100.0, k0 / 5]]]
        text += f" 0.0 {k0}\n 100.0 {k0 / 5}\n"
    else:
        a, b = ENG_ALA[ikawi]
        kw.update(alangaw=a, blangaw=b)
        text += _consts(a, b)
    return kw, text + _consts(0.05, 10.0)  # FODRW, CONC


ENG_AW = {
    "iarea4": ((4, 1), {"x0": 20.0}),
    "iarea5": ((5, 1), {"area": 20.0}),
    "ikawi3": ((4, 3), {"sigma": 0.6}),
    "ikawi4": ((4, 4), {"k0": 0.5}),
}


@requires_usgt
@pytest.mark.parametrize("branch", list(ENG_AW))
def test_b3_engine_aw_flopy_equals_hand(function_tmpdir, branch):
    (iarea, ikawi), _ = ENG_AW[branch]
    kw, hand = _eng_aw(iarea, ikawi)
    rh = _eng_run(function_tmpdir / "hand", hand=hand, hand_imcomp=0)
    rf = _eng_run(function_tmpdir / "flopy", bct_kw=kw)
    assert rh[0], "hand-written file did not run"
    assert rf[0]
    assert np.array_equal(_last(rf[1], 1)[0], _last(rh[1], 1)[0])


@requires_usgt
@pytest.mark.parametrize("branch", list(ENG_AW))
def test_b3_engine_aw_sensitivity(function_tmpdir, branch):
    """The datum of the branch changes the result (and the A-W term matters)."""
    (iarea, ikawi), change = ENG_AW[branch]
    ref = _eng_run(function_tmpdir / "ref", bct_kw=_eng_aw(iarea, ikawi)[0])
    alt = _eng_run(function_tmpdir / "alt", bct_kw=_eng_aw(iarea, ikawi, **change)[0])
    off = _eng_run(function_tmpdir / "off", bct_kw={"ifod": 1, "fodrw": 0.05})
    assert ref[0] and alt[0] and off[0]
    r, a, o = (_last(x[1], 1)[0] for x in (ref, alt, off))
    assert np.all(np.abs(r - o) > 1e-3)
    assert np.all(np.abs(a - r) > 1e-3)
