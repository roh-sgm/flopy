"""MfUsgBct VARIABLE_SOLUBILITY and REACTION1 (USG-T 2.8.1).

Contract, from glo2btnu1.f and gwt2rxnu1.f (USG-T 2.8.1):

- Options (item 1, read word by word): SOLUBILITY sets ISOLUBILITY=1 and
  VARIABLE_SOLUBILITY sets ISOLUBILITY=2 (lines 90-98); the last word wins.
  REACTION1 sets IREACT=1 (lines 133-137). The record is read with URDCOM
  and URWORD (lines 64-67, 141): a word after "#", ";" or "!!" in the record
  is still an option (probes vs50-vs54, rx56-rx57).
- USG-T 2.7.0 reads VARIABLE_SOLUBILITY as 2.8.1 does; only REACTION1 needs
  2.8.1.
- VARIABLE_SOLUBILITY: SOLLIMVAR and SOLSLOPEVAR are read in the species loop
  (all layers of the limit, then all layers of the slope), after ADSORB and
  FLICH and before the decay arrays (structured 1236-1258, unstructured
  1816-1837). The temperature reads none.
- Guards (NotImplementedError, measured with USG-T 2.8.1 and 2.7.0):
  with immobile components the immobile arrays are stored out of SOLLIMVAR
  (NEQS, MCOMP) (line 408) and change the mobile results; with IHEAT=1 the
  budget reads SOLLIMVAR of the temperature (line 2649); CLN nodes are never
  filled (lines 1825 and 1835) but are used (line 2446); with DPT the immobile
  domain uses SOLLIM (gwt2dptu1.f lines 2711-2712), not allocated: the engine
  stops with a segmentation fault.
- REACTION1: GWT2RXN1AR (line 431) reads, after the item 1 records and the
  A-W zone data and before ICBUND: IRXNCB NRXN (fixed format 2I10), then per
  reaction AKRXN, NPARTL, IPARTL, ASTOL, NPARTR, IPARTR, ASTOR, and AMWCOMP
  with NTCOMP values (gwt2rxnu1.f lines 42-168). AKRXN, NPARTL and NPARTR
  are list-directed reads of one value (lines 79, 85, 93): the rest of the
  line is ignored and a D exponent is accepted (probes rx50-rx55). The engine stops for
  NRXN < 1, AKRXN <= 0, a number of participants outside 1..NTCOMP, a
  component outside 1..NTCOMP, a coefficient <= 0 and AMWCOMP <= 0 of a
  participant. USG-T 2.7.0 does not read REACTION1 and stops while reading the
  reaction block.
- With NRXN >= 2, USG-T 2.8.1 reads each side into IPARTL(NRXN, NRXPART) by
  columns (U1DINT(IPARTL(IR,1), ...), lines 90-100) and stops when a side
  has two or more participants (probes rx60-rx63): NotImplementedError.
  One participant per side runs (rx64), and so does one reaction with two
  reactants (rx65).
- Item 1 is read while the word before ends before column 198 (probes rx80,
  vs70); words end at a blank, a comma or a tab, also in IRXNCB NRXN
  (URWORD; probes vs71, rx73-rx75). A blank line before an array control
  record of the block stops the engine (rx77, rx78).

Expected files are written by hand from this contract, never by the FloPy
writer. Engine tests (requires_usgt) run one-layer models (DISU, IDISP=1).
"""

import io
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
    MfUsgCln,
    MfUsgDisU,
    MfUsgDpt,
    MfUsgLpf,
    MfUsgOc,
    MfUsgSms,
)
from flopy.modflow import ModflowDis
from flopy.utils.mfreadnam import NamData

PRS, BULK, ADS, FOD, CONC = 0.21, 1.61, 1.1, 3.2, 21.0
VS = " VARIABLE_SOLUBILITY"
SOL = " SOLUBILITY"
RX = " REACTION1"
HEAT = {
    "iheat": 1,
    "htcondw": 0.58,
    "rhow": 1000.0,
    "htcapw": 4200.0,
    "htcaps": 51.0,
    "htconds": 52.0,
    "heat": 31.0,
    "bulkd": BULK,
}
HEAT_LINE = " 0.58 1000.0 4200.0\n"
A_TO_B = [{"k": 0.01, "reactants": [(1, 1.0)], "products": [(2, 1.0)]}]
AMW = [0.1, 0.05]
RX_KW = {"reaction1": True, "reactions": A_TO_B, "amwcomp": AMW}


# ------------------------------------------------------------------ helpers


def _model(ws, structured=False, nlay=1, free=True):
    """MfUsg with a 3-cell (per layer) DIS or DISU grid and BAS."""
    ml = MfUsg(modelname="m", model_ws=str(ws), structured=structured)
    if structured:
        ModflowDis(
            ml,
            nlay=nlay,
            nrow=1,
            ncol=3,
            nper=1,
            steady=True,
            botm=[-1.0 * (k + 1) for k in range(nlay)],
        )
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
    ml.free_format_input = free
    return ml


def _bct(ml, **kw):
    base = {"mcomp": 1, "itvd": 0, "idisp": 0, "prsity": PRS, "conc": CONC}
    return MfUsgBct(ml, **{**base, **kw})


def _head(mcomp=1, iadsorb=0, ifod=0, iheat=0, imcomp=0, icbndflg=1, opts=""):
    """Hand-written item 1 (IDISP=0, options on the same record)."""
    return (
        f" 1 0 {mcomp} {icbndflg} 0 {iadsorb} 0 -999.0 1.0e-6 0 0 0.0"
        f" 0 {ifod} 0 {iheat} {imcomp} 0 0{opts}\n"
    )


def _head_fixed(mcomp=1, iadsorb=0, ifod=0, opts=""):
    """Item 1 of ``_head`` in fixed format: FORMAT 2 of glo2btnu1.f:174
    (7I10,2F10.3,2I10,F10.3,7I10), options after column 190."""
    ints7 = (1, 0, mcomp, 1, 0, iadsorb, 0)
    tail7 = (0, ifod, 0, 0, 0, 0, 0)
    fields = (*ints7, "-999.0", "1.0e-6", 0, 0, "0.0", *tail7)
    return "".join(f"{v:>10}" for v in fields) + f"{opts}\n"


def _consts(*values):
    return "".join(f"CONSTANT {v}\n" for v in values)


def _hand(ws, text, name="hand.bct"):
    p = Path(ws) / name
    p.write_text("# hand-written BCT\n" + text)
    return str(p)


def _written(bct, ws, name="written.bct"):
    bct.fn_path = str(Path(ws) / name)
    bct.write_file()
    return Path(bct.fn_path).read_text()


def _parse(text):
    """Item 1 and the records that follow, in file order (no FloPy reader).

    Comment and blank lines are skipped. CONSTANT records and INTERNAL
    records whose values are all equal give ("value", v); other INTERNAL
    records ("values", [...]); any other record ("record", [numbers]).
    """
    lines = [
        ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")
    ]
    t = lines[0].split()
    out = [[float(v) for v in t[:19]], sorted(v.upper() for v in t[19:])]
    i = 1
    while i < len(lines):
        t = lines[i].split()
        key = t[0].upper()
        if key == "CONSTANT":
            out.append(("value", round(float(t[1]), 5)))
        elif key == "INTERNAL":
            i += 1
            c = float(t[1])
            vals = [round(c * float(v), 5) for v in lines[i].split()]
            out.append(("value", vals[0]) if len(set(vals)) == 1 else ("values", vals))
        else:
            out.append(("record", [round(float(v), 5) for v in t]))
        i += 1
    return out


def _value(arr):
    """Value of a per-layer list of constant Util2d."""
    return round(float(arr[0].array.mean()), 5)


def _state(ml):
    return (
        [type(p).__name__ for p in ml.packagelist],
        (ml.itrnsp, ml.mcomp, ml.iheat, ml.imcomp),
    )


def _load(ws, ml, text, eud=None):
    path = _hand(ws, text)
    return MfUsgBct.load(path, ml, ext_unit_dict=eud)


# ------------------------------------------------- VARIABLE_SOLUBILITY: I/O

# case -> (model kwargs, BCT kwargs, hand-written file)
VS_CASES = {
    "disu": (
        {},
        {"ifod": 1, "fodrw": FOD, "sollimvar": 5.0, "solslopevar": 0.5},
        _head(ifod=1, opts=VS) + _consts(PRS, 5.0, 0.5, FOD, CONC),
    ),
    "dis": (
        {"structured": True},
        {"ifod": 1, "fodrw": FOD, "sollimvar": 5.0, "solslopevar": 0.5},
        _head(ifod=1, opts=VS) + _consts(PRS, 5.0, 0.5, FOD, CONC),
    ),
    # all layers of the limit, then all layers of the slope
    "dis_2_layers": (
        {"structured": True, "nlay": 2},
        {"sollimvar": [[5.0, 9.9]], "solslopevar": [[0.5, 0.7]]},
        _head(opts=VS) + _consts(PRS, PRS, 5.0, 9.9, 0.5, 0.7, CONC, CONC),
    ),
    # per species: ADSORB, SOLLIMVAR, SOLSLOPEVAR, FODRW, CONC
    "disu_m2_adsorb": (
        {},
        {
            "mcomp": 2,
            "iadsorb": 1,
            "bulkd": BULK,
            "adsorb": [1.1, 1.2],
            "ifod": 1,
            "fodrw": [3.1, 3.2],
            "sollimvar": [5.0, 6.0],
            "solslopevar": [0.5, 0.6],
            "conc": [21.0, 22.0],
        },
        _head(mcomp=2, iadsorb=1, ifod=1, opts=VS)
        + _consts(PRS, BULK, 1.1, 5.0, 0.5, 3.1, 21.0, 1.2, 6.0, 0.6, 3.2, 22.0),
    ),
    "disu_m2_adsorb_fixed": (
        {"free": False},
        {
            "mcomp": 2,
            "iadsorb": 1,
            "bulkd": BULK,
            "adsorb": [1.1, 1.2],
            "ifod": 1,
            "fodrw": [3.1, 3.2],
            "sollimvar": [5.0, 6.0],
            "solslopevar": [0.5, 0.6],
            "conc": [21.0, 22.0],
        },
        _head_fixed(mcomp=2, iadsorb=1, ifod=1, opts=VS)
        + _consts(PRS, BULK, 1.1, 5.0, 0.5, 3.1, 21.0, 1.2, 6.0, 0.6, 3.2, 22.0),
    ),
}
VS_PARAMS = pytest.mark.parametrize("case", list(VS_CASES))


@VS_PARAMS
def test_vs_written(function_tmpdir, case):
    model_kw, kw, hand = VS_CASES[case]
    bct = _bct(_model(function_tmpdir, **model_kw), variable_solubility=True, **kw)
    assert bct.solubility == 2
    assert _parse(_written(bct, function_tmpdir)) == _parse(hand)


def test_vs_written_solubility2(function_tmpdir):
    """solubility=2 is VARIABLE_SOLUBILITY (ISOLUBILITY=2)."""
    model_kw, kw, hand = VS_CASES["disu"]
    bct = _bct(_model(function_tmpdir, **model_kw), solubility=2, **kw)
    assert bct.solubility == 2
    assert _parse(_written(bct, function_tmpdir)) == _parse(hand)


@VS_PARAMS
def test_vs_loaded(function_tmpdir, case):
    model_kw, kw, hand = VS_CASES[case]
    bct = _load(function_tmpdir, _model(function_tmpdir, **model_kw), hand)
    assert bct.solubility == 2
    lim = kw["sollimvar"]
    lim = lim if isinstance(lim, list) else [lim]
    assert [round(float(u.array.mean()), 5) for u in bct.sollimvar[0]] == (
        lim[0] if isinstance(lim[0], list) else [lim[0]]
    )
    assert _parse(_written(bct, function_tmpdir)) == _parse(hand)


# option words: (options, layout, expected ISOLUBILITY); with IADSORB=1 the
# two layouts differ (SOLLIM SOLSLOPE once before the loop, or per species
# after ADSORB)
ONCE = _consts(PRS, BULK, 5.0, 0.5, ADS, CONC)
PER_SPECIES = _consts(PRS, BULK, ADS, 5.0, 0.5, CONC)
WORD_CASES = {
    "variable_only": (VS, PER_SPECIES, 2),
    "solubility_then_variable": (SOL + VS, PER_SPECIES, 2),
    "variable_then_solubility": (VS + SOL, ONCE, 1),
    "solubility_only": (SOL, ONCE, 1),
}


@pytest.mark.parametrize("case", list(WORD_CASES))
def test_vs_option_word_last_wins(function_tmpdir, case):
    """ISOLUBILITY comes from the exact words, the last one winning
    (VARIABLE_SOLUBILITY contains SOLUBILITY as a substring)."""
    opts, layout, isol = WORD_CASES[case]
    hand = _head(iadsorb=1, opts=opts) + layout
    bct = _load(function_tmpdir, _model(function_tmpdir), hand)
    assert bct.solubility == isol
    text = _written(bct, function_tmpdir)
    words = text.splitlines()[1].split()[19:]
    assert words == (["VARIABLE_SOLUBILITY"] if isol == 2 else ["SOLUBILITY"])
    expected = _head(iadsorb=1, opts=VS if isol == 2 else SOL) + layout
    assert _parse(text) == _parse(expected)


# option word after a comment character in item 1: read by the engine as a
# separate word (probes vs50-vs54), not when glued to the character (vs53)
COMMENT_CASES = {
    "hash": (" #" + VS, 2),
    "semicolon": (" ;" + VS, 2),
    "bangbang": (" !!" + VS, 2),
    "hash_text": (" # comment" + VS, 2),
    "hash_glued": (" #VARIABLE_SOLUBILITY", None),
}


@pytest.mark.parametrize("case", list(COMMENT_CASES))
def test_vs_option_after_comment_char(function_tmpdir, case):
    opts, isol = COMMENT_CASES[case]
    layout = PER_SPECIES if isol == 2 else _consts(PRS, BULK, ADS, CONC)
    bct = _load(
        function_tmpdir, _model(function_tmpdir), _head(iadsorb=1, opts=opts) + layout
    )
    assert bct.solubility == isol
    if isol == 2:
        assert [u.array.mean() for u in bct.sollimvar[0]] == [5.0]
        assert [u.array.mean() for u in bct.solslopevar[0]] == [0.5]


# ---------------------------------------- VARIABLE_SOLUBILITY: errors, guards


@pytest.mark.parametrize(
    "kw",
    [
        {
            "solubility": True,
            "sollim": 5.0,
            "solslope": 0.5,
            "sollimvar": 5.0,
            "solslopevar": 0.5,
        },
        {"solslopevar": 0.5},
        {"sollimvar": 5.0},
        {"mcomp": 2, "conc": [1.0, 2.0], "sollimvar": [5.0], "solslopevar": 0.5},
    ],
    ids=["both_options", "no_sollimvar", "no_solslopevar", "one_of_two_species"],
)
def test_vs_construction_errors(function_tmpdir, kw):
    ml = _model(function_tmpdir)
    before = _state(ml)
    with pytest.raises(ValueError):
        _bct(ml, variable_solubility=True, **kw)
    assert _state(ml) == before


GUARD_KW = {
    "imcomp": {"imcomp": 1, "imconc": 2.0},
    "iheat": HEAT,
}
# The guard message names both options, so it differs from the blanket
# rejection of VARIABLE_SOLUBILITY in the base.
GUARD_WORD = {
    "imcomp": "VARIABLE_SOLUBILITY.*IMCOMP",
    "iheat": "VARIABLE_SOLUBILITY.*IHEAT",
    "cln": "VARIABLE_SOLUBILITY.*CLN",
    "dpt": "VARIABLE_SOLUBILITY.*DPT",
}


@pytest.mark.parametrize("which", list(GUARD_KW))
def test_vs_guard_construction(function_tmpdir, which):
    ml = _model(function_tmpdir)
    before = _state(ml)
    with pytest.raises(NotImplementedError, match=GUARD_WORD[which]):
        _bct(
            ml,
            variable_solubility=True,
            sollimvar=5.0,
            solslopevar=0.5,
            **GUARD_KW[which],
        )
    assert _state(ml) == before


GUARD_FILES = {
    # IMCOMP=1: mobile species then the immobile component (with its arrays)
    "imcomp": _head(imcomp=1, opts=VS) + _consts(PRS, 5.0, 0.5, CONC, 5.0, 0.5, 2.0),
    # IHEAT=1: no arrays for the temperature
    "iheat": _head(iheat=1, opts=VS)
    + HEAT_LINE
    + _consts(PRS, BULK, 51.0, 52.0, 5.0, 0.5, CONC, 31.0),
}


@pytest.mark.parametrize("which", list(GUARD_FILES))
def test_vs_guard_load(function_tmpdir, which):
    ml = _model(function_tmpdir)
    before = _state(ml)
    with pytest.raises(NotImplementedError, match=GUARD_WORD[which]):
        _load(function_tmpdir, ml, GUARD_FILES[which])
    assert _state(ml) == before


@pytest.mark.parametrize("which", list(GUARD_KW))
def test_vs_guard_write_rechecks_counts(function_tmpdir, which):
    """Guard on write too: ISOLUBILITY set to 2 after construction."""
    bct = _bct(_model(function_tmpdir), **GUARD_KW[which])
    bct.solubility = 2
    path = Path(function_tmpdir) / "guard.bct"
    bct.fn_path = str(path)
    with pytest.raises(NotImplementedError, match=GUARD_WORD[which]):
        bct.write_file()
    assert not path.exists()


def _add_cln(ml):
    MfUsgCln(
        ml,
        ncln=1,
        iclnnds=-1,
        nndcln=2,
        nclngwc=2,
        node_prop=[[1, 1, 0, 10.0, 0.5, 1.57, 0, 0], [2, 1, 0, 10.0, 0.5, 1.57, 0, 0]],
        cln_gwc=[[1, 1, 0, 0.0, 10.0, 1.0, 0], [2, 3, 0, 0.0, 10.0, 1.0, 0]],
        cln_circ=[[1, 0.5, 3.23e10]],
        strt=1.0,
        conc=CONC,
    )


def _add_dpt(ml):
    MfUsgDpt(ml, phif=0.3, prsityim=0.25, bulkdim=1.6, dlim=0.0, ddtr=0.0, concim=0.0)


@pytest.mark.parametrize("which", ["cln", "dpt"])
def test_vs_guard_write_cln_dpt(function_tmpdir, which):
    """CLN and DPT packages are added after the BCT package: checked on write,
    before the file is opened."""
    ml = _model(function_tmpdir)
    bct = _bct(ml, variable_solubility=True, sollimvar=5.0, solslopevar=0.5)
    {"cln": _add_cln, "dpt": _add_dpt}[which](ml)
    path = Path(function_tmpdir) / "guard.bct"
    bct.fn_path = str(path)
    with pytest.raises(NotImplementedError, match=GUARD_WORD[which]):
        bct.write_file()
    assert not path.exists()


def test_vs_write_no_warning(function_tmpdir):
    """USG-T 2.7.0 reads VARIABLE_SOLUBILITY as 2.8.1 does: no warning."""
    model_kw, kw, _ = VS_CASES["disu_m2_adsorb"]
    bct = _bct(_model(function_tmpdir, **model_kw), variable_solubility=True, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _written(bct, function_tmpdir)


# ------------------------------------------------------------ REACTION1: I/O


def _block(irxncb=0, k=0.01, ipl=1, asl=1.0, ipr=2, asr=1.0, amw=AMW, first=None):
    """Hand-written REACTION1 block with one reaction (free format)."""
    first = first if first is not None else f"{irxncb} 1\n"
    return (
        first
        + f"{k}\n1\n"
        + _consts(ipl, asl)
        + "1\n"
        + _consts(ipr, asr)
        + "INTERNAL 1.0 (FREE) -1\n"
        + " ".join(str(v) for v in amw)
        + "\n"
    )


def _rx_text(reactions, amw, first=None):
    """Hand-written REACTION1 block (free format), INTERNAL arrays."""
    s = first if first is not None else f"0 {len(reactions)}\n"
    for rxn in reactions:
        s += f"{rxn['k']}\n"
        for side in ("reactants", "products"):
            parts = rxn[side]
            s += f"{len(parts)}\nINTERNAL 1 (FREE) -1\n"
            s += " ".join(str(c) for c, _ in parts) + "\n"
            s += "INTERNAL 1.0 (FREE) -1\n" + " ".join(str(a) for _, a in parts) + "\n"
    return s + "INTERNAL 1.0 (FREE) -1\n" + " ".join(str(v) for v in amw) + "\n"


# A -> 1.5 B, B -> C: one participant per side, which USG-T 2.8.1 runs
# with NRXN = 2 (probe rx64)
TWO_REACTIONS = [
    {"k": 0.01, "reactants": [(1, 1.0)], "products": [(2, 1.5)]},
    {"k": 0.005, "reactants": [(2, 1.0)], "products": [(3, 1.0)]},
]
TWO_AMW = [0.1, 0.05, 0.2]
TWO_BLOCK = _rx_text(TWO_REACTIONS, TWO_AMW)
AW5 = {
    "aw_adsorb": True,
    "iarea_fn": 5,
    "ikawi_fn": 1,
    "nazones": 1,
    "natabrows": 2,
    "iawizonmap": 1,
    "awi_area_tab": [[[0.0, 123.25], [1.0, 0.0]]],
    "alangaw": 0.0,
    "blangaw": 0.0,
}

# case -> (model kwargs, BCT kwargs, hand-written file)
RX_CASES = {
    "free": (
        {},
        {"mcomp": 2, "conc": [21.0, 0.0], **RX_KW},
        _head(mcomp=2, opts=RX) + _block() + _consts(PRS, 21.0, 0.0),
    ),
    "fixed": (
        {"free": False},
        {"mcomp": 2, "conc": [21.0, 0.0], **RX_KW},
        _head_fixed(mcomp=2, opts=RX)
        + _block(first="         0         1\n")
        + _consts(PRS, 21.0, 0.0),
    ),
    "two_reactions": (
        {},
        {
            "mcomp": 3,
            "conc": [21.0, 0.0, 0.0],
            "reaction1": True,
            "reactions": TWO_REACTIONS,
            "amwcomp": TWO_AMW,
        },
        _head(mcomp=3, opts=RX) + TWO_BLOCK + _consts(PRS, 21.0, 0.0, 0.0),
    ),
    # after the heat record, before ICBUND (ICBNDFLG=0); AMWCOMP has NTCOMP
    # values (temperature included)
    "heat_icbund": (
        {},
        {
            "mcomp": 2,
            "conc": [21.0, 0.0],
            "icbndflg": 0,
            "icbund": 1,
            **HEAT,
            "reaction1": True,
            "reactions": A_TO_B,
            "amwcomp": [0.1, 0.05, 1.0],
        },
        _head(mcomp=2, iheat=1, icbndflg=0, opts=RX)
        + HEAT_LINE
        + _block(amw=[0.1, 0.05, 1.0])
        + _consts(1, PRS, BULK, 51.0, 52.0, 21.0, 0.0, 31.0),
    ),
    # after the A-W zone data (NAZONES NATABROWS, zone map, area table)
    "aw_tabular": (
        {},
        {"mcomp": 2, "conc": [21.0, 0.0], **AW5, **RX_KW},
        _head(mcomp=2, opts=" A-W_ADSORB 5 1" + RX)
        + " 1 2\nCONSTANT 1\n 0.0 123.25\n 1.0 0.0\n"
        + _block()
        + _consts(PRS, 0.0, 0.0, 21.0, 0.0, 0.0, 0.0),
    ),
}
RX_PARAMS = pytest.mark.parametrize("case", list(RX_CASES))


@RX_PARAMS
def test_rx_written(function_tmpdir, case):
    model_kw, kw, hand = RX_CASES[case]
    bct = _bct(_model(function_tmpdir, **model_kw), **kw)
    text = _written(bct, function_tmpdir)
    assert _parse(text) == _parse(hand)
    if case == "fixed":  # IRXNCB NRXN read with (I10,I10)
        assert "         0         1\n" in text.splitlines(True)


@RX_PARAMS
def test_rx_loaded(function_tmpdir, case):
    model_kw, kw, hand = RX_CASES[case]
    bct = _load(function_tmpdir, _model(function_tmpdir, **model_kw), hand)
    assert bct.reaction1 == 1
    assert bct.irxncb == 0
    assert bct.reactions == kw["reactions"]
    assert np.allclose(bct.amwcomp.array, kw["amwcomp"])
    assert _parse(_written(bct, function_tmpdir)) == _parse(hand)


def test_rx_loaded_blank_lines(function_tmpdir):
    """Blank lines before AKRXN and NPARTL are skipped (list-directed reads)."""
    hand = (
        _head(mcomp=2, opts=RX)
        + "0 1\n\n0.01\n\n1\n"
        + _consts(1, 1.0)
        + "1\n"
        + _consts(2, 1.0)
        + "INTERNAL 1.0 (FREE) -1\n0.1 0.05\n"
        + _consts(PRS, 21.0, 0.0)
    )
    bct = _load(function_tmpdir, _model(function_tmpdir), hand)
    assert bct.reactions == A_TO_B


# AKRXN, NPARTL and NPARTR: first value of the line, D exponent (rx50-rx55)
LIST_DIRECTED = {
    "akrxn_trailing_text": ("0.01  constant of reaction 1", "1", "1"),
    "akrxn_d_upper": ("1.0D-2", "1", "1"),
    "akrxn_d_lower": ("1.0d-2", "1", "1"),
    "akrxn_two_values": ("0.01 0.02", "1", "1"),
    "npartl_trailing_text": ("0.01", "1  reactants", "1"),
    "npartr_trailing_text": ("0.01", "1", "1  products"),
}


@pytest.mark.parametrize("case", list(LIST_DIRECTED))
def test_rx_loaded_list_directed(function_tmpdir, case):
    k, npl, npr = LIST_DIRECTED[case]
    hand = (
        _head(mcomp=2, opts=RX)
        + f"0 1\n{k}\n{npl}\n"
        + _consts(1, 1.0)
        + f"{npr}\n"
        + _consts(2, 1.0)
        + "INTERNAL 1.0 (FREE) -1\n0.1 0.05\n"
        + _consts(PRS, 21.0, 0.0)
    )
    bct = _load(function_tmpdir, _model(function_tmpdir), hand)
    assert bct.reactions == A_TO_B
    assert _parse(_written(bct, function_tmpdir)) == _parse(RX_CASES["free"][2])


@pytest.mark.parametrize("sep", ["#", ";"])
def test_rx_option_after_comment_char(function_tmpdir, sep):
    """REACTION1 after a comment character is still read (probes rx56-rx57)."""
    hand = _head(mcomp=2, opts=f" {sep}" + RX) + _block() + _consts(PRS, 21.0, 0.0)
    bct = _load(function_tmpdir, _model(function_tmpdir), hand)
    assert bct.reaction1 == 1
    assert bct.reactions == A_TO_B


def test_rx_allowed_by_engine(function_tmpdir):
    """A component on both sides and AMWCOMP=0 of a non-participant run in
    USG-T 2.8.1 (probes rx17, rx18)."""
    reactions = [{"k": 0.01, "reactants": [(1, 1.0)], "products": [(1, 2.0)]}]
    bct = _bct(
        _model(function_tmpdir),
        mcomp=2,
        conc=[21.0, 0.0],
        reaction1=True,
        reactions=reactions,
        amwcomp=[0.1, 0.0],
    )
    hand = (
        _head(mcomp=2, opts=RX)
        + _block(ipr=1, asr=2.0, amw=[0.1, 0.0])
        + _consts(PRS, 21.0, 0.0)
    )
    assert _parse(_written(bct, function_tmpdir)) == _parse(hand)


def _rx(**change):
    r = {"k": 0.01, "reactants": [(1, 1.0)], "products": [(2, 1.0)]}
    r.update(change)
    return [r]


RX_INVALID = {
    "no_reactions": {"reactions": []},
    "k_zero": {"reactions": _rx(k=0.0)},
    "k_negative": {"reactions": _rx(k=-0.01)},
    "no_reactants": {"reactions": _rx(reactants=[])},
    "no_products": {"reactions": _rx(products=[])},
    "too_many_reactants": {"reactions": _rx(reactants=[(1, 1.0), (2, 1.0), (1, 1.0)])},
    "component_zero": {"reactions": _rx(reactants=[(0, 1.0)])},
    "component_above_ntcomp": {"reactions": _rx(products=[(3, 1.0)])},
    "coefficient_zero": {"reactions": _rx(reactants=[(1, 0.0)])},
    "coefficient_negative": {"reactions": _rx(products=[(2, -1.0)])},
    "amw_zero_participant": {"amwcomp": [0.0, 0.05]},
    "amw_too_few": {"amwcomp": [0.1]},
    "no_amwcomp": {"amwcomp": None},
    "no_reaction_list": {"reactions": None},
}


@pytest.mark.parametrize("case", list(RX_INVALID))
def test_rx_construction_errors(function_tmpdir, case):
    kw = {"mcomp": 2, "conc": [21.0, 0.0], **RX_KW, **RX_INVALID[case]}
    kw = {k: v for k, v in kw.items() if v is not None}
    ml = _model(function_tmpdir)
    before = _state(ml)
    with pytest.raises(ValueError):
        _bct(ml, **kw)
    assert _state(ml) == before


# hand-written files the engine stops on (probes rx06-rx16)
RX_BAD_FILES = {
    "nrxn0": _block(first="0 0\n"),
    "blank_before_irxncb": "\n" + _block(),
    "k_zero": _block(k=0.0),
    "k_negative": _block(k=-0.01),
    "component_zero": _block(ipl=0),
    "component_above_ntcomp": _block(ipr=3),
    "coefficient_zero": _block(asl=0.0),
    "amw_zero_participant": _block(amw=[0.0, 0.05]),
    "npartl0": "0 1\n0.01\n0\n1\n" + _consts(2, 1.0) + "CONSTANT 0.1\n",
    "npartl_above_ntcomp": (
        "0 1\n0.01\n3\nINTERNAL 1 (FREE) -1\n1 2 1\nCONSTANT 1.0\n1\n"
        + _consts(2, 1.0)
        + "CONSTANT 0.1\n"
    ),
}


@pytest.mark.parametrize("case", list(RX_BAD_FILES))
def test_rx_load_errors(function_tmpdir, case):
    hand = _head(mcomp=2, opts=RX) + RX_BAD_FILES[case] + _consts(PRS, 21.0, 0.0)
    ml = _model(function_tmpdir)
    before = _state(ml)
    # NRXN = 0 would also fail later on the empty reaction list
    with pytest.raises(ValueError, match="NRXN" if case == "nrxn0" else None):
        _load(function_tmpdir, ml, hand)
    assert _state(ml) == before


def test_rx_write_rechecks(function_tmpdir):
    bct = _bct(_model(function_tmpdir), mcomp=2, conc=[21.0, 0.0], **RX_KW)
    bct.reactions[0]["k"] = 0.0
    path = Path(function_tmpdir) / "bad.bct"
    bct.fn_path = str(path)
    with pytest.raises(ValueError):
        bct.write_file()
    assert not path.exists()


def test_rx_write_warns_270(function_tmpdir):
    """USG-T 2.7.0 does not read REACTION1 and stops (probe rx01, 2.7.0)."""
    bct = _bct(_model(function_tmpdir), mcomp=2, conc=[21.0, 0.0], **RX_KW)
    with pytest.warns(UserWarning, match="2.7.0"):
        _written(bct, function_tmpdir)


def _nam_units(ml):
    ml.write_name_file()
    text = (Path(ml.model_ws) / f"{ml.name}.nam").read_text()
    return {
        int(t[1]): t[0].upper()
        for t in (ln.split() for ln in text.splitlines())
        if len(t) >= 3 and not t[0].startswith("#")
    }


@pytest.mark.parametrize("irxncb", [45, 0, -1])
def test_rx_irxncb_name_file(function_tmpdir, irxncb):
    """IRXNCB > 0 is a unit of the name file (DATA(BINARY)); the BCT file
    cites the same unit (R-017)."""
    ml = _model(function_tmpdir)
    bct = _bct(ml, mcomp=2, conc=[21.0, 0.0], irxncb=irxncb, **RX_KW)
    text = _written(bct, function_tmpdir)
    assert text.splitlines()[2].split()[:2] == [str(irxncb), "1"]
    units = _nam_units(ml)
    if irxncb > 0:
        assert units.get(irxncb) == "DATA(BINARY)"
    else:
        assert 45 not in units


def test_rx_irxncb_loaded(function_tmpdir):
    ml = _model(function_tmpdir)
    path = _hand(
        function_tmpdir, _head(mcomp=2, opts=RX) + _block(45) + _consts(PRS, 21.0, 0.0)
    )
    pk = ml.mfnam_packages
    eud = {
        150: NamData("BCT", path, None, pk),
        45: NamData("DATA(BINARY)", str(function_tmpdir / "m.rxn"), None, pk),
    }
    bct = MfUsgBct.load(path, ml, ext_unit_dict=eud)
    assert bct.irxncb == 45
    assert _nam_units(ml).get(45) == "DATA(BINARY)"
    assert 45 in ml.pop_key_list


def test_rx_irxncb_loaded_keeps_file_name(function_tmpdir):
    """The name of unit IRXNCB comes from the name file."""
    ml = _model(function_tmpdir)
    path = _hand(
        function_tmpdir, _head(mcomp=2, opts=RX) + _block(45) + _consts(PRS, 21.0, 0.0)
    )
    pk = ml.mfnam_packages
    eud = {
        150: NamData("BCT", path, None, pk),
        45: NamData("DATA(BINARY)", str(function_tmpdir / "flux.rxb"), None, pk),
    }
    MfUsgBct.load(path, ml, ext_unit_dict=eud)
    ml.write_name_file()
    lines = (Path(ml.model_ws) / f"{ml.name}.nam").read_text().splitlines()
    assert [ln.split()[2] for ln in lines if ln.split()[1:2] == ["45"]] == ["flux.rxb"]


def test_rx_load_error_closes_handle(function_tmpdir):
    """A ValueError in the reaction block closes the file (as the other
    load errors do)."""
    path = _hand(
        function_tmpdir,
        _head(mcomp=2, opts=RX) + _block(k=0.0) + _consts(PRS, 21.0, 0.0),
    )
    with open(path) as f:
        with pytest.raises(ValueError):
            MfUsgBct.load(f, _model(function_tmpdir))
        assert f.closed


def test_rx_load_fixed_record_by_columns(function_tmpdir):
    """Fixed format: IRXNCB NRXN is read with (I10,I10); a free-format line
    stops USG-T 2.8.1 (probe rx05) and is rejected."""
    hand = _head(mcomp=2, opts=RX) + _block(first=" 0 1\n") + _consts(PRS, 21.0, 0.0)
    ml = _model(function_tmpdir, free=False)
    with pytest.raises(ValueError):
        _load(function_tmpdir, ml, hand)


def test_rx_loaded_coefficient_single_precision(function_tmpdir):
    """Coefficients are read as single precision arrays and kept as the
    value written (0.3, not 0.30000001192...)."""
    hand = _head(mcomp=2, opts=RX) + _block(asl=0.3, asr=0.7) + _consts(PRS, 21.0, 0.0)
    bct = _load(function_tmpdir, _model(function_tmpdir), hand)
    assert bct.reactions[0]["reactants"] == [(1, 0.3)]
    assert bct.reactions[0]["products"] == [(2, 0.7)]


def test_vs_write_rechecks_species(function_tmpdir):
    """sollimvar with another number of species than mcomp: ValueError on
    write, before the file is opened."""
    bct = _bct(
        _model(function_tmpdir),
        variable_solubility=True,
        sollimvar=5.0,
        solslopevar=0.5,
    )
    bct.sollimvar = []
    path = Path(function_tmpdir) / "bad.bct"
    bct.fn_path = str(path)
    with pytest.raises(ValueError, match="sollimvar"):
        bct.write_file()
    assert not path.exists()


# ------------------------------------------- multiple reactions (gate 4)

# NRXN >= 2 with a side of two or more participants: USG-T 2.8.1 reads the
# side with U1DINT(IPARTL(IR,1), ...) into IPARTL(NRXN, NRXPART), which is
# stored by columns, and stops with "COMPONENT INDEX OUT OF RANGE: 0"
# (gwt2rxnu1.f lines 90-140; probes rx60-rx63). NotImplementedError.
MULTI_PARTICIPANTS = {
    "first_two_reactants": [
        {"k": 0.002, "reactants": [(1, 1.0), (2, 2.0)], "products": [(3, 1.0)]},
        {"k": 0.01, "reactants": [(3, 1.0)], "products": [(1, 1.0)]},
    ],
    "two_products": [
        {"k": 0.01, "reactants": [(1, 1.0)], "products": [(2, 1.0), (3, 1.0)]},
        {"k": 0.005, "reactants": [(2, 1.0)], "products": [(1, 1.0)]},
    ],
    "last_two_reactants": [
        {"k": 0.01, "reactants": [(3, 1.0)], "products": [(1, 1.0)]},
        {"k": 0.002, "reactants": [(1, 1.0), (2, 2.0)], "products": [(3, 1.0)]},
    ],
}
M3 = {"mcomp": 3, "conc": [10.0, 8.0, 0.0], "reaction1": True, "amwcomp": TWO_AMW}
MULTI_PARAMS = pytest.mark.parametrize("case", list(MULTI_PARTICIPANTS))


@MULTI_PARAMS
def test_rx_multi_participants_guard_construction(function_tmpdir, case):
    ml = _model(function_tmpdir)
    before = _state(ml)
    with pytest.raises(NotImplementedError, match="NRXN"):
        _bct(ml, **M3, reactions=MULTI_PARTICIPANTS[case])
    assert _state(ml) == before


@MULTI_PARAMS
def test_rx_multi_participants_guard_load(function_tmpdir, case):
    hand = (
        _head(mcomp=3, opts=RX)
        + _rx_text(MULTI_PARTICIPANTS[case], TWO_AMW)
        + _consts(PRS, 10.0, 8.0, 0.0)
    )
    ml = _model(function_tmpdir)
    before = _state(ml)
    with open(_hand(function_tmpdir, hand)) as f:
        with pytest.raises(NotImplementedError, match="NRXN"):
            MfUsgBct.load(f, ml)
        assert f.closed
    assert _state(ml) == before


@MULTI_PARAMS
def test_rx_multi_participants_guard_write(function_tmpdir, case):
    bct = _bct(_model(function_tmpdir), **M3, reactions=TWO_REACTIONS)
    bct.reactions = MULTI_PARTICIPANTS[case]
    path = Path(function_tmpdir) / "bad.bct"
    bct.fn_path = str(path)
    with pytest.raises(NotImplementedError, match="NRXN"):
        bct.write_file()
    assert not path.exists()


def test_rx_one_reaction_two_reactants(function_tmpdir):
    """NRXN = 1 with two reactants runs in USG-T 2.8.1 (probe rx65): no guard."""
    rxn = MULTI_PARTICIPANTS["first_two_reactants"][:1]
    bct = _bct(_model(function_tmpdir), **M3, reactions=rxn)
    hand = (
        _head(mcomp=3, opts=RX) + _rx_text(rxn, TWO_AMW) + _consts(PRS, 10.0, 8.0, 0.0)
    )
    assert _parse(_written(bct, function_tmpdir)) == _parse(hand)
    assert _load(function_tmpdir, _model(function_tmpdir), hand).reactions == rxn


# ------------------------------------------- item 1 word limit (gate 4)


# Item 1 is read word by word while LLOC < 200 (glo2btnu1.f lines 64-141);
# URWORD leaves LLOC after the delimiter of the word (utl7u1.f), so a word
# is read when the word before it ends at column 197 or before (probes
# rx80 and vs70: 197 read, 198 not, both builds). In fixed format the 19
# fields take columns 1-190 and one option word is read.
@pytest.mark.parametrize("end, read", [(197, True), (198, False)])
def test_record1_word_limit(end, read):
    line = f"{0:10d}" * 19 + " " + "X" * (end - 191) + " REACTION1"
    assert ("REACTION1" in MfUsgBct._record1_words(line)) is read


def test_record1_word_after_comma():
    """A comma ends a word as a blank does (URWORD; probes vs71, rx73)."""
    line = f"{0:10d}" * 19 + " " + "X" * 5 + ",REACTION1"
    assert MfUsgBct._record1_words(line)[-2:] == ["XXXXX", "REACTION1"]


def test_record1_word_after_column_200(function_tmpdir):
    """A word that starts after column 200 is read when the word before it
    ends at column 197 (probe rx81)."""
    line = f"{0:10d}" * 19 + " XXXXXX" + " " * 8 + "REACTION1"
    assert line.index("REACTION1") + 1 == 206
    assert "REACTION1" in MfUsgBct._record1_words(line)


# fixed format: the other option word would not be read (probes rx80-rx83:
# USG-T 2.8.1 stops, or runs without the option and gives other results)
LIMIT_CASES = {
    "vs_rx": {
        "variable_solubility": True,
        "sollimvar": [5.0, 5.0],
        "solslopevar": [0.5, 0.5],
    },
    "solubility_rx": {"solubility": True, "sollim": 5.0, "solslope": 0.5},
    "timeweight_rx": {"timeweight": 0.5},
    "vs_timeweight": {
        "variable_solubility": True,
        "sollimvar": [5.0, 5.0],
        "solslopevar": [0.5, 0.5],
        "timeweight": 0.5,
    },
}


@pytest.mark.parametrize("case", list(LIMIT_CASES))
def test_rx_vs_record1_limit_fixed(function_tmpdir, case):
    rx = RX_KW if case.endswith("_rx") else {}
    kw = {"mcomp": 2, "conc": [21.0, 0.0], **rx, **LIMIT_CASES[case]}
    bct = _bct(_model(function_tmpdir, free=False), **kw)
    path = Path(function_tmpdir) / "bad.bct"
    bct.fn_path = str(path)
    with pytest.raises(ValueError, match="column"):
        bct.write_file()
    assert not path.exists()


def test_rx_vs_words_written_first(function_tmpdir):
    """REACTION1 and VARIABLE_SOLUBILITY are written before the other
    option words of item 1."""
    bct = _bct(
        _model(function_tmpdir),
        mcomp=2,
        conc=[21.0, 0.0],
        timeweight=0.5,
        chaindecay=True,
        nparent=[0, 0],
        **LIMIT_CASES["vs_rx"],
        **RX_KW,
    )
    words = _written(bct, function_tmpdir).splitlines()[1].split()[19:]
    assert words == [
        "VARIABLE_SOLUBILITY",
        "REACTION1",
        "TIMEWEIGHT",
        "0.5",
        "CHAINDECAY",
    ]


# ---------------------------------------- item 1 limit on load (gate 5)

# USG-T 2.8.1 and 2.7.0 do not read VARIABLE_SOLUBILITY or REACTION1 after
# a word that ends at column 198 or later, in free and in fixed format
# (probes n1_vs_free_end198, n1f_vs_fixed_end198, n1_rx_noblock_*_end198):
# FloPy loads the file as the engine reads it and warns (UserWarning).
VS_LIMIT = {
    "ifod": 1,
    "fodrw": FOD,
    "variable_solubility": True,
    "sollimvar": 5.0,
    "solslopevar": 0.5,
}


def _past(text, word, end, then=""):
    """``text`` (as FloPy writes it) with its option words replaced by a word
    of X that ends at column ``end``, then ``word``."""
    head, item1, rest = text.split("\n", 2)
    nums = re.split(r" +[A-Z]", item1.rstrip(), maxsplit=1)[0]
    return f"{then}{nums} {'X' * (end - len(nums) - 1)} {word}\n{rest}"


@pytest.mark.parametrize("free", [True, False], ids=["free", "fixed"])
@pytest.mark.parametrize("end", [197, 198])
def test_vs_load_column_limit(function_tmpdir, free, end):
    text = _written(
        _bct(_model(function_tmpdir, free=free), **VS_LIMIT), function_tmpdir
    )
    hand = _past(text, "VARIABLE_SOLUBILITY", end)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        bct = _load(function_tmpdir, _model(function_tmpdir, free=free), hand)
    lost = [x for x in w if "VARIABLE_SOLUBILITY" in str(x.message)]
    if end == 197:
        assert bct.solubility == 2 and not lost
        assert _parse(_written(bct, function_tmpdir, "re.bct")) == _parse(text)
    else:
        # read as the engine reads it: SOLLIMVAR and SOLSLOPEVAR become
        # FODRW and CONC
        assert not bct.solubility and len(lost) == 1
        assert issubclass(lost[0].category, UserWarning)
        plain = _bct(_model(function_tmpdir, free=free), ifod=1, fodrw=5.0, conc=0.5)
        assert _parse(_written(bct, function_tmpdir, "re.bct")) == _parse(
            _written(plain, function_tmpdir, "plain.bct")
        )


@pytest.mark.parametrize("free", [True, False], ids=["free", "fixed"])
def test_vs_load_after_solubility_past_limit(function_tmpdir, free):
    """SOLUBILITY read, VARIABLE_SOLUBILITY after the limit: ISOLUBILITY is 1
    as in the engine (probes n1_sol_then_vs_free, n1f_sol_then_vs_fixed)."""
    kw = {"ifod": 1, "fodrw": FOD, "solubility": True, "sollim": 9.0, "solslope": 0.5}
    text = _written(_bct(_model(function_tmpdir, free=free), **kw), function_tmpdir)
    head, item1, rest = text.split("\n", 2)
    item1 = item1.rstrip()
    if free:
        item1 += " " + "X" * (197 - len(item1))  # SOLUBILITY ... X ends at 198
    hand = f"{head}\n{item1} VARIABLE_SOLUBILITY\n{rest}"
    with pytest.warns(UserWarning, match="VARIABLE_SOLUBILITY"):
        bct = _load(function_tmpdir, _model(function_tmpdir, free=free), hand)
    assert bct.solubility == 1
    assert _parse(_written(bct, function_tmpdir, "re.bct")) == _parse(text)


@pytest.mark.parametrize("free", [True, False], ids=["free", "fixed"])
def test_vs_load_then_solubility_past_limit(function_tmpdir, free):
    """VARIABLE_SOLUBILITY read, SOLUBILITY after the limit: ISOLUBILITY
    stays 2 as in the engine, with a warning (probes n2_vs_in_sol_out_*)."""
    text = _written(
        _bct(_model(function_tmpdir, free=free), **VS_LIMIT), function_tmpdir
    )
    head, item1, rest = text.split("\n", 2)
    item1 = item1.rstrip()
    if free:
        item1 += " " + "X" * (197 - len(item1))  # the X word ends at 198
    hand = f"{head}\n{item1} SOLUBILITY\n{rest}"
    with pytest.warns(UserWarning, match="SOLUBILITY after column 197"):
        bct = _load(function_tmpdir, _model(function_tmpdir, free=free), hand)
    assert bct.solubility == 2
    assert _parse(_written(bct, function_tmpdir, "re.bct")) == _parse(text)


@pytest.mark.parametrize("free", [True, False], ids=["free", "fixed"])
def test_solubility_alone_past_limit_as_base(function_tmpdir, free):
    """SOLUBILITY alone after the limit is still loaded, as the base loads it
    (USG-T does not read it: probes n2_sol_out_alone_*; a stated limit)."""
    kw = {"ifod": 1, "fodrw": FOD, "solubility": True, "sollim": 9.0, "solslope": 0.5}
    text = _written(_bct(_model(function_tmpdir, free=free), **kw), function_tmpdir)
    hand = _past(text, "SOLUBILITY", 198)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        bct = _load(function_tmpdir, _model(function_tmpdir, free=free), hand)
    assert bct.solubility == 1
    assert not [x for x in w if "column" in str(x.message)]


@pytest.mark.parametrize("free", [True, False], ids=["free", "fixed"])
@pytest.mark.parametrize("end", [197, 198])
def test_rx_load_column_limit(function_tmpdir, free, end):
    """REACTION1 after the limit is not read; the engine then runs without a
    reaction block (probes n1_rx_noblock_*_end198) and so does FloPy."""
    kw = {"mcomp": 2, "conc": [21.0, 0.0]}
    text = _written(_bct(_model(function_tmpdir, free=free), **kw), function_tmpdir)
    head, item1, rest = text.split("\n", 2)
    nums = item1.rstrip()
    hand = f"{head}\n{nums} {'X' * (end - len(nums) - 1)} REACTION1\n"
    if end == 197:
        hand += (_block() if free else _block(first=f"{0:10d}{1:10d}\n")) + rest
        bct = _load(function_tmpdir, _model(function_tmpdir, free=free), hand)
        assert bct.reaction1 == 1
    else:
        hand += rest
        with pytest.warns(UserWarning, match="REACTION1"):
            bct = _load(function_tmpdir, _model(function_tmpdir, free=free), hand)
        assert not bct.reaction1
        assert _parse(_written(bct, function_tmpdir, "re.bct")) == _parse(text)


def test_rx_vs_record1_limit_free(function_tmpdir):
    """Free format: VARIABLE_SOLUBILITY and REACTION1 come first and are
    always read; a later option word past the limit raises ValueError
    before the file is opened, as in fixed format."""
    bct = _bct(
        _model(function_tmpdir),
        mcomp=2,
        conc=[21.0, 0.0],
        timeweight=0.5,
        chaindecay=True,
        nparent=[0, 0],
        only_satadsorb=True,
        imasswr=50,
        crootname="mfile",
        **LIMIT_CASES["vs_rx"],
        **RX_KW,
    )
    words = MfUsgBct._record1_words(bct._item1_text())
    assert words[19:21] == ["VARIABLE_SOLUBILITY", "REACTION1"]
    path = Path(function_tmpdir) / "bad.bct"
    bct.fn_path = str(path)
    with pytest.raises(ValueError, match="50 MULTIFILE mfile"):
        bct.write_file()
    assert not path.exists()


# ---------------------------------- commas and tabs between words (gate 4)

# URWORD ends a word at a blank, a comma or a tab (utl7u1.f); USG-T 2.8.1
# and 2.7.0 read these forms (probes vs71, rx73-rx75)
COMMA_FORMS = {
    "comma_before_vs": _head(ifod=1, opts=" FOO,VARIABLE_SOLUBILITY"),
    "solubility_comma_vs": _head(ifod=1, opts=" SOLUBILITY,VARIABLE_SOLUBILITY"),
    "record1_commas": _head(ifod=1, opts=VS).strip().replace(" ", ",") + "\n",
    "tab_before_vs": _head(ifod=1, opts="\tVARIABLE_SOLUBILITY"),
}


@pytest.mark.parametrize("case", list(COMMA_FORMS))
def test_vs_option_words_comma(function_tmpdir, case):
    hand = COMMA_FORMS[case] + _consts(PRS, 5.0, 0.5, FOD, CONC)
    bct = _load(function_tmpdir, _model(function_tmpdir), hand)
    assert (bct.solubility, bct.ifod) == (2, 1)
    assert (_value(bct.sollimvar[0]), _value(bct.solslopevar[0])) == (5.0, 0.5)
    assert _parse(_written(bct, function_tmpdir)) == _parse(VS_CASES["disu"][2])


def test_rx_option_after_comma(function_tmpdir):
    hand = _head(mcomp=2, opts=",REACTION1") + _block() + _consts(PRS, 21.0, 0.0)
    bct = _load(function_tmpdir, _model(function_tmpdir), hand)
    assert (bct.reaction1, bct.reactions) == (1, A_TO_B)


@pytest.mark.parametrize(
    "first",
    ["0,1\n", "0, 1\n", "0,,1\n", "0\t1\n"],
    ids=["comma", "comma_space", "two_commas", "tab"],
)
def test_rx_control_record_separators(function_tmpdir, first):
    """IRXNCB NRXN in free format is read with URWORD (gwt2rxnu1.f lines
    46-48; probe rx75)."""
    hand = _head(mcomp=2, opts=RX) + _block(first=first) + _consts(PRS, 21.0, 0.0)
    bct = _load(function_tmpdir, _model(function_tmpdir), hand)
    assert (bct.irxncb, bct.reactions) == (0, A_TO_B)


# ----------------------------------------- blank lines in the block (gate 4)

# a blank line where U1DINT or U1DREL read an array control record: USG-T
# 2.8.1 stops (probes rx77, rx78); FloPy raises ValueError
ONE_SIDE = "1\nCONSTANT 1\nCONSTANT 1.0\n"
BLANK_AT = {
    "ipartl": "0 1\n0.01\n1\n\nCONSTANT 1\nCONSTANT 1.0\n" + ONE_SIDE,
    "astol": "0 1\n0.01\n1\nCONSTANT 1\n\nCONSTANT 1.0\n" + ONE_SIDE,
    "ipartr": "0 1\n0.01\n" + ONE_SIDE + "1\n\nCONSTANT 1\nCONSTANT 1.0\n",
    "amwcomp": "0 1\n0.01\n" + ONE_SIDE + ONE_SIDE + "\n",
}


@pytest.mark.parametrize("case", list(BLANK_AT))
def test_rx_load_blank_line_before_array(function_tmpdir, case):
    hand = (
        _head(mcomp=2, opts=RX)
        + BLANK_AT[case]
        + "INTERNAL 1.0 (FREE) -1\n0.1 0.05\n"
        + _consts(PRS, 21.0, 0.0)
    )
    ml = _model(function_tmpdir)
    before = _state(ml)
    with pytest.raises(ValueError, match="blank"):
        _load(function_tmpdir, ml, hand)
    assert _state(ml) == before


# --------------------------------- attributes changed after build (gate 4)

ATTRIBUTE_CHANGES = {
    "reaction1_off": ({"mcomp": 2, "conc": [21.0, 0.0], **RX_KW}, {"reaction1": None}),
    "reaction1_on": ({"mcomp": 2, "conc": [21.0, 0.0]}, {"reaction1": 1}),
    "variable_solubility_off": (
        {"variable_solubility": True, "sollimvar": 5.0, "solslopevar": 0.5},
        {"solubility": None},
    ),
}


@pytest.mark.parametrize("case", list(ATTRIBUTE_CHANGES))
def test_option_word_change_rejected_before_open(function_tmpdir, case):
    """The REACTION1 and VARIABLE_SOLUBILITY words are set when the package
    is built: reaction1 or solubility changed afterwards raise ValueError
    before the file is opened, never a file without its block or arrays."""
    kw, change = ATTRIBUTE_CHANGES[case]
    bct = _bct(_model(function_tmpdir), **kw)
    for name, value in change.items():
        setattr(bct, name, value)
    path = Path(function_tmpdir) / "bad.bct"
    bct.fn_path = str(path)
    with pytest.raises(ValueError, match="built"):
        bct.write_file()
    assert not path.exists()


# ------------------------------------------- unchanged without these options

# text the base writer (f56218d0) produces for these configurations, after
# the heading line (captured from the base export, see the gate 2 report)
BASE_TEXT = {
    "disu_plain": (
        {},
        {},
        "   1   0   1   1   0   0   0  -9.990000e+02   1.000000e-06   0   0"
        "   0.000000e+00   0   0   0   0   0   0   0 \n"
        "CONSTANT    2.100000E-01                           #prsity"
        "                        \n"
        "CONSTANT    2.100000E+01                           #conc comp 1"
        "                   \n",
    ),
    "dis_solubility": (
        {"structured": True},
        {
            "iadsorb": 1,
            "adsorb": 1.1,
            "bulkd": 1.61,
            "ifod": 1,
            "fodrw": 3.2,
            "solubility": True,
            "sollim": 5.0,
            "solslope": 0.5,
        },
        "   1   0   1   1   0   1   0  -9.990000e+02   1.000000e-06   0   0"
        "   0.000000e+00   0   1   0   0   0   0   0  SOLUBILITY \n"
        "CONSTANT    2.100000E-01                           #prsity"
        "                        \n"
        "CONSTANT    1.610000E+00                           #bulkd"
        "                         \n"
        "CONSTANT    5.000000E+00                           #sollim"
        "                        \n"
        "CONSTANT    5.000000E-01                           #solslope"
        "                      \n"
        "CONSTANT    1.100000E+00                           #adsorb comp 1"
        "                 \n"
        "CONSTANT    3.200000E+00                           #fodrw comp 1"
        "                  \n"
        "CONSTANT    2.100000E+01                           #conc comp 1"
        "                   \n",
    ),
    "disu_m2_heat": (
        {},
        {
            "mcomp": 2,
            "conc": [21.0, 22.0],
            **{k: v for k, v in HEAT.items() if k != "bulkd"},
            "bulkd": 1.61,
        },
        "   1   0   2   1   0   0   0  -9.990000e+02   1.000000e-06   0   0"
        "   0.000000e+00   0   0   0   1   0   0   0 \n"
        "  5.80e-01  1.00e+03  4.20e+03\n"
        "CONSTANT    2.100000E-01                           #prsity"
        "                        \n"
        "CONSTANT    1.610000E+00                           #bulkd"
        "                         \n"
        "CONSTANT    5.100000E+01                           #htcaps"
        "                        \n"
        "CONSTANT    5.200000E+01                           #htconds"
        "                       \n"
        "CONSTANT    2.100000E+01                           #conc comp 1"
        "                   \n"
        "CONSTANT    2.200000E+01                           #conc comp 2"
        "                   \n"
        "CONSTANT    3.100000E+01                           #heat"
        "                          \n",
    ),
}


@pytest.mark.parametrize("case", list(BASE_TEXT))
def test_text_unchanged_without_options(function_tmpdir, case):
    """Byte lock: a BCT without VARIABLE_SOLUBILITY or REACTION1 is written as
    the base writes it (heading line excluded: it carries the version)."""
    model_kw, kw, expected = BASE_TEXT[case]
    bct = _bct(_model(function_tmpdir, **model_kw), **kw)
    f = io.StringIO()
    bct.write_file(f=f)
    assert f.getvalue().split("\n", 1)[1] == expected


# ------------------------------------------------------- engine (requires_usgt)

ENG_GRID = _consts(0.2, 0.0, 0.0, 0.0)  # PRSITY, ANGLEX, DL, DT


def _eng_head(mcomp=1, ifod=0, opts=""):
    return f" 1 0 {mcomp} 1 1 0 0 -999.0 1.0e-6 1 0 0.0 0 {ifod} 0 0 0 0 0{opts}\n"


def _eng_model(ws, bct_kw, dpt=None):
    """5-node DISU line, one layer, no flow; IDISP=1 with DL=DT=0."""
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
        fahl=100.0,
        top=10.0,
        bot=0.0,
        area=100.0,
        nper=1,
        perlen=10.0,
        nstp=2,
        steady=False,
    )
    MfUsgBas(ml, ibound=1, strt=9.5)
    MfUsgLpf(ml, laytyp=0, hk=1.0, ss=1.0e-3)
    MfUsgSms(ml, linmeth=1)
    kw = {"prsity": 0.2, "idisp": 1, "dl": 0.0, "dt": 0.0, "conc": 10.0}
    bct = MfUsgBct(ml, **{**kw, **bct_kw})
    if dpt is not None:
        MfUsgDpt(ml, phif=0.3, prsityim=0.25, bulkdim=1.6, dlim=0.0, ddtr=0.0, **dpt)
    MfUsgOc(
        ml,
        stress_period_data={
            (0, 1): ["save head", "save concentration", "save budget", "print budget"]
        },
    )
    return ml, bct


def _eng_run(ml, bct, hand=None):
    """Write (the BCT by hand if given) and run. Returns (normal termination,
    CON bytes, listing text, engine version (major, minor))."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        if hand is None:
            ml.write_input()
        else:
            ml.write_input(
                SelPackList=[p.name[0] for p in ml.packagelist if p.name[0] != "BCT"]
            )
            Path(bct.fn_path).write_text("# hand-written BCT\n" + hand)
    success, buff = ml.run_model(silent=True, report=True)
    ws = Path(ml.model_ws)
    lst = (ws / "m.list").read_text(errors="replace")
    version = re.search(r"USG-TRANSPORT VERSION\s+(\d+)\.(\d+)", lst).groups()
    ok = success and any("normal termination" in b.lower() for b in buff)
    con = (ws / "m.con").read_bytes() if ok else None
    return ok, con, lst, (int(version[0]), int(version[1]))


def _conc(data):
    """{record index: values} of an unstructured single-precision CON file."""
    out, off = [], 0
    while off < len(data):
        n1, n2 = struct.unpack_from("<ii", data, off + 32)
        n = n2 - n1 + 1
        out.append(np.array(struct.unpack_from(f"<{n}f", data, off + 44)))
        off += 44 + 4 * n
    return out


def _budget(lst, label):
    """Cumulative values of the last listing lines that start with label."""
    return [
        float(m.group(1))
        for m in re.finditer(rf"^\s*{label}\s*=\s*(\S+)", lst, flags=re.MULTILINE)
    ]


def _skip_reaction1_270(version):
    if version < (2, 8):
        pytest.skip("USG-T 2.7.0 does not read REACTION1 and stops (probe rx01)")


VS_ENG = {"ifod": 1, "fodrw": 0.05, "variable_solubility": True}
SOL_ENG = {"ifod": 1, "fodrw": 0.05, "solubility": True}


@requires_usgt
def test_vs_engine_flopy_equals_hand(function_tmpdir):
    hand = _eng_head(ifod=1, opts=VS) + ENG_GRID + _consts(5.0, 2.0, 0.05, 10.0)
    fa = _eng_run(
        *_eng_model(
            function_tmpdir / "flopy", {**VS_ENG, "sollimvar": 5.0, "solslopevar": 2.0}
        )
    )
    fb = _eng_run(*_eng_model(function_tmpdir / "hand", {}), hand=hand)
    assert fb[0], "hand-written file did not run"
    assert fa[0] and fa[1] == fb[1]


@requires_usgt
def test_vs_engine_uniform_equals_solubility(function_tmpdir):
    """Uniform SOLLIMVAR/SOLSLOPEVAR give the concentrations and the
    precipitated mass of SOLUBILITY with the same values (probes vs01, vs02)."""
    va = _eng_run(
        *_eng_model(
            function_tmpdir / "var", {**VS_ENG, "sollimvar": 5.0, "solslopevar": 2.0}
        )
    )
    sa = _eng_run(
        *_eng_model(
            function_tmpdir / "sol",
            {**SOL_ENG, "sollim": 5.0, "solslope": 2.0},
        )
    )
    assert va[0] and sa[0]
    assert va[1] == sa[1]
    precip = _budget(va[2], "MASS PRECIP")
    assert precip and precip == _budget(sa[2], "MASS PRECIP")
    assert max(precip) > 0.0


@requires_usgt
def test_vs_engine_zone_sensitivity(function_tmpdir):
    """A limit (or a slope) changed in node 3 changes only node 3, to the value
    of SOLUBILITY with that limit (slope) everywhere."""
    runs = {
        "ref": {"sollimvar": 5.0, "solslopevar": 2.0},
        "lim": {"sollimvar": [np.array([5, 5, 9.9, 5, 5.0])], "solslopevar": 2.0},
        "slope": {"sollimvar": 5.0, "solslopevar": [np.array([2, 2, 0.5, 2, 2.0])]},
    }
    c = {}
    for k, kw in runs.items():
        ok, con, _, _ = _eng_run(*_eng_model(function_tmpdir / k, {**VS_ENG, **kw}))
        assert ok, k
        c[k] = _conc(con)[-1]
    sol = {}
    for k, (lim, slope) in {"lim": (9.9, 2.0), "slope": (5.0, 0.5)}.items():
        ok, con, _, _ = _eng_run(
            *_eng_model(
                function_tmpdir / f"sol_{k}",
                {**SOL_ENG, "sollim": lim, "solslope": slope},
            )
        )
        assert ok
        sol[k] = _conc(con)[-1]
    for k in ("lim", "slope"):
        changed = np.abs(c[k] - c["ref"]) > 1e-4
        assert changed.tolist() == [False, False, True, False, False], k
        assert c[k][2] == sol[k][2]


def _heun(c0, rate, dt, nstp):
    """SGWT2RXN1RK (gwt2rxnu1.f) for one reactant: Heun sub-steps, rate in
    mol per unit water volume (AKRXN / (PRSITY * Sn), Sn = 1 here)."""
    x = c0
    for _ in range(nstp):
        nsub = 1 + int(10.0 * rate * dt)
        h = dt / nsub
        for _ in range(nsub):
            r = rate * x
            xp = max(x - r * h, 0.0)
            x = max(x - 0.5 * (r + rate * xp) * h, 0.0)
    return x


RX_ENG = {"mcomp": 2, "conc": [10.0, 0.0], **RX_KW}
RX_ENG_HAND = (
    _eng_head(mcomp=2, opts=RX)
    + "0 1\n0.01\n1\nCONSTANT 1\nCONSTANT 1.0\n1\nCONSTANT 2\nCONSTANT 1.0\n"
    + "INTERNAL 1.0 (FREE) -1\n0.1 0.05\n"
    + ENG_GRID
    + _consts(10.0, 0.0)
)


@requires_usgt
def test_rx_engine_flopy_equals_hand(function_tmpdir):
    fb = _eng_run(*_eng_model(function_tmpdir / "hand", {"mcomp": 2}), hand=RX_ENG_HAND)
    _skip_reaction1_270(fb[3])
    fa = _eng_run(*_eng_model(function_tmpdir / "flopy", RX_ENG))
    assert fb[0], "hand-written file did not run"
    assert fa[0] and fa[1] == fb[1]


@pytest.mark.parametrize("k", [0.01, 0.02])
@requires_usgt
def test_rx_engine_known_solution(function_tmpdir, k):
    """A -> B, no flow: A and B follow the engine integrator (rate k / (PRSITY * Sn),
    molecular weights 0.1 and 0.05) and the MASS REACTION budget closes."""
    reactions = [{"k": k, "reactants": [(1, 1.0)], "products": [(2, 1.0)]}]
    ok, con, lst, version = _eng_run(
        *_eng_model(function_tmpdir, {**RX_ENG, "reactions": reactions})
    )
    _skip_reaction1_270(version)
    assert ok
    a, b = _conc(con)[-2:]
    xa0 = 10.0 / 0.1
    xa = _heun(xa0, k / 0.2, 5.0, 2)
    assert np.allclose(a, xa * 0.1, rtol=1e-5)
    assert np.allclose(b, (xa0 - xa) * 0.05, rtol=1e-5)
    # far from the exact exponential only by the integrator
    assert math.isclose(a[0], 10.0 * math.exp(-k / 0.2 * 10.0), rel_tol=5e-3)
    react = _budget(lst, "MASS REACTION")
    water = 5 * 100.0 * 10.0 * 0.2
    # comp 1: IN 0, OUT (10 - A) * water; comp 2: IN B * water, OUT 0
    assert math.isclose(react[-3], (10.0 - a[0]) * water, rel_tol=1e-4)
    assert math.isclose(react[-2], b[0] * water, rel_tol=1e-4)


@requires_usgt
def test_rx_engine_irxncb_file(function_tmpdir):
    ml, bct = _eng_model(function_tmpdir, {**RX_ENG, "irxncb": 45})
    ok, _, _, version = _eng_run(ml, bct)
    _skip_reaction1_270(version)
    assert ok
    name = _nam_file_of_unit(ml, 45)
    assert b"MASS REACTION" in (Path(ml.model_ws) / name).read_bytes()


def _nam_file_of_unit(ml, unit):
    text = (Path(ml.model_ws) / f"{ml.name}.nam").read_text()
    for t in (ln.split() for ln in text.splitlines()):
        if len(t) >= 3 and t[1] == str(unit):
            return t[2]
    raise AssertionError(f"unit {unit} not in the name file")


@requires_usgt
def test_rx_engine_dpt(function_tmpdir):
    """With DPT the reaction also runs in the immobile domain (IM MASS
    REACTION, probe rx29); FloPy file = hand-written file."""
    dpt = {"concim": [10.0, 0.0]}
    fb = _eng_run(
        *_eng_model(function_tmpdir / "hand", {"mcomp": 2}, dpt=dpt), hand=RX_ENG_HAND
    )
    _skip_reaction1_270(fb[3])
    fa = _eng_run(*_eng_model(function_tmpdir / "flopy", RX_ENG, dpt=dpt))
    assert fb[0] and fa[0]
    assert fa[1] == fb[1]
    assert max(_budget(fa[2], "IM MASS REACTION")) > 0.0


TWO_ENG_HAND = (
    _eng_head(mcomp=3, opts=RX) + TWO_BLOCK + ENG_GRID + _consts(12.0, 3.0, 0.0)
)


@requires_usgt
def test_rx_engine_two_reactions(function_tmpdir):
    """A -> 1.5 B, B -> C with NRXN = 2 (probe rx64): FloPy file =
    hand-written file, and the second reaction runs (C > 0)."""
    kw = {
        "mcomp": 3,
        "conc": [12.0, 3.0, 0.0],
        "reaction1": True,
        "reactions": TWO_REACTIONS,
        "amwcomp": TWO_AMW,
    }
    fb = _eng_run(
        *_eng_model(function_tmpdir / "hand", {"mcomp": 3}), hand=TWO_ENG_HAND
    )
    _skip_reaction1_270(fb[3])
    fa = _eng_run(*_eng_model(function_tmpdir / "flopy", kw))
    assert fb[0], "hand-written file did not run"
    assert fa[0] and fa[1] == fb[1]
    assert "REACTION EQUATION NUMBER   2" in fa[2]
    assert _conc(fa[1])[-1].min() > 0.0
