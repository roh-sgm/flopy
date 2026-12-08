"""MfUsgDpt (USG-T DPT) block 2: SD_MASS_TR, SPTLRCTIM, immobile components.

Expected read sequences are written by hand from GWT2DPTU1AR (USG-T 2.8.1
gwt2dptu1.f; line numbers below are 2.8.1). They never come from the FloPy
writer. Every array is one CONSTANT record with a distinct value, so the
sequence of values identifies the arrays. Engine tests (requires_usgt) compare
a FloPy file with a hand-written file on the same model, on a one-layer DISU
grid with IDISP=1.

Species loop DO ICOMP=1,NTCOMP (364-634), for each component: SPTLRCTIM, one
array per parent, with BCT CHAINDECAY and SPATIALREACT (369-385); ADSORBIM,
FLICHIM, the decay arrays (399-586); DDTTRSD with SD_MASS_TR, only for
ICOMP <= MCOMPT (590-600); CONCIM (604-631). DDTTR is read only without
SD_MASS_TR (301-308).
"""

import io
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
    MfUsgBcf,
    MfUsgBct,
    MfUsgDisU,
    MfUsgDpf,
    MfUsgDpt,
    MfUsgLpf,
    MfUsgOc,
    MfUsgSms,
)

# distinct values per array
PHIF, PRS, BULK, DLIM, DDTR, SIM = 0.41, 0.21, 1.61, 0.51, 0.111, 0.91
D1, D2, D3 = 0.121, 0.131, 0.141  # DDTTRSD per species
S1, S2 = 0.71, 0.72  # SPTLRCTIM per parent
C1, C2, C3 = 11.0, 12.0, 13.0  # CONCIM
SENTINEL = "SENTINEL DPT FILE\n"
BCT_KW = {"mcomp": 1, "icbndflg": 1, "idisp": 0, "prsity": 0.2, "conc": 21.0}
BASE = {
    "phif": PHIF,
    "prsityim": PRS,
    "bulkdim": BULK,
    "dlim": DLIM,
    "ddtr": DDTR,
    "sim": SIM,
}
SD_2_70 = "SD_MASS_TR is USG-T 2.8.1 input"


def _model(ws, name, bct, dpf=False):
    m = MfUsg(modelname=name, model_ws=str(ws), structured=False)
    MfUsgDisU(
        m,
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
    MfUsgBas(m)
    if dpf:
        MfUsgBcf(m)
        MfUsgDpf(m)
    MfUsgBct(m, **{**BCT_KW, **bct})
    return m


def _values(text):
    """(header tokens, CONSTANT values) of a DPT file text."""
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    head = lines[0].split()
    vals = []
    for ln in lines[1:]:
        t = ln.split()
        assert t[0].upper() == "CONSTANT", ln
        vals.append(round(float(t[1]), 6))
    return head, vals


def _written(dpt):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        dpt.write_file()
    return _values(Path(dpt.fn_path).read_text())


def _hand_text(header, values):
    return header + "\n" + "".join(f"CONSTANT {v}\n" for v in values)


def _assert_rejected_untouched(dpt, exc, match):
    """write_file raises before opening: the file and a handle stay intact."""
    p = Path(dpt.fn_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(SENTINEL)
    with pytest.raises(exc, match=match):
        dpt.write_file()
    assert p.read_text() == SENTINEL
    buf = io.StringIO("PREFIX\n")
    buf.seek(0, io.SEEK_END)
    pos = buf.tell()
    with pytest.raises(exc, match=match):
        dpt.write_file(f=buf)
    assert not buf.closed and buf.getvalue() == "PREFIX\n" and buf.tell() == pos


def _first(util):
    return round(float(util.array.ravel()[0]), 6)


def _load_reload(ws, name, bct, header, values, dpf=False, written_head=None):
    """Load a hand-written file, check the cursor, write it again and compare
    the written sequence with the hand-written one. written_head is the
    header FloPy writes back when the hand-written options are not in its
    own case and order."""
    body = _hand_text(header, values)
    buf = io.StringIO(body)
    m = _model(ws, name, bct, dpf=dpf)
    d = MfUsgDpt.load(buf, m)
    assert not buf.closed and buf.tell() == len(body)
    head, vals = _values(body)
    if written_head is not None:
        head = written_head.split()
    assert _written(d) == (head, vals)
    return d


# ================================================================ part A
# ---------------------------------------------------------------- SD_MASS_TR

SD2 = {"mcomp": 2, "conc": [21.0, 22.0]}


def test_b2_sd_mass_tr_sequence(function_tmpdir):
    # 153-154 option; 301 no DDTTR; 590-600 DDTTRSD per species before CONCIM
    m = _model(function_tmpdir, "sd", SD2)
    dpt = MfUsgDpt(m, **BASE, concim=[C1, C2], sd_mass_tr=True, ddtrsd=[D1, D2])
    head, vals = _written(dpt)
    assert head == ["0", "0", "1", "0", "0", "0", "0", "SD_MASS_TR"]
    assert vals == [PHIF, PRS, D1, C1, D2, C2]


def test_b2_sd_mass_tr_with_reactions_sequence(function_tmpdir):
    # DDTTRSD after the adsorption and decay arrays of each species (590)
    m = _model(function_tmpdir, "sdr", SD2)
    dpt = MfUsgDpt(
        m,
        **BASE,
        iadsorbim=1,
        izodim=1,
        ifodim=1,
        adsorbim=[1.1, 1.2],
        zodrwim=[3.1, 3.2],
        fodrwim=[5.1, 5.2],
        concim=[C1, C2],
        sd_mass_tr=True,
        ddtrsd=[D1, D2],
    )
    vals = _written(dpt)[1]
    assert vals == [PHIF, PRS, BULK, 1.1, 3.1, 5.1, D1, C1, 1.2, 3.2, 5.2, D2, C2]


def test_b2_sd_mass_tr_scalar_ddtrsd(function_tmpdir):
    m = _model(function_tmpdir, "sds", SD2)
    dpt = MfUsgDpt(m, **BASE, concim=[C1, C2], sd_mass_tr=True, ddtrsd=D3)
    assert _written(dpt)[1] == [PHIF, PRS, D3, C1, D3, C2]
    assert len(dpt.ddtrsd) == 2 and _first(dpt.ddtrsd[1]) == D3


def test_b2_sd_mass_tr_ndarray_ddtrsd(function_tmpdir):
    # a one-dimensional ndarray is a sequence, as for concim
    m = _model(function_tmpdir, "sdnp", SD2)
    dpt = MfUsgDpt(
        m, **BASE, concim=[C1, C2], sd_mass_tr=True, ddtrsd=np.array([D1, D2])
    )
    assert _written(dpt)[1] == [PHIF, PRS, D1, C1, D2, C2]
    with pytest.raises(ValueError, match="ddtrsd"):
        MfUsgDpt(m, **BASE, concim=[C1, C2], sd_mass_tr=True, ddtrsd=np.array([D1]))


def test_b2_sd_mass_tr_dpf_sequence(function_tmpdir):
    # with DPF: no PHIF (263), DLIM with IDISPIM (292), no DDTTR (301)
    m = _model(function_tmpdir, "sdd", SD2, dpf=True)
    dpt = MfUsgDpt(
        m, **BASE, idispim=1, concim=[C1, C2], sd_mass_tr=True, ddtrsd=[D1, D2]
    )
    assert _written(dpt)[1] == [PRS, DLIM, D1, C1, D2, C2]


def test_b2_sd_mass_tr_immobile_without_ddtrsd(function_tmpdir):
    # 590: DDTTRSD only for ICOMP <= MCOMPT; the immobile component reads CONCIM
    m = _model(function_tmpdir, "sdi", {"imcomp": 1, "imconc": 2.0})
    dpt = MfUsgDpt(m, **BASE, concim=[C1, C2], sd_mass_tr=True, ddtrsd=[D1])
    assert _written(dpt)[1] == [PHIF, PRS, D1, C1, C2]


def test_b2_sd_mass_tr_absent_ddtr_written(function_tmpdir):
    # control: without the option DDTTR is written and DDTTRSD is not built
    m = _model(function_tmpdir, "sdn", SD2)
    dpt = MfUsgDpt(m, **BASE, concim=[C1, C2], ddtrsd=[D1, D2])
    assert _written(dpt)[1] == [PHIF, PRS, DDTR, C1, C2]
    assert dpt.sd_mass_tr is False and not hasattr(dpt, "ddtrsd")


@pytest.mark.parametrize(
    "opts, written",
    [
        ("SD_MASS_TR", "SD_MASS_TR"),
        ("sd_mass_tr", "SD_MASS_TR"),
        ("SD_MASS_TR MOBILESAT", "MOBILESAT SD_MASS_TR"),
        ("FRAHK Sd_Mass_Tr", "FRAHK SD_MASS_TR"),
    ],
    ids=["upper", "lower", "before_mobilesat", "after_frahk"],
)
def test_b2_sd_mass_tr_load_reload(function_tmpdir, opts, written):
    # 137-158: the second option loop reads the word anywhere, in any case
    d = _load_reload(
        function_tmpdir,
        "sdl",
        SD2,
        "0 0 1 0 0 0 0 " + opts,
        [PHIF, PRS, D1, C1, D2, C2],
        written_head="0 0 1 0 0 0 0 " + written,
    )
    assert d.sd_mass_tr is True
    assert [_first(u) for u in d.ddtrsd] == [D1, D2]
    assert [_first(u) for u in d.concim] == [C1, C2]


def test_b2_sd_mass_tr_load_with_dpf(function_tmpdir):
    # the second option loop does not depend on IDPF (137-158)
    d = _load_reload(
        function_tmpdir,
        "sdlf",
        SD2,
        "0 0 1 0 0 0 0 SD_MASS_TR",
        [PRS, D1, C1, D2, C2],
        dpf=True,
    )
    assert d.sd_mass_tr is True and [_first(u) for u in d.ddtrsd] == [D1, D2]


def test_b2_sd_mass_tr_warns_2_7_0(function_tmpdir):
    m = _model(function_tmpdir, "sdw", SD2)
    dpt = MfUsgDpt(m, **BASE, concim=[C1, C2], sd_mass_tr=True, ddtrsd=[D1, D2])
    with pytest.warns(UserWarning, match=SD_2_70):
        dpt.write_file()


def test_b2_no_sd_mass_tr_no_warning(function_tmpdir):
    m = _model(function_tmpdir, "sdnw", SD2)
    dpt = MfUsgDpt(m, **BASE, concim=[C1, C2])
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        dpt.write_file()


@pytest.mark.parametrize(
    "ddtrsd", [[D1], [D1, D2, D3], []], ids=["short", "long", "empty"]
)
def test_b2_sd_mass_tr_ddtrsd_length_checked(function_tmpdir, ddtrsd):
    m = _model(function_tmpdir, "sdlc", SD2)
    with pytest.raises(ValueError, match="ddtrsd"):
        MfUsgDpt(m, **BASE, concim=[C1, C2], sd_mass_tr=True, ddtrsd=ddtrsd)


def test_b2_sd_mass_tr_set_after_build_rejected(function_tmpdir):
    m = _model(function_tmpdir, "sdm", SD2)
    dpt = MfUsgDpt(m, **BASE, concim=[C1, C2])
    dpt.sd_mass_tr = True
    _assert_rejected_untouched(dpt, ValueError, "ddtrsd")


def test_b2_sd_mass_tr_ddtr_not_needed(function_tmpdir):
    # with the option DDTTR is not read, so a missing ddtr is not an error
    m = _model(function_tmpdir, "sdnd", SD2)
    dpt = MfUsgDpt(m, **BASE, concim=[C1, C2], sd_mass_tr=True, ddtrsd=[D1, D2])
    del dpt.ddtr
    assert _written(dpt)[1] == [PHIF, PRS, D1, C1, D2, C2]


# ---------------------------------------------------------------- SPTLRCTIM


def _chain(nparent, jparent, mcomp=None, **kw):
    n = mcomp if mcomp is not None else len(nparent)
    sptlrct = [[0.5] * k if k else [] for k in nparent]
    return {
        "mcomp": n,
        "conc": 21.0,
        "chaindecay": True,
        "spatialreact": True,
        "nparent": nparent,
        "jparent": jparent,
        "sptlrct": sptlrct,
        **kw,
    }


CH2 = _chain([0, 1], [0, 1])
CH3 = _chain([0, 0, 2], [0, 0, [1, 2]])


def test_b2_sptlrctim_one_parent_sequence(function_tmpdir):
    # 369-385: comp 2 reads one SPTLRCTIM array before its other data
    m = _model(function_tmpdir, "sp1", CH2)
    dpt = MfUsgDpt(m, **BASE, concim=[C1, C2], sptlrctim=[0, [S1]])
    assert _written(dpt)[1] == [PHIF, PRS, DDTR, C1, S1, C2]
    assert dpt.sptlrctim[0] == 0 and _first(dpt.sptlrctim[1][0]) == S1


def test_b2_sptlrctim_two_parents_with_decay_sequence(function_tmpdir):
    m = _model(function_tmpdir, "sp2", CH3)
    dpt = MfUsgDpt(
        m,
        **BASE,
        ifodim=1,
        fodrwim=[5.1, 5.2, 5.3],
        concim=[C1, C2, C3],
        sptlrctim=[[], 0, [S1, S2]],
    )
    vals = _written(dpt)[1]
    assert vals == [PHIF, PRS, DDTR, 5.1, C1, 5.2, C2, S1, S2, 5.3, C3]


def test_b2_sptlrctim_with_sd_mass_tr_sequence(function_tmpdir):
    m = _model(function_tmpdir, "sp3", CH2)
    dpt = MfUsgDpt(
        m,
        **BASE,
        concim=[C1, C2],
        sptlrctim=[0, [S1]],
        sd_mass_tr=True,
        ddtrsd=[D1, D2],
    )
    assert _written(dpt)[1] == [PHIF, PRS, D1, C1, S1, D2, C2]


def test_b2_sptlrctim_no_parents_writes_nothing(function_tmpdir):
    # NPARENT=0 for every component: no SPTLRCTIM array is read
    m = _model(function_tmpdir, "sp0", _chain([0, 0], [0, 0]))
    dpt = MfUsgDpt(m, **BASE, concim=[C1, C2])
    assert _written(dpt)[1] == [PHIF, PRS, DDTR, C1, C2]


def test_b2_sptlrctim_without_spatialreact_not_read(function_tmpdir):
    # 175, 369: CHAINDECAY without SPATIALREACT reads no SPTLRCTIM
    bct = {**CH2, "spatialreact": False, "stotio": [0, 0.5]}
    bct.pop("sptlrct")
    m = _model(function_tmpdir, "spn", bct)
    dpt = MfUsgDpt(m, **BASE, concim=[C1, C2], sptlrctim=[0, [S1]])
    assert _written(dpt)[1] == [PHIF, PRS, DDTR, C1, C2]
    assert not hasattr(dpt, "sptlrctim")


@pytest.mark.parametrize(
    "bct, values, expected",
    [
        (CH2, [PHIF, PRS, DDTR, C1, S1, C2], [[], [S1]]),
        (CH3, [PHIF, PRS, DDTR, C1, C2, S1, S2, C3], [[], [], [S1, S2]]),
    ],
    ids=["one_parent", "two_parents"],
)
def test_b2_sptlrctim_load_reload(function_tmpdir, bct, values, expected):
    d = _load_reload(function_tmpdir, "spl", bct, "0 0 1 0 0 0 0", values)
    got = [[_first(u) for u in e] if e else [] for e in d.sptlrctim]
    assert got == expected


@pytest.mark.parametrize(
    "sptlrctim",
    [None, [0], [0, []], [0, [S1, S2]], [0, S1]],
    ids=["missing", "short", "no_parent_value", "too_many", "not_a_list"],
)
def test_b2_sptlrctim_checked_at_construction(function_tmpdir, sptlrctim):
    m = _model(function_tmpdir, "spc", CH2)
    with pytest.raises(ValueError, match="sptlrctim"):
        MfUsgDpt(m, **BASE, concim=[C1, C2], sptlrctim=sptlrctim)


@pytest.mark.parametrize("how", ["more_parents", "spatialreact_added"])
def test_b2_sptlrctim_bct_changed_after_build_rejected(function_tmpdir, how):
    # the current BCT package decides what is read (369-385)
    if how == "more_parents":
        m = _model(function_tmpdir, "spm", CH2)
        dpt = MfUsgDpt(m, **BASE, concim=[C1, C2], sptlrctim=[0, [S1]])
        MfUsgBct(m, **{**BCT_KW, **_chain([0, 2], [0, [1, 2]])})
    else:
        bct = {**CH2, "spatialreact": False, "stotio": [0, 0.5]}
        bct.pop("sptlrct")
        m = _model(function_tmpdir, "spa", bct)
        dpt = MfUsgDpt(m, **BASE, concim=[C1, C2])
        MfUsgBct(m, **{**BCT_KW, **CH2})
    _assert_rejected_untouched(dpt, ValueError, "sptlrctim")


# ---------------------------------------------------------------- INPUTSAT


def test_b2_inputsat_warns(function_tmpdir):
    # 330 reads SIM into TEMPC, allocated at 362 (local 2.8.1 and 2.7.0 builds
    # stop); the file is still written as USG-T reads it
    m = _model(function_tmpdir, "isw", {})
    dpt = MfUsgDpt(m, **BASE, concim=C1, inputsat=True)
    with pytest.warns(UserWarning, match="INPUTSAT"):
        dpt.write_file()
    head, vals = _values(Path(dpt.fn_path).read_text())
    assert head[7:] == ["INPUTSAT"] and vals == [PHIF, PRS, DDTR, SIM, C1]


# ================================================================ part B
# ------------------------------------------------- immobile components
# 364-634: the species loop runs over every component, immobile components
# included, and reads ADSORBIM (399-410), FLICHIM (412-424), ZODRWIM and
# ZODRSIM (428-471), FODRWIM and FODRSIM (507-552) with the same flags as for
# the mobile species; DDTTRSD only for ICOMP <= MCOMPT (590). Values: 3.0k
# ADSORBIM, 4.0k FLICHIM, 5.0k ZODRWIM, 6.0k ZODRSIM, 7.0k FODRWIM, 8.0k
# FODRSIM of component k.

IM_2_70 = "immobile components is USG-T 2.8.1 input"
IM1 = {"imcomp": 1, "imconc": 2.0}
IM2 = {"imcomp": 2, "imconc": [2.0, 3.0]}
SPECIES = ("adsorbim", "flichim", "zodrwim", "zodrsim", "fodrwim", "fodrsim")


def _species_kw(ncomp):
    """The six per-species lists, one distinct value per component."""
    return {
        name: [round(base + (k + 1) / 100, 6) for k in range(ncomp)]
        for name, base in zip(SPECIES, (3.0, 4.0, 5.0, 6.0, 7.0, 8.0))
    }


IMM_CASES = {
    # id: (iadsorbim, izodim, ifodim, immobile BCT, expected sequence)
    "ads1_im1": (1, 0, 0, IM1, [PHIF, PRS, BULK, DDTR, 3.01, C1, 3.02, C2]),
    "ads2_im1": (
        2,
        0,
        0,
        IM1,
        [PHIF, PRS, BULK, DDTR, 3.01, 4.01, C1, 3.02, 4.02, C2],
    ),
    "ads3_im1": (
        3,
        0,
        0,
        IM1,
        [PHIF, PRS, BULK, DDTR, 3.01, 4.01, C1, 3.02, 4.02, C2],
    ),
    "zod1_im1": (0, 1, 0, IM1, [PHIF, PRS, DDTR, 5.01, C1, 5.02, C2]),
    "zod2_im1": (
        1,
        2,
        0,
        IM1,
        [PHIF, PRS, BULK, DDTR, 3.01, 6.01, C1, 3.02, 6.02, C2],
    ),
    "zod3_im1": (
        1,
        3,
        0,
        IM1,
        [PHIF, PRS, BULK, DDTR, 3.01, 5.01, 6.01, C1, 3.02, 5.02, 6.02, C2],
    ),
    "fod1_im1": (0, 0, 1, IM1, [PHIF, PRS, DDTR, 7.01, C1, 7.02, C2]),
    "fod2_im1": (
        1,
        0,
        2,
        IM1,
        [PHIF, PRS, BULK, DDTR, 3.01, 8.01, C1, 3.02, 8.02, C2],
    ),
    "fod3_im1": (
        1,
        0,
        3,
        IM1,
        [PHIF, PRS, BULK, DDTR, 3.01, 7.01, 8.01, C1, 3.02, 7.02, 8.02, C2],
    ),
    "all1_im2": (
        1,
        1,
        1,
        IM2,
        [PHIF, PRS, BULK, DDTR]
        + [3.01, 5.01, 7.01, C1, 3.02, 5.02, 7.02, C2, 3.03, 5.03, 7.03, C3],
    ),
    "all3_im2": (
        3,
        3,
        3,
        IM2,
        [PHIF, PRS, BULK, DDTR]
        + [3.01, 4.01, 5.01, 6.01, 7.01, 8.01, C1]
        + [3.02, 4.02, 5.02, 6.02, 7.02, 8.02, C2]
        + [3.03, 4.03, 5.03, 6.03, 7.03, 8.03, C3],
    ),
}


def _imm_dpt(ws, name, case):
    ads, izod, ifod, bct, _ = IMM_CASES[case]
    ncomp = 1 + bct["imcomp"]
    m = _model(ws, name, bct)
    dpt = MfUsgDpt(
        m,
        **BASE,
        iadsorbim=ads,
        izodim=izod,
        ifodim=ifod,
        **_species_kw(ncomp),
        concim=[C1, C2, C3][:ncomp],
    )
    return dpt


@pytest.mark.parametrize("case", list(IMM_CASES))
def test_b2_imm_sequence(function_tmpdir, case):
    dpt = _imm_dpt(function_tmpdir, "ims", case)
    assert _written(dpt)[1] == IMM_CASES[case][4]


@pytest.mark.parametrize("case", list(IMM_CASES))
def test_b2_imm_load_reload(function_tmpdir, case):
    ads, izod, ifod, bct, values = IMM_CASES[case]
    ncomp = 1 + bct["imcomp"]
    d = _load_reload(
        function_tmpdir, "iml", bct, f"0 0 1 {ads} 0 {izod} {ifod}", values
    )
    for name in SPECIES:
        assert len(getattr(d, name)) == ncomp, name
    if ads:
        assert [_first(u) for u in d.adsorbim] == _species_kw(ncomp)["adsorbim"]


def test_b2_imm_lists_have_one_entry_per_component(function_tmpdir):
    # without reactions the six lists hold mcomp + imcomp zeros
    m = _model(function_tmpdir, "imz", IM2)
    dpt = MfUsgDpt(m, **BASE, concim=[C1, C2, C3])
    for name in SPECIES:
        assert getattr(dpt, name) == [0, 0, 0], name
    assert _written(dpt)[1] == [PHIF, PRS, DDTR, C1, C2, C3]


@pytest.mark.parametrize(
    "kw",
    [
        {"iadsorbim": 1, "adsorbim": [3.01, 3.02]},
        {"izodim": 1, "zodrwim": [5.01, 5.02]},
        {"ifodim": 1, "fodrwim": [7.01, 7.02]},
    ],
    ids=["adsorption", "zero_order", "first_order"],
)
def test_b2_imm_data_warns_2_7_0(function_tmpdir, kw):
    # 2.7.0 reads only CONCIM for an immobile component (probe P4)
    m = _model(function_tmpdir, "imw", IM1)
    dpt = MfUsgDpt(m, **BASE, **kw, concim=[C1, C2])
    with pytest.warns(UserWarning, match=IM_2_70):
        dpt.write_file()


@pytest.mark.parametrize(
    "bct, kw",
    [
        (IM1, {}),
        (IM1, {"izodim": 2, "zodrsim": [6.01, 6.02]}),
        ({}, {"iadsorbim": 1, "ifodim": 1, "adsorbim": 3.01, "fodrwim": 7.01}),
    ],
    ids=["concim_only", "zod2_without_adsorption", "no_immobile"],
)
def test_b2_imm_no_data_no_warning(function_tmpdir, bct, kw):
    # IZODIM=2 without adsorption reads nothing (428-471)
    m = _model(function_tmpdir, "imnw", bct)
    dpt = MfUsgDpt(m, **BASE, **kw, concim=C1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        dpt.write_file()


@pytest.mark.parametrize(
    "kw, name",
    [
        ({"iadsorbim": 1, "adsorbim": [3.01]}, "adsorbim"),
        ({"iadsorbim": 2, "flichim": [4.01]}, "flichim"),
        ({"izodim": 1, "zodrwim": [5.01]}, "zodrwim"),
        ({"iadsorbim": 1, "izodim": 2, "zodrsim": [6.01]}, "zodrsim"),
        ({"ifodim": 1, "fodrwim": [7.01]}, "fodrwim"),
        ({"iadsorbim": 1, "ifodim": 2, "fodrsim": [8.01]}, "fodrsim"),
    ],
    ids=list(SPECIES),
)
def test_b2_imm_short_list_rejected(function_tmpdir, kw, name):
    # one value per mobile species is not enough when the array is read
    m = _model(function_tmpdir, "imsl", IM1)
    with pytest.raises(ValueError, match=name):
        MfUsgDpt(m, **BASE, **kw, concim=[C1, C2])


def test_b2_imm_short_list_not_read_accepted(function_tmpdir):
    m = _model(function_tmpdir, "imsn", IM1)
    dpt = MfUsgDpt(m, **BASE, adsorbim=[3.01], concim=[C1, C2])
    assert _written(dpt)[1] == [PHIF, PRS, DDTR, C1, C2]


def test_b2_imm_long_list_without_immobile_accepted(function_tmpdir):
    m = _model(function_tmpdir, "imll", {})
    dpt = MfUsgDpt(m, **BASE, iadsorbim=1, adsorbim=[3.01, 3.02], concim=C1)
    assert _written(dpt)[1] == [PHIF, PRS, BULK, DDTR, 3.01, C1]


@pytest.mark.parametrize("how", ["list_cut", "flag_set"])
def test_b2_imm_mutation_rejected(function_tmpdir, how):
    m = _model(function_tmpdir, f"imm_{how}", IM1)
    if how == "list_cut":
        dpt = MfUsgDpt(m, **BASE, iadsorbim=1, adsorbim=[3.01, 3.02], concim=C1)
        dpt.adsorbim = dpt.adsorbim[:1]
        name = "adsorbim"
    else:
        dpt = MfUsgDpt(m, **BASE, concim=C1)
        dpt.ifodim = 1
        name = "fodrwim"
    _assert_rejected_untouched(dpt, ValueError, name)


def test_b2_imm_aw_still_rejected(function_tmpdir):
    # dpt2aw_adsorb.f 60, 278: ALANGAWIM and BLANGAWIM are sized for MCOMP
    m = _model(function_tmpdir, "imaw", IM1)
    with pytest.raises(NotImplementedError, match=r"IMCOMP.*dpt2aw_adsorb\.f"):
        MfUsgDpt(m, **BASE, aw_adsorbim=True, concim=C1)


# ---------------------------------------- SPTLRCTIM and immobile components

# immobile daughter of the mobile species; mobile species 2 with the
# immobile component 3 as parent (JPARENT holds component numbers 1..NTCOMP)
IM_DAUGHTER = _chain([0, 1], [0, [1]], mcomp=1, **IM1)
IM_PARENT = _chain([0, 1, 0], [0, [3], 0], mcomp=2, **IM1)


def test_b2_sptlrctim_immobile_daughter_sequence(function_tmpdir):
    m = _model(function_tmpdir, "spid", IM_DAUGHTER)
    dpt = MfUsgDpt(m, **BASE, concim=[C1, C2], sptlrctim=[0, [S1]])
    with pytest.warns(UserWarning, match=IM_2_70):
        dpt.write_file()
    assert _values(Path(dpt.fn_path).read_text())[1] == [
        PHIF,
        PRS,
        DDTR,
        C1,
        S1,
        C2,
    ]


def test_b2_sptlrctim_immobile_parent_sequence(function_tmpdir):
    # the immobile parent itself reads only CONCIM: no warning
    m = _model(function_tmpdir, "spip", IM_PARENT)
    dpt = MfUsgDpt(m, **BASE, concim=[C1, C2, C3], sptlrctim=[0, [S1], 0])
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        dpt.write_file()
    assert _values(Path(dpt.fn_path).read_text())[1] == [
        PHIF,
        PRS,
        DDTR,
        C1,
        S1,
        C2,
        C3,
    ]


def test_b2_sptlrctim_immobile_daughter_with_decay_sequence(function_tmpdir):
    # 369-385 before 507-523 for the immobile component too
    m = _model(function_tmpdir, "spidd", IM_DAUGHTER)
    dpt = MfUsgDpt(
        m,
        **BASE,
        ifodim=1,
        fodrwim=[7.01, 7.02],
        concim=[C1, C2],
        sptlrctim=[0, [S1]],
    )
    assert _written(dpt)[1] == [PHIF, PRS, DDTR, 7.01, C1, S1, 7.02, C2]


@pytest.mark.parametrize(
    "bct, values, expected",
    [
        (IM_DAUGHTER, [PHIF, PRS, DDTR, C1, S1, C2], [[], [S1]]),
        (IM_PARENT, [PHIF, PRS, DDTR, C1, S1, C2, C3], [[], [S1], []]),
    ],
    ids=["immobile_daughter", "immobile_parent"],
)
def test_b2_sptlrctim_immobile_load_reload(function_tmpdir, bct, values, expected):
    d = _load_reload(function_tmpdir, "spil", bct, "0 0 1 0 0 0 0", values)
    got = [[_first(u) for u in e] if e else [] for e in d.sptlrctim]
    assert got == expected


# ------------------------------------------ load of a hand-written file
# SD_MASS_TR, CHAINDECAY SPATIALREACT with NPARENT = 0, 1, 2 (the immobile
# component 3 is daughter of species 1 and 2), IADSORBIM=IZODIM=IFODIM=3.
# Each array has its own value, so each loaded array tells where it was read.

ALL_BCT = _chain([0, 1, 2], [0, [1], [1, 2]], mcomp=2, **IM1)
ALL_SPT = [0, [0.712], [0.713, 0.723]]


def _all_values():
    """Hand-written values in the order of GWT2DPTU1AR: no DDTTR (301); per
    component SPTLRCTIM (369), ADSORBIM to FODRSIM (399-586), DDTTRSD for
    mobile species (590), CONCIM (604)."""
    sp = _species_kw(3)
    vals = [PHIF, PRS, BULK]
    for k in range(3):
        vals += ALL_SPT[k] or []
        vals += [sp[name][k] for name in SPECIES]
        vals += [[D1, D2][k]] if k < 2 else []
        vals += [[C1, C2, C3][k]]
    return vals


def test_b2_combined_load_hand_written(function_tmpdir):
    d = _load_reload(
        function_tmpdir, "all", ALL_BCT, "0 0 1 3 0 3 3 SD_MASS_TR", _all_values()
    )
    assert d.sd_mass_tr is True
    assert [_first(u) for u in d.ddtrsd] == [D1, D2]
    got = [[_first(u) for u in e] if e else 0 for e in d.sptlrctim]
    assert got == ALL_SPT
    for name, expected in _species_kw(3).items():
        assert [_first(u) for u in getattr(d, name)] == expected, name
    assert [_first(u) for u in d.concim] == [C1, C2, C3]


# ---------------------------------------------------------------- engine


def _eng_model(ws, bct_kw):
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
    kw = {
        "itrnsp": 1,
        "mcomp": 1,
        "prsity": 0.2,
        "idisp": 1,
        "dl": 0.0,
        "dt": 0.0,
        "diffnc": 0.0,
        "conc": 10.0,
    }
    MfUsgBct(ml, **{**kw, **bct_kw})
    MfUsgOc(ml, stress_period_data={(0, 1): ["save head", "save concentration"]})
    return ml


def _eng_run(ml, hand=None, hand_bct=None, only_281=None):
    """Write (the DPT and the BCT by hand if given) and run; return (CON
    bytes, CIM bytes, engine version (major, minor)). With only_281 (the
    reason), skip under an engine before 2.8 once its version is known."""
    ml.add_output_file(77, fname="m.cim", binflag=True, package="DPT")
    by_hand = {"DPT": hand, "BCT": hand_bct}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        if hand is None and hand_bct is None:
            ml.write_input()
        else:
            ml.write_input(
                SelPackList=[
                    p.name[0] for p in ml.packagelist if by_hand.get(p.name[0]) is None
                ]
            )
            for name, text in by_hand.items():
                if text is not None:
                    Path(ml.get_package(name).fn_path).write_text(text)
    success, buff = ml.run_model(silent=True, report=True)
    ws = Path(ml.model_ws)
    lst = (ws / "m.list").read_text(errors="replace")
    major, minor = re.search(r"USG-TRANSPORT VERSION\s+(\d+)\.(\d+)", lst).groups()
    if only_281 and (int(major), int(minor)) < (2, 8):
        pytest.skip(f"{only_281}: USG-T 2.7.0 reads it out of order (probe P4)")
    assert success and any("normal termination" in b.lower() for b in buff), buff[-5:]
    return (
        (ws / "m.con").read_bytes(),
        (ws / "m.cim").read_bytes(),
        (
            int(major),
            int(minor),
        ),
    )


def _records(data):
    """(text, values) of unstructured single-precision CON/CIM records."""
    out, off = [], 0
    while off < len(data):
        _, _, _, _, text, n1, n2, _ = struct.unpack_from("<iiff16siii", data, off)
        off += 44
        n = n2 - n1 + 1
        out.append(
            (text.decode().strip(), np.array(struct.unpack_from(f"<{n}f", data, off)))
        )
        off += 4 * n
    return out


def _last(data, ncomp):
    """Last record of each of the ncomp components."""
    return [values for _, values in _records(data)[-ncomp:]]


def _skip_before_281(version, what):
    if version < (2, 8):
        pytest.skip(f"{what}: USG-T 2.7.0 reads it out of order (probe P2/P4)")


ENG = {"phif": 0.4, "prsityim": 0.2, "ddtr": 0.05}
SD_ENG = {"mcomp": 2}


def _sd_flopy(ws, d2):
    ml = _eng_model(ws, SD_ENG)
    MfUsgDpt(
        ml,
        idptcon=77,
        unitnumber=158,
        **ENG,
        concim=0.0,
        sd_mass_tr=True,
        ddtrsd=[0.05, d2],
    )
    return _eng_run(ml)


@requires_usgt
def test_b2_engine_sd_mass_tr_flopy_equals_hand(function_tmpdir):
    ml = _eng_model(function_tmpdir / "hand", SD_ENG)
    MfUsgDpt(ml, filenames="manual.dpt", concim=0.0)
    hand = _eng_run(
        ml, _hand_text("0 77 1 0 0 0 0 SD_MASS_TR", [0.4, 0.2, 0.05, 0.0, 0.02, 0.0])
    )
    _skip_before_281(hand[2], SD_2_70)
    flopy = _sd_flopy(function_tmpdir / "flopy", 0.02)
    assert flopy[:2] == hand[:2]


@requires_usgt
def test_b2_engine_sd_mass_tr_sensitivity(function_tmpdir):
    ref = _sd_flopy(function_tmpdir / "ref", 0.05)
    _skip_before_281(ref[2], SD_2_70)
    off = _sd_flopy(function_tmpdir / "off", 0.0)
    con_ref, con_off = _last(ref[0], 2), _last(off[0], 2)
    cim_ref, cim_off = _last(ref[1], 2), _last(off[1], 2)
    # species 1 unchanged; species 2 does not exchange with DDTTRSD = 0
    assert np.array_equal(con_ref[0], con_off[0])
    assert np.array_equal(cim_ref[0], cim_off[0])
    assert np.allclose(cim_off[1], 0.0) and np.all(cim_ref[1] > 1.0)
    assert np.allclose(con_off[1], 10.0) and np.all(con_ref[1] < 10.0 - 1.0)


SP_ENG = {
    "mcomp": 2,
    "conc": [10.0, 0.0],
    "chaindecay": True,
    "spatialreact": True,
    "nparent": [0, 1],
    "jparent": [0, 1],
    "sptlrct": [[], [0.5]],
}


def _sp_flopy(ws, factor):
    ml = _eng_model(ws, SP_ENG)
    MfUsgDpt(
        ml,
        idptcon=77,
        unitnumber=158,
        **ENG,
        ifodim=1,
        fodrwim=[0.1, 0.0],
        concim=[10.0, 0.0],
        sptlrctim=[0, [factor]],
    )
    return _eng_run(ml)


@requires_usgt
def test_b2_engine_sptlrctim_flopy_equals_hand(function_tmpdir):
    ml = _eng_model(function_tmpdir / "hand", SP_ENG)
    MfUsgDpt(
        ml,
        filenames="manual.dpt",
        concim=[0.0, 0.0],
        sptlrctim=[0, [0.0]],
    )
    values = [0.4, 0.2, 0.05, 0.1, 10.0, 0.7, 0.0, 0.0]
    hand = _eng_run(ml, _hand_text("0 77 1 0 0 0 1", values))
    flopy = _sp_flopy(function_tmpdir / "flopy", 0.7)
    assert flopy[:2] == hand[:2]
    assert np.all(_last(hand[1], 2)[1] > 1.0e-3)  # generated in the matrix


@requires_usgt
def test_b2_engine_sptlrctim_sensitivity(function_tmpdir):
    a = _sp_flopy(function_tmpdir / "a", 0.5)
    b = _sp_flopy(function_tmpdir / "b", 0.9)
    cim_a, cim_b = _last(a[1], 2), _last(b[1], 2)
    assert np.array_equal(cim_a[0], cim_b[0])  # the parent is unchanged
    assert np.all(cim_b[1] > cim_a[1] + 1.0e-3)  # more of the parent generated


# ------------------------------------------- engine, immobile components
# 2.8.1 only (probe P4: 2.7.0 reads only CONCIM for an immobile component).
# Hand-written values per component in the order of the species loop.

IMM_2_81 = "per-species data of immobile components"
IMM_ENG_BCT = {"mcomp": 1, "imcomp": 1, "imconc": 2.0}
IMM_ENG_HEAD = [0.4, 0.2, 1.6, 0.05]  # PHIF, PRSITYIM, BULKDIM, DDTTR
IMM_ENG = {
    # id: (flags, arrays in read order, mobile values, immobile values)
    "ads1_fod1": (
        {"iadsorbim": 1, "ifodim": 1},
        ("adsorbim", "fodrwim"),
        [0.5, 0.05],
        [0.7, 0.03],
    ),
    "ads1_zod1": (
        {"iadsorbim": 1, "izodim": 1},
        ("adsorbim", "zodrwim"),
        [0.5, 0.01],
        [0.7, 0.02],
    ),
    "ads2_zod2_fod2": (
        {"iadsorbim": 2, "izodim": 2, "ifodim": 2},
        ("adsorbim", "flichim", "zodrsim", "fodrsim"),
        [0.5, 0.9, 0.01, 0.05],
        [0.7, 0.8, 0.02, 0.03],
    ),
    "ads3_zod3_fod3": (
        {"iadsorbim": 3, "izodim": 3, "ifodim": 3},
        ("adsorbim", "flichim", "zodrwim", "zodrsim", "fodrwim", "fodrsim"),
        [0.5, 0.1, 0.01, 0.01, 0.05, 0.05],
        [0.7, 0.2, 0.02, 0.02, 0.03, 0.03],
    ),
}


def _imm_eng_flopy(ws, case, imm=None):
    flags, names, mob, im = IMM_ENG[case]
    im = imm or im
    ml = _eng_model(ws, IMM_ENG_BCT)
    MfUsgDpt(
        ml,
        idptcon=77,
        unitnumber=158,
        **ENG,
        bulkdim=1.6,
        **flags,
        **{name: [mob[j], im[j]] for j, name in enumerate(names)},
        concim=[0.0, 5.0],
    )
    return _eng_run(ml, only_281=IMM_2_81)


def _imm_eng_header(flags):
    ads, izod, ifod = (flags.get(k, 0) for k in ("iadsorbim", "izodim", "ifodim"))
    return f"0 77 1 {ads} 0 {izod} {ifod}"


@requires_usgt
@pytest.mark.parametrize("case", list(IMM_ENG))
def test_b2_engine_imm_flopy_equals_hand(function_tmpdir, case):
    flags, _, mob, im = IMM_ENG[case]
    ml = _eng_model(function_tmpdir / "hand", IMM_ENG_BCT)
    MfUsgDpt(ml, filenames="manual.dpt", concim=0.0)
    values = IMM_ENG_HEAD + mob + [0.0] + im + [5.0]
    hand = _eng_run(ml, _hand_text(_imm_eng_header(flags), values), only_281=IMM_2_81)
    flopy = _imm_eng_flopy(function_tmpdir / "flopy", case)
    assert flopy[:2] == hand[:2]
    assert np.all(_last(hand[1], 2)[1] < 5.0 - 1.0e-3)  # the immobile CIM moves


@requires_usgt
def test_b2_engine_imm_sensitivity(function_tmpdir):
    # FODRWIM of the immobile component changes its CIM only (probe P4)
    a = _imm_eng_flopy(function_tmpdir / "a", "ads1_fod1", [0.7, 0.03])
    b = _imm_eng_flopy(function_tmpdir / "b", "ads1_fod1", [0.7, 0.09])
    con_a, con_b = _last(a[0], 2), _last(b[0], 2)
    cim_a, cim_b = _last(a[1], 2), _last(b[1], 2)
    assert np.array_equal(con_a[0], con_b[0])
    assert np.array_equal(cim_a[0], cim_b[0])
    assert np.all(cim_b[1] < cim_a[1] - 1.0e-3)


def _imm_eng_only_imm_cim_changes(a, b):
    """CIM records (a, b) of the immobile component, after checking that
    both CON records and the mobile CIM record are unchanged."""
    con_a, con_b = _last(a[0], 2), _last(b[0], 2)
    cim_a, cim_b = _last(a[1], 2), _last(b[1], 2)
    assert np.array_equal(con_a[0], con_b[0])
    assert np.array_equal(con_a[1], con_b[1])
    assert np.array_equal(cim_a[0], cim_b[0])
    return cim_a[1], cim_b[1]


@requires_usgt
def test_b2_engine_imm_adsorbim_sensitivity(function_tmpdir):
    # IADSORBIM=1: a larger ADSORBIM of the immobile component keeps more of
    # it sorbed, out of the water phase that decays with FODRWIM
    a = _imm_eng_flopy(function_tmpdir / "a", "ads1_fod1", [0.7, 0.03])
    b = _imm_eng_flopy(function_tmpdir / "b", "ads1_fod1", [1.4, 0.03])
    cim_a, cim_b = _imm_eng_only_imm_cim_changes(a, b)
    assert np.all(cim_b > cim_a + 1.0e-3)


@requires_usgt
def test_b2_engine_imm_zodrwim_sensitivity(function_tmpdir):
    # IZODIM=1: a larger zero-order decay rate of the immobile component in
    # the water phase lowers its CIM
    a = _imm_eng_flopy(function_tmpdir / "a", "ads1_zod1", [0.7, 0.02])
    b = _imm_eng_flopy(function_tmpdir / "b", "ads1_zod1", [0.7, 0.06])
    cim_a, cim_b = _imm_eng_only_imm_cim_changes(a, b)
    assert np.all(cim_b < cim_a - 1.0e-3)


# ------------------------------------------------------ engine, BCT + DPT
# Both packages written by FloPy against both written by hand: IMCOMP=1 with
# ADSORB/FODRW in BCT and ADSORBIM/FODRWIM in DPT for both components, and
# CHAINDECAY SPATIALREACT with the immobile component as daughter of the
# mobile species (SPTLRCT in BCT, SPTLRCTIM in DPT).

JOINT_BCT = {
    "imcomp": 1,
    "imconc": 5.0,
    "iadsorb": 1,
    "bulkd": 1.6,
    "adsorb": [0.5, 0.7],
    "ifod": 1,
    "fodrw": [0.05, 0.03],
    "chaindecay": True,
    "spatialreact": True,
    "nparent": [0, 1],
    "jparent": [0, [1]],
    "sptlrct": [0, [0.8]],
}


def _joint_bct_hand():
    # ITRNSP IPAKCB MCOMP ICBNDFLG ITVD IADSORB ICT CINACT CICLOSE IDISP IXDISP
    # DIFFNC IZOD IFOD IFMBC IHEAT IMCOMP IDISPCLN NSEQITR + options
    head = (
        " 1 0 1 1 1 1 0 -999.0 1.0e-6 1 0 0.0 0 1 0 0 1 0 0 CHAINDECAY SPATIALREACT\n"
    )
    grid = _hand_text("", [0.2, 1.6, 0.0, 0.0, 0.0])[1:]  # PRSITY BULKD ANGLEX DL DT
    mobile = " 0\n" + _hand_text("", [0.5, 0.05, 10.0])[1:]  # NPARENT ADSORB FODRW CONC
    # NPARENT, JPARENT, SPTLRCT, ADSORB, FODRW, IMCONC
    immobile = " 1\n" + _hand_text("", [1, 0.8, 0.7, 0.03, 5.0])[1:]
    return head + grid + mobile + immobile


def _joint_dpt_kw(fodrwim, factor=0.6):
    return {
        **ENG,
        "bulkdim": 1.6,
        "iadsorbim": 1,
        "ifodim": 1,
        "adsorbim": [0.5, 0.4],
        "fodrwim": [0.05, fodrwim],
        "sptlrctim": [0, [factor]],
        "concim": [0.0, 5.0],
    }


def _joint_flopy(ws, fodrwim, factor=0.6):
    ml = _eng_model(ws, JOINT_BCT)
    MfUsgDpt(ml, idptcon=77, unitnumber=158, **_joint_dpt_kw(fodrwim, factor))
    return _eng_run(ml, only_281=IMM_2_81)


@requires_usgt
def test_b2_engine_joint_bct_dpt_flopy_equals_hand(function_tmpdir):
    ml = _eng_model(function_tmpdir / "hand", JOINT_BCT)
    MfUsgDpt(ml, filenames="manual.dpt", concim=0.0, sptlrctim=[0, [0.0]])
    values = [0.4, 0.2, 1.6, 0.05, 0.5, 0.05, 0.0, 0.6, 0.4, 0.03, 5.0]
    hand = _eng_run(
        ml,
        _hand_text("0 77 1 1 0 0 1", values),
        hand_bct="# hand-written BCT\n" + _joint_bct_hand(),
        only_281=IMM_2_81,
    )
    flopy = _joint_flopy(function_tmpdir / "flopy", 0.03)
    assert flopy[:2] == hand[:2]


@requires_usgt
def test_b2_engine_joint_bct_dpt_sensitivity(function_tmpdir):
    # FODRWIM (DPT) of the immobile daughter: its CIM changes, the mobile
    # parent does not
    a = _joint_flopy(function_tmpdir / "a", 0.03)
    b = _joint_flopy(function_tmpdir / "b", 0.09)
    con_a, con_b = _last(a[0], 2), _last(b[0], 2)
    cim_a, cim_b = _last(a[1], 2), _last(b[1], 2)
    assert np.array_equal(con_a[0], con_b[0])
    assert np.array_equal(cim_a[0], cim_b[0])
    assert np.all(cim_b[1] < cim_a[1] - 1.0e-3)


@requires_usgt
def test_b2_engine_joint_bct_dpt_sptlrctim_sensitivity(function_tmpdir):
    # SPTLRCTIM (DPT) of the immobile daughter changes the CON record of the
    # immobile component (more of the parent generated), not its CIM record
    # (observed with 2.8.1); the mobile parent does not change
    a = _joint_flopy(function_tmpdir / "a", 0.03, 0.6)
    b = _joint_flopy(function_tmpdir / "b", 0.03, 0.9)
    con_a, con_b = _last(a[0], 2), _last(b[0], 2)
    cim_a, cim_b = _last(a[1], 2), _last(b[1], 2)
    assert np.array_equal(con_a[0], con_b[0])
    assert np.array_equal(cim_a[0], cim_b[0])
    assert np.all(con_b[1] > con_a[1] + 1.0e-3)


# --------------------------------------- engine, immobile parent (probe P8b)
# The mobile species is the daughter of the immobile component (JPARENT 2 =
# MCOMP + 1), with first-order decay of the parent in BCT and in DPT, so that
# the mobile species reads one SPTLRCTIM array (369-385) and the immobile
# parent reads FODRWIM (507-523) before its CONCIM.

IMM_PARENT_BCT = {
    "conc": 0.0,
    "imcomp": 1,
    "imconc": 5.0,
    "ifod": 1,
    "fodrw": [0.0, 0.05],
    "chaindecay": True,
    "spatialreact": True,
    "nparent": [1, 0],
    "jparent": [[2], 0],
    "sptlrct": [[0.8], 0],
}


def _imm_parent_bct_hand():
    # ITRNSP IPAKCB MCOMP ICBNDFLG ITVD IADSORB ICT CINACT CICLOSE IDISP IXDISP
    # DIFFNC IZOD IFOD IFMBC IHEAT IMCOMP IDISPCLN NSEQITR + options
    head = (
        " 1 0 1 1 1 0 0 -999.0 1.0e-6 1 0 0.0 0 1 0 0 1 0 0 CHAINDECAY SPATIALREACT\n"
    )
    grid = _hand_text("", [0.2, 0.0, 0.0, 0.0])[1:]  # PRSITY ANGLEX DL DT
    # NPARENT, JPARENT, SPTLRCT, FODRW, CONC
    mobile = " 1\n" + _hand_text("", [2, 0.8, 0.0, 0.0])[1:]
    immobile = " 0\n" + _hand_text("", [0.05, 5.0])[1:]  # NPARENT FODRW IMCONC
    return head + grid + mobile + immobile


def _imm_parent_flopy(ws, factor):
    ml = _eng_model(ws, IMM_PARENT_BCT)
    MfUsgDpt(
        ml,
        idptcon=77,
        unitnumber=158,
        **ENG,
        ifodim=1,
        fodrwim=[0.0, 0.05],
        concim=[0.0, 5.0],
        sptlrctim=[[factor], 0],
    )
    return _eng_run(ml, only_281=IMM_2_81)


@requires_usgt
def test_b2_engine_imm_parent_flopy_equals_hand(function_tmpdir):
    ml = _eng_model(function_tmpdir / "hand", IMM_PARENT_BCT)
    MfUsgDpt(ml, filenames="manual.dpt", concim=0.0, sptlrctim=[[0.0], 0])
    # PHIF PRSITYIM DDTTR; mobile: SPTLRCTIM FODRWIM CONCIM; immobile: FODRWIM
    # CONCIM
    values = [0.4, 0.2, 0.05, 0.5, 0.0, 0.0, 0.05, 5.0]
    hand = _eng_run(
        ml,
        _hand_text("0 77 1 0 0 0 1", values),
        hand_bct="# hand-written BCT\n" + _imm_parent_bct_hand(),
        only_281=IMM_2_81,
    )
    flopy = _imm_parent_flopy(function_tmpdir / "flopy", 0.5)
    assert flopy[:2] == hand[:2]
    assert np.all(_last(hand[1], 2)[0] > 1.0)  # generated from the parent


@requires_usgt
def test_b2_engine_imm_parent_sensitivity(function_tmpdir):
    a = _imm_parent_flopy(function_tmpdir / "a", 0.5)
    b = _imm_parent_flopy(function_tmpdir / "b", 0.9)
    cim_a, cim_b = _last(a[1], 2), _last(b[1], 2)
    assert np.all(cim_b[0] > cim_a[0] + 1.0e-3)  # more of the parent generated
    assert np.array_equal(cim_a[1], cim_b[1])  # the parent itself is unchanged
