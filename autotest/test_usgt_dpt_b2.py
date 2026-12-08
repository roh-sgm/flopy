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


def _eng_run(ml, hand=None):
    """Write (the DPT by hand if given) and run; return (CON bytes, CIM bytes,
    engine version (major, minor))."""
    ml.add_output_file(77, fname="m.cim", binflag=True, package="DPT")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        if hand is None:
            ml.write_input()
        else:
            ml.write_input(
                SelPackList=[p.name[0] for p in ml.packagelist if p.name[0] != "DPT"]
            )
            Path(ml.get_package("DPT").fn_path).write_text(hand)
    success, buff = ml.run_model(silent=True, report=True)
    ws = Path(ml.model_ws)
    lst = (ws / "m.list").read_text(errors="replace")
    major, minor = re.search(r"USG-TRANSPORT VERSION\s+(\d+)\.(\d+)", lst).groups()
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
