"""MfUsgDpt: IZODIM/IFODIM = 4 with A-W_ADSORBIM and the guards left (TRN-J).

Expected read sequences are written by hand from GWT2DPTU1AR (USG-T 2.8.1
gwt2dptu1.f; line numbers are 2.8.1). They never come from the FloPy writer.
Every array is one CONSTANT record with a distinct value, so the sequence of
values identifies the arrays.

Option 4 (zero-order or first-order decay in water, on soil and on the
air-water interface) is read only with A-W_ADSORBIM (473-504, 554-585), per
component after FLICHIM: ZODRWIM, ZODRSIM, ZODRAWIM, then FODRWIM, FODRSIM,
FODRAWIM, whatever IADSORBIM is.

The guards are backed by probes run with the local gfortran builds of USG-T
2.8.1 and 2.7.0 on macOS (segmentation fault); the Windows executable was not
tested. Engine tests (requires_usgt) run option 4, also with BCT chain decay,
with USG-T 2.8.1 only: the local USG-T 2.7.0 build stops with it (probe q4).
"""

import builtins
import hashlib
import io
import re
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
from flopy.modflow import ModflowDis
from flopy.utils import Util3d

# distinct values per array (component 2 adds 0.01 where it has its own)
PHIF, PRS, BULK, DLIM, DDTR, SIM, DDSD = 0.41, 0.21, 1.61, 0.51, 0.111, 0.91, 0.121
AMAX, X2, X1, X0 = 2.5, 0.25, 0.35, 0.45
AL, BL = 3.5, 4.5
ADS, FLI = 1.1, 1.3
ZW, ZS, ZAW = 3.1, 3.3, 3.7
FW, FS, FAW = 5.1, 5.3, 5.7
C1 = 11.0
SENTINEL = "SENTINEL DPT FILE\n"
BASE = {"phif": PHIF, "prsityim": PRS, "bulkdim": BULK, "ddtr": DDTR}


def _model(ws, name, structured=False, counts=(1, 0, 0), dpf=False):
    """Model with manual component counts (no BCT), as the A-W tests of
    test_usgt_dpt.py; 3 cells in one layer."""
    m = MfUsg(modelname=name, model_ws=str(ws), structured=structured)
    if structured:
        ModflowDis(m, nlay=1, nrow=1, ncol=3, nper=1, steady=True)
    else:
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
    m.itrnsp = 1
    m.mcomp, m.iheat, m.imcomp = counts
    return m


def _per(value, mcomp):
    """Distinct value per component: value, value + 0.01, ..."""
    return [round(value + 0.01 * i, 6) for i in range(mcomp)]


def _aw_kw(iarea, mcomp):
    kw = {"aw_adsorbim": True, "iarea_fnim": iarea, "ikawi_fnim": 1}
    if iarea == 1:
        kw["awamaxim"] = AMAX
    else:
        kw.update(awarea_x2im=X2, awarea_x1im=X1, awarea_x0im=X0)
    kw.update(alangawim=_per(AL, mcomp), blangawim=_per(BL, mcomp))
    return kw


def _unapplied(name, ads, izod, ifod):
    """Whether USG-T 2.8.1 reads the option-4 rate ``name`` and does not
    apply it (water; soil without adsorption; 1335, 1354, 1386, 1405):
    write_file rejects it unless it is 0."""
    flag = izod if name[0] == "z" else ifod
    return flag == 4 and (name[4] == "w" or (name[4] == "s" and not ads))


def _decay4_kw(ads, izod, ifod, mcomp, applied_only=False):
    """With applied_only, the rates USG-T reads and does not apply are 0."""
    kw = {"iadsorbim": ads, "izodim": izod, "ifodim": ifod}
    if ads:
        kw["adsorbim"] = _per(ADS, mcomp)
    for name, value in (
        ("zodrwim", ZW),
        ("zodrsim", ZS),
        ("zodrawim", ZAW),
        ("fodrwim", FW),
        ("fodrsim", FS),
        ("fodrawim", FAW),
    ):
        kw[name] = _per(value, mcomp)
        if applied_only and _unapplied(name, ads, izod, ifod):
            kw[name] = [0.0] * mcomp
    kw["concim"] = _per(C1, mcomp)
    return kw


def _values(text):
    """(header tokens, CONSTANT values) of a DPT file text."""
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    vals = []
    for ln in lines[1:]:
        t = ln.split()
        assert t[0].upper() == "CONSTANT", ln
        vals.append(round(float(t[1]), 6))
    return lines[0].split(), vals


def _write_quiet(dpt, f=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        dpt.write_file(f=f)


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


# (IADSORBIM, IZODIM, IFODIM, IAREA_FNIM, MCOMP)
DECAY4 = {
    "z4_ads0_amax_m1": (0, 4, 0, 1, 1),
    "f4_ads0_amax_m1": (0, 0, 4, 1, 1),
    "zf4_ads0_x210_m1": (0, 4, 4, 4, 1),
    "z4_ads1_amax_m2": (1, 4, 0, 1, 2),
    "f4_ads1_x210_m2": (1, 0, 4, 4, 2),
    "zf4_ads1_amax_m2": (1, 4, 4, 1, 2),
    "z4_f1_ads0_m1": (0, 4, 1, 1, 1),
    "z4_f1_ads1_m2": (1, 4, 1, 4, 2),
}


def _expected(ads, izod, ifod, iarea, mcomp, applied_only=False):
    """(header tokens, values) of the file USG-T reads, by hand: option 1
    (427-437, 508-518) next to option 4 (473-504, 554-585). With
    applied_only, the rates USG-T reads and does not apply are 0, so the
    order is checked with the applied ones."""
    zw = 0.0 if applied_only and izod == 4 else ZW
    zs = 0.0 if applied_only and izod == 4 and not ads else ZS
    fw = 0.0 if applied_only and ifod == 4 else FW
    fs = 0.0 if applied_only and ifod == 4 and not ads else FS
    head = ["0", "0", "1", str(ads), "0", str(izod), str(ifod)]
    head += ["A-W_ADSORBIM", str(iarea), "1"]
    vals = [PHIF, PRS] + ([BULK] if ads else []) + [DDTR]  # 263-308
    vals += [AMAX] if iarea == 1 else [X2, X1, X0]  # RP1, 356-358
    for i in range(mcomp):
        d = 0.01 * i
        dzw, dzs = (d if zw else 0.0), (d if zs else 0.0)
        dfw, dfs = (d if fw else 0.0), (d if fs else 0.0)
        vals += [AL + d, BL + d]  # RP2, 394-396
        if ads:
            vals.append(ADS + d)  # 399-410
        vals += {0: [], 1: [ZW + d], 4: [zw + dzw, zs + dzs, ZAW + d]}[izod]
        vals += {
            0: [],
            1: [FW + d],
            4: [fw + dfw, fs + dfs, FAW + d],
        }[ifod]
        vals.append(C1 + d)  # 604-631
    return head, [round(v, 6) for v in vals]


def _build_decay4(ws, name, case, structured=False):
    """Built to be written: the rates USG-T reads and does not apply are 0."""
    ads, izod, ifod, iarea, mcomp = DECAY4[case]
    m = _model(ws, name, structured=structured, counts=(mcomp, 0, 0))
    kw = _decay4_kw(ads, izod, ifod, mcomp, applied_only=True)
    dpt = MfUsgDpt(m, **BASE, **_aw_kw(iarea, mcomp), **kw)
    return m, dpt


# ---------------------------------------------------------------- option 4


@pytest.mark.parametrize("case", list(DECAY4))
def test_trnj_decay4_written_sequence(function_tmpdir, case):
    _, dpt = _build_decay4(function_tmpdir, "ws", case)
    _write_quiet(dpt)
    got = _values(Path(dpt.fn_path).read_text())
    assert got == _expected(*DECAY4[case], applied_only=True)


@pytest.mark.parametrize("structured", [False, True], ids=["disu", "structured"])
@pytest.mark.parametrize("case", ["zf4_ads1_amax_m2", "f4_ads1_x210_m2"])
def test_trnj_decay4_load_hand_file(function_tmpdir, case, structured):
    ads, izod, ifod, iarea, mcomp = DECAY4[case]
    head, vals = _expected(*DECAY4[case])
    f = Path(function_tmpdir) / "hand.dpt"
    f.write_text(" ".join(head) + "\n" + "".join(f"CONSTANT {v}\n" for v in vals))
    m = _model(function_tmpdir, "ld", structured=structured, counts=(mcomp, 0, 0))
    dpt = MfUsgDpt.load(str(f), m)
    assert (dpt.izodim, dpt.ifodim, dpt.iadsorbim) == (izod, ifod, ads)
    for i in range(mcomp):
        d = 0.01 * i
        if izod == 4:
            assert [_first(dpt.zodrwim[i]), _first(dpt.zodrsim[i])] == [
                round(ZW + d, 6),
                round(ZS + d, 6),
            ]
            assert _first(dpt.zodrawim[i]) == round(ZAW + d, 6)
        if ifod == 4:
            assert [_first(dpt.fodrwim[i]), _first(dpt.fodrsim[i])] == [
                round(FW + d, 6),
                round(FS + d, 6),
            ]
            assert _first(dpt.fodrawim[i]) == round(FAW + d, 6)
        assert _first(dpt.concim[i]) == round(C1 + d, 6)
    # rewritten as it is: rejected (rates read and not applied, not 0)
    _assert_rejected_untouched(dpt, NotImplementedError, "ZODRWIM|FODRWIM")
    # corrected in FloPy (those rates set to 0), then rewritten
    for name in ("zodrwim", "zodrsim", "fodrwim", "fodrsim"):
        if _unapplied(name, ads, izod, ifod):
            arrs = getattr(dpt, name)
            for i in range(mcomp):
                arrs[i] = Util3d(m, arrs[i].shape, np.float32, 0.0, name=name)
    _write_quiet(dpt)
    expected = _expected(*DECAY4[case], applied_only=True)
    assert _values(Path(dpt.fn_path).read_text()) == expected


def test_trnj_decay4_fixed_format_round_trip(function_tmpdir):
    # fixed format (7I10, options from column 71, gwt2dptu1.f 60-64)
    _, dpt = _build_decay4(function_tmpdir, "fx", "zf4_ads1_amax_m2")
    dpt.parent.free_format_input = False
    _write_quiet(dpt)
    text = Path(dpt.fn_path).read_text()
    line = next(ln for ln in text.splitlines() if not ln.startswith("#"))
    assert [int(line[10 * i : 10 * i + 10]) for i in range(7)] == [0, 0, 1, 1, 0, 4, 4]
    assert line[70:].split() == ["A-W_ADSORBIM", "1", "1"]
    m2 = _model(function_tmpdir / "re", "fx", counts=(2, 0, 0))
    m2.free_format_input = False
    dpt2 = MfUsgDpt.load(str(dpt.fn_path), m2)
    assert [_first(a) for a in dpt2.zodrawim] == [ZAW, round(ZAW + 0.01, 6)]
    assert [_first(a) for a in dpt2.fodrawim] == [FAW, round(FAW + 0.01, 6)]


def test_trnj_decay4_warns_270(function_tmpdir):
    # 2.7.0 stops with IFODIM=4 while IFODIM=1 runs; with IZODIM=4 the stop
    # is not attributable to option 4, since 2.7.0 also stops with IZODIM=1
    ifod = r"with IFODIM=4 \(probe q4; IFODIM=1 runs"
    izod = r"with IZODIM=4 \(probe q4\), which is not conclusive"
    for case, present, absent in (
        ("z4_ads0_amax_m1", [izod], [ifod]),
        ("f4_ads0_amax_m1", [ifod], [izod]),
        ("zf4_ads0_x210_m1", [ifod, izod], []),
    ):
        _, dpt = _build_decay4(function_tmpdir / case, "wn", case)
        with pytest.warns(UserWarning, match=r"USG-T 2\.7\.0") as rec:
            dpt.write_file()
        (msg,) = [str(w.message) for w in rec if "2.7.0 on macOS" in str(w.message)]
        assert re.search(SCOPE, msg), msg
        for pattern in present:
            assert re.search(pattern, msg), (case, msg)
        for pattern in absent:
            assert not re.search(pattern, msg), (case, msg)


def test_trnj_decay4_short_list_rejected(function_tmpdir):
    m = _model(function_tmpdir, "sl", counts=(2, 0, 0))
    kw = {**_decay4_kw(0, 4, 0, 2), "zodrawim": [ZAW]}
    with pytest.raises(ValueError, match="zodrawim"):
        MfUsgDpt(m, **BASE, **_aw_kw(1, 2), **kw)


def test_trnj_decay4_short_list_rejected_fodrawim(function_tmpdir):
    m = _model(function_tmpdir, "sl", counts=(2, 0, 0))
    kw = {**_decay4_kw(0, 0, 4, 2), "fodrawim": [FAW]}
    with pytest.raises(ValueError, match="fodrawim"):
        MfUsgDpt(m, **BASE, **_aw_kw(1, 2), **kw)


@pytest.mark.parametrize("flag", ["izodim", "ifodim"])
def test_trnj_decay4_mutation_without_arrays(function_tmpdir, flag):
    # built with A-W_ADSORBIM and no decay; option 4 set afterwards: the
    # arrays read for it are missing, so nothing is written
    m = _model(function_tmpdir, "mu")
    dpt = MfUsgDpt(m, **BASE, **_aw_kw(1, 1), concim=C1)
    setattr(dpt, flag, 4)
    _assert_rejected_untouched(dpt, ValueError, "zodrwim|fodrwim")


def test_trnj_decay4_default_arguments_change_nothing(function_tmpdir):
    # zodrawim and fodrawim are read only with option 4: a package built
    # without them writes what it wrote before
    m = _model(function_tmpdir, "df")
    a = MfUsgDpt(m, **BASE, **_aw_kw(1, 1), izodim=1, zodrwim=ZW, concim=C1)
    b = MfUsgDpt(
        _model(function_tmpdir / "b", "df"),
        **BASE,
        **_aw_kw(1, 1),
        izodim=1,
        zodrwim=ZW,
        concim=C1,
        zodrawim=9.9,
        fodrawim=9.8,
    )
    _write_quiet(a)
    _write_quiet(b)
    assert Path(a.fn_path).read_text() == Path(b.fn_path).read_text()


# ---------------------------------------------------------------- guards

SCOPE = r"gfortran.*Windows"


def _seq23(ads, izod, ifod):
    """Values of the complete file of A-W_ADSORBIM 1 1 with options 1 to 3,
    as USG-T reads it (by hand: 263-308, 356-358, 394-423, 427-472,
    508-553, 604-631)."""
    vals = [PHIF, PRS] + ([BULK] if ads else []) + [DDTR, AMAX, AL, BL]
    vals += [ADS] if ads else []
    vals += {0: [], 1: [ZW], 2: [ZS] if ads else [], 3: [ZW, ZS]}[izod]
    vals += {0: [], 1: [FW], 2: [FS] if ads else [], 3: [FW, FS]}[ifod]
    return vals + [C1]


@pytest.mark.parametrize(
    "ads, izod, ifod",
    [(0, 2, 0), (1, 2, 0), (1, 3, 0), (0, 0, 2), (1, 0, 2), (1, 0, 3), (1, 2, 1)],
    ids=["z2", "z2_ads", "z3_ads", "f2", "f2_ads", "f3_ads", "z2_ads_f1"],
)
def test_trnj_aw_decay23_rejected(function_tmpdir, ads, izod, ifod):
    # dpt2aw_adsorb.f 739-741 and 759-760 use ZODRAWIM/FODRAWIM with
    # IZODIM/IFODIM >= 2; they are allocated only for option 4 (gwt2dptu1.f
    # 200-209, 226-235): probes q5/q5b, segmentation fault
    m = _model(function_tmpdir, "g23")
    kw = {"iadsorbim": ads, "izodim": izod, "ifodim": ifod, "concim": C1}
    kw.update(adsorbim=ADS, zodrwim=ZW, zodrsim=ZS, fodrwim=FW, fodrsim=FS)
    with pytest.raises(NotImplementedError, match="A-W_ADSORBIM") as err:
        MfUsgDpt(m, **BASE, **_aw_kw(1, 1), **kw)
    assert re.search(SCOPE, str(err.value), re.S)
    # on load of the complete file, before any array
    header = f"0 0 1 {ads} 0 {izod} {ifod} A-W_ADSORBIM 1 1"
    body = "".join(f"CONSTANT {v}\n" for v in _seq23(ads, izod, ifod))
    buf = io.StringIO(header + "\n" + body)
    with pytest.raises(NotImplementedError, match="A-W_ADSORBIM"):
        MfUsgDpt.load(buf, _model(function_tmpdir / "l", "g23"))
    assert buf.tell() == len(header) + 1


@pytest.mark.parametrize("flag", ["izodim", "ifodim"])
@pytest.mark.parametrize("value", [2, 3])
def test_trnj_aw_decay23_mutation_rejected(function_tmpdir, flag, value):
    m = _model(function_tmpdir, "gm")
    kw = {"iadsorbim": 1, "adsorbim": ADS, flag: 1}
    kw["zodrwim" if flag == "izodim" else "fodrwim"] = ZW
    dpt = MfUsgDpt(m, **BASE, **_aw_kw(1, 1), **kw, concim=C1)
    # the arrays the new value reads are present: only the guard rejects it
    if flag == "izodim":
        dpt.zodrsim = dpt.zodrwim
    else:
        dpt.fodrsim = dpt.fodrwim
    setattr(dpt, flag, value)
    _assert_rejected_untouched(dpt, NotImplementedError, "A-W_ADSORBIM")


def test_trnj_aw_decay23_load_file_closed(function_tmpdir, monkeypatch):
    f = Path(function_tmpdir) / "g.dpt"
    body = "".join(f"CONSTANT {v}\n" for v in _seq23(0, 2, 0))
    f.write_text("0 0 1 0 0 2 0 A-W_ADSORBIM 1 1\n" + body)
    m = _model(function_tmpdir, "gc")
    opened = []
    real_open = builtins.open

    def spy(*args, **kwargs):
        fh = real_open(*args, **kwargs)
        opened.append(fh)
        return fh

    monkeypatch.setattr(builtins, "open", spy)
    with pytest.raises(NotImplementedError, match="A-W_ADSORBIM"):
        MfUsgDpt.load(str(f), m)
    monkeypatch.undo()
    mine = [fh for fh in opened if Path(fh.name).name == "g.dpt"]
    assert mine and all(fh.closed for fh in mine)


@pytest.mark.parametrize(
    "counts, kw, match",
    [
        ((1, 1, 0), {}, "IHEAT"),
        ((1, 0, 0), {"izodim": 3}, "IZODIM=3"),
        ((1, 0, 0), {"ifodim": 3}, "IFODIM=3"),
        ((1, 0, 0), {"izodim": 4}, "IZODIM=4"),
        ((1, 0, 0), {"ifodim": 4}, "IFODIM=4"),
        ((1, 0, 0), {"izodim": 4, "iadsorbim": 1}, "IZODIM=4"),
        ((1, 0, 1), _aw_kw(1, 1), "IMCOMP"),
    ],
    ids=["heat", "izod3", "ifod3", "izod4", "ifod4", "izod4_ads", "aw_imcomp"],
)
def test_trnj_guards_left_state_measured_scope(function_tmpdir, counts, kw, match):
    # the guards left: each message says what was measured and where
    m = _model(function_tmpdir, "gl", counts=counts)
    with pytest.raises(NotImplementedError, match=match) as err:
        MfUsgDpt(m, **BASE, **kw)
    assert re.search(SCOPE, str(err.value), re.S)


# ------------------------------------------------- bytes of cases already written
# Expected texts generated with the base f88cc5a8 (not with this branch), by
# _t7_package below, kept as (length, sha256) of the UTF-8 text; the heading
# comment line is left out.

T7_CASES = {
    "default": ({}, {}),
    "ads1_z1_f3": ({}, {"iadsorbim": 1, "izodim": 1, "ifodim": 3}),
    "ads2_z2_f2": ({}, {"iadsorbim": 2, "izodim": 2, "ifodim": 2}),
    "ads3_z3_f3_m2": (
        {"counts": (2, 0, 0)},
        {"iadsorbim": 3, "izodim": 3, "ifodim": 3},
    ),
    "z2_f2_no_ads": ({}, {"izodim": 2, "ifodim": 2}),
    "aw1_z1_f1": ({}, {"aw": 1, "izodim": 1, "ifodim": 1}),
    "aw4_m2_ads1": ({"counts": (2, 0, 0)}, {"aw": 4, "iadsorbim": 1}),
    "sd_mass_tr_m2_f1": ({"counts": (2, 0, 0)}, {"sd_mass_tr": True, "ifodim": 1}),
    "imcomp_ads1_f1": ({"counts": (1, 0, 1)}, {"iadsorbim": 1, "ifodim": 1}),
    "structured_icbund_options": (
        {"structured": True},
        {"icbndimflg": 0, "frahk": True, "mobilesat": True},
    ),
    "dpf_dispim": ({"dpf": True}, {"idispim": 1}),
    "fixed_format_aw4_z1": ({"fixed": True}, {"aw": 4, "izodim": 1}),
}


def _t7_package(ws, case):
    mkw, dkw = T7_CASES[case]
    counts = mkw.get("counts", (1, 0, 0))
    m = _model(
        ws,
        "t7",
        structured=mkw.get("structured", False),
        counts=counts,
        dpf=mkw.get("dpf", False),
    )
    if mkw.get("fixed"):
        m.free_format_input = False
    ncomp = counts[0] + counts[2]
    dkw = dict(dkw)
    kw = {**BASE, "dlim": DLIM, "sim": SIM, "icbundim": 1}
    aw = dkw.pop("aw", None)
    if aw:
        kw.update(_aw_kw(aw, counts[0]))
    for name, value in (
        ("adsorbim", ADS),
        ("flichim", FLI),
        ("zodrwim", ZW),
        ("zodrsim", ZS),
        ("fodrwim", FW),
        ("fodrsim", FS),
        ("concim", C1),
    ):
        kw[name] = _per(value, ncomp)
    if dkw.get("sd_mass_tr"):
        kw["ddtrsd"] = _per(DDSD, counts[0])
    return MfUsgDpt(m, **{**kw, **dkw})


def _t7_text(dpt):
    buf = io.StringIO()
    _write_quiet(dpt, f=buf)
    return "".join(
        ln for ln in buf.getvalue().splitlines(keepends=True) if not ln.startswith("#")
    )


T7_EXPECTED = {
    "default": (
        403,
        "fae0011aa0417f69929b79cafe1fe623a4bc0a3255497a66450af6a35936ed67",
    ),
    "ads1_z1_f3": (
        818,
        "a4d1d73ea1c6b6802619f955e548b59e157471bd6bcf914a20064904539899a6",
    ),
    "ads2_z2_f2": (
        818,
        "c89f4265e712c61cf9a82202be9a9b75016571ef7b8969e7dc4eb11d999ddc01",
    ),
    "ads3_z3_f3_m2": (
        1565,
        "de96dfd52de649e0d65adc60bdbb6a4ab44c68f7c066d8d589921d4c1b45262f",
    ),
    "z2_f2_no_ads": (
        403,
        "fadba551489e23197a241ff3e8df7b894668567a31d0d7d7b7f9fb04ee67df62",
    ),
    "aw1_z1_f1": (
        835,
        "da4994fa0a0bbc4be367dbfcd11e3bb6bac970f2d64c08b95ee28183ebb62b17",
    ),
    "aw4_m2_ads1": (
        1333,
        "d5ac220f0d3eeb11f7e698e41ef5469b6a4afd50327c0cec4e6062421ad77fe8",
    ),
    "sd_mass_tr_m2_f1": (
        746,
        "8543b1fc4dd4df7bd364c4b6b4ebefa4fee7ca1cc465533f307bade402b147cb",
    ),
    "imcomp_ads1_f1": (
        901,
        "5f1a11ccd78be0cae5dad467bca4d3f56dbc11c82f3f94e1506158ffd0bf407d",
    ),
    "structured_icbund_options": (
        502,
        "a6f19d653f2683e51c0d8bd35b3784944170dffb66b62c8c195dea61ce3f7046",
    ),
    "dpf_dispim": (
        403,
        "b86bb7da8106eff8c148504e7960548c73b228d2303c40d3bfe3bb06266e7385",
    ),
    "fixed_format_aw4_z1": (
        918,
        "28c1b2632660511e4d88ec30c05583371222baf216a52fb5f8c819e7d9421282",
    ),
}


@pytest.mark.parametrize("case", list(T7_CASES))
def test_trnj_existing_bytes_unchanged(function_tmpdir, case):
    data = _t7_text(_t7_package(function_tmpdir, case)).encode()
    assert (len(data), hashlib.sha256(data).hexdigest()) == T7_EXPECTED[case]


# ---------------------------------------------------------------- engine (2.8.1)

ENGINE_270 = (
    "USG-T 2.7.0 stops (segmentation fault, local gfortran build) with "
    "IZODIM/IFODIM=4 and A-W_ADSORBIM (probe q4)"
)


def _eng_model(ws, bct_kw=None):
    """DISU of 5 nodes in one layer (no C-O3-4 condition), no flow, one
    period of 10 d in 2 steps; BCT with A-W_ADSORB 4 1 (the immobile A-W
    decay uses the A-W area and IKAWI_FN of the mobile domain,
    dpt2aw_adsorb.f 729-741). ``bct_kw`` replaces BCT arguments."""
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
    bct = {
        "itrnsp": 1,
        "mcomp": 1,
        "prsity": 0.2,
        "idisp": 1,
        "dl": 0.0,
        "dt": 0.0,
        "diffnc": 0.0,
        "conc": 10.0,
        "aw_adsorb": True,
        "iarea_fn": 4,
        "ikawi_fn": 1,
        "awarea_x2": 0.0,
        "awarea_x1": 0.0,
        "awarea_x0": 50.0,
        "alangaw": 0.01,
        "blangaw": 0.1,
    }
    MfUsgBct(ml, **{**bct, **(bct_kw or {})})
    MfUsgOc(ml, stress_period_data={(0, 1): ["save head", "save concentration"]})
    return ml


ENG_AW = {
    "aw_adsorbim": True,
    "iarea_fnim": 4,
    "ikawi_fnim": 1,
    "awarea_x2im": 0.0,
    "awarea_x1im": 0.0,
    "awarea_x0im": 50.0,
    "alangawim": 0.01,
    "blangawim": 0.1,
    "phif": 0.4,
    "prsityim": 0.2,
    "ddtr": 0.05,
    "concim": 5.0,
}

# case: (DPT keyword arguments besides ENG_AW, hand-written file after the
# option line: one value per CONSTANT record, as gwt2dptu1.f reads them)
ENG_CASES = {
    "z4": (
        {"izodim": 4, "zodrwim": 0.0, "zodrsim": 0.0, "zodrawim": 0.001},
        (
            "0 77 1 0 0 4 0",
            [0.4, 0.2, 0.05, 0.0, 0.0, 50.0, 0.01, 0.1] + [0.0, 0.0, 0.001, 5.0],
        ),
    ),
    "f4": (
        {"ifodim": 4, "fodrwim": 0.0, "fodrsim": 0.0, "fodrawim": 0.05},
        (
            "0 77 1 0 0 0 4",
            [0.4, 0.2, 0.05, 0.0, 0.0, 50.0, 0.01, 0.1] + [0.0, 0.0, 0.05, 5.0],
        ),
    ),
    "z4_ads": (
        {
            "iadsorbim": 1,
            "bulkdim": 1.6,
            "adsorbim": 0.5,
            "izodim": 4,
            "zodrwim": 0.0,
            "zodrsim": 0.05,
            "zodrawim": 0.001,
        },
        (
            "0 77 1 1 0 4 0",
            [0.4, 0.2, 1.6, 0.05, 0.0, 0.0, 50.0, 0.01, 0.1]
            + [0.5, 0.0, 0.05, 0.001, 5.0],
        ),
    ),
    "zf4": (
        {
            "izodim": 4,
            "ifodim": 4,
            "zodrwim": 0.0,
            "zodrsim": 0.0,
            "zodrawim": 0.001,
            "fodrwim": 0.0,
            "fodrsim": 0.0,
            "fodrawim": 0.05,
        },
        (
            "0 77 1 0 0 4 4",
            [0.4, 0.2, 0.05, 0.0, 0.0, 50.0, 0.01, 0.1]
            + [0.0, 0.0, 0.001, 0.0, 0.0, 0.05, 5.0],
        ),
    ),
}


def _hand_text(case):
    head, vals = ENG_CASES[case][1]
    return head + " A-W_ADSORBIM 4 1\n" + "".join(f"CONSTANT {v}\n" for v in vals)


def _mass_budget(lst):
    """The MASS BUDGET blocks of a listing."""
    out, keep = [], False
    for line in lst.splitlines():
        if "MASS BUDGET FOR ENTIRE MODEL" in line:
            keep = True
        if keep:
            out.append(line)
        if keep and "PERCENT DISCREPANCY" in line:
            keep = False
    assert out
    return out


def _eng_run(ml, hand=None):
    """Write (the DPT by hand if given) and run with the engine. Skip under
    an engine before 2.8 (it stops with option 4); return CON, CIM and the
    mass budget of the listing."""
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
    version = re.search(r"USG-TRANSPORT VERSION\s+(\d+)\.(\d+)", "\n".join(buff))
    assert version, buff[-5:]
    if tuple(int(v) for v in version.groups()) < (2, 8):
        pytest.skip(ENGINE_270)
    assert success and any("normal termination" in b.lower() for b in buff), buff[-5:]
    ws = Path(ml.model_ws)
    return {
        "con": (ws / "m.con").read_bytes(),
        "cim": (ws / "m.cim").read_bytes(),
        "budget": _mass_budget((ws / "m.list").read_text(errors="replace")),
    }


def _flopy_run(ws, **kw):
    ml = _eng_model(ws)
    MfUsgDpt(ml, idptcon=77, unitnumber=158, **{**ENG_AW, **kw})
    return _eng_run(ml)


def _cim_last(out):
    data = out["cim"]
    # last record: 44-byte header, then one float per node
    return np.frombuffer(data[-20:], dtype="<f4")


@requires_usgt
@pytest.mark.parametrize("case", list(ENG_CASES))
def test_trnj_engine_decay4_flopy_equals_hand(function_tmpdir, case):
    api = _flopy_run(function_tmpdir / "api", **ENG_CASES[case][0])
    hand = _eng_run(
        _with_dpt_placeholder(_eng_model(function_tmpdir / "hand")), _hand_text(case)
    )
    # loaded from the hand file and written again by FloPy
    f = Path(function_tmpdir) / "hand_src.dpt"
    f.write_text(_hand_text(case))
    ml = _eng_model(function_tmpdir / "reload")
    MfUsgDpt.load(str(f), ml)
    reload = _eng_run(ml)
    assert api == hand
    assert reload == hand


def _with_dpt_placeholder(ml):
    MfUsgDpt(ml, unitnumber=158, filenames="manual.dpt")
    return ml


@requires_usgt
@pytest.mark.parametrize(
    "case, name, pos, values",
    [
        ("z4", "zodrawim", -2, (0.001, 0.002)),
        ("f4", "fodrawim", -2, (0.06, 0.12)),
        ("z4_ads", "zodrsim", -3, (0.0, 0.07)),
    ],
    ids=["zodrawim", "fodrawim", "zodrsim_ads"],
)
def test_trnj_engine_decay4_sensitivity(function_tmpdir, case, name, pos, values):
    out = []
    for i, value in enumerate(values):
        ws = function_tmpdir / f"s{i}"
        out.append(_flopy_run(ws, **{**ENG_CASES[case][0], name: value}))
        # FloPy writes the new value where USG-T reads the array
        head, vals = ENG_CASES[case][1]
        vals = list(vals)
        vals[pos] = value
        assert _values((ws / "m.dpt").read_text()) == (
            head.split() + ["A-W_ADSORBIM", "4", "1"],
            [round(v, 6) for v in vals],
        )
    # a larger decay rate leaves less mass in the immobile domain
    assert out[0]["cim"] != out[1]["cim"]
    assert np.all(_cim_last(out[1]) < _cim_last(out[0]))


# ------------------------------------- engine (2.8.1), option 4 and chain decay
# Component 2 is the daughter of component 1 (BCT CHAINDECAY). In the
# immobile domain the daughter is generated from the A-W decay of the parent
# with the parent's ZODRAWIM/FODRAWIM and STOTIO, or SPTLRCTIM with
# SPATIALREACT (GWT2DPT1GENAWIM, dpt2aw_adsorb.f 2.8.1:829, 848; called with
# IAW_ADSORBIM, gwt2dptu1.f 2.8.1:1512-1513). Option 4 does not apply the
# water rate (1386, 1405) and there is no adsorption, so the A-W decay is
# the only source of the daughter.

CHAIN_BCT = {
    "mcomp": 2,
    "conc": [10.0, 0.0],
    "chaindecay": True,
    "nparent": [0, 1],
    "jparent": [0, 1],
}

# case: (BCT arguments, DPT flag, rate of the parent, SPTLRCTIM of the daughter)
CHAIN_CASES = {
    "f4_stotio": ({"spatialreact": False, "stotio": [0, 0.5]}, "ifodim", 0.05, None),
    "z4_sptlrctim": (
        {"spatialreact": True, "sptlrct": [[], [0.5]]},
        "izodim",
        0.001,
        0.7,
    ),
}


def _chain_dpt_kw(case, rate):
    _, flag, _, factor = CHAIN_CASES[case]
    pre = "zodr" if flag == "izodim" else "fodr"
    kw = {
        **ENG_AW,
        flag: 4,
        f"{pre}wim": 0.0,
        f"{pre}sim": 0.0,
        f"{pre}awim": [rate, 0.0],
        "concim": [10.0, 0.0],
    }
    if factor is not None:
        kw["sptlrctim"] = [0, [factor]]
    return kw


def _chain_hand_text(case, rate):
    """The DPT file of the case, by hand from GWT2DPTU1AR (2.8.1): per
    component SPTLRCTIM of each parent (369-385), ALANGAWIM, BLANGAWIM
    (394-396), the three arrays of option 4 (473-504 or 554-585), CONCIM."""
    _, flag, _, factor = CHAIN_CASES[case]
    head = "0 77 1 0 0 4 0" if flag == "izodim" else "0 77 1 0 0 0 4"
    vals = [0.4, 0.2, 0.05, 0.0, 0.0, 50.0]  # PHIF PRSITYIM DDTTR X2 X1 X0
    vals += [0.01, 0.1, 0.0, 0.0, rate, 10.0]  # component 1 (parent)
    vals += [] if factor is None else [factor]  # component 2: SPTLRCTIM
    vals += [0.01, 0.1, 0.0, 0.0, 0.0, 0.0]
    return head + " A-W_ADSORBIM 4 1\n" + "".join(f"CONSTANT {v}\n" for v in vals)


def _chain_model(ws, case):
    return _eng_model(ws, {**CHAIN_BCT, **CHAIN_CASES[case][0]})


def _cim_parent_daughter(out):
    """Last CIM record of the parent and of the daughter (one record per
    component and step, the parent first; 44-byte header, 5 nodes)."""
    data = out["cim"]
    return (
        np.frombuffer(data[-84:-64], dtype="<f4"),
        np.frombuffer(data[-20:], dtype="<f4"),
    )


@requires_usgt
@pytest.mark.parametrize("case", list(CHAIN_CASES))
def test_trnj_engine_decay4_chain_flopy_equals_hand(function_tmpdir, case):
    rate = CHAIN_CASES[case][2]
    ml = _chain_model(function_tmpdir / "api", case)
    MfUsgDpt(ml, idptcon=77, unitnumber=158, **_chain_dpt_kw(case, rate))
    api = _eng_run(ml)
    ml = _chain_model(function_tmpdir / "hand", case)
    MfUsgDpt(
        ml,
        unitnumber=158,
        filenames="manual.dpt",
        concim=[0.0, 0.0],
        sptlrctim=None if CHAIN_CASES[case][3] is None else [0, [0.0]],
    )
    hand = _eng_run(ml, _chain_hand_text(case, rate))
    # loaded from the hand file and written again by FloPy
    f = Path(function_tmpdir) / "hand_src.dpt"
    f.write_text(_chain_hand_text(case, rate))
    ml = _chain_model(function_tmpdir / "reload", case)
    MfUsgDpt.load(str(f), ml)
    reload = _eng_run(ml)
    assert api == hand
    assert reload == hand


@requires_usgt
@pytest.mark.parametrize("case", list(CHAIN_CASES))
def test_trnj_engine_decay4_chain_sensitivity(function_tmpdir, case):
    rate = CHAIN_CASES[case][2]
    out = []
    for i, value in enumerate((0.0, rate)):
        ml = _chain_model(function_tmpdir / f"s{i}", case)
        MfUsgDpt(ml, idptcon=77, unitnumber=158, **_chain_dpt_kw(case, value))
        out.append(_eng_run(ml))
    (p0, d0), (p1, d1) = (_cim_parent_daughter(o) for o in out)
    # without the parent's A-W rate no daughter is generated
    assert np.all(d0 == 0.0)
    # with it the parent decays and the daughter is generated from it
    assert np.all(p1 < p0)
    assert np.all(d1 > 1.0e-3)
