"""DISU with IDSYMRD = 1: symmetric connection arrays of length NJAGS.

Contract (USG-T 2.8.1; 2.7.0 reads the same):

- NJAGS = (NJAG - NODES) / 2. With IDSYMRD = 1, IVC (IVSD = 1), CL1, CL2 and
  FAHL in DISU, ANGLEX and KSAT (IKCFLAG /= 0) in LPF and BCF, and ANGLEX
  (IDISP /= 0) in BCT are read with NJAGS values (utl7u1.f :3155-3218 and
  :3260-3310; calls in glo2basu1.f :771, gwf2basu1.f :966-975,
  gwf2bcf-lpf-u1.f :748, :821, :3809, :3977, glo2btnu1.f :1594).
- Order (FILLISYM, glo2basu1.f :928-938): the k-th value belongs to the k-th
  pair (n, m) with m > n, taking n = 1..NODES and, within node n, the order
  of JA (not the node number).
- With CLN, or GNC with ISYMGNCn = 0 (both enlarge the matrix), the engine
  distributes the symmetric values wrongly (utl7u1.f :3177-3192, :3283-3297):
  FloPy refuses to write that model and warns when it loads one.

Every model here is written by hand from that contract (12-node DISU, two
layers of 2 x 3 cells, irregular DELR and DELC, JA in descending order), and
FloPy files are compared with those hand files. Engine tests (requires_usgt)
also compare a hand file with IDSYMRD = 1 with its IDSYMRD = 0 twin.
"""

import math
import shutil
import struct
import warnings
from pathlib import Path

import numpy as np
import pytest

from autotest.usgt_exe import USGT_EXE, requires_usgt
from flopy.mbase import run_model
from flopy.mfusg import (
    MfUsg,
    MfUsgBas,
    MfUsgBcf,
    MfUsgBct,
    MfUsgCln,
    MfUsgDisU,
    MfUsgGnc,
    MfUsgLpf,
)
from flopy.utils import mfreadnam

# ------------------------------------------------------------------ the grid

NLAY, NROW, NCOL = 2, 2, 3
DELR = [10.0, 20.0, 40.0]
DELC = [15.0, 30.0]
TOP = [10.0, 5.0]
BOT = [5.0, 0.0]
NODES = NLAY * NROW * NCOL
NCPL = NROW * NCOL
HK = [1.0, 3.0, 0.5, 2.0, 7.0, 1.5, 4.0, 0.8, 2.5, 6.0, 1.2, 3.5]
VKA = [0.2, 0.5, 0.1, 0.3, 0.9, 0.4, 0.6, 0.2, 0.7, 0.3, 0.5, 0.8]
CHANI = 0.2  # LPF CHANI / BCF TRPY of the anisotropic cases
SS = 1.0e-3
CONC0 = 100.0  # initial concentration of node 1 (BCT cases)
PERTURB = 1.5  # factor applied to one symmetric value (sensitivity controls)


def _node(k, i, j):
    return k * NCPL + i * NCOL + j + 1


def _kij(n):
    n -= 1
    return n // NCPL, (n % NCPL) // NCOL, n % NCOL


def _neighbours(n):
    k, i, j = _kij(n)
    out = []
    if k > 0:
        out.append(_node(k - 1, i, j))
    if i > 0:
        out.append(_node(k, i - 1, j))
    if j > 0:
        out.append(_node(k, i, j - 1))
    if j < NCOL - 1:
        out.append(_node(k, i, j + 1))
    if i < NROW - 1:
        out.append(_node(k, i + 1, j))
    if k < NLAY - 1:
        out.append(_node(k + 1, i, j))
    return out


def _connectivity():
    """IAC and JA (1-based, diagonal first, neighbours in descending order)."""
    iac, ja = [], []
    for n in range(1, NODES + 1):
        nb = sorted(_neighbours(n), reverse=True)
        iac.append(1 + len(nb))
        ja += [n] + nb
    return iac, ja


IAC, JA = _connectivity()
NJAG = len(JA)
NJAGS = (NJAG - NODES) // 2


def _pairs():
    """(row n, connected node m) for every off-diagonal JA entry, in JA order."""
    out, p = [], 0
    for n, c in zip(range(1, NODES + 1), IAC):
        out += [(n, m) for m in JA[p + 1 : p + c]]
        p += c
    return out


def _sym_pairs():
    """The NJAGS pairs (n, m), m > n, in the order USG-T reads them."""
    return [(n, m) for n, m in _pairs() if m > n]


def _conn(name, n, m):
    """Value of a connection array for the connection n -> m."""
    kn, i_n, jn = _kij(n)
    km, im, jm = _kij(m)
    vertical = kn != km
    if name == "ivc":
        return int(vertical)
    if name == "ksat":
        return VKA[min(n, m) - 1] if vertical else 0.5 * (HK[n - 1] + HK[m - 1])
    if vertical:
        half = {"cl1": 0.5 * (TOP[kn] - BOT[kn]), "cl2": 0.5 * (TOP[km] - BOT[km])}
        return {**half, "fahl": DELR[jn] * DELC[i_n], "anglex": 0.0}[name]
    thick = TOP[kn] - BOT[kn]
    if i_n == im:  # along a row
        vals = {
            "cl1": 0.5 * DELR[jn],
            "cl2": 0.5 * DELR[jm],
            "fahl": DELC[i_n] * thick,
            "anglex": 0.0 if jm > jn else math.pi,
        }
    else:  # along a column (rows numbered southwards)
        vals = {
            "cl1": 0.5 * DELC[i_n],
            "cl2": 0.5 * DELC[im],
            "fahl": DELR[jn] * thick,
            "anglex": 1.5 * math.pi if im > i_n else 0.5 * math.pi,
        }
    return vals[name]


def _values(name, idsymrd, perturb=None):
    """Connection array as read by USG-T: NJAGS values (IDSYMRD = 1) or NJAG
    values with a zero diagonal (IDSYMRD = 0; only the upper triangle is used,
    except CL12, whose lower triangle holds CL2). perturb: (name, k) scales
    the k-th symmetric connection by PERTURB in either layout."""
    target = None
    if perturb is not None and perturb[0] == name:
        target = _sym_pairs()[perturb[1]]

    def value(n, m):
        lo, hi = min(n, m), max(n, m)
        if name == "cl12":
            v = _conn("cl1", n, m) if m > n else _conn("cl2", m, n)
        else:
            v = _conn(name, lo, hi)
        return v * PERTURB if (lo, hi) == target else v

    if idsymrd == 1:
        return [value(n, m) for n, m in _sym_pairs()]
    out, p = [], 0
    for n, c in zip(range(1, NODES + 1), IAC):
        out.append(0 if name == "ivc" else 0.0)
        out += [value(n, m) for m in JA[p + 1 : p + c]]
        p += c
    return out


# --------------------------------------------------------- hand-written files


def _array(values, fmt="{:.8g}"):
    lines = ["INTERNAL 1 (FREE) -1"]
    for s in range(0, len(values), 10):
        lines.append(" ".join(fmt.format(v) for v in values[s : s + 10]))
    return "\n".join(lines) + "\n"


def _iarray(values):
    return _array([int(v) for v in values], "{:d}")


def _disu_text(case):
    idsymrd, ivsd = case["idsymrd"], case.get("ivsd", 1)
    p = case.get("perturb")
    period = "10.0 5 1.0 TR" if case.get("bct") else "1.0 1 1.0 SS"
    t = ["# hand-written DISU\n"]
    t.append(f"{NODES} {NLAY} {NJAG} {ivsd} 1 4 2 {idsymrd}\n")
    t.append("0 0\n")
    t.append(_iarray([NCPL] * NLAY))
    t += [f"CONSTANT {v}\n" for v in TOP + BOT]
    area = [DELR[j] * DELC[i] for i in range(NROW) for j in range(NCOL)]
    t += [_array(area)] * (1 if ivsd == -1 else NLAY)
    t.append(_iarray(IAC))
    t.append(_iarray(JA))
    if ivsd == 1:
        t.append(_iarray(_values("ivc", idsymrd)))
    if idsymrd == 1:
        t.append(_array(_values("cl1", 1, p)))
        t.append(_array(_values("cl2", 1, p)))
    else:
        t.append(_array(_values("cl12", 0, p)))
    t.append(_array(_values("fahl", idsymrd, p)))
    t.append(period + "\n")
    return "".join(t)


def _bas_text(case):
    t = ["# hand-written BAS6\n", "FREE\n"]
    t += ["CONSTANT 1\n"] * NLAY + ["-999.0\n"] + ["CONSTANT 5.0\n"] * NLAY
    return "".join(t)


def _lpf_text(case):
    idsymrd, ikcflag = case["idsymrd"], case.get("ikcflag", 0)
    chani = case.get("chani", 1.0)
    p = case.get("perturb")
    t = ["# hand-written LPF\n", f"0 -999.0 0 {ikcflag}\n", "0 0\n0 0\n"]
    t += [f"{chani} {chani}\n", "0 0\n0 0\n"]
    if chani != 1.0:
        t.append(_array(_values("anglex", idsymrd, p)))
    for k in range(NLAY):
        if ikcflag == 0:
            t.append(_array(HK[k * NCPL : (k + 1) * NCPL]))
            t.append(_array(VKA[k * NCPL : (k + 1) * NCPL]))
        if case.get("bct"):
            t.append(f"CONSTANT {SS}\n")
    if ikcflag != 0:
        t.append(_array(_values("ksat", idsymrd, p)))
    return "".join(t)


def _tran(k):
    thick = TOP[k] - BOT[k]
    return [HK[k * NCPL + c] * thick for c in range(NCPL)]


def _vcont():
    out = []
    for c in range(NCPL):
        r = 0.5 * (TOP[0] - BOT[0]) / VKA[c] + 0.5 * (TOP[1] - BOT[1]) / VKA[NCPL + c]
        out.append(1.0 / r)
    return out


def _bcf_text(case):
    idsymrd, ikcflag = case["idsymrd"], case.get("ikcflag", 0)
    trpy = case.get("trpy", 1.0)
    p = case.get("perturb")
    t = ["# hand-written BCF\n", f"0 -999.0 0 1.0 1 0 0 {ikcflag}\n", "0 0\n"]
    if ikcflag == 0:
        t.append(f"CONSTANT {trpy}\n")
        if trpy != 1.0:
            t.append(_array(_values("anglex", idsymrd, p)))
    for k in range(NLAY):
        if ikcflag == 0:
            t.append(_array(_tran(k)))
            if k < NLAY - 1:
                t.append(_array(_vcont()))
    if ikcflag != 0:
        t.append(_array(_values("ksat", idsymrd, p)))
    return "".join(t)


def _bct_text(case):
    p = case.get("perturb")
    idisp = case.get("idisp", 1)
    t = ["# hand-written BCT\n"]
    t.append(f" 1 0 1 1 1 0 0 -999.0 1.0e-6 {idisp} 0 0.0 0 0 0 0 0 0 0\n")
    t += ["CONSTANT 0.2\n"] * NLAY  # PRSITY
    t.append(_array(_values("anglex", case["idsymrd"], p)))
    if idisp == 1:
        t += ["CONSTANT 5.0\n"] * NLAY  # DL
        t += ["CONSTANT 0.5\n"] * NLAY  # DT
    else:  # DLX, DLY, DLZ, DTXY, DTYZ, DTXZ, each by layer
        for v in (5.0, 4.0, 1.0, 0.5, 0.2, 0.3):
            t += [f"CONSTANT {v}\n"] * NLAY
    conc = [0.0] * NODES
    conc[0] = CONC0
    for k in range(NLAY):
        t.append(_array(conc[k * NCPL : (k + 1) * NCPL]))
    return "".join(t)


# CLN well (one node) joining nodes 3 (layer 1) and 10 (layer 2): it moves
# water (heads change by about 0.24 with both engines in the Gate 2 probes).
CLN_TEXT = (
    "# hand-written CLN\n1 -1 0 0 0 0 2 1\nCONSTANT 1\n"
    "1 1 1 10.0 2.0 0.0 0 0\n1 3 0 0.0 1.0 1.0 0\n1 10 0 0.0 1.0 1.0 0\n"
    "1 0.5 1000.0\nCONSTANT 1\nCONSTANT 5.0\n"
)


def _gnc_text(isym):
    """One ghost node between nodes 1 and 2, contributing node 5 (not a
    neighbour of node 1: with ISYMGNCn = 0 the engine adds connections)."""
    return f"# hand-written GNC\n0 0 1 1 0 {isym} 0\n1 2 5 0.3\n"


def _write_hand(ws, case):
    """All files of a hand-written model in ws; returns the name file."""
    ws = Path(ws)
    ws.mkdir(parents=True, exist_ok=True)
    flow = case.get("flow", "lpf")
    files = {
        "p.disu": ("DISU", 11, _disu_text(case)),
        "p.bas": ("BAS6", 13, _bas_text(case)),
        f"p.{flow}": (
            "LPF" if flow == "lpf" else "BCF6",
            15,
            (_lpf_text if flow == "lpf" else _bcf_text)(case),
        ),
        "p.chd": ("CHD", 16, f"# CHD\n2 0\n2 0\n1 10.0 10.0\n{NODES} 1.0 1.0\n"),
        "p.sms": ("SMS", 27, "1e-08 1e-08 100 100 1 0 1\n2 0 0 7 0 0 0 0.001\n"),
    }
    oc = "HEAD SAVE UNIT 51\n"
    step = 1
    if case.get("bct"):
        files["p.bct"] = ("BCT", 150, _bct_text(case))
        oc += "CONC SAVE UNIT 55\n"
        step = 5
    oc += f"PERIOD 1 STEP {step}\n SAVE HEAD\n"
    if case.get("bct"):
        oc += " SAVE CONCENTRATION\n"
    files["p.oc"] = ("OC", 14, oc)
    if case.get("cln"):
        files["p.cln"] = ("CLN", 17, CLN_TEXT)
    if case.get("gnc") is not None:
        files["p.gnc"] = ("GNC", 18, _gnc_text(case["gnc"]))
    nam = ["LIST 2 p.lst\n"]
    for fname, (ftype, unit, text) in files.items():
        (ws / fname).write_text(text)
        nam.append(f"{ftype} {unit} {fname}\n")
    nam.append("DATA(BINARY) 51 p.hds REPLACE\n")
    if case.get("bct"):
        nam.append("DATA(BINARY) 55 p.con REPLACE\n")
    (ws / "p.nam").write_text("".join(nam))
    return "p.nam"


# --------------------------------------------------------- FloPy models


def _model(ws, free=True):
    ml = MfUsg(modelname="p", model_ws=str(ws), structured=False)
    ml.free_format_input = free
    return ml


def _flopy_disu(ml, case):
    idsymrd, ivsd = case["idsymrd"], case.get("ivsd", 1)
    p = case.get("perturb")
    kw = {}
    if ivsd == 1:
        kw["ivc"] = np.array(_values("ivc", idsymrd))
    if idsymrd == 1:
        kw["cl1"] = np.array(_values("cl1", 1, p))
        kw["cl2"] = np.array(_values("cl2", 1, p))
    else:
        kw["cl12"] = np.array(_values("cl12", 0, p))
    area = [DELR[j] * DELC[i] for i in range(NROW) for j in range(NCOL)]
    transient = bool(case.get("bct"))
    return MfUsgDisU(
        ml,
        nodes=NODES,
        nlay=NLAY,
        njag=NJAG,
        ivsd=ivsd,
        idsymrd=idsymrd,
        nodelay=[NCPL] * NLAY,
        top=[np.full(NCPL, v) for v in TOP],
        bot=[np.full(NCPL, v) for v in BOT],
        area=np.array(area) if ivsd == -1 else [np.array(area)] * NLAY,
        iac=np.array(IAC),
        ja=np.array(JA),
        fahl=np.array(_values("fahl", idsymrd, p)),
        perlen=10.0 if transient else 1.0,
        nstp=5 if transient else 1,
        steady=not transient,
        **kw,
    )


def _flopy_model(ws, case, free=True):
    """DISU, BAS and the flow package (and BCT) built from scratch."""
    idsymrd, ikcflag = case["idsymrd"], case.get("ikcflag", 0)
    p = case.get("perturb")
    ml = _model(ws, free)
    _flopy_disu(ml, case)
    MfUsgBas(ml, ibound=1, strt=5.0, ifrefm=free)

    def layered(v):
        return [np.array(v[k * NCPL : (k + 1) * NCPL]) for k in range(NLAY)]

    if case.get("flow", "lpf") == "lpf":
        chani = case.get("chani", 1.0)
        MfUsgLpf(
            ml,
            laytyp=0,
            chani=chani,
            ikcflag=ikcflag,
            hk=layered(HK),
            vka=layered(VKA),
            ss=SS,
            anglex=np.array(_values("anglex", idsymrd, p)) if chani != 1.0 else 0.0,
            ksat=np.array(_values("ksat", idsymrd, p)) if ikcflag else 1.0,
        )
    else:
        trpy = case.get("trpy", 1.0)
        MfUsgBcf(
            ml,
            laycon=0,
            trpy=trpy,
            ikcflag=ikcflag,
            tran=[np.array(_tran(k)) for k in range(NLAY)],
            vcont=[np.array(_vcont())],
            anglex=np.array(_values("anglex", idsymrd, p)) if trpy != 1.0 else 0.0,
            ksat=np.array(_values("ksat", idsymrd, p)) if ikcflag else 1.0,
        )
    if case.get("bct"):
        conc = np.zeros(NODES)
        conc[0] = CONC0
        MfUsgBct(
            ml,
            mcomp=1,
            itvd=1,
            idisp=1,
            prsity=0.2,
            anglex=np.array(_values("anglex", idsymrd, p)),
            dl=5.0,
            dt=0.5,
            conc=[conc],  # one component, all nodes
        )
    return ml


def _pkg_file(case):
    return {"disu": "p.disu", "bct": "p.bct"}.get(case["pkg"], f"p.{case['flow']}")


def _load_package(ws, case, free=True):
    """Load the file of the package under test (after DISU and BAS) into a
    new model in ws; returns the package."""
    ml = _model(ws, free)
    disu = MfUsgDisU.load(str(Path(ws) / "p.disu"), ml)
    if case["pkg"] == "disu":
        return disu
    MfUsgBas.load(str(Path(ws) / "p.bas"), ml)
    if case["pkg"] == "bct":
        MfUsgLpf.load(str(Path(ws) / "p.lpf"), ml)
        return MfUsgBct.load(str(Path(ws) / "p.bct"), ml)
    cls = MfUsgLpf if case["flow"] == "lpf" else MfUsgBcf
    return cls.load(str(Path(ws) / _pkg_file(case)), ml)


def _records(text):
    """Values of the array records of a file, in order (INTERNAL records with
    their data lines, CONSTANT records as one value)."""
    lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]
    out, i = [], 0
    while i < len(lines):
        tok = lines[i].split()
        key = tok[0].upper() if tok else ""
        if key == "CONSTANT":
            out.append([float(tok[1])])
        elif key == "INTERNAL":
            vals, i = [], i + 1
            while i < len(lines) and lines[i].split():
                if not all(_is_number(v) for v in lines[i].split()):
                    break
                vals += [float(v) for v in lines[i].split()]
                i += 1
            out.append(vals)
            continue
        i += 1
    return out


def _is_number(tok):
    try:
        float(tok)
    except ValueError:
        return False
    return True


def _same_record(x, y):
    """Same values; a CONSTANT record (one value) matches an INTERNAL record
    holding that value in every position."""
    if len(x) != len(y) and 1 not in (len(x), len(y)):
        return False
    return bool(np.allclose(x, y, rtol=1e-6, atol=0))


def _same_records(a, b):
    ra, rb = _records(a), _records(b)
    return len(ra) == len(rb) and all(_same_record(x, y) for x, y in zip(ra, rb))


# ------------------------------------------------------------------- cases

# package under test, its hand-file options, and the perturbed array (IVSD = 0
# outside the DISU cases, so that IVC does not take part)
CASES = {
    "disu_ivsd1": {"pkg": "disu", "flow": "lpf", "ivsd": 1, "pert": ("fahl", 3)},
    "disu_ivsd0": {"pkg": "disu", "flow": "lpf", "ivsd": 0, "pert": ("cl1", 2)},
    "disu_ivsdm1": {"pkg": "disu", "flow": "lpf", "ivsd": -1, "pert": ("cl2", 2)},
    "lpf_anglex": {
        "pkg": "lpf",
        "flow": "lpf",
        "ivsd": 0,
        "chani": CHANI,
        "pert": ("anglex", 1),
    },
    "lpf_ksat1": {
        "pkg": "lpf",
        "flow": "lpf",
        "ivsd": 0,
        "ikcflag": 1,
        "pert": ("ksat", 3),
    },
    "lpf_ksatm1": {
        "pkg": "lpf",
        "flow": "lpf",
        "ivsd": 0,
        "ikcflag": -1,
        "pert": ("ksat", 3),
    },
    "bcf_anglex": {
        "pkg": "bcf",
        "flow": "bcf",
        "ivsd": 0,
        "trpy": CHANI,
        "pert": ("anglex", 1),
    },
    "bcf_ksat1": {
        "pkg": "bcf",
        "flow": "bcf",
        "ivsd": 0,
        "ikcflag": 1,
        "pert": ("ksat", 3),
    },
    "bcf_ksatm1": {
        "pkg": "bcf",
        "flow": "bcf",
        "ivsd": 0,
        "ikcflag": -1,
        "pert": ("ksat", 3),
    },
    "bct_anglex": {
        "pkg": "bct",
        "flow": "lpf",
        "ivsd": 0,
        "bct": True,
        "pert": ("anglex", 1),
    },
}


def _case(name, idsymrd, perturb=False, **extra):
    c = {k: v for k, v in CASES[name].items() if k != "pert"}
    c.update(idsymrd=idsymrd, **extra)
    if perturb:
        c["perturb"] = CASES[name]["pert"]
    return c


# ------------------------------------------------------- tests without engine


@pytest.mark.parametrize("name", list(CASES))
def test_idsymrd1_hand_file_loads_and_rewrites(function_tmpdir, name):
    """FloPy loads the hand-written IDSYMRD = 1 file with NJAGS values in the
    file order and writes the same records back."""
    case = _case(name, 1)
    _write_hand(function_tmpdir, case)
    hand = (function_tmpdir / _pkg_file(case)).read_text()
    pkg = _load_package(function_tmpdir, case)
    arrays = {
        "disu": ["cl1", "cl2", "fahl"] + (["ivc"] if case.get("ivsd", 1) == 1 else []),
        "lpf": ["anglex"] if case.get("chani") else ["ksat"],
        "bcf": ["anglex"] if case.get("trpy") else ["ksat"],
        "bct": ["anglex"],
    }[case["pkg"]]
    for a in arrays:
        got = np.asarray(getattr(pkg, a).array).ravel()
        assert got.shape == (NJAGS,), (name, a, got.shape)
        assert np.allclose(got, _values(a, 1), rtol=1e-6), (name, a)
    pkg.fn_path = str(function_tmpdir / "rewritten")
    pkg.write_file()
    assert _same_records(Path(pkg.fn_path).read_text(), hand), name


@pytest.mark.parametrize("name", list(CASES))
def test_idsymrd1_built_from_scratch_writes_njags(function_tmpdir, name):
    """A package built with NJAGS-long arrays writes the hand-written records."""
    case = _case(name, 1)
    _write_hand(function_tmpdir / "hand", case)
    ml = _flopy_model(function_tmpdir / "flopy", case)
    pkg = ml.get_package({"bcf": "BCF6"}.get(case["pkg"], case["pkg"].upper()))
    pkg.write_file()
    written = Path(pkg.fn_path).read_text()
    hand = (function_tmpdir / "hand" / _pkg_file(case)).read_text()
    assert _same_records(written, hand), name


# (package, argument): an NJAG-long array where IDSYMRD = 1 reads NJAGS values
NJAG_LONG = {
    "disu_ivc": ("disu_ivsd1", "ivc"),
    "lpf_anglex": ("lpf_anglex", "anglex"),
    "lpf_ksat": ("lpf_ksat1", "ksat"),
    "bcf_anglex": ("bcf_anglex", "anglex"),
    "bcf_ksat": ("bcf_ksat1", "ksat"),
    "bct_anglex": ("bct_anglex", "anglex"),
}


@pytest.mark.parametrize("label", list(NJAG_LONG))
def test_idsymrd1_njag_long_array_rejected_before_writing(function_tmpdir, label):
    """With IDSYMRD = 1 an NJAG-long connection array is refused when the
    package is built (the Util2d shape error), so no file is written."""
    name, arg = NJAG_LONG[label]
    case = _case(name, 1)
    full = np.array(_values(arg, 0), dtype=int if arg == "ivc" else float)
    ws = function_tmpdir / "m"
    if case["pkg"] == "disu":
        ml = _model(ws)
        with pytest.raises(Exception, match="shape"):
            MfUsgDisU(
                ml,
                nodes=NODES,
                nlay=NLAY,
                njag=NJAG,
                ivsd=1,
                idsymrd=1,
                nodelay=[NCPL] * NLAY,
                iac=np.array(IAC),
                ja=np.array(JA),
                ivc=full,
                cl1=np.array(_values("cl1", 1)),
                cl2=np.array(_values("cl2", 1)),
                fahl=np.array(_values("fahl", 1)),
            )
    else:
        ml = _model(ws)
        _flopy_disu(ml, dict(case, ivsd=0))
        MfUsgBas(ml, ibound=1, strt=5.0)
        kw = {arg: full, "ikcflag": 1 if arg == "ksat" else 0}
        with pytest.raises(Exception, match="shape"):
            if case["pkg"] == "lpf":
                MfUsgLpf(ml, chani=case.get("chani", 1.0), **kw)
            elif case["pkg"] == "bcf":
                MfUsgBcf(ml, laycon=0, trpy=case.get("trpy", 1.0), **kw)
            else:
                MfUsgBct(ml, mcomp=1, idisp=1, prsity=0.2, conc=0.0, anglex=full)
    assert not ws.exists() or not any(ws.iterdir()), sorted(
        p.name for p in ws.iterdir()
    )


def _guard_model(ws, cln=False, gnc=None):
    """Hand model (IVSD = 0, IDSYMRD = 1) loaded package by package, plus the
    hand-written CLN or GNC; returns (model, disu)."""
    case = _case("disu_ivsd0", 1, cln=cln, gnc=gnc)
    _write_hand(ws, case)
    ml = _model(ws / "out")
    disu = MfUsgDisU.load(str(ws / "p.disu"), ml)
    MfUsgBas.load(str(ws / "p.bas"), ml)
    if cln:
        MfUsgCln.load(str(ws / "p.cln"), ml)
    if gnc is not None:
        MfUsgGnc.load(str(ws / "p.gnc"), ml)
    return ml, disu


@pytest.mark.parametrize("path", ["disu_write_file", "model_write_input"])
@pytest.mark.parametrize("variant", ["cln", "gnc_isym0"])
def test_idsymrd1_with_cln_or_gnc_rejected_before_writing(
    function_tmpdir, variant, path
):
    """USG-T reads the symmetric arrays wrongly with CLN or with GNC that adds
    connections (ISYMGNCn = 0): FloPy refuses to write the DISU file, also when
    the whole model is written with write_input (DISU is the first package of
    the model, so no file is written at all)."""
    kw = {"cln": True} if variant == "cln" else {"gnc": 0}
    ml, disu = _guard_model(function_tmpdir, **kw)
    out = Path(ml.model_ws)
    before = sorted(q.name for q in out.iterdir())  # BAS6.chk, from the load
    with pytest.raises(NotImplementedError, match="use IDSYMRD = 0"):
        if path == "disu_write_file":
            disu.write_file()
        else:
            ml.write_input()
    assert not Path(disu.fn_path).exists()
    assert sorted(q.name for q in out.iterdir()) == before == ["BAS6.chk"]


def test_idsymrd1_guard_cln_added_before_disu(function_tmpdir):
    """Limit of the guard: write_input writes the packages placed before
    DISU. With the CLN package first, only its file is written, then the
    error is raised."""
    ml, disu = _guard_model(function_tmpdir, cln=True)
    names = [p.name[0] for p in ml.packagelist]
    ml.packagelist.insert(0, ml.packagelist.pop(names.index("CLN")))
    out = Path(ml.model_ws)
    assert sorted(q.name for q in out.iterdir()) == ["BAS6.chk"]  # from the load
    with pytest.raises(NotImplementedError, match="use IDSYMRD = 0"):
        ml.write_input()
    assert sorted(q.name for q in out.iterdir()) == ["BAS6.chk", "p.cln"]


def test_idsymrd1_with_gnc_isym1_written(function_tmpdir):
    """GNC with ISYMGNCn = 1 adds no connection: the DISU file is written."""
    ml, disu = _guard_model(function_tmpdir, gnc=1)
    disu.write_file()
    assert _same_records(
        Path(disu.fn_path).read_text(), (function_tmpdir / "p.disu").read_text()
    )


@pytest.mark.parametrize("variant", ["cln", "gnc_isym0", "gnc_isym1", "none"])
def test_idsymrd1_load_warns_with_cln_or_gnc(function_tmpdir, variant):
    """Loading DISU with IDSYMRD = 1 warns when the name file has CLN, or GNC
    with ISYMGNCn = 0; no warning otherwise."""
    kw = {"cln": {"cln": True}, "gnc_isym0": {"gnc": 0}, "gnc_isym1": {"gnc": 1}}
    case = _case("disu_ivsd0", 1, **kw.get(variant, {}))
    _write_hand(function_tmpdir, case)
    ml = _model(function_tmpdir)
    eud = mfreadnam.parsenamefile(str(function_tmpdir / "p.nam"), ml.mfnam_packages)
    f = str(function_tmpdir / "p.disu")
    if variant in ("cln", "gnc_isym0"):
        with pytest.warns(UserWarning, match="use IDSYMRD = 0"):
            MfUsgDisU.load(f, ml, ext_unit_dict=eud)
    else:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            MfUsgDisU.load(f, ml, ext_unit_dict=eud)
        assert not [str(w.message) for w in caught if "IDSYMRD" in str(w.message)]
    for entry in eud.values():
        if entry.filehandle is not None:
            entry.filehandle.close()


# one case per package (DISU IVC, LPF, BCF, BCT), fixed format
FIXED_CASES = ["disu_ivsd1", "lpf_anglex", "bcf_ksat1", "bct_anglex"]


def _connection_arrays(case):
    return {
        "disu": ["cl1", "cl2", "fahl"] + (["ivc"] if case.get("ivsd", 1) == 1 else []),
        "lpf": ["anglex"] if case.get("chani") else ["ksat"],
        "bcf": ["anglex"] if case.get("trpy") else ["ksat"],
        "bct": ["anglex"],
    }[case["pkg"]]


@pytest.mark.parametrize("name", FIXED_CASES)
def test_idsymrd1_fixed_format(function_tmpdir, name):
    """IDSYMRD = 1 in fixed format: the file FloPy writes has the records of
    the hand file, loads again with NJAGS values and is written again with
    the same records."""
    case = _case(name, 1)
    _write_hand(function_tmpdir / "hand", case)
    hand = (function_tmpdir / "hand" / _pkg_file(case)).read_text()
    ws = function_tmpdir / "fixed"
    ml = _flopy_model(ws, case, free=False)
    for pkg in ml.packagelist:
        pkg.write_file()
    assert _same_records((ws / _pkg_file(case)).read_text(), hand), name
    pkg = _load_package(ws, case, free=False)
    for a in _connection_arrays(case):
        got = np.asarray(getattr(pkg, a).array).ravel()
        assert got.shape == (NJAGS,), (name, a, got.shape)
        assert np.allclose(got, _values(a, 1), rtol=1e-6), (name, a)
    pkg.fn_path = str(ws / "rewritten")
    pkg.write_file()
    assert _same_records((ws / "rewritten").read_text(), hand), name


@pytest.mark.parametrize("control", ["open_close", "external"])
def test_idsymrd1_array_in_separate_file(function_tmpdir, control):
    """An IDSYMRD = 1 array (LPF ANGLEX) read from its own file by OPEN/CLOSE
    or EXTERNAL loads with NJAGS values and is written again with the
    records of the hand file."""
    case = _case("lpf_anglex", 1)
    ws = function_tmpdir
    _write_hand(ws, case)
    hand = (ws / "p.lpf").read_text()
    values = _values("anglex", 1)
    block = _array(values)
    assert hand.count(block) == 1
    (ws / "anglex.dat").write_text("\n".join(block.splitlines()[1:]) + "\n")
    if control == "open_close":
        header = "OPEN/CLOSE anglex.dat 1.0 (FREE) -1\n"
    else:
        header = "EXTERNAL 60 1.0 (FREE) -1\n"
        (ws / "p.nam").write_text((ws / "p.nam").read_text() + "DATA 60 anglex.dat\n")
    (ws / "p.lpf").write_text(hand.replace(block, header))
    ml = _model(ws)
    eud = mfreadnam.parsenamefile(str(ws / "p.nam"), ml.mfnam_packages)
    try:
        MfUsgDisU.load(str(ws / "p.disu"), ml, ext_unit_dict=eud)
        MfUsgBas.load(str(ws / "p.bas"), ml, ext_unit_dict=eud)
        pkg = MfUsgLpf.load(str(ws / "p.lpf"), ml, ext_unit_dict=eud)
    finally:
        for entry in eud.values():
            if entry.filehandle is not None:
                entry.filehandle.close()
    got = np.asarray(pkg.anglex.array).ravel()
    assert got.shape == (NJAGS,), got.shape
    assert np.allclose(got, values, rtol=1e-6)
    pkg.fn_path = str(ws / "rewritten")
    pkg.write_file()
    assert _same_records((ws / "rewritten").read_text(), hand), control


def test_idsymrd1_bct_idisp2_loads_and_rewrites(function_tmpdir):
    """BCT with IDISP = 2 (DLX to DTXZ) and IDSYMRD = 1: ANGLEX loads with
    NJAGS values and the file is written again with the same records."""
    case = _case("bct_anglex", 1, idisp=2)
    _write_hand(function_tmpdir, case)
    hand = (function_tmpdir / "p.bct").read_text()
    pkg = _load_package(function_tmpdir, case)
    assert pkg.idisp == 2
    got = np.asarray(pkg.anglex.array).ravel()
    assert got.shape == (NJAGS,), got.shape
    assert np.allclose(got, _values("anglex", 1), rtol=1e-6)
    pkg.fn_path = str(function_tmpdir / "rewritten")
    pkg.write_file()
    assert _same_records((function_tmpdir / "rewritten").read_text(), hand)


# IDSYMRD = 0 battery: the files FloPy writes must not change (criterion f).
# The test checks the records against the hand files, in free and fixed
# format; the byte comparison of the same files written at the base and at
# the candidate is made outside the test suite, from the two pytest
# temporary trees.
BATTERY = list(CASES)


@pytest.mark.parametrize("free", [True, False], ids=["free", "fixed"])
@pytest.mark.parametrize("name", BATTERY)
def test_idsymrd0_files_written(function_tmpdir, name, free):
    case = _case(name, 0)
    _write_hand(function_tmpdir / "hand", case)
    ml = _flopy_model(function_tmpdir / "flopy", case, free=free)
    for pkg in ml.packagelist:
        pkg.write_file()
    pkg = ml.get_package({"bcf": "BCF6"}.get(case["pkg"], case["pkg"].upper()))
    hand = (function_tmpdir / "hand" / _pkg_file(case)).read_text()
    assert _same_records(Path(pkg.fn_path).read_text(), hand), (name, free)


# ---------------------------------------------------------- engine tests


def _last_record(path):
    """Values of the last record of an unstructured single-precision head or
    concentration file (per layer: 44-byte header, then REAL*4 values)."""
    data, out, off, layers = Path(path).read_bytes(), {}, 0, []
    while off < len(data):
        n1, n2, ilay = struct.unpack_from("<3i", data, off + 32)
        n = n2 - n1 + 1
        out[ilay] = np.array(struct.unpack_from(f"<{n}f", data, off + 44))
        off += 44 + 4 * n
    return np.concatenate([out[k] for k in sorted(out)])


def _run(ws, label):
    success, buff = run_model(
        USGT_EXE, "p.nam", model_ws=str(ws), silent=True, report=True
    )
    ok = success and any("normal termination" in b.lower() for b in buff)
    assert ok, f"{label}: USG-T ({USGT_EXE}) did not terminate normally in {ws}"
    out = _last_record(Path(ws) / "p.hds")
    if (Path(ws) / "p.con").exists():
        out = np.concatenate([out, _last_record(Path(ws) / "p.con")])
    return out


def _maxdiff(a, b):
    return float(np.abs(np.asarray(a) - np.asarray(b)).max())


ENGINE_CASES = dict(CASES)
ENGINE_CASES["gnc_isym1"] = dict(CASES["disu_ivsd1"], gnc=1)


@requires_usgt
@pytest.mark.parametrize("name", list(ENGINE_CASES))
def test_exe_idsymrd_twins(function_tmpdir, name):
    """Hand IDSYMRD = 1 = hand IDSYMRD = 0 twin = the IDSYMRD = 1 file loaded
    and written again by FloPy = the package built from scratch by FloPy; a
    perturbed symmetric value changes the result (heads, and concentrations in
    the BCT case)."""
    spec = ENGINE_CASES[name]
    extra = {"gnc": spec["gnc"]} if "gnc" in spec else {}
    base = {k: v for k, v in spec.items() if k not in ("pert", "gnc")}

    def case(idsymrd, perturb=False):
        c = dict(base, idsymrd=idsymrd, **extra)
        if perturb:
            c["perturb"] = spec["pert"]
        return c

    ws = function_tmpdir
    _write_hand(ws / "hand1", case(1))
    _write_hand(ws / "hand0", case(0))
    _write_hand(ws / "pert1", case(1, True))
    h1 = _run(ws / "hand1", f"{name} hand IDSYMRD=1")
    h0 = _run(ws / "hand0", f"{name} hand IDSYMRD=0")
    hp = _run(ws / "pert1", f"{name} perturbed")
    assert _maxdiff(h1, h0) <= 1e-6, (
        f"{name}: IDSYMRD 1 vs 0 max diff {_maxdiff(h1, h0)}"
    )
    assert _maxdiff(hp, h1) > 1e-3, f"{name}: perturbation max diff {_maxdiff(hp, h1)}"

    # FloPy loads the hand file of the package under test and writes it again
    shutil.copytree(ws / "hand1", ws / "loaded")
    pkg = _load_package(ws / "loaded", case(1))
    pkg.fn_path = str(ws / "loaded" / _pkg_file(case(1)))
    pkg.write_file()
    hl = _run(ws / "loaded", f"{name} loaded and rewritten")
    assert _maxdiff(hl, h1) <= 1e-6, (
        f"{name}: loaded vs hand max diff {_maxdiff(hl, h1)}"
    )

    # FloPy builds the package from scratch
    shutil.copytree(ws / "hand1", ws / "scratch")
    ml = _flopy_model(ws / "scratch", case(1))
    pkg = ml.get_package({"bcf": "BCF6"}.get(spec["pkg"], spec["pkg"].upper()))
    pkg.write_file()
    hs = _run(ws / "scratch", f"{name} built from scratch")
    assert _maxdiff(hs, h1) <= 1e-6, (
        f"{name}: scratch vs hand max diff {_maxdiff(hs, h1)}"
    )
