"""
mfusgoc module.  Contains the MfusgOc class. Note that the user can access
the MfusgOc class as `flopy.mfusg.MfusgOc`.

"""

import math
import os
import re
import warnings
from decimal import Decimal, localcontext
from itertools import pairwise
from numbers import Real

import numpy as np

from ..pakbase import Package
from ..utils.utils_def import type_from_iterable
from .mfusg import MfUsg

# reuse the URWORD REAL helpers of the DIS stress-period records
from .mfusgdis import _REAL_WORD, _stofrac_from_word, _stofrac_word

_ATS_WORDS = ("DELTAT", "TMINAT", "TMAXAT", "TADJAT", "TCUTAT")
# ATS1RP replaces values below these limits by the defaults (glo2basu1.f);
# the limits and defaults are REAL constants
_ATS_LIMITS = {
    "DELTAT": (float(np.float32(1.0e-20)), "1.0"),
    "TMINAT": (float(np.float32(1.0e-20)), "1.0E-10"),
    "TMAXAT": (float(np.float32(1.0e-20)), "1.0E10"),
    "TADJAT": (1.0, "2.0"),
    "TCUTAT": (1.0, "5.0"),
}
# solver parameters SGWF2BAS7N reads per stress period besides MXITER; NUMTRACK
# is an INTEGER, the others are REAL. USG-T 2.7 reads HCLOSE and BTOL only
_SOLVER_WORDS = (
    "HCLOSE",
    "BTOL",
    "THETA",
    "AKAPPA",
    "GAMMA",
    "AMOMENTUM",
    "NUMTRACK",
    "BREDUC",
    "RESLIM",
    "TRUNCATEDNEWTONCUTOFF",
)
_OC_OPTIONS = (
    "ATS",
    "ATSA",
    "NPTIMES",
    "NPSTPS",
    "FASTFORWARD",
    "FASTFORWARDC",
    "BOOTSTRAPPING",
)
# first words of the records USG-T skips before the first PERIOD (SGWF2BAS7J)
_SKIPPED_WORDS = ("ATSA", "FASTFORWARD", "FASTFORWARDC")
# first words USG-T reads as numeric output control although they are options
_NUMERIC_FIRST = ("ATS", "NPTIMES", "NPSTPS")
# TMINAT when TIMOT is read (PTIMES1RP) and TIMOT(NPTIMES+1)
_TIMOT_GAP = float(np.float32(1.0e-10))
_TIMOT_END = float(np.float32(1.0e20))


def _ats_real(word, name):
    """REAL value of an ATS parameter word as USG-T reads it (URWORD)."""
    try:
        return _stofrac_from_word(word, 0)
    except ValueError:
        raise ValueError(
            f"MfUsgOc: {name} {word!r} is not a finite REAL number USG-T can "
            "read (or it is beyond the REAL range)"
        ) from None


def _timot_value(word):
    """DOUBLE value of a TIMOT word (list-directed READ)."""
    m = _REAL_WORD.match(word)
    if m is None:
        raise ValueError(
            f"MfUsgOc: TIMOT {word!r} is not supported: numbers separated by "
            "blanks, tabs or commas are read; repeat counts, null values, '/', "
            "quotes and comments are not"
        )
    mantissa, e1, e2 = m.groups()
    with localcontext() as ctx:
        ctx.prec = 400
        value = float(Decimal(mantissa).scaleb(int(e1 or e2 or 0)))
    if not math.isfinite(value):
        raise ValueError(f"MfUsgOc: TIMOT {word!r} is beyond the DOUBLE range")
    return value


def _read_timot(f, nptimes):
    """Read the NPTIMES output times that follow the first OC record like
    USG-T (PTIMES1RP, list-directed READ of DOUBLE values over as many lines
    as needed)."""
    timot = []
    while len(timot) < nptimes:
        line = f.readline()
        if not line:
            raise ValueError(
                f"MfUsgOc: end of file while reading {nptimes} TIMOT values"
            )
        words = re.split(r"\s*,\s*|\s+", line.strip())
        if words[-1] == "" and len(words) > 1:
            words.pop()  # a comma that ends the line
        if words == [""]:
            continue  # blank line
        if "" in words:
            raise ValueError(
                f"MfUsgOc: TIMOT line {line.strip()!r} has a null value (not supported)"
            )
        timot += [_timot_value(w) for w in words]
    if len(timot) > nptimes:
        raise ValueError(
            f"MfUsgOc: the TIMOT lines have {len(timot)} values but NPTIMES is "
            f"{nptimes} (USG-T would ignore the extra values)"
        )
    return timot


def _ats_action(text):
    """'NAME value' for an OC action whose first word is DELTAT, TMINAT,
    TMAXAT, TADJAT or TCUTAT (URWORD: blanks, tabs and commas separate words,
    any case), once the value is a REAL USG-T reads; None for other actions."""
    words = [w for w in re.split(r"[\s,]+", text.strip().upper()) if w]
    if not words or words[0] not in _ATS_WORDS:
        return None
    if len(words) < 2:
        raise ValueError(f"MfUsgOc: {words[0]} needs a value")
    _ats_real(words[1], words[0])
    return f"{words[0]} {words[1]}"


def _oc_word(line):
    """First word of an OC record as URWORD finds it ('' when it has none)."""
    return next((w for w in re.split(r"[\s,]+", line.upper()) if w), "")


def _not_read(line):
    """ValueError for an OC record whose first word USG-T does not read at
    that place of the file."""
    return ValueError(
        f"MfUsgOc: OC record {line.strip()!r} starts with {_oc_word(line)!r}, "
        "which USG-T does not read there (it stops with ERROR READING OUTPUT "
        "CONTROL INPUT DATA)"
    )


def _solver_action(text):
    """'NAME value' for an OC action whose first word is one of _SOLVER_WORDS
    (URWORD: blanks, tabs and commas separate words, any case); None for
    other actions. FloPy requires an explicit finite REAL value (an INTEGER
    for NUMTRACK) and rejects the rest; this is a guard of FloPy, USG-T reads
    some of those records (a missing value as zero, for example)."""
    words = [w for w in re.split(r"[\s,]+", text.strip().upper()) if w]
    if not words or words[0] not in _SOLVER_WORDS:
        return None
    if len(words) < 2:
        raise ValueError(f"MfUsgOc: {words[0]} needs a value")
    msg = f"MfUsgOc: {words[0]} value {words[1]!r}: FloPy requires an explicit "
    if words[0] != "NUMTRACK":
        try:
            _stofrac_from_word(words[1], 0)
        except ValueError:
            raise ValueError(msg + "finite REAL number") from None
    elif (
        re.fullmatch(r"[+-]?\d+", words[1]) is None
        or len(words[1]) > 30
        or abs(int(words[1])) >= 2**31
    ):
        raise ValueError(msg + "INTEGER of up to 30 characters, below 2**31")
    return f"{words[0]} {words[1]}"


def _first_record_words(line):
    """Upper-case words of the first OC record as USG-T scans it for options:
    blanks, tabs and commas separate words, URWORD reads the first 399
    characters and the scan stops after the word that ends at column 198 or
    later (LLOC >= 200); options beyond that point are blanked (their values
    are kept in place)."""
    words = []
    scanned = True
    for m in re.finditer(r"[^\s,]+", line[:399]):
        word = m.group().upper()
        words.append(word if scanned or word not in _OC_OPTIONS else "")
        if m.end() >= 198:
            scanned = False
    return words


def _int_field(words, idx, name):
    """INTEGER field idx of the first OC record words as URWORD reads it: 0
    when the record ends before it; ValueError for a word that is not an
    integer (USG-T stops)."""
    if idx >= len(words):
        return 0
    if re.fullmatch(r"[+-]?\d{1,29}", words[idx]) is None:
        raise ValueError(
            f"MfUsgOc: {name} {words[idx]!r} on the first OC record is not an "
            "integer (USG-T stops)"
        )
    return int(words[idx])


# F10.3 field without blanks: sign, mantissa, exponent (E or D, or a sign)
_F_FIELD = re.compile(r"([+-]?)(\d*)(?:\.(\d*))?(?:[ED]([+-]?\d+)|([+-]\d+))?")


def _fixed_real(field, name):
    """DOUBLE value of an F10.3 field as Fortran reads it: blanks are
    ignored, a blank field is 0, and without a decimal point the last 3
    digits of the mantissa are decimals (also with an exponent)."""
    text = field.replace(" ", "").upper()
    if not text:
        return 0.0
    m = _F_FIELD.fullmatch(text)
    if m is None or not (m.group(2) or m.group(3)):
        raise ValueError(
            f"MfUsgOc: {name} field {field!r} of a fixed-format ATS record is "
            "not a number FloPy reads under F10.3 (digits, an optional decimal "
            "point and an optional exponent)"
        )
    sign, whole, frac, e1, e2 = m.groups()
    scale = -3 if frac is None else -len(frac)
    with localcontext() as ctx:
        ctx.prec = 400
        value = float(
            Decimal(sign + (whole + (frac or "") or "0")).scaleb(
                scale + int(e1 or e2 or 0)
            )
        )
    if not math.isfinite(value):
        raise ValueError(f"MfUsgOc: {name} field {field!r} is beyond the DOUBLE range")
    return value


def _fixed_int(field, name):
    """INTEGER value of an I10 field as Fortran reads it: blanks are
    ignored and a blank field is 0."""
    text = field.replace(" ", "")
    if not text:
        return 0
    if re.fullmatch(r"[+-]?\d+", text) is None or abs(int(text)) >= 2**31:
        raise ValueError(
            f"MfUsgOc: {name} field {field!r} of fixed-format numeric output "
            "control is not an INTEGER (USG-T stops)"
        )
    return int(text)


def _fixed_ints(f, n, per_line, name):
    """n INTEGER values read with the format (<per_line>I10): a line gives
    at most per_line values and the format starts a new line for the rest
    (format reversion); a short line is padded with blanks."""
    values = []
    while len(values) < n:
        line = f.readline()
        if not line:
            raise ValueError(f"MfUsgOc: end of file while reading {name}")
        line = line.rstrip("\r\n")
        k = min(per_line, n - len(values))
        values += [_fixed_int(line[10 * i : 10 * i + 10], name) for i in range(k)]
    return values


def _has_dpt(model, ext_unit_dict=None):
    """True when the name file has DPT (IUNIT(30) of USG-T): a DPT package,
    a DPT entry skipped by load_only, or, while the name file is loaded, a
    DPT entry not loaded yet."""
    if model.get_package("DPT") is not None:
        return True
    if ext_unit_dict is not None and any(
        v.filetype == "DPT" for v in ext_unit_dict.values()
    ):
        return True
    return any(ft == "DPT" for ft, _ in model._skipped_nam_entries.values())


def _has_cln(model):
    """True when the model has CLN (INCLN > 0 in USG-T): the flag set by
    MfUsg.load from the name file, or a CLN package built in memory."""
    return bool(model.icln) or model.get_package("CLN") is not None


def _warn_unreached(option, isp, its, nper, nstp, ats):
    """Warn when the FASTFORWARD(C) time step is not one of the model's
    (without ATS the time steps of a period are NSTP)."""
    if isp < 1 or its < 1 or isp > nper or (not ats and its > nstp[isp - 1]):
        warnings.warn(
            f"MfUsgOc: {option} stress period {isp} time step {its} is not a "
            "time step of the model; USG-T does not reach it",
            UserWarning,
        )


class _NumericAts:
    """Numeric output control with ATS records (ATS1RP) written as words.

    USG-T reads one ATS record and one set of flags per stress period
    (GWF2BAS7OC once per period with ATS, mfusg.f 158-165). The word form
    keeps the values USG-T uses: ATS1RP replaces values below its limits by
    the defaults, sets DELTAT=PERLEN in steady-state periods and caps DELTAT
    by TIMOT when the record has NPTIMES > 0, which the word form does not
    do. The record NPTIMES switches TIMOT on or off; its value bounds the
    TIMOT read in GWF2FASTFORWARD, GWT2FASTFORWARD and, with ITRNSP 2, in
    GWF2READHEADS, so there it must be the one of the first line (with
    ITRNSP 4 the heads are read at time 0 only, mfusg.f 316-321, and the
    value does not act). The record NPSTPS is used as
    MOD(KSTP,NPSTPS), so a negative value acts as its absolute value. IBOOT
    acts when it is 1 and IBOOTSCALE when it is not 0, and only with
    BOOTSTRAPPING; they become BOOTSTRAP, NOBOOTSTRAP, BOOTSTRAPSCALE and
    NOBOOTSTRAPSCALE when they change (SGWF2BAS7N keeps them between
    periods). INCODE < 0 reuses the head, drawdown and concentration flags of
    the previous period; ICBCFL = 2 makes every later budget compact
    (IBDOPT = 2). With transport USG-T reads ISPCFL and 6 IOFLG values per
    layer (glo2basu1.f 3594-3671); ISPCFL = 0 writes no concentration, like
    IHDDFL = 0 for heads and drawdowns. CLN and DPF read nothing more here.

    In fixed format USG-T reads the record with (5F10.3,4I10) as DOUBLE
    values (ATS1RP) and the flags and IOFLG with (4I10), (5I10) or (6I10);
    with transport and INCODE > 0 the six values of a layer under (5I10)
    take two lines. A field Fortran reads as a number with an explicit
    point, implied decimals, an exponent or blanks is loaded; any other
    field raises ValueError, also some that gfortran reads (a lone sign or
    point, an exponent letter without digits, Q exponents, Inf, a value
    beyond the DOUBLE range, a comma in an integer field). A value that,
    once the defaults replace the values below the limits, is not a REAL
    is rejected for any of the five values (0.1 and 1.0E-5 are rejected):
    the word form gives REAL values, and USG-T uses the DOUBLE one.

    In free format with transport the flag and IOFLG values are the leading
    integers of their line, separated by blanks or by a comma, as USG-T
    reads them. A line with fewer than USG-T reads (5 and 6) is rejected:
    USG-T goes on reading on the next line, and other text after the
    integers (a comment, '/', an empty value) is not read by FloPy. Text
    after the integers is rejected only on such a short line; a full line
    followed by a comment is loaded. An empty value between commas and a
    repeat count (4*1) among the values USG-T reads are rejected, although
    USG-T reads them.

    The word form has one NPTIMES and one NPSTPS for all periods. NPSTPS
    may differ in steady-state records: every time step of a steady-state
    period is output (ATS1AD), so the words take the NPSTPS common to the
    transient records (with none, the common NPSTPS or else none). NPTIMES
    may be off in some records when the words, with NPTIMES on, act the same
    in those periods in any case (_check_nptimes_off): up to the last such
    period no time step of a period with NPTIMES on can reach two pending
    TIMOT (ITIMOT moves by one per time step), and the first TIMOT not
    reached for certain before a period with NPTIMES off (even if every
    transient period ended TMINAT before PERLEN) is beyond its end plus
    TMINAT and, in a transient period, minus TMINAT not before the end plus
    TMAXAT (no time step cut at it, ATS1AJ 6C). A TIMOT within rounding of
    these limits is rejected. This also rejects files where USG-T gives the
    same results: two TIMOT reached in one time step and the second output
    in the next one, two TIMOT in the first two time steps of a transient
    period, a TIMOT that is reached only if no transient period ends early
    (for example a TIMOT at the end of a transient period with NPTIMES on
    followed by one with NPTIMES off), and, without RTS, ETS, FHB and QRT
    time series, the TMAXAT limit.

    Rejected because the word form cannot represent what USG-T reads: a
    DELTAT capped by TIMOT to a value that is not a REAL, a fixed-format
    value that is not a REAL, ICBCFL other than 0 before the first
    ICBCFL = 2, NPSTPS that changes between transient records, and NPTIMES
    on and off in records other than as above. Rejected as limits of FloPy
    (USG-T reads the file): with FASTFORWARD(C) or ITRNSP 2, a record
    NPTIMES > 0 other than the one of the first line; FASTFORWARD(C) with
    NPTIMES on and off (the TIMOT checks assume a run from time 0); ITRNSP 2
    or 4 without SAVE HEAD in any period (USG-T reads the heads from the
    head unit of the first line, and the words write HEAD SAVE UNIT only
    with SAVE HEAD); and, in MfUsgOc.load, BOOTSTRAPPING with DPF or DPT.
    Rejected because USG-T crashes:
    NPTIMES > 0 in a record without TIMOT (not allocated). Rejected because
    USG-T ends normally with wrong results: a first transient time step
    beyond NPTIMES+1 (TIMOT read out of bounds; the period is not
    simulated) and INCODE < 0 in stress period 1 (IOFLG not set; undefined
    output, no heads written). FASTFORWARD(C) without NPTIMES is loaded:
    USG-T reads one record per stress period, also in the periods it skips
    (mfusg.f 158-159).
    """

    def __init__(self, model, kwargs, words):
        self.fixed = not model.free_format_input
        self.itrnsp = model.itrnsp
        # FASTFORWARD(C) with NPTIMES: USG-T reads TIMOT up to the record
        # NPTIMES while it fast-forwards
        self.ff = ""
        if kwargs["nptimes"] > 0:
            self.ff = " and ".join(
                n for n in ("FASTFORWARD", "FASTFORWARDC") if n in words
            )
        dis = model.get_package("DIS")
        if dis is None:
            dis = model.get_package("DISU")
        self.perlen = dis.perlen.array
        self.steady = dis.steady.array
        self.nptimes = kwargs["nptimes"]
        # TIMOT(1..NPTIMES+1) as ATS1RP reads it
        self.timot = [None] + list(kwargs["timot"] or []) + [_TIMOT_END]
        self.npstps = set()
        self.timot_on = []
        # per stress period: steady-state, NPTIMES on, |NPSTPS| and the REAL
        # DELTAT (after the TIMOT cap), TMINAT, TMAXAT and TADJAT of ATS1RP
        self.periods = []
        self.iboot = 0
        self.ibootscale = 0
        self.head = None  # head, drawdown and concentration words of IOFLG
        self.compact = False
        self.cbc_before = 0  # first ICBCFL other than 0 before an ICBCFL = 2

    def record(self, line, kper):
        """Word actions for the ATS record of stress period kper."""
        kp = kper + 1
        if self.fixed:
            # (5F10.3,4I10) read from the line (ATS1RP): DOUBLE values
            line = line.rstrip("\r\n")
            values = [
                _fixed_real(line[10 * i : 10 * i + 10], name)
                for i, name in enumerate(_ATS_WORDS)
            ]
            nptk, npsk, iboot, ibootscale = [
                _fixed_int(line[50 + 10 * i : 60 + 10 * i], name)
                for i, name in enumerate(("NPTIMES", "NPSTPS", "IBOOT", "IBOOTSCALE"))
            ]
        else:
            # upper case like the word form loaded from a file
            words = [w.upper() for w in re.split(r"[\s,]+", line.strip()) if w]
            if len(words) < 5:
                raise ValueError(
                    f"MfUsgOc: ATS record of stress period {kp} must give "
                    "DELTAT TMINAT TMAXAT TADJAT TCUTAT"
                )
            nptk, npsk, iboot, ibootscale = [
                int(w) for w in (words[5:9] + ["0"] * 4)[:4]
            ]
            values = words[:5]
        on = nptk > 0
        if on and self.nptimes <= 0:
            raise NotImplementedError(
                f"MfUsgOc: ATS record of stress period {kp} has NPTIMES {nptk} "
                "but the first line gives no NPTIMES and TIMOT: USG-T reads "
                "TIMOT, which it did not allocate (it crashes)"
            )
        if on and nptk != self.nptimes:
            if self.ff:
                raise NotImplementedError(
                    f"MfUsgOc: ATS record of stress period {kp} with {self.ff}: "
                    f"USG-T reads TIMOT up to the record NPTIMES ({nptk}) while it "
                    "fast-forwards; a record NPTIMES other than the one of the "
                    f"first line ({self.nptimes}) is not supported (a FloPy "
                    "limit; USG-T reads the file)"
                )
            if self.itrnsp == 2:
                raise NotImplementedError(
                    f"MfUsgOc: ATS record of stress period {kp} with ITRNSP 2: "
                    f"USG-T reads TIMOT up to the record NPTIMES ({nptk}) when it "
                    "reads the heads; a record NPTIMES other than the one of the "
                    f"first line ({self.nptimes}) is not supported (a FloPy "
                    "limit; USG-T reads the file)"
                )
        self.timot_on.append(on)
        self.npstps.add(abs(npsk))
        text = {}
        for name, value in zip(_ATS_WORDS, values):
            limit, default = _ATS_LIMITS[name]
            if not self.fixed:
                text[name] = default if _ats_real(value, name) < limit else value
            elif value < limit:
                text[name] = default
            elif float(np.float32(value)) != value:
                raise NotImplementedError(
                    f"MfUsgOc: ATS record of stress period {kp} in fixed format: "
                    f"{name} {value!r} is not a REAL value; USG-T reads it in "
                    "DOUBLE, but the word form gives REAL values"
                )
            else:
                text[name] = _stofrac_word(value).upper()
        if self.steady[kper]:
            # DELTAT = PERLEN; a value at or above PERLEN is cut to PERLEN
            up = np.nextafter(np.float32(self.perlen[kper]), np.float32(np.inf))
            text["DELTAT"] = _stofrac_word(up).upper()
        elif on:
            if kp > self.nptimes + 1:
                raise NotImplementedError(
                    f"MfUsgOc: ATS record of stress period {kp}: USG-T reads "
                    "TIMOT beyond NPTIMES+1 for its first time step"
                )
            cap = self.timot[1] if kp == 1 else self.timot[kp] - self.timot[kp - 1]
            if _ats_real(text["DELTAT"], "DELTAT") > cap:
                if float(np.float32(cap)) != cap:
                    raise NotImplementedError(
                        f"MfUsgOc: ATS record of stress period {kp}: USG-T "
                        f"caps DELTAT by TIMOT to {cap!r}, which is not a REAL "
                        "value; USG-T reads it, but the word form cannot "
                        "represent it"
                    )
                text["DELTAT"] = _stofrac_word(np.float32(cap)).upper()
        real = [
            float(np.float32(_ats_real(text[name], name))) for name in _ATS_WORDS[:4]
        ]
        self.periods.append((bool(self.steady[kper]), on, abs(npsk), *real))
        actions = [f"{name} {text[name]}" for name in _ATS_WORDS]
        boot, scale = int(iboot == 1), int(ibootscale != 0)
        if boot != self.iboot:
            actions.append("BOOTSTRAP" if boot else "NOBOOTSTRAP")
            self.iboot = boot
        if scale != self.ibootscale:
            actions.append("BOOTSTRAPSCALE" if scale else "NOBOOTSTRAPSCALE")
            self.ibootscale = scale
        return actions

    def flags(self, kper, incode, icbcfl):
        """Check the flags of stress period kper before they are used."""
        msg = f"MfUsgOc: numeric OC with ATS records, stress period {kper + 1}: "
        if incode < 0 and self.head is None:
            raise NotImplementedError(
                msg + "INCODE < 0 reuses IOFLG, which USG-T has not set before "
                "(undefined output)"
            )
        if icbcfl == 2:
            if self.cbc_before:
                raise NotImplementedError(
                    msg + f"ICBCFL = 2 after ICBCFL = {self.cbc_before} in an "
                    "earlier period: USG-T writes the earlier budget "
                    "non-compact and the later ones compact; it reads this, "
                    "but the word form cannot represent it"
                )
            self.compact = True
        elif icbcfl != 0 and not self.compact and not self.cbc_before:
            self.cbc_before = icbcfl

    def flag_values(self, f):
        """INCODE, IHDDFL, IBUDFL, ICBCFL (and ISPCFL with transport) of a
        fixed-format file ((4I10) or (5I10))."""
        n = 5 if self.itrnsp else 4
        return _fixed_ints(f, n, n, "INCODE IHDDFL IBUDFL ICBCFL")

    def values(self, line, n, name, kper):
        """The n values of a free-format flag or IOFLG line with transport:
        its leading integers, separated by blanks or by a comma as USG-T
        reads them (list-directed READ). A line that gives fewer than n is
        rejected."""
        words = re.split(r"\s*,\s*|\s+", line.strip())
        ints = []
        for word in words:
            if re.fullmatch(r"[+-]?\d+", word) is None:
                break
            ints.append(word)
        if len(ints) >= n:
            return ints[:n]
        rest = words[len(ints) :]
        msg = (
            f"MfUsgOc: numeric OC with ATS records and transport, stress "
            f"period {kper + 1}: the {name} line gives {len(ints)} of the {n} "
            "integer values USG-T reads"
        )
        if rest in ([], [""]):
            msg += "; USG-T goes on reading on the next line"
        elif rest[0]:
            msg += f", then {rest[0]!r}, which FloPy does not read as a value"
        else:
            msg += ", then an empty value, which FloPy does not read"
        raise NotImplementedError(msg + " (not supported by FloPy)")

    def ioflg(self, f, incode, kper):
        """IOFLG values of one layer: 4, or 6 with transport. In fixed format
        (4I10) or (6I10) with INCODE = 0 and (5I10) with INCODE > 0, so with
        transport the sixth value is on the next line."""
        n = 6 if self.itrnsp else 4
        if self.fixed:
            return _fixed_ints(f, n, n if incode == 0 else 5, "IOFLG")
        if self.itrnsp:
            return self.values(f.readline(), n, "IOFLG", kper)
        # USG-T reads n values (the rest is skipped by the list-directed READ)
        return f.readline().strip().split()[:n]

    def actions(self, ihddfl, ispcfl, ioflg=None):
        """Head, drawdown and concentration actions of IOFLG (the new one,
        or the last one when ioflg is None) that IHDDFL and, with transport,
        ISPCFL let USG-T write."""
        if ioflg is not None:
            self.head = ioflg
        return [
            a
            for a in self.head
            if ((self.itrnsp and ispcfl) if "CONC" in a.upper() else ihddfl)
        ]

    def finish(self, kwargs):
        """Set NPTIMES, TIMOT and NPSTPS once all ATS records are read."""
        on = self.timot_on
        if any(on) and not all(on):
            if self.ff:
                # the TIMOT checks assume a run from time 0
                raise NotImplementedError(
                    f"MfUsgOc: numeric OC with ATS records and {self.ff}: "
                    "NPTIMES > 0 in some records and NPTIMES <= 0 in others is "
                    "not supported"
                )
            self._check_nptimes_off()
        # the NPSTPS of a steady-state record does not act (ATS1AD outputs
        # every time step of a steady-state period)
        transient = {p[2] for p in self.periods if not p[0]}
        if len(transient) > 1:
            raise NotImplementedError(
                f"MfUsgOc: ATS records with different NPSTPS {sorted(transient)} "
                "in transient stress periods: USG-T reads them, but the word "
                "form has one NPSTPS for all periods"
            )
        if transient:
            kwargs["npsteps"] = transient.pop()
        else:
            kwargs["npsteps"] = self.npstps.pop() if len(self.npstps) == 1 else 0
        if on and not any(on) and kwargs["nptimes"] > 0:
            # TIMOT is read and checked (PTIMES1RP) but not used
            for a, b in pairwise(kwargs["timot"]):
                if not b - a > _TIMOT_GAP:
                    raise ValueError(
                        f"MfUsgOc: TIMOT values {a!r} and {b!r} are not "
                        "increasing by more than TMINAT=1.0E-10 (USG-T stops)"
                    )
            kwargs["nptimes"] = 0
            kwargs["timot"] = None

    def _check_nptimes_off(self):
        """Raise unless the word form, with NPTIMES > 0 in all periods, acts
        as the records with NPTIMES <= 0 in some periods. Times are sums of
        the REAL PERLEN in DOUBLE, as TOTIM; every doubt is rejected.

        glo2basu1.f: ATS1AD (3270-3275) outputs at most one TIMOT per time
        step, with the TMINAT of the period. ATS1AJ caps the time step at
        the pending TIMOT from the third step (6C, 3426-3430; called with
        the KSTP of the step just converged, mfusg.f 692); the RTS, ETS,
        FHB and QRT series (6D-6G, 3432-3465) and the period end (8, 3473)
        each make a step longer by less than TMINAT. A transient period
        can end less than its TMINAT before PERLEN (ATS1AJ 7, 3468, after a
        short first step or a step cut by ATS1CT 3507-3510).

        Up to the last period with NPTIMES off, a period with NPTIMES on
        must not be able to reach two pending TIMOT in one time step: two
        in its single steady-state step or its first two transient steps,
        or two less than 6 TMINAT apart. A TIMOT counts as output only
        when it is reached even if every transient period ended TMINAT
        early. In a period with NPTIMES off, the first TIMOT not counted
        so must be beyond the period end plus TMINAT and, in a transient
        period, minus TMINAT not before the end plus TMAXAT (6C). This
        rejects files where USG-T gives the same results (a TIMOT left
        pending and output in a later step of the period, a TIMOT at the
        end of a transient period with NPTIMES on followed by one with
        NPTIMES off, and without time series the TMAXAT limit).

        A steady-state period is taken as a single time step. Read from
        the source, not measured: with a BCT file in the name file a
        steady-state period can take more time steps (glo2basu1.f
        1158-1164); if its step does not converge and is cut, the cap at
        a pending TIMOT (6C) could act in the next one, and the TMAXAT
        limit is not asked for in steady-state periods."""
        timot = self.timot[1:]  # TIMOT(1..NPTIMES+1)
        last = max(k for k, p in enumerate(self.periods) if not p[1])
        done = 0  # TIMOT(1..done) output before the period in any case
        maybe = 0  # TIMOT(1..maybe) can have been output before the period
        start = 0.0  # end of the previous period (no drift)
        drift = 0.0  # time the transient periods can end before PERLEN
        for kper in range(last + 1):
            steady, on, _, deltat, tminat, tmaxat, tadjat = self.periods[kper]
            kp = kper + 1
            perlen = float(np.float32(self.perlen[kper]))
            end = start + perlen
            if not steady:
                drift += tminat
            eps = 1.0e-9 * max(1.0, end)
            msg = (
                "MfUsgOc: ATS records with NPTIMES > 0 in some stress periods "
                f"and NPTIMES <= 0 in stress period {last + 1}: "
            )
            tail = (
                "; USG-T reads them, but the word form has one NPTIMES for all periods"
            )
            pending = timot[done:]
            if on:
                if steady:
                    reach = end
                else:
                    first = min(deltat, perlen)
                    second = min(tmaxat, first * tadjat)
                    reach = min(end, start + first + second + 5.0 * tminat)
                if sum(t - tminat <= reach + eps for t in pending) > 1:
                    raise NotImplementedError(
                        msg + f"the first time steps of stress period {kp} can "
                        "reach two TIMOT, and USG-T outputs one per time step "
                        "(ATS1AD), so one can be pending in a later period" + tail
                    )
                if not steady:
                    for a, b in pairwise(pending):
                        if b - tminat > end + eps:
                            break
                        if b - a < 6.0 * tminat + eps:
                            raise NotImplementedError(
                                msg + f"TIMOT {a!r} and {b!r} are less than 6 "
                                f"TMINAT apart in stress period {kp}: one time "
                                "step can reach both, and USG-T outputs one per "
                                "time step (ATS1AD), so one can be pending in a "
                                "later period" + tail
                            )
                reached = sum(t - tminat <= end + eps for t in pending)
                maybe = max(maybe, done + reached)
                done += sum(t - tminat <= end - drift - eps for t in pending)
                start = end
                continue
            t = pending[0]
            limits = [("TMINAT", t - (end + tminat))]
            if not steady:
                limits.append(("TMAXAT", t - tminat - (end + tmaxat)))
            why = (
                f"TIMOT {t!r} is pending in stress period {kp} (NPTIMES off) "
                f"and within rounding ({eps!r}) of the end of the period "
                f"{end!r} plus TMINAT or TMAXAT, where the sums of the time "
                "steps decide"
            )
            if done < maybe:
                why = (
                    f"TIMOT {t!r} may be pending in stress period {kp} "
                    "(NPTIMES off): USG-T reaches it in an earlier period "
                    "only if that period does not end before PERLEN (rounding "
                    f"or a time step cut, up to {drift!r} in all)"
                )
            for _, d in limits:
                if abs(d) <= eps or (d < 0 and done < maybe):
                    raise NotImplementedError(msg + why + tail)
            if limits[0][1] < 0:
                raise NotImplementedError(
                    msg + f"TIMOT {t!r} is pending and not beyond the end of "
                    f"stress period {kp} {end!r} plus TMINAT {tminat!r}: with "
                    "NPTIMES > 0 USG-T outputs it in the period (ATS1AD), with "
                    "NPTIMES <= 0 it does not" + tail
                )
            if not steady and limits[1][1] < 0:
                raise NotImplementedError(
                    msg + f"TIMOT {t!r} minus TMINAT {tminat!r} is before the "
                    f"end of stress period {kp} {end!r} plus TMAXAT "
                    f"{tmaxat!r}: with NPTIMES > 0 USG-T can cut a time step at "
                    "it (ATS1AJ), and the RTS, ETS, FHB and QRT time series "
                    "then adjust a different step" + tail
                )
            start = end


class _NumericFlags:
    """Numeric output control without ATS written as words.

    USG-T reads one set of flags per simulated time step (GWF2BAS7OC,
    mfusg.f 503): 4 flags and 4 IOFLG values without transport, 5 flags
    (ISPCFL) and 6 IOFLG values with it (glo2basu1.f 3584-3598, 3617-3697).
    INCODE < 0 reuses IOFLG (3610-3614); IHDDFL = 0 writes no head or
    drawdown (4341) and ISPCFL = 0 no concentration (glo2btnu1.f 4406), so
    those actions are dropped (the order of the others is kept). ICBCFL = 2
    makes every later budget compact (IBDOPT = 2, 3606); numeric output
    control never saves auxiliary data (IAUXSV, 998 and 1460).

    With FASTFORWARD(C), USG-T reads no record up to the fast-forward time
    step (mfusg.f 279-290); the records go, in order, to the later steps.
    With FASTFORWARD and FASTFORWARDC to different time steps, the step of
    FASTFORWARDC decides (GWT2FASTFORWARD runs last and sets IFAST); the
    heads are still read up to the step of FASTFORWARD, which the word form
    keeps because both are written as read.

    Rejected: INCODE < 0 in the first record read with IHDDFL (or, with
    transport, ISPCFL) other than 0 (IOFLG has no value yet, glo2basu1.f
    976; undefined output; with both 0 no IOFLG value is used) and ICBCFL
    other than 0 before the first ICBCFL = 2 (the word form cannot
    represent it).
    """

    def __init__(self, model, kwargs):
        self.itrnsp = model.itrnsp
        self.ioflg = None  # actions of the last IOFLG read
        self.compact = False
        self.cbc_before = 0  # first ICBCFL other than 0 before an ICBCFL = 2
        ff = (kwargs["ispfast"], kwargs["itsfast"])
        ffc = (kwargs["ispfastc"], kwargs["itsfastc"])
        self.target = None  # (period, time step) of the fast-forward
        if kwargs.get("fastforwardc"):
            self.target = ffc
        elif kwargs.get("fastforward"):
            self.target = ff

    def skipped(self, kper, kstp):
        """True for a time step up to the fast-forward step (no record)."""
        return self.target is not None and (kper + 1, kstp + 1) <= self.target

    def flags(self, kper, kstp, incode, ihddfl, icbcfl, ispcfl):
        """Check the flags of a time step before they are used."""
        msg = (
            "MfUsgOc: numeric OC without ATS, stress period "
            f"{kper + 1} time step {kstp + 1}: "
        )
        uses_ioflg = ihddfl or (self.itrnsp and ispcfl)
        if incode < 0 and self.ioflg is None and uses_ioflg:
            raise NotImplementedError(
                msg + "INCODE < 0 in the first record read reuses IOFLG, "
                "which USG-T has not set before (undefined output)"
            )
        if icbcfl == 2:
            if self.cbc_before:
                raise NotImplementedError(
                    msg + f"ICBCFL = 2 after ICBCFL = {self.cbc_before} in an "
                    "earlier time step: USG-T writes the earlier budget "
                    "non-compact and the later ones compact; it reads this, "
                    "but the word form cannot represent it"
                )
            self.compact = True
        elif icbcfl != 0 and not self.compact and not self.cbc_before:
            self.cbc_before = icbcfl

    def actions(self, ihddfl, ispcfl, ioflg=None):
        """Head, drawdown and concentration actions of IOFLG (the new one,
        or the last one when ioflg is None) that IHDDFL and ISPCFL let
        USG-T write."""
        if ioflg is not None:
            self.ioflg = ioflg
        return [
            a
            for a in self.ioflg or []
            if ((self.itrnsp and ispcfl) if "CONC" in a.upper() else ihddfl)
        ]


class MfUsgOc(Package):
    """
    MODFLOW USG Transport Output Control (OC) Package Class.

    Parameters
    ----------
    model : model object
        The model object (of type :class:`flopy.mfusg.MfUsg`) to which
        this package will be added.
    ihedfm : int (default is 0)
        is a code for the format in which heads will be printed.
    iddnfm : int (default is 0)
        is a code for the format in which drawdown will be printed.
    chedfm : string (default is None)
        is a character value that specifies the format for saving heads.
    cddnfm : string (default is None)
        is a character value that specifies the format for saving drawdown.
    cboufm : string (default is None)
        is a character value that specifies the format for saving ibound.
    stress_period_data : dictionary of lists
        Dictionary key is a tuple with the zero-based period and step
        (IPEROC, ITSOC) for each print/save option list. If stress_period_data
        is None, then heads are saved for the last time step of each stress
        period. (default is None)

        The list can have any valid MFUSG OC print/save option:
            PRINT HEAD
            PRINT DRAWDOWN
            PRINT BUDGET
            SAVE HEAD
            SAVE DRAWDOWN
            SAVE BUDGET
            SAVE IBOUND

            The lists can also include (1) DDREFERENCE in the list to reset
            drawdown reference to the period and step and (2) a list of layers
            for PRINT HEAD, SAVE HEAD, PRINT DRAWDOWN, SAVE DRAWDOWN, and
            SAVE IBOUND.

        stress_period_data = {(0,1):['save head']}) would save the head for
        the second timestep in the first stress period.

    compact : boolean
        Save results in compact budget form. (default is True).
    extension : list of strings
        (default is ['oc', 'hds', 'ddn', 'cbc', 'ibo']).
    unitnumber : list of ints
        (default is [14, 51, 52, 53, 0]).
    filenames : str or list of str
    atsa : int, optional keyword (default is 0)
        1 turns on adaptive time stepping (ATSA). USG-T also turns it on when
        nptimes or npsteps is positive, and so does write_file.
    nptimes : int, optional keyword (default is 0)
        Number of output times (NPTIMES).
    npsteps : int, optional keyword (default is 0)
        Output every npsteps time steps (NPSTPS); 0 writes no NPSTPS.
    timot : sequence of float, optional keyword
        The nptimes output times (TIMOT), increasing by more than 1.0E-10.
        They are written once, after the first line, with their full double
        precision value.
    compact_aux : bool, optional keyword (default is True)
        COMPACT BUDGET is written with AUX (auxiliary data are saved in the
        budget files). False writes COMPACT BUDGET alone; load sets it from
        the file.

    Attributes
    ----------

    Methods
    -------

    See Also
    --------

    Notes
    -----
    The "words" method for specifying output control is the only option
    available.  Also, the "compact" budget should normally be used as it
    produces files that are typically much smaller.  The compact budget form is
    also a requirement for using the MODPATH particle tracking program.

    With ATS, USG-T reads output control once per stress period, so at most
    one non-empty stress_period_data entry per stress period is written, as
    ``PERIOD k [DDREFERENCE]``. DELTAT, TMINAT, TMAXAT, TADJAT and TCUTAT
    actions keep their REAL text. Numeric output control with ATS records is
    loaded as words for flow models in free format (one ATS record and one
    set of flags per stress period). The record NPTIMES switches TIMOT on
    (> 0) or off (<= 0): all off loads without NPTIMES and TIMOT, and a DELTAT
    that TIMOT caps is written as the cap when the cap is a REAL value.
    Records with NPTIMES off in some periods load with the NPTIMES and TIMOT
    of the first line when USG-T would act the same with NPTIMES on in those
    periods in any case (no time step can reach two pending TIMOT before
    them; the first TIMOT not reached for certain is beyond their end plus
    TMINAT and, in a transient period, beyond the end plus TMAXAT plus
    TMINAT). A negative NPSTPS is
    loaded as its absolute value; the NPSTPS of steady-state records does
    not change the output, as USG-T outputs every steady-state time step
    (it still evaluates MOD(KSTP,NPSTPS) there, see NPSTPS 0 below). IBOOT
    and IBOOTSCALE
    become BOOTSTRAP/NOBOOTSTRAP and BOOTSTRAPSCALE/NOBOOTSTRAPSCALE where they
    change; BOOTSTRAPPING is kept, and FloPy neither writes nor checks the
    head file it reads. INCODE < 0 reuses the head, drawdown and
    concentration flags of the previous period, IHDDFL = 0 writes no head
    or drawdown action, ICBCFL = 2 loads as COMPACT BUDGET without AUX, and
    with transport ISPCFL and the concentration columns of IOFLG give the
    concentration actions (ISPCFL = 0 writes none). Fixed format is read
    as USG-T reads it (DOUBLE values of the ATS record), but loads only
    with ATS values that are exact in single precision (0.1 and 1.0E-5 are
    rejected). Known limit: when
    the run stops in a period with IHDDFL = 0
    (a steady-state period that does not converge, or a time step
    cut below TMINAT), USG-T sets IHDDFL = 1 (ATS1CT) and prints and saves
    as IOFLG asks the heads and drawdowns from before the failed step
    (ATS1CT restores HOLD), labeled with that step and the time at its
    start, also when INCODE < 0 reuses IOFLG; the word form writes none of
    them. A transient time step that fails and is retried writes nothing.
    NotImplementedError is raised where the word form cannot represent what
    USG-T reads (a TIMOT cap or a fixed-format value that is not a REAL
    value, ICBCFL other than 0
    before the first ICBCFL = 2, NPSTPS that changes between transient
    records, NPTIMES off where a TIMOT can be pending or act, or within
    rounding of these limits; this check is wider than needed, see
    _check_nptimes_off), where
    USG-T crashes (NPTIMES in a record without TIMOT), where USG-T ends
    normally with wrong results (a first time step beyond NPTIMES+1, which
    is not simulated; INCODE < 0 in stress period 1, undefined output with
    no heads written), and as limits of FloPy where USG-T reads the file:
    with FASTFORWARD(C) or ITRNSP 2 a record NPTIMES > 0 other than the one
    of the first line, FASTFORWARD(C) with NPTIMES on and off, ITRNSP 2 or 4
    without SAVE HEAD in any period (the words would lose the head unit
    USG-T reads the heads from), BOOTSTRAPPING with DPF or DPT, and, in
    free format with transport, a flag or IOFLG line with fewer leading
    integers than USG-T reads (USG-T goes on reading on the next line; a
    comment, '/' or an empty value after them is not read by FloPy; a full
    line followed by a comment is loaded), and an empty value between commas
    or a repeat count (4*1) among the values USG-T reads. A common
    NPSTPS of 0 is loaded as no output cadence; in the
    numeric file USG-T then evaluates MOD(KSTP,0) at every step, also for
    a 0 in a steady-state record. The engine tests of such files pass
    with local macOS arm64 builds and did not end normally on Linux
    x86-64; the words FloPy writes have no NPSTPS 0 and are compared
    with a word control on every platform. Not checked with the official
    binary.

    Numeric output control without ATS is loaded as USG-T reads it: one
    record per time step, INCODE < 0 reuses the head, drawdown and
    concentration flags of the last record that gave them, IHDDFL = 0 writes
    no head or drawdown action, ISPCFL = 0 (with transport) no concentration
    action, ICBCFL = 2 loads as COMPACT BUDGET without AUX, and without
    transport the fifth and later columns are not read. NotImplementedError
    is raised for INCODE < 0 in the first record read (undefined output in
    USG-T) and for ICBCFL other than 0 before the first ICBCFL = 2 (the word
    form cannot represent it). With a BCT file in the name file the first
    numeric line has ISPCFM and ISPCUN (a word in their place raises
    ValueError, as USG-T stops); without it they are not read. Fixed format
    and IXSEC are read as before (not checked).

    FASTFORWARD and FASTFORWARDC are read on the first record only, with the
    fields USG-T reads: ISPFAST ITSFAST IUGFAST and IUCFAST with CLN;
    ISPFASTC ITSFASTC IUGFASTC, IUCFASTC with CLN and IUDFASTC with DPT. A
    missing field is 0 and one that is not an integer raises ValueError.
    write_file writes them on the first record (on the ATSA line, or as its
    first words), FASTFORWARD before FASTFORWARDC and before BOOTSTRAPPING.
    IUDFAST and IUMFASTC are not read by USG-T: write_file warns
    (UserWarning) and does not write them. FASTFORWARDC with DPT on a
    structured grid and IUDFASTC > 0 raises NotImplementedError on write
    (USG-T reads into an array it does not allocate; USG-T 2.8.1 and 2.7.0
    end with a segmentation fault).
    Without ATS, USG-T reads no numeric record up to the fast-forward time
    step: the records go, in order, to the later time steps and the ones
    left over are not read. With FASTFORWARD and FASTFORWARDC to different
    time steps, the step of FASTFORWARDC decides which records are not read.
    A repeated FASTFORWARD(C) keeps the last one, as USG-T. A time step that
    is not one of the model's (period or step below 1, period above NPER,
    or, without ATS, step above NSTP) gives a UserWarning on load and on
    write: USG-T does not reach it.
    FloPy neither writes nor checks the files FASTFORWARD(C) read.

    HCLOSE, BTOL, THETA, AKAPPA, GAMMA, AMOMENTUM, NUMTRACK, BREDUC, RESLIM and
    TRUNCATEDNEWTONCUTOFF actions keep their value as written. FloPy requires
    an explicit finite REAL value for them (an INTEGER for NUMTRACK): another
    value, or none, raises ValueError on load and on write. This is a guard
    of FloPy; USG-T reads some of those records (a missing value as zero).
    USG-T 2.7 reads HCLOSE, BTOL and MXITER only and stops at the other
    solver words.

    Loading output control by words raises ValueError, instead of dropping
    the record, for a solver word before the first PERIOD record and for a
    record that none of the words FloPy looks for matches (USG-T stops at
    both). The lines USG-T skips before the first PERIOD (ATSA, FASTFORWARD,
    FASTFORWARDC) are skipped. This does not check the whole file like USG-T
    does: the other records are matched by substring, so a first word that
    contains HEAD, DRAWDOWN, IBOUND, CONC, COMPACT, PERIOD, PRINT, SAVE,
    MXITER or BOOTSTRAP (PRINTX, MXITERS) is taken as that word although
    USG-T stops at it.

    Examples
    --------

    >>> import flopy
    >>> m = flopy.mfusg.MfUsg()
    >>> spd = {(0, 0): ['print head'],
    ...   (0, 1): [],
    ...   (0, 249): ['print head'],
    ...   (0, 250): [],
    ...   (0, 499): ['print head', 'save ibound'],
    ...   (0, 500): [],
    ...   (0, 749): ['print head', 'ddreference'],
    ...   (0, 750): [],
    ...   (0, 999): ['print head']}
    >>> oc = flopy.mfusg.MfusgOc(m, stress_period_data=spd, cboufm='(20i5)')

    """

    def __init__(
        self,
        model,
        ihedfm=0,
        iddnfm=0,
        ispcfm=0,
        chedfm=None,
        cddnfm=None,
        cspcfm=None,
        cboufm=None,
        compact=True,
        stress_period_data={(0, 0): ["save head"]},
        extension=["oc", "hds", "ddn", "cbc", "ibo", "con"],
        unitnumber=None,
        filenames=None,
        label="LABEL",
        **kwargs,
    ):
        """Constructs the MfusgOc object."""
        msg = (
            "Model object must be of type flopy.mfusg.MfUsg\n"
            f"but received type: {type(model)}."
        )
        assert isinstance(model, MfUsg), msg

        if unitnumber is None:
            unitnumber = MfUsgOc._defaultunit()
        elif isinstance(unitnumber, list):
            if len(unitnumber) < 6:
                for idx in range(len(unitnumber), 6):
                    unitnumber.append(0)
        self.label = label

        # set filenames
        filenames = self._prepare_filenames(filenames, 6)

        # support structured and unstructured dis
        dis = model.get_package("DIS")
        if dis is None:
            dis = model.get_package("DISU")

        if stress_period_data is None:
            stress_period_data = {
                (kper, dis.nstp.array[kper] - 1): ["save head"]
                for kper in range(dis.nper)
            }

        # process kwargs
        if "save_every" in kwargs:
            save_every = int(kwargs.pop("save_every"))
        else:
            save_every = None
        if save_every is not None:
            if "save_types" in kwargs:
                save_types = kwargs.pop("save_types")
                if isinstance(save_types, str):
                    save_types = [save_types]
            else:
                save_types = ["save head", "save budget"]
            if "save_conc" in kwargs:
                save_types.append("save conc")
            if "save_start" in kwargs:
                save_start = int(kwargs.pop("save_start"))
            else:
                save_start = 1
            stress_period_data = {}
            for kper in range(dis.nper):
                icnt = save_start
                for kstp in range(dis.nstp[kper]):
                    if icnt == save_every:
                        stress_period_data[kper, kstp] = save_types
                        icnt = 0
                    else:
                        stress_period_data[kper, kstp] = []
                    icnt += 1

        # adaptive time stepping
        self.atsa = 0
        self.nptimes = 0
        self.npsteps = 0
        self.timot = None

        # FASTFORWARD initial conditions of heads
        self.fastforward = False
        self.ispfast = 0
        self.itsfast = 0
        self.iugfast = 0
        self.iucfast = 0
        self.iudfast = 0

        # FASTFORWARDC initial conditions of concentration
        self.fastforwardc = False
        self.ispfastc = 0
        self.itsfastc = 0
        self.iugfastc = 0
        self.iucfastc = 0
        self.iudfastc = 0
        self.iumfastc = 0

        if "atsa" in kwargs:
            self.atsa = int(kwargs.pop("atsa"))
        if "nptimes" in kwargs:
            self.nptimes = int(kwargs.pop("nptimes"))
        if "npsteps" in kwargs:
            self.npsteps = int(kwargs.pop("npsteps"))
        if "timot" in kwargs:
            self.timot = kwargs.pop("timot")

        # COMPACT BUDGET AUX (auxiliary data saved in the budget files)
        self.compact_aux = bool(kwargs.pop("compact_aux", True))

        if "fastforward" in kwargs:
            self.fastforward = int(kwargs.pop("fastforward"))

        if self.fastforward:
            if "ispfast" in kwargs:
                self.ispfast = int(kwargs.pop("ispfast"))
            if "itsfast" in kwargs:
                self.itsfast = int(kwargs.pop("itsfast"))
            if "iugfast" in kwargs:
                self.iugfast = int(kwargs.pop("iugfast"))
            if "iucfast" in kwargs:
                self.iucfast = int(kwargs.pop("iucfast"))
            if "iudfast" in kwargs:
                self.iudfast = int(kwargs.pop("iudfast"))

        if "fastforwardc" in kwargs:
            self.fastforwardc = int(kwargs.pop("fastforwardc"))

        if self.fastforwardc:
            if "ispfastc" in kwargs:
                self.ispfastc = int(kwargs.pop("ispfastc"))
            if "itsfastc" in kwargs:
                self.itsfastc = int(kwargs.pop("itsfastc"))
            if "iugfastc" in kwargs:
                self.iugfastc = int(kwargs.pop("iugfastc"))
            if "iucfastc" in kwargs:
                self.iucfastc = int(kwargs.pop("iucfastc"))
            if "iudfastc" in kwargs:
                self.iudfastc = int(kwargs.pop("iudfastc"))
            if "iumfastc" in kwargs:
                self.iumfastc = int(kwargs.pop("iumfastc"))

        # BOOTSTRAPPING: read the first-iteration head estimate of a transient
        # run from a separate file (USG-T). Per glo2basu1.f the option lives on
        # the FIRST OC line (SGWF2BAS7I); the per-record reader SGWF2BAS7J does
        # not accept it as a standalone line. ``bootstrapping`` may be passed
        # explicitly when authoring, or is inferred when a head unit (iugboot)
        # is supplied (e.g. on load).
        self.iugboot = int(kwargs.pop("iugboot", 0))
        self.iucboot = int(kwargs.pop("iucboot", 0))
        self.iudboot = int(kwargs.pop("iudboot", 0))
        self.bootstrapping = (
            bool(int(kwargs.pop("bootstrapping", 0))) or self.iugboot != 0
        )

        # set output unit numbers based on oc settings
        self.savehead = False
        self.saveddn = False
        self.savebud = False
        self.saveibnd = False
        self.savespc = False
        for key, value in stress_period_data.items():
            for t in list(value):
                tlwr = t.lower()
                if "save head" in tlwr:
                    self.savehead = True
                    if unitnumber[1] == 0:
                        unitnumber[1] = 51
                if "save drawdown" in tlwr:
                    self.saveddn = True
                    if unitnumber[2] == 0:
                        unitnumber[2] = 52
                if "save budget" in tlwr:
                    self.savebud = True
                    if unitnumber[3] == 0 and filenames is None:
                        unitnumber[3] = 53
                if "save ibound" in tlwr:
                    self.saveibnd = True
                    if unitnumber[4] == 0:
                        unitnumber[4] = 54
                if "save conc" in tlwr:
                    self.savespc = True
                    if unitnumber[5] == 0:
                        unitnumber[5] = 55

        # do not create head, ddn, or cbc output files if output is not
        # specified in the oc stress_period_data
        if not self.savehead:
            unitnumber[1] = 0
        if not self.saveddn:
            unitnumber[2] = 0
        if not self.savebud:
            unitnumber[3] = 0
        if not self.saveibnd:
            unitnumber[4] = 0
        if not self.savespc:
            unitnumber[5] = 0

        self.iuhead = unitnumber[1]
        self.iuddn = unitnumber[2]
        self.iubud = unitnumber[3]
        self.iuibnd = unitnumber[4]
        self.iuspc = unitnumber[5]

        # add output files
        # head file
        if self.savehead:
            model.add_output_file(
                unitnumber[1],
                fname=filenames[1],
                extension=extension[1],
                binflag=chedfm is None,
            )
        # drawdown file
        if self.saveddn:
            model.add_output_file(
                unitnumber[2],
                fname=filenames[2],
                extension=extension[2],
                binflag=cddnfm is None,
            )
        # budget file
        # Nothing is needed for the budget file

        # ibound file
        if self.saveibnd:
            model.add_output_file(
                unitnumber[4],
                fname=filenames[4],
                extension=extension[4],
                binflag=cboufm is None,
            )

        # concentration file
        if self.savespc:
            model.add_output_file(
                unitnumber[5],
                fname=filenames[5],
                extension=extension[5],
                binflag=cspcfm is None,
            )

        # call base package constructor
        super().__init__(
            model,
            extension=extension[0],
            name=self._ftype(),
            unit_number=unitnumber[0],
            filenames=filenames[0],
        )

        self._generate_heading()

        self.url = "oc.html"
        self.ihedfm = ihedfm
        self.iddnfm = iddnfm
        self.chedfm = chedfm
        self.cddnfm = cddnfm

        self.cboufm = cboufm

        self.ispcfm = ispcfm
        self.cspcfm = cspcfm

        self.compact = compact

        self.stress_period_data = stress_period_data

        self.parent.add_package(self)

    def check(self, f=None, verbose=True, level=1, checktype=None):
        """
        Check package data for common errors.

        Parameters
        ----------
        f : str or file handle
            String defining file name or file handle for summary file
            of check method output. If a string is passed a file handle
            is created. If f is None, check method does not write
            results to a summary file. (default is None)
        verbose : bool
            Boolean flag used to determine if check method results are
            written to the screen.
        level : int
            Check method analysis level. If level=0, summary checks are
            performed. If level=1, full checks are performed.

        Returns
        -------
        None

        Examples
        --------

        >>> import flopy
        >>> m = flopy.mfusg.MfUsg.load('model.nam')
        >>> m.oc.check()

        """
        chk = self._get_check(f, verbose, level, checktype)
        dis = self.parent.get_package("DIS")
        if dis is None:
            dis = self.parent.get_package("DISU")
        if dis is None:
            chk._add_to_summary("Error", package="OC", desc="DIS package not available")
        else:
            # generate possible actions expected
            expected_actions = []
            for first in ["PRINT", "SAVE"]:
                for second in ["HEAD", "DRAWDOWN", "BUDGET", "IBOUND", "CONC"]:
                    expected_actions.append([first, second])
            # remove exception
            del expected_actions[expected_actions.index(["PRINT", "IBOUND"])]
            # USG-T-specific OC actions (glo2basu1.f SGWF2BAS7N): single-word
            # toggles and keyword-value parameters that are valid per stress
            # period and must not be flagged as ignored.
            usgt_single = {
                "BOOTSTRAP",
                "NOBOOTSTRAP",
                "BOOTSTRAPSCALE",
                "NOBOOTSTRAPSCALE",
                "DDREFERENCE",
            }
            usgt_param = {
                "DELTAT",
                "TMINAT",
                "TMAXAT",
                "TADJAT",
                "TCUTAT",
                "HCLOSE",
                "BTOL",
                "MXITER",
                "THETA",
                "AKAPPA",
                "GAMMA",
                "AMOMENTUM",
                "NUMTRACK",
                "BREDUC",
                "RESLIM",
                "TRUNCATEDNEWTONCUTOFF",
            }
            keys = list(self.stress_period_data.keys())
            for kper in range(dis.nper):
                for kstp in range(dis.nstp[kper]):
                    kperkstp = (kper, kstp)
                    if kperkstp in keys:
                        del keys[keys.index(kperkstp)]
                        data = self.stress_period_data[kperkstp]
                        if not isinstance(data, list):
                            data = [data]
                        for action in data:
                            words = action.upper().split()
                            if not words:
                                continue
                            # SAVE IBOUND: FloPy preserves it, but USG-T 2.7's OC
                            # reader has it commented out (glo2basu1.f).
                            if words[0:2] == ["SAVE", "IBOUND"]:
                                chk._add_to_summary(
                                    "Warning",
                                    package="OC",
                                    desc="SAVE IBOUND is preserved by FloPy but "
                                    "rejected by USG-T 2.7",
                                )
                            elif words[0] in usgt_single:
                                # valid single-word USG-T action
                                continue
                            elif words[0] in usgt_param:
                                # USG-T keyword that requires a value
                                # (glo2basu1.f SGWF2BAS7N reads one after it)
                                if len(words) < 2:
                                    chk._add_to_summary(
                                        "Warning",
                                        package="OC",
                                        desc=f"action {action!r} ignored; "
                                        f"{words[0]} requires a value",
                                    )
                            elif len(words) < 2:
                                chk._add_to_summary(
                                    "Warning",
                                    package="OC",
                                    desc=f"action {action!r} ignored; too few words",
                                )
                            elif words[0:2] not in expected_actions:
                                chk._add_to_summary(
                                    "Warning",
                                    package="OC",
                                    desc=f"action {action!r} ignored",
                                )
                            # TODO: check data list of layers for some actions
            for kperkstp in keys:
                # repeat as many times as remaining keys not used
                chk._add_to_summary(
                    "Warning",
                    package="OC",
                    desc="action(s) defined in OC stress_period_data ignored "
                    "as they are not part the stress periods defined by DIS",
                )
        chk.summarize()
        return chk

    def _check_before_writing(self):
        """Check the ATS settings before the file is opened; return the ATS
        flag and the TIMOT values (USG-T turns ATS on with ATSA, NPTIMES or
        NPSTPS)."""
        if (
            self.fastforwardc
            and self.iudfastc > 0
            and _has_dpt(self.parent)
            and self.parent.get_package("DISU") is None
        ):
            raise NotImplementedError(
                "MfUsgOc: FASTFORWARDC with DPT on a structured grid (DIS) and "
                "IUDFASTC > 0 is not supported: USG-T reads the immobile "
                "domain concentrations into an array it allocates only for "
                "unstructured grids (glo2basu1.f 2380-2385, 2421)"
            )
        if self.fastforward and self.iudfast != 0:
            warnings.warn(
                f"MfUsgOc: IUDFAST {self.iudfast} is not written: USG-T does "
                "not read it (IDPF is 0 when the OC file is read)",
                UserWarning,
            )
        if self.fastforwardc and self.iumfastc != 0:
            warnings.warn(
                f"MfUsgOc: IUMFASTC {self.iumfastc} is not written: USG-T does "
                "not read it",
                UserWarning,
            )
        for name in ("atsa", "nptimes", "npsteps"):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError(
                    f"MfUsgOc: {name} must be a non-negative integer, got {value!r}"
                )
        ats = bool(self.atsa or self.nptimes > 0 or self.npsteps > 0)
        dis = self.parent.get_package("DIS") or self.parent.get_package("DISU")
        for option, isp, its in (
            ("FASTFORWARD", self.ispfast, self.itsfast),
            ("FASTFORWARDC", self.ispfastc, self.itsfastc),
        ):
            if getattr(self, option.lower()) and dis is not None:
                _warn_unreached(option, isp, its, dis.nper, dis.nstp.array, ats)
        timot = []
        if self.timot is not None:
            if np.ndim(self.timot) != 1:
                raise ValueError(
                    "MfUsgOc: timot must be a one-dimensional sequence, got "
                    f"shape {np.shape(self.timot)}"
                )
            for t in self.timot:
                if isinstance(t, (bool, np.bool_)) or not isinstance(t, Real):
                    raise ValueError(f"MfUsgOc: TIMOT value {t!r} is not a number")
                timot.append(float(t))
        if len(timot) != self.nptimes:
            raise ValueError(
                f"MfUsgOc: NPTIMES is {self.nptimes} but {len(timot)} TIMOT "
                "values are given"
            )
        if not all(math.isfinite(t) for t in timot):
            raise ValueError("MfUsgOc: TIMOT values must be finite")
        for a, b in pairwise(timot):
            if not b - a > _TIMOT_GAP:
                raise ValueError(
                    f"MfUsgOc: TIMOT values {a!r} and {b!r} are not increasing "
                    "by more than TMINAT=1.0E-10 (USG-T stops)"
                )
        kpers = []
        for (kper, kstp), data in self.stress_period_data.items():
            data = data if isinstance(data, list) else [data]
            if data:
                kpers.append(kper)
            for item in data:
                _ats_action(item)
                _solver_action(item)
        dup = sorted({k + 1 for k in kpers if kpers.count(k) > 1})
        if ats and dup:
            raise ValueError(
                "MfUsgOc: with ATS, USG-T reads output control once per stress "
                f"period; several time steps are given for stress period(s) {dup}"
            )
        return ats, timot

    def write_file(self):
        """
        Write the package file.

        Returns
        -------
        None

        """
        ats, timot = self._check_before_writing()
        with open(self.fn_path, "w") as f_oc:
            self._write(f_oc, ats, timot)

    def _write(self, f_oc, ats, timot):
        f_oc.write(f"{self.heading}\n")

        # write options. BOOTSTRAPPING must sit on the first OC line (USG-T's
        # SGWF2BAS7I parses it there; SGWF2BAS7J rejects it as a standalone
        # record), so it is appended to the ATSA line or written as line 1.
        boot = ""
        if self.bootstrapping:
            boot = f" BOOTSTRAPPING {self.iugboot:.0f}"
            if getattr(self.parent, "icln", 0):
                boot += f" {self.iucboot:.0f}"
            if getattr(self.parent, "idpf", 0):
                boot += f" {self.iudboot:.0f}"
        # FASTFORWARD(C) is read on the first OC line only (SGWF2BAS7I),
        # with the fields USG-T reads there
        icln = _has_cln(self.parent)
        ff = []
        if self.fastforward:
            ff += ["FASTFORWARD", self.ispfast, self.itsfast, self.iugfast]
            ff += [self.iucfast] if icln else []
        if self.fastforwardc:
            ff += ["FASTFORWARDC", self.ispfastc, self.itsfastc, self.iugfastc]
            ff += [self.iucfastc] if icln else []
            ff += [self.iudfastc] if _has_dpt(self.parent) else []
        ff = " ".join(str(w) for w in ff)
        if ats:
            f_oc.write("ATSA ")
            if self.nptimes > 0:
                f_oc.write(f"NPTIMES {self.nptimes} ")
            if self.npsteps > 0:
                f_oc.write(f"NPSTPS {self.npsteps} ")
            f_oc.write(f"{ff}{boot}\n")
            # TIMOT follows the first record once (PTIMES1RP); repr keeps
            # the DOUBLE value
            for i in range(0, len(timot), 10):
                f_oc.write(" ".join(repr(t) for t in timot[i : i + 10]) + "\n")
        elif ff:
            # FASTFORWARD(C) as the first word: output control by words
            f_oc.write(f"{ff}{boot}\n")
        elif boot:
            f_oc.write(f"{boot.strip()}\n")

        line = f"HEAD PRINT FORMAT {self.ihedfm:3.0f}\n"
        f_oc.write(line)
        if self.chedfm is not None:
            line = f"HEAD SAVE FORMAT {self.chedfm:20s} {self.label}\n"
            f_oc.write(line)
        if self.savehead:
            line = f"HEAD SAVE UNIT {self.iuhead:5.0f}\n"
            f_oc.write(line)

        f_oc.write(f"DRAWDOWN PRINT FORMAT {self.iddnfm:3.0f}\n")
        if self.cddnfm is not None:
            line = f"DRAWDOWN SAVE FORMAT {self.cddnfm:20s} {self.label}\n"
            f_oc.write(line)
        if self.saveddn:
            line = f"DRAWDOWN SAVE UNIT {self.iuddn:5.0f}\n"
            f_oc.write(line)

        if self.saveibnd:
            if self.cboufm is not None:
                line = f"IBOUND SAVE FORMAT {self.cboufm:20s} {self.label}\n"
                f_oc.write(line)
            line = f"IBOUND SAVE UNIT {self.iuibnd:5.0f}\n"
            f_oc.write(line)

        if self.savespc:
            f_oc.write(f"CONC PRINT FORMAT {self.ispcfm:3.0f}\n")
            if self.cspcfm is not None:
                line = f"CONC SAVE FORMAT {self.cspcfm:20s} {self.label}\n"
                f_oc.write(line)
            line = f"CONC SAVE UNIT {self.iuspc:5.0f}\n"
            f_oc.write(line)

        if self.compact:
            aux = " AUX" if self.compact_aux else ""
            f_oc.write(f"COMPACT BUDGET{aux}\n")

        # add a line separator between header and stress
        #  period data
        #        f_oc.write("\n")

        # write the transient sequence described by the data dict
        nr, nc, nl, nper = self.parent.get_nrow_ncol_nlay_nper()
        dis = self.parent.get_package("DIS")
        if dis is None:
            dis = self.parent.get_package("DISU")
        nstp = dis.nstp

        keys = list(self.stress_period_data.keys())
        keys.sort()

        if ats:
            # USG-T reads ATS output control once per stress period and skips
            # the word after the period number only if it is not DDREFERENCE,
            # so STEP is not written
            for kperkstp in keys:
                data = self.stress_period_data[kperkstp]
                data = data if isinstance(data, list) else [data]
                if kperkstp[0] >= nper or not data:
                    continue
                ddnref = ""
                lines = ""
                for item in data:
                    if "DDREFERENCE" in item.upper():
                        ddnref = item.lower()
                    else:
                        lines += f"  {item}\n"
                f_oc.write(f"period {kperkstp[0] + 1} {ddnref}\n")
                f_oc.write(lines)
            return

        data = []
        ddnref = ""
        lines = ""
        for kper in range(nper):
            for kstp in range(nstp[kper]):
                kperkstp = (kper, kstp)
                if kperkstp in keys:
                    data = self.stress_period_data[kperkstp]
                    if not isinstance(data, list):
                        data = [data]
                    lines = ""
                    if len(data) > 0:
                        for item in data:
                            if "DDREFERENCE" in item.upper():
                                ddnref = item.lower()
                            else:
                                lines += f"  {item}\n"
                # Emit the period header when there are actions OR only a
                # DDREFERENCE (which rides on the period line); otherwise a
                # ddreference-only period would be dropped and the flag would
                # leak into the next written period.
                if len(lines) > 0 or ddnref:
                    f_oc.write(f"period {kper + 1} step {kstp + 1} {ddnref}\n")
                    f_oc.write(lines)
                    ddnref = ""
                    lines = ""

    def _set_singlebudgetunit(self, budgetunit):
        if budgetunit is None:
            budgetunit = self.parent.next_ext_unit()
        self.iubud = budgetunit

    def _set_budgetunit(self):
        iubud = []
        for i, pp in enumerate(self.parent.packagelist):
            if hasattr(pp, "ipakcb"):
                if pp.ipakcb > 0:
                    iubud.append(pp.ipakcb)
        if len(iubud) < 1:
            iubud = None
        elif len(iubud) == 1:
            iubud = iubud[0]
        self.iubud = iubud

    def get_budgetunit(self):
        """
        Get the budget file unit number(s).

        Parameters
        ----------
        None

        Returns
        -------
        iubud : integer or list of integers
            Unit number or list of cell-by-cell budget output unit numbers.
            None is returned if ipakcb is less than one for all packages.
        """

        # set iubud by iterating through the packages
        self._set_budgetunit()
        return self.iubud

    def reset_budgetunit(self, budgetunit=None, fname=None):
        """
        Reset the cell-by-cell budget unit (ipakcb) for every package that
        can write cell-by-cell data when SAVE BUDGET is specified in the
        OC file to the specified budgetunit.

        Parameters
        ----------
        budgetunit : int, optional
            Unit number for cell-by-cell output data. If budgetunit is None
            then the next available external unit number is assigned. Default
            is None
        fname : string, optional
            Filename to use for cell-by-cell output file. If fname=None the
            cell-by-cell output file will be created using the model name and
            a '.cbc' file extension. Default is None.

        Returns
        -------
        None

        """

        # remove existing output file
        for pp in self.parent.packagelist:
            if hasattr(pp, "ipakcb"):
                if pp.ipakcb > 0:
                    self.parent.remove_output(unit=pp.ipakcb)
                    pp.ipakcb = 0

        # set the unit number used for all cell-by-cell output
        self._set_singlebudgetunit(budgetunit)

        # add output file
        for pp in self.parent.packagelist:
            if hasattr(pp, "ipakcb"):
                pp.ipakcb = self.iubud
                self.parent.add_output_file(pp.ipakcb, fname=fname, package=pp.name)

        return

    @staticmethod
    def get_ocoutput_units(f, ext_unit_dict=None):
        """
        Get head and drawdown units from a OC file.

        Parameters
        ----------
        f : filename or file handle
            File to load.
        ext_unit_dict : dictionary, optional
            If the arrays in the file are specified using EXTERNAL,
            or older style array control records, then `f` should be a file
            handle.  In this case ext_unit_dict is required, which can be
            constructed using the function
            :class:`flopy.utils.mfreadnam.parsenamefile`.

        Returns
        -------
        ihedun : integer
            Unit number of the head file.
        fhead : str
            File name of the head file. Is only defined if ext_unit_dict is
            passed and the unit number is a valid key.
            , headfilename, oc : MfUsgOc object
            MfUsgOc object.
        iddnun : integer
            Unit number of the drawdown file.
        fddn : str
            File name of the drawdown file. Is only defined if ext_unit_dict is
            passed and the unit number is a valid key.

        Examples
        --------

        >>> import flopy
        >>> ihds, hf, iddn, df = flopy.mfusg.MfUsgOc.get_ocoutput_units('test.oc')

        """

        # initialize
        ihedun = 0
        iddnun = 0
        fhead = None
        fddn = None

        numericformat = False

        openfile = not hasattr(f, "read")
        if openfile:
            filename = f
            f = open(filename, "r")

        # read header
        ipos = f.tell()
        while True:
            line = f.readline()
            if line[0] == "#":
                continue
            elif line[0] == []:
                continue
            else:
                lnlst = line.strip().split()
                try:
                    ihedun, iddnun = int(lnlst[2]), int(lnlst[3])
                    numericformat = True
                except:
                    f.seek(ipos)
                # exit so the remaining data can be read
                #  from the file based on numericformat
                break
        # read word formats
        if not numericformat:
            while True:
                line = f.readline()
                if len(line) < 1:
                    break
                lnlst = line.strip().split()
                if line[0] == "#":
                    continue

                # skip blank line in the OC file
                if len(lnlst) < 1:
                    continue

                # dataset 1 values
                elif (
                    "HEAD" in lnlst[0].upper()
                    and "SAVE" in lnlst[1].upper()
                    and "UNIT" in lnlst[2].upper()
                ):
                    ihedun = int(lnlst[3])
                elif (
                    "DRAWDOWN" in lnlst[0].upper()
                    and "SAVE" in lnlst[1].upper()
                    and "UNIT" in lnlst[2].upper()
                ):
                    iddnun = int(lnlst[3])
                # dataset 2
                elif "PERIOD" in lnlst[0].upper():
                    break
        if ext_unit_dict is not None:
            if ihedun in ext_unit_dict:
                fhead = ext_unit_dict[ihedun]
            if iddnun in ext_unit_dict:
                fddn = ext_unit_dict[iddnun]

        if openfile:
            f.close()

        # return
        return ihedun, fhead, iddnun, fddn

    @classmethod
    def load(cls, f, model, nper=None, nstp=None, nlay=None, ext_unit_dict=None):
        """
        Load an existing package.

        Parameters
        ----------
        f : filename or file handle
            File to load.
        model : model object
            The model object (of type :class:`flopy.mfusg.MfUsg`) to
            which this package will be added.
        nper : int
            The number of stress periods.  If nper is None, then nper will be
            obtained from the model object. (default is None).
        nstp : int or list of ints
            Integer of list of integers containing the number of time steps
            in each stress period. If nstp is None, then nstp will be obtained
            from the DIS or DISU packages attached to the model object. The
            length of nstp must be equal to nper. (default is None).
        nlay : int
            The number of model layers.  If nlay is None, then nnlay will be
            obtained from the model object. nlay only needs to be specified
            if an empty model object is passed in and the oc file being loaded
            is defined using numeric codes. (default is None).
        ext_unit_dict : dictionary, optional
            If the arrays in the file are specified using EXTERNAL,
            or older style array control records, then `f` should be a file
            handle.  In this case ext_unit_dict is required, which can be
            constructed using the function
            :class:`flopy.utils.mfreadnam.parsenamefile`.

        Returns
        -------
        oc : MfUsgOc object
            MfUsgOc object.

        Examples
        --------

        >>> import flopy
        >>> m = flopy.mfusg.Mfusg()
        >>> oc = flopy.mfusg.MfUsgOc.load('test.oc', m)

        """

        if not hasattr(f, "read"):
            # the file opened here is closed also when reading fails
            with open(f, "r") as fh:
                return cls.load(
                    fh,
                    model,
                    nper=nper,
                    nstp=nstp,
                    nlay=nlay,
                    ext_unit_dict=ext_unit_dict,
                )

        if model.verbose:
            print("loading oc package file...")

        # set nper
        if nper is None or nlay is None:
            nrow, ncol, nlay, nper = model.get_nrow_ncol_nlay_nper()

        if nper == 0 or nlay == 0:
            raise ValueError(
                "discretization package not defined for the model, "
                "nper and nlay must be provided to the .load() method"
            )

        # set nstp
        if nstp is None:
            dis = model.get_package("DIS")
            if dis is None:
                dis = model.get_package("DISU")
            if dis is None:
                raise ValueError(
                    "discretization package not defined for the model, "
                    "a nstp list must be provided to the .load() method"
                )
            nstp = list(dis.nstp.array)
        else:
            if isinstance(nstp, (int, float)):
                nstp = [int(nstp)]

        # validate the size of nstp
        if len(nstp) != nper:
            raise OSError(
                f"nstp must be a list with {nper} entries, "
                f"provided nstp list has {len(nstp)} entries."
            )

        # initialize
        ihedfm = 0
        iddnfm = 0

        ihedun = 0
        iddnun = 0
        ibouun = 0

        compact = False
        chedfm = None
        cddnfm = None
        cboufm = None

        # concentration of species
        ispcfm = 0
        ispcun = 0
        cspcfm = None

        stress_period_data = {}

        # read header
        kwargs = {}
        kwargs["atsa"] = 0
        kwargs["nptimes"] = 0
        kwargs["npsteps"] = 0
        kwargs["timot"] = None

        # FASTFORWARD initial conditions of heads
        # stress period number to fast-forward
        kwargs["ispfast"] = 0
        # time step number to fast-forward
        kwargs["itsfast"] = 0
        # unit number for groundwater head file
        kwargs["iugfast"] = 0
        # unit number for CLN domain head file
        kwargs["iucfast"] = 0
        # unit number for dual domain head file
        kwargs["iudfast"] = 0
        # FASTFORWARD initial conditions of concentration
        # stress period number to fast-forward concentration
        kwargs["ispfastc"] = 0
        # time step number to fast-forward concentration
        kwargs["itsfastc"] = 0
        # unit number for groundwater concentration file
        kwargs["iugfastc"] = 0
        # unit number for CLN domain concentration file
        kwargs["iucfastc"] = 0
        # unit number for dual domain concentration file
        kwargs["iudfastc"] = 0
        # unit number for matrix diffusion concentration file
        kwargs["iumfastc"] = 0

        # BOOTSTRAPPING initial conditions of heads
        # unit number for groundwater head file
        kwargs["iugboot"] = 0
        # unit number for CLN domain head file
        kwargs["iucboot"] = 0
        # unit number for dual domain head file
        kwargs["iudboot"] = 0

        numericformat = False

        filename = os.path.basename(f.name)

        line = f.readline().upper()
        while line[0] == "#":
            line = f.readline().upper()

        lnlst = line.strip().split()
        try:
            ihedfm, iddnfm = int(lnlst[0]), int(lnlst[1])
            ihedun, iddnun = int(lnlst[2]), int(lnlst[3])
            numericformat = True
        except:
            f.seek(0)

        # read options (only the words USG-T scans on the first record)
        lnlst = _first_record_words(line)
        if not numericformat and lnlst and lnlst[0] in _NUMERIC_FIRST:
            raise ValueError(
                f"MfUsgOc: USG-T reads an OC file whose first word is {lnlst[0]} "
                "as numeric output control and stops; start the first line "
                "with ATSA"
            )
        if not numericformat:
            ispcfm = type_from_iterable(lnlst, index=4)
            ispcun = type_from_iterable(lnlst, index=5)
        elif model.get_package("BCT") is not None:
            # 6 integers with BCT in the name file (glo2basu1.f 1190-1216)
            ispcfm = _int_field(lnlst, 4, "ISPCFM")
            ispcun = _int_field(lnlst, 5, "ISPCUN")
        if "ATS" in lnlst or "ATSA" in lnlst:
            kwargs["atsa"] = 1
        if "NPTIMES" in lnlst:
            idx = lnlst.index("NPTIMES")
            kwargs["nptimes"] = int(lnlst[idx + 1])
        if "NPSTPS" in lnlst:
            idx = lnlst.index("NPSTPS")
            kwargs["npsteps"] = int(lnlst[idx + 1])
        # the fields USG-T reads (glo2basu1.f 1079-1125): IUDFAST is never
        # read (IDPF is 0 there) and IUMFASTC is commented out
        fields = {
            "FASTFORWARD": ["ispfast", "itsfast", "iugfast"]
            + (["iucfast"] if _has_cln(model) else []),
            "FASTFORWARDC": ["ispfastc", "itsfastc", "iugfastc"]
            + (["iucfastc"] if _has_cln(model) else [])
            + (["iudfastc"] if _has_dpt(model, ext_unit_dict) else []),
        }
        for option, names in fields.items():
            if option in lnlst:
                # repeated, the last one is kept (each one is read in turn)
                idx = len(lnlst) - 1 - lnlst[::-1].index(option)
                kwargs[option.lower()] = 1
                for k, name in enumerate(names, 1):
                    kwargs[name] = _int_field(lnlst, idx + k, f"{option} {name}")
        if (
            numericformat
            and (kwargs["atsa"] or kwargs["nptimes"] > 0 or kwargs["npsteps"] > 0)
            and "BOOTSTRAPPING" in lnlst
            and (model.idpf or _has_dpt(model, ext_unit_dict))
        ):
            raise NotImplementedError(
                "MfUsgOc: numeric OC with ATS records and BOOTSTRAPPING with "
                f"{'DPF' if model.idpf else 'DPT'} is not supported (a FloPy "
                "limit; USG-T reads the file)"
            )
        if "BOOTSTRAPPING" in lnlst:
            idx = lnlst.index("BOOTSTRAPPING")
            kwargs["iugboot"] = int(lnlst[idx + 1])
            if model.icln:
                kwargs["iucboot"] = int(lnlst[idx + 2])
            if model.idpf:
                kwargs["iudboot"] = int(lnlst[idx + 3])
        if kwargs["nptimes"] > 0 or kwargs["npsteps"] > 0:
            # USG-T turns ATS on when NPTIMES or NPSTPS is given
            kwargs["atsa"] = 1
        for option in fields:
            if kwargs.get(option.lower()):
                isp, its = (kwargs[name] for name in fields[option][:2])
                _warn_unreached(option, isp, its, nper, nstp, kwargs["atsa"])

        # read numeric formats
        if numericformat:
            # read TIMOT values
            if kwargs["nptimes"] > 0:
                kwargs["timot"] = _read_timot(f, kwargs["nptimes"])
            if kwargs["atsa"]:
                atsconv = _NumericAts(model, kwargs, lnlst)
            else:
                numflags = _NumericFlags(model, kwargs)
            # process each line
            lines = []
            # Item 3 is read for each time step if adaptive time stepping is not used.
            for iperoc in range(nper):
                # adaptive time stepping is used, read item 3 for each stress period
                if kwargs["atsa"]:
                    nstp[iperoc] = 1
                for itsoc in range(nstp[iperoc]):
                    if not kwargs["atsa"] and numflags.skipped(iperoc, itsoc):
                        # USG-T reads no record up to the fast-forward step
                        continue
                    lines = []
                    if kwargs["atsa"]:
                        lines += atsconv.record(f.readline(), iperoc)

                    if kwargs["atsa"] and atsconv.fixed:
                        lnlst = atsconv.flag_values(f)
                    else:
                        line = f.readline()
                        lnlst = line.strip().split()
                        if kwargs["atsa"] and atsconv.itrnsp:
                            lnlst = atsconv.values(line, 5, "flag", iperoc)
                    incode, ihddfl = int(lnlst[0]), int(lnlst[1])
                    ibudfl, icbcfl = int(lnlst[2]), int(lnlst[3])
                    ispcfl = type_from_iterable(lnlst, index=4)
                    if kwargs["atsa"]:
                        atsconv.flags(iperoc, incode, icbcfl)
                        if incode < 0:
                            # USG-T reuses IOFLG; the budget flags are read
                            if ibudfl != 0:
                                lines.append("PRINT BUDGET")
                            if icbcfl != 0:
                                lines.append("SAVE BUDGET")
                            lines += atsconv.actions(ihddfl, ispcfl)
                            stress_period_data[iperoc, itsoc] = list(lines)
                            continue
                    else:
                        numflags.flags(iperoc, itsoc, incode, ihddfl, icbcfl, ispcfl)
                        if incode < 0:
                            # USG-T reuses IOFLG; the other flags are read
                            if ibudfl != 0:
                                lines.append("PRINT BUDGET")
                            if icbcfl != 0:
                                lines.append("SAVE BUDGET")
                            lines += numflags.actions(ihddfl, ispcfl)
                            stress_period_data[iperoc, itsoc] = list(lines)
                            continue
                    # set print and save budget flags
                    if ibudfl != 0:
                        lines.append("PRINT BUDGET")
                    if icbcfl != 0:
                        lines.append("SAVE BUDGET")
                    nbud = len(lines)
                    if incode == 0:
                        if kwargs["atsa"]:
                            lnlst = atsconv.ioflg(f, incode, iperoc)
                        else:
                            line = f.readline()
                            lnlst = line.strip().split()
                        hdpr, ddpr = int(lnlst[0]), int(lnlst[1])
                        hdsv, ddsv = int(lnlst[2]), int(lnlst[3])
                        cnpr = type_from_iterable(lnlst, index=4)
                        cnsv = type_from_iterable(lnlst, index=5)
                        if hdpr != 0:
                            lines.append("PRINT HEAD")
                        if ddpr != 0:
                            lines.append("PRINT DRAWDOWN")
                        if cnpr != 0:
                            lines.append("PRINT CONC")
                        if hdsv != 0:
                            lines.append("SAVE HEAD")
                        if ddsv != 0:
                            lines.append("SAVE DRAWDOWN")
                        if cnsv != 0:
                            lines.append("SAVE CONC")
                    elif incode > 0:
                        headprint = ""
                        headsave = ""
                        ddnprint = ""
                        ddnsave = ""
                        spcprint = ""
                        spcsave = ""
                        for k in range(nlay):
                            if kwargs["atsa"]:
                                lnlst = atsconv.ioflg(f, incode, iperoc)
                            else:
                                line = f.readline()
                                lnlst = line.strip().split()
                            hdpr, ddpr = int(lnlst[0]), int(lnlst[1])
                            hdsv, ddsv = int(lnlst[2]), int(lnlst[3])
                            cnpr = type_from_iterable(lnlst, index=4)
                            cnsv = type_from_iterable(lnlst, index=5)
                            if hdpr != 0:
                                headprint += f" {k + 1}"
                            if ddpr != 0:
                                ddnprint += f" {k + 1}"
                            if hdsv != 0:
                                headsave += f" {k + 1}"
                            if ddsv != 0:
                                ddnsave += f" {k + 1}"
                            if cnpr != 0:
                                spcprint += f" {k + 1}"
                            if cnsv != 0:
                                spcsave += f" {k + 1}"
                        if len(headprint) > 0:
                            lines.append(f"PRINT HEAD{headprint}")
                        if len(ddnprint) > 0:
                            lines.append(f"PRINT DRAWDOWN{ddnprint}")
                        if len(headsave) > 0:
                            lines.append(f"SAVE HEAD{headsave}")
                        if len(ddnsave) > 0:
                            lines.append(f"SAVE DRAWDOWN{ddnsave}")
                        if len(spcprint) > 0:
                            lines.append(f"PRINT CONC{spcprint}")
                        if len(spcsave) > 0:
                            lines.append(f"SAVE CONC{spcsave}")
                    if kwargs["atsa"]:
                        lines[nbud:] = atsconv.actions(ihddfl, ispcfl, lines[nbud:])
                    else:
                        lines[nbud:] = numflags.actions(ihddfl, ispcfl, lines[nbud:])
                    stress_period_data[iperoc, itsoc] = list(lines)
            if kwargs["atsa"]:
                atsconv.finish(kwargs)
                saves = any(
                    "save head" in t.lower()
                    for v in stress_period_data.values()
                    for t in v
                )
                if model.itrnsp in (2, 4) and ihedun != 0 and not saves:
                    # the words write HEAD SAVE UNIT only with SAVE HEAD
                    raise NotImplementedError(
                        f"MfUsgOc: numeric OC with ATS records and ITRNSP "
                        f"{model.itrnsp} without SAVE HEAD in any period: USG-T "
                        f"reads the heads from the head unit {ihedun} of the "
                        "first line, which the words FloPy writes do not keep "
                        "without SAVE HEAD (a FloPy limit; USG-T reads the file)"
                    )
                if atsconv.compact:
                    compact = True
                    kwargs["compact_aux"] = False
            elif numflags.compact:
                # IAUXSV is never set by numeric output control
                compact = True
                kwargs["compact_aux"] = False

        # Output Control Using Words
        else:
            # TIMOT follows the first record (PTIMES1RP)
            first = f.readline()
            while first[:1] == "#":
                first = f.readline()
            if kwargs["nptimes"] > 0:
                kwargs["timot"] = _read_timot(f, kwargs["nptimes"])
            pending = [first]
            last_period = 0
            iperoc, itsoc = 0, 0
            lines = []
            # words whose record USG-T skips: the options of the first record
            # (read above), then _SKIPPED_WORDS until the first PERIOD; empty
            # from the first PERIOD on
            skipped = _OC_OPTIONS
            while True:
                if not pending and skipped:
                    skipped = _SKIPPED_WORDS
                line = (pending.pop() if pending else f.readline()).upper()
                if not line:
                    if len(lines) > 0:
                        stress_period_data[iperoc, itsoc] = list(lines)
                    break
                lnlst = line.strip().split()
                if line[0] == "#":
                    continue

                # added by JJS 12/12/14 to avoid error when there is a blank line
                if lnlst == []:
                    continue
                # end add

                # dataset 1 values
                elif (
                    "HEAD" in lnlst[0] and "PRINT" in lnlst[1] and "FORMAT" in lnlst[2]
                ):
                    ihedfm = int(lnlst[3])

                elif "HEAD" in lnlst[0] and "SAVE" in lnlst[1] and "FORMAT" in lnlst[2]:
                    chedfm = lnlst[3]
                elif "HEAD" in lnlst[0] and "SAVE" in lnlst[1] and "UNIT" in lnlst[2]:
                    ihedun = int(lnlst[3])
                elif (
                    "DRAWDOWN" in lnlst[0]
                    and "PRINT" in lnlst[1]
                    and "FORMAT" in lnlst[2]
                ):
                    iddnfm = int(lnlst[3])
                elif (
                    "DRAWDOWN" in lnlst[0]
                    and "SAVE" in lnlst[1]
                    and "FORMAT" in lnlst[2]
                ):
                    cddnfm = lnlst[3]
                elif (
                    "DRAWDOWN" in lnlst[0] and "SAVE" in lnlst[1] and "UNIT" in lnlst[2]
                ):
                    iddnun = int(lnlst[3])
                elif (
                    "IBOUND" in lnlst[0] and "SAVE" in lnlst[1] and "FORMAT" in lnlst[2]
                ):
                    cboufm = lnlst[3]
                elif "IBOUND" in lnlst[0] and "SAVE" in lnlst[1] and "UNIT" in lnlst[2]:
                    ibouun = int(lnlst[3])
                elif (
                    "CONC" in lnlst[0] and "PRINT" in lnlst[1] and "FORMAT" in lnlst[2]
                ):
                    ispcfm = int(lnlst[3])
                elif "CONC" in lnlst[0] and "SAVE" in lnlst[1] and "FORMAT" in lnlst[2]:
                    cspcfm = lnlst[3]
                elif "CONC" in lnlst[0] and "SAVE" in lnlst[1] and "UNIT" in lnlst[2]:
                    ispcun = int(lnlst[3])
                elif "COMPACT" in lnlst[0]:
                    compact = True
                    # AUX or AUXILIARY after COMPACT BUDGET turns IAUXSV on
                    words = [w for w in re.split(r"[\s,]+", line.strip()) if w]
                    if not kwargs.get("compact_aux"):
                        kwargs["compact_aux"] = words[2:3] in (["AUX"], ["AUXILIARY"])

                # dataset 2
                elif "PERIOD" in lnlst[0]:
                    skipped = ()
                    iperoc1 = int(lnlst[1]) - 1
                    if kwargs["atsa"]:
                        # USG-T reads ATS output control once per stress
                        # period: a period given again (or out of order) would
                        # be applied to a later period; STEP is skipped and
                        # DDREFERENCE is read only right after the period
                        if iperoc1 + 1 <= last_period:
                            raise NotImplementedError(
                                "MfUsgOc: with ATS, PERIOD records must give "
                                "each stress period once and in order; stress "
                                f"period {iperoc1 + 1} follows {last_period}"
                            )
                        last_period = iperoc1 + 1
                        if "DDREFERENCE" in lnlst[3:]:
                            raise NotImplementedError(
                                "MfUsgOc: with ATS, USG-T ignores DDREFERENCE "
                                f"after STEP (stress period {iperoc1 + 1})"
                            )
                        itsoc1 = 0
                    elif "STEP" in lnlst:
                        itsoc1 = int(lnlst[3]) - 1
                    else:
                        itsoc1 = 0

                    if len(lines) > 0:
                        if iperoc1 > 0 or itsoc1 > 0:
                            # create period step tuple
                            kperkstp = (iperoc, itsoc)
                            # save data
                            stress_period_data[kperkstp] = lines
                        # reset lines
                        lines = []

                    # update iperoc and itsoc
                    iperoc, itsoc = iperoc1, itsoc1

                    # do not used data that exceeds nper
                    if iperoc > nper:
                        break

                    # DDREFERENCE rides on the period line on write; recapture
                    # it as an action so it survives the round-trip.
                    if "DDREFERENCE" in lnlst:
                        lines.append("DDREFERENCE")

                # dataset 3 — keep the whole action so layer qualifiers
                # (e.g. "SAVE HEAD 1 2") survive the round-trip.
                elif "PRINT" in lnlst[0] or "SAVE" in lnlst[0]:
                    lines.append(" ".join(lnlst))
                elif (action := _ats_action(line)) is not None:
                    # keep the REAL word as written once USG-T can read it
                    lines.append(action)
                elif skipped and _oc_word(line) in _SOLVER_WORDS:
                    # USG-T reads the solver words after a PERIOD record only
                    raise _not_read(line)
                elif (action := _solver_action(line)) is not None:
                    # keep the value as written
                    lines.append(action)
                elif "MXITER" in lnlst[0]:
                    lines.append(f"{lnlst[0]} {int(lnlst[1]):11d}")
                elif "BOOTSTRAP" in lnlst[0]:
                    lines.append(f"{lnlst[0]}")
                elif "NOBOOTSTRAP" in lnlst[0]:
                    lines.append(f"{lnlst[0]}")
                elif "BOOTSTRAPSCALE" in lnlst[0]:
                    lines.append(f"{lnlst[0]}")
                elif "NOBOOTSTRAPSCALE" in lnlst[0]:
                    lines.append(f"{lnlst[0]}")
                elif _oc_word(line) not in skipped:
                    raise _not_read(line)

        # reset unit numbers
        unitnumber = cls._defaultunit()
        if ext_unit_dict is not None:
            for key, value in ext_unit_dict.items():
                if value.filetype == cls._ftype():
                    unitnumber[0] = key
                    fname = os.path.basename(value.filename)
        else:
            fname = os.path.basename(filename)

        # initialize filenames list
        filenames = [fname, None, None, None, None, None]

        # fill remainder of filenames list
        if ihedun > 0:
            unitnumber[1] = ihedun
            try:
                filenames[1] = os.path.basename(ext_unit_dict[ihedun].filename)
            except:
                if model.verbose:
                    print("head file name will be generated by flopy")
        if iddnun > 0:
            unitnumber[2] = iddnun
            try:
                filenames[2] = os.path.basename(ext_unit_dict[iddnun].filename)
            except:
                if model.verbose:
                    print("drawdown file name will be generated by flopy")
        if ibouun > 0:
            unitnumber[4] = ibouun
            try:
                filenames[4] = os.path.basename(ext_unit_dict[ibouun].filename)
            except:
                if model.verbose:
                    print("ibound file name will be generated by flopy")
            if cboufm is None:
                cboufm = True
        if ispcun > 0:
            unitnumber[5] = ispcun
            try:
                filenames[5] = os.path.basename(ext_unit_dict[ispcun].filename)
            except:
                if model.verbose:
                    print("concentration file name will be generated by flopy")

        # add unit numbers to pop_key_list
        for u in unitnumber:
            model.add_pop_key_list(u)

        return cls(
            model,
            ihedfm=ihedfm,
            iddnfm=iddnfm,
            ispcfm=ispcfm,
            chedfm=chedfm,
            cddnfm=cddnfm,
            cboufm=cboufm,
            cspcfm=cspcfm,
            compact=compact,
            stress_period_data=stress_period_data,
            unitnumber=unitnumber,
            filenames=filenames,
            **kwargs,
        )

    @staticmethod
    def _ftype():
        return "OC"

    @staticmethod
    def _defaultunit():
        return [14, 0, 0, 0, 0, 0, 0]
