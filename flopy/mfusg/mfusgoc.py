"""
mfusgoc module.  Contains the MfusgOc class. Note that the user can access
the MfusgOc class as `flopy.mfusg.MfusgOc`.

"""

import io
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
    as needed). An error names the first TIMOT line."""
    first = f.n + 1
    timot = []
    try:
        while len(timot) < nptimes:
            line = f.readline()
            if not line:
                raise ValueError(
                    f"MfUsgOc: end of file while reading {nptimes} TIMOT values"
                )
            if line[:1] == "#":
                raise ValueError(
                    "MfUsgOc: a comment line here is not supported: USG-T stops "
                    "(it reads the line as TIMOT)"
                )
            words = re.split(r"\s*,\s*|\s+", line.strip())
            if words[-1] == "" and len(words) > 1:
                words.pop()  # a comma that ends the line
            if words == [""]:
                continue  # blank line
            if "" in words:
                raise ValueError(
                    f"MfUsgOc: TIMOT line {line.strip()!r} has a null value (not "
                    "supported)"
                )
            timot += [_timot_value(w) for w in words]
    except ValueError as e:
        if f.n < first:
            raise
        raise ValueError(_timot_where(f, first) + str(e)[9:]) from None
    if len(timot) > nptimes:
        raise ValueError(
            _timot_where(f, first) + f"the TIMOT lines have {len(timot)} values "
            f"but NPTIMES is {nptimes} (USG-T would ignore the extra values)"
        )
    return timot


def _timot_where(f, n):
    """Start of the message of a TIMOT error at line n."""
    return f"MfUsgOc: line {n} (TIMOT): {f.text(n)!r}: "


def _check_timot_order(f, n, timot):
    """PTIMES1RP stops unless TIMOT increases by more than TMINAT, which is
    1.0E-10 there (glo2basu1.f 1152-1166 set it before 1276)."""
    for a, b in pairwise(timot):
        if not b - a > _TIMOT_GAP:
            raise ValueError(
                _timot_where(f, n) + f"TIMOT values {a!r} and {b!r} are not "
                "increasing by more than TMINAT=1.0E-10 (USG-T stops)"
            )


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
        # gfortran ends a field at a comma and USG-T runs the file
        error = NotImplementedError if "," in text else ValueError
        raise error(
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
            "control is not an INTEGER FloPy reads under I10"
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


def _check_records_keys(records):
    """ValueError unless the ats_records dict has the keys MfUsgOc.load
    gives it."""
    keys = ("format", "itrnsp", "nlay", "periods")
    missing = [k for k in keys if k not in records]
    if missing:
        raise ValueError(
            f"MfUsgOc: ats_records has no {', '.join(repr(k) for k in missing)}"
            f" (it needs {', '.join(repr(k) for k in keys)}, as MfUsgOc.load "
            "gives them)"
        )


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


class _Lines:
    """A file read line by line that counts and keeps the lines it reads
    (without the line end), for the line numbers of error messages."""

    def __init__(self, f, start=0):
        self.f = f
        self.name = getattr(f, "name", "")
        self.start = start  # lines before the first one read
        self.n = start  # number of the last line read
        self.lines = []

    def readline(self):
        line = self.f.readline()
        if line:
            self.n += 1
            self.lines.append(line.rstrip("\r\n"))
        return line

    def seek(self, pos):
        self.f.seek(pos)
        if pos == 0:
            self.n = self.start
            self.lines = []

    def text(self, n):
        """Line n as read, without the line end."""
        return self.lines[n - self.start - 1]


def _ioflg_actions(rows, layers):
    """PRINT and SAVE actions of IOFLG rows: one row for all layers, or with
    layers one row per layer (HEAD, DRAWDOWN and, with transport, CONC)."""
    names = ("PRINT HEAD", "PRINT DRAWDOWN", "SAVE HEAD", "SAVE DRAWDOWN")
    names += ("PRINT CONC", "SAVE CONC")
    on = [[] for _ in names]
    for k, row in enumerate(rows):
        # indexed as before: a row with fewer than 4 values raises IndexError
        values = [int(row[0]), int(row[1]), int(row[2]), int(row[3])]
        values += [type_from_iterable(row, index=4), type_from_iterable(row, index=5)]
        for i, v in enumerate(values):
            if v != 0:
                on[i].append(f" {k + 1}")
    if not layers:
        order = (0, 1, 4, 2, 3, 5)
        return [names[i] for i in order if on[i]]
    return [names[i] + "".join(on[i]) for i in range(6) if on[i]]


class _NumericAts:
    """Numeric output control with ATS records (ATS1RP), loaded as words or
    as records.

    USG-T reads one ATS record and one set of flags per stress period
    (GWF2BAS7OC once per period with ATS, mfusg.f 158-165); the ATS record is
    read with URDCOM, which skips lines with '#' in column 1 before it. The
    word form keeps the values USG-T uses: ATS1RP replaces values below its
    limits by the defaults, sets DELTAT=PERLEN in steady-state periods and
    caps DELTAT by TIMOT when the record has NPTIMES > 0, which the word form
    does not do. The record NPTIMES switches TIMOT on or off; its value
    bounds the TIMOT read in GWF2FASTFORWARD, GWT2FASTFORWARD and, with
    ITRNSP 2, in GWF2READHEADS (with ITRNSP 4 the heads are read at time 0
    only, mfusg.f 316-321). The record NPSTPS is used as MOD(KSTP,NPSTPS),
    so a negative value acts as its absolute value. IBOOT acts when it is 1
    and IBOOTSCALE when it is not 0, and only with BOOTSTRAPPING; they become
    BOOTSTRAP, NOBOOTSTRAP, BOOTSTRAPSCALE and NOBOOTSTRAPSCALE when they
    change (SGWF2BAS7N keeps them between periods). INCODE < 0 reuses the
    head, drawdown and concentration flags of the previous period; ICBCFL =
    2 makes every later budget compact (IBDOPT = 2). With transport USG-T
    reads ISPCFL and 6 IOFLG values per layer (glo2basu1.f 3594-3671);
    ISPCFL = 0 writes no concentration, like IHDDFL = 0 for heads and
    drawdowns. CLN and DPF read nothing more here.

    In fixed format USG-T reads the record with (5F10.3,4I10) as DOUBLE
    values (ATS1RP) and the flags and IOFLG with (4I10), (5I10) or (6I10);
    with transport and INCODE > 0 the six values of a layer under (5I10)
    take two lines. A field Fortran reads as a number with an explicit
    point, implied decimals, an exponent or blanks is read; any other field
    raises ValueError, also some that gfortran reads (a lone sign or point,
    an exponent letter without digits, Q exponents, Inf, a value beyond the
    DOUBLE range, a comma in an integer field). In free format the flag and
    IOFLG values are the leading integers of their line, separated by
    blanks or, with transport, by a comma, as USG-T reads them.

    The file loads as words when the word form represents it. It loads as
    records (MfUsgOc.ats_records, written back line by line) when the word
    form cannot represent what USG-T reads: NPSTPS that changes between
    transient records, NPTIMES on and off in records (other than where the
    words act the same, _check_nptimes_off), a DELTAT capped by TIMOT or a
    fixed-format value that is not a REAL, ICBCFL other than 0 before the
    first ICBCFL = 2, a record NPTIMES larger than the one of the first line
    with FASTFORWARD(C) or ITRNSP 2, FASTFORWARD(C) with NPTIMES on and off,
    and ITRNSP 2 or 4 without SAVE HEAD in any period (the words write HEAD
    SAVE UNIT only with SAVE HEAD).

    The file is rejected, with the line, its stress period and the line as
    it is in the file, where USG-T does not run it or where FloPy does not
    read the line. ValueError where USG-T stops, NotImplementedError for a
    limit of FloPy or where USG-T ends with wrong results; a flag or IOFLG
    line with fewer values than USG-T reads raises NotImplementedError.
    While the file is read, the checks follow the order of the file and the
    first line rejected is the one reported: a line FloPy does not read;
    NPTIMES > 0 in a record without TIMOT (USG-T reads TIMOT, which it did
    not allocate, and crashes); a first transient time step beyond NPTIMES+1
    (ATS1RP reads TIMOT(KPER) outside TIMOT; the period is not simulated);
    INCODE < 0 in stress period 1 (IOFLG not set); a record NPTIMES smaller
    than the one of the first line with FASTFORWARD(C) or ITRNSP 2; INCODE >
    0 with XSECTION and more than one layer (USG-T reads one IOFLG line for
    all layers, FloPy one per layer). Once the whole file is read, as
    records, and so after any line rejected while reading: a record with
    NPSTPS 0 (MOD(KSTP,0) in ATS1AD), and TIMOT left pending while NPTIMES
    is off (_check_lag). Files that load as words get no check of pending
    TIMOT.
    """

    def __init__(self, model, kwargs, words, f):
        self.f = f
        self.fixed = not model.free_format_input
        self.itrnsp = model.itrnsp
        bas = model.get_package("BAS6")
        self.xsection = bool(getattr(bas, "ixsec", False))
        # FASTFORWARD(C) with NPTIMES: USG-T reads TIMOT up to the record
        # NPTIMES while it fast-forwards
        self.ff = ""
        if kwargs["nptimes"] > 0:
            self.ff = " and ".join(
                n for n in ("FASTFORWARD", "FASTFORWARDC") if n in words
            )
        # GWF2FASTFORWARD moves ITIMOT past the TIMOT before the time it reads
        self.ff_period = kwargs.get("ispfast", 0) if "FASTFORWARD" in words else 0
        # GWT2FASTFORWARD alone moves only the TIMOT pointer of transport
        self.ffc_period = 0
        if "FASTFORWARDC" in words and not self.ff_period:
            self.ffc_period = kwargs.get("ispfastc", 0)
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
        self.limit = False  # the word form cannot represent the file
        self.records = []  # the lines of each stress period
        self.record_lines = []  # line number of the ATS record of each period
        self.npstps0 = None  # line number and period of a record NPSTPS 0

    def where(self, n, kper, part):
        """Start of the message of a rejected line."""
        text = f" {self.f.text(n)!r}:" if n > self.f.start else ""
        return (
            f"MfUsgOc: numeric OC with ATS records, line {n} (stress period "
            f"{kper + 1}, {part}):{text} "
        )

    def read_period(self, kper, nlay):
        """Read the lines of stress period kper; return its word actions."""
        f = self.f
        first = f.n
        line = f.readline()
        while line[:1] == "#":
            # URDCOM skips them before the ATS record
            line = f.readline()
        lines = self.record(line, kper)
        if self.fixed:
            values = self.flag_values(kper)
        else:
            n = 5 if self.itrnsp else 4
            values = self.values(f.readline(), n, "flags", kper)
        nflags = f.n
        incode, ihddfl, ibudfl, icbcfl = (int(v) for v in values[:4])
        ispcfl = int(values[4]) if self.itrnsp else 0
        self.flags(kper, incode, icbcfl, nflags)
        if ibudfl != 0:
            lines.append("PRINT BUDGET")
        if icbcfl != 0:
            lines.append("SAVE BUDGET")
        if incode < 0:
            # USG-T reuses IOFLG
            lines += self.actions(ihddfl, ispcfl)
        else:
            if incode > 0 and nlay > 1 and self.xsection:
                raise NotImplementedError(
                    self.where(nflags, kper, "flags") + "INCODE > 0 with "
                    "XSECTION in BAS6: USG-T reads one IOFLG line for all "
                    "layers (glo2basu1.f 3692-3699) and FloPy one per layer "
                    "(a FloPy limit)"
                )
            rows = [self.ioflg(incode, kper) for _ in range(nlay if incode else 1)]
            nbud = len(lines)
            lines += _ioflg_actions(rows, incode > 0)
            lines[nbud:] = self.actions(ihddfl, ispcfl, lines[nbud:])
        self.records.append(tuple(f.lines[first - f.start : f.n - f.start]))
        return lines

    def record(self, line, kper):
        """Word actions for the ATS record of stress period kper."""
        kp = kper + 1
        n = self.f.n
        self.record_lines.append(n)
        if not line:
            raise ValueError(
                f"MfUsgOc: end of file before the ATS record of stress period {kp}"
            )
        where = self.where(n, kper, "ATS record")
        if self.fixed:
            # (5F10.3,4I10) read from the line (ATS1RP): DOUBLE values
            line = line.rstrip("\r\n")
            try:
                values = [
                    _fixed_real(line[10 * i : 10 * i + 10], name)
                    for i, name in enumerate(_ATS_WORDS)
                ]
                nptk, npsk, iboot, ibootscale = [
                    _fixed_int(line[50 + 10 * i : 60 + 10 * i], name)
                    for i, name in enumerate(
                        ("NPTIMES", "NPSTPS", "IBOOT", "IBOOTSCALE")
                    )
                ]
            except (ValueError, NotImplementedError) as e:
                text = where + str(e).removeprefix("MfUsgOc: ")
                raise type(e)(text) from None
        else:
            # upper case like the word form loaded from a file
            words = [w.upper() for w in re.split(r"[\s,]+", line.strip()) if w]
            if not words:
                raise NotImplementedError(
                    where + "an empty line: USG-T reads it as an ATS record "
                    "with every value 0, which gives the default DELTAT, "
                    "TMINAT, TMAXAT, TADJAT and TCUTAT (ATS1RP 4240-4244) and "
                    "NPSTPS 0 (MOD(KSTP, 0) in ATS1AD, undefined in Fortran). "
                    "FloPy does not load it (a FloPy limit)"
                )
            if words[0].startswith("#"):
                raise ValueError(
                    where + "a comment that does not start in column 1: USG-T "
                    "stops (it reads '#' as DELTAT; it skips comment lines only "
                    "with '#' in column 1)"
                )
            if len(words) < 5:
                raise NotImplementedError(
                    where + "the ATS record must give DELTAT TMINAT TMAXAT "
                    f"TADJAT TCUTAT (it gives {len(words)} values); USG-T reads "
                    "the missing values as 0, and NPSTPS 0 gives MOD(KSTP, 0) "
                    "in ATS1AD (undefined in Fortran)"
                )
            ints = []
            for name, w in zip(
                ("NPTIMES", "NPSTPS", "IBOOT", "IBOOTSCALE"), words[5:9]
            ):
                if w.startswith("#"):
                    raise ValueError(
                        where + f"after {5 + len(ints)} values, the comment "
                        f"'#': USG-T stops (it reads '#' as {name})"
                    )
                if re.fullmatch(r"[+-]?\d{1,29}", w) is None:
                    raise ValueError(
                        where + f"{name} {w!r} is not an integer FloPy reads"
                    )
                ints.append(int(w))
            nptk, npsk, iboot, ibootscale = (ints + [0] * 4)[:4]
            values = words[:5]
            for name, value in zip(_ATS_WORDS, values):
                try:
                    _ats_real(value, name)
                except ValueError:
                    if _REAL_WORD.match(value) and len(value) <= 30:
                        raise NotImplementedError(
                            where + f"{name} {value!r} is beyond the REAL range "
                            "FloPy writes back (a FloPy limit)"
                        ) from None
                    raise ValueError(
                        where + f"{name} {value!r} is not a REAL number FloPy reads"
                    ) from None
        on = nptk > 0
        if on and self.nptimes <= 0:
            raise NotImplementedError(
                where + f"NPTIMES {nptk}, but the first line gives no NPTIMES "
                "and TIMOT: USG-T reads TIMOT, which it did not allocate (it "
                "crashes)"
            )
        if on and nptk != self.nptimes and (self.ff or self.itrnsp == 2):
            if self.ff:
                how = (
                    f"with {self.ff} USG-T reads TIMOT up to the record NPTIMES "
                    f"({nptk}) while it fast-forwards"
                )
            else:
                how = (
                    "with ITRNSP 2 USG-T reads the heads at TIMOT up to the "
                    f"record NPTIMES ({nptk})"
                )
            if nptk < self.nptimes:
                raise NotImplementedError(
                    where + how + "; a record NPTIMES smaller than the one of "
                    f"the first line ({self.nptimes}) can make USG-T compute a "
                    "negative time step (it then ends the run there, still "
                    "with normal termination)"
                )
            # larger: the TIMOT loops stop at TIMOT(NPTIMES+1) = 1.0E20
            self.limit = True
        if npsk == 0 and self.npstps0 is None:
            self.npstps0 = (n, kper)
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
                # USG-T uses the DOUBLE value; the word form gives REAL ones
                self.limit = True
                text[name] = repr(value)
            else:
                text[name] = _stofrac_word(value).upper()
        if self.steady[kper]:
            # DELTAT = PERLEN; a value at or above PERLEN is cut to PERLEN
            up = np.nextafter(np.float32(self.perlen[kper]), np.float32(np.inf))
            text["DELTAT"] = _stofrac_word(up).upper()
        elif on:
            if kp > self.nptimes + 1:
                raise NotImplementedError(
                    where + "the first time step of this transient period reads "
                    f"TIMOT({kp}), beyond NPTIMES+1 = {self.nptimes + 1} values "
                    "of TIMOT: USG-T reads outside TIMOT (it computes a negative "
                    "time step and ends the run there, still with normal "
                    "termination)"
                )
            cap = self.timot[1] if kp == 1 else self.timot[kp] - self.timot[kp - 1]
            if _ats_real(text["DELTAT"], "DELTAT") > cap:
                if float(np.float32(cap)) != cap:
                    # USG-T caps DELTAT to a value that is not a REAL
                    self.limit = True
                    text["DELTAT"] = repr(cap)
                else:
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

    def flags(self, kper, incode, icbcfl, n):
        """Check the flags of stress period kper (line n) before they are
        used."""
        if incode < 0 and self.head is None:
            raise NotImplementedError(
                self.where(n, kper, "flags") + "INCODE < 0 reuses IOFLG, which "
                "USG-T has not set before (undefined output)"
            )
        if icbcfl == 2:
            if self.cbc_before:
                # USG-T writes the earlier budget non-compact and the later
                # ones compact; the word form cannot represent it
                self.limit = True
            self.compact = True
        elif icbcfl != 0 and not self.compact and not self.cbc_before:
            self.cbc_before = icbcfl

    def fixed_ints(self, n, per_line, name, kper, part):
        """_fixed_ints with the first line of the values in the message."""
        first = self.f.n + 1
        try:
            return _fixed_ints(self.f, n, per_line, name)
        except ValueError as e:
            if self.f.n < first:
                raise
            text = str(e).removeprefix("MfUsgOc: ")
            raise ValueError(self.where(first, kper, part) + text) from None

    def flag_values(self, kper):
        """INCODE, IHDDFL, IBUDFL, ICBCFL (and ISPCFL with transport) of a
        fixed-format file ((4I10) or (5I10))."""
        n = 5 if self.itrnsp else 4
        return self.fixed_ints(n, n, "INCODE IHDDFL IBUDFL ICBCFL", kper, "flags")

    def values(self, line, n, name, kper):
        """The n values of a free-format flag or IOFLG line: its leading
        integers, separated by blanks or, with transport, by a comma as
        USG-T reads them (list-directed READ). A line that gives fewer than
        n is rejected."""
        if not line:
            raise ValueError(
                f"MfUsgOc: end of file before the {name} of stress period {kper + 1}"
            )
        where = self.where(self.f.n, kper, name if name == "IOFLG" else "flags")
        if line[:1] == "#":
            raise ValueError(
                where + "a comment line here: USG-T stops (it reads the line "
                f"as the {name}; it skips comment lines only before an ATS "
                "record)"
            )
        if self.itrnsp:
            words = re.split(r"\s*,\s*|\s+", line.strip())
        else:
            words = line.split() or [""]
        ints = []
        for word in words:
            if re.fullmatch(r"[+-]?\d+", word) is None:
                break
            ints.append(word)
        if len(ints) >= n:
            return ints[:n]
        rest = words[len(ints) :]
        k = len(ints)
        reads = (
            f"{'with transport ' if self.itrnsp else ''}USG-T reads {n} integer "
            f"values here; the line gives {k} of the {n}"
        )
        limit = ". FloPy does not load it (a FloPy limit; USG-T reads this line)."
        if rest in ([], [""]):
            raise NotImplementedError(
                where + reads + ", and USG-T reads the rest on the next line. "
                "FloPy does not read values split across lines."
            )
        word = rest[0]
        if re.fullmatch(r"\d+\*\S*", word):
            count = word.split("*")[0]
            raise NotImplementedError(
                where + f"{word!r} is a repeat count: USG-T reads it as {count} "
                f"values of {word.split('*')[1] or 'the earlier value'}{limit}"
            )
        if word.startswith("#"):
            # NotImplementedError with transport, as before
            error = NotImplementedError if self.itrnsp else ValueError
            raise error(
                where + reads + ", then '#': USG-T stops (it reads '#' as a "
                "value, and it is not an integer)."
            )
        if word.startswith("/"):
            raise NotImplementedError(
                where + reads + ", then '/': USG-T keeps the earlier values of "
                "the rest" + limit
            )
        if not word:
            raise NotImplementedError(
                where + reads + ", then an empty value: USG-T keeps the earlier "
                "value" + limit
            )
        if not self.itrnsp:
            raise ValueError(
                where + reads + f", then {word!r}, which FloPy does not read as "
                "an integer (blanks separate the values)"
            )
        raise NotImplementedError(
            where + reads + f", then {word!r}, which FloPy does not read as a value."
        )

    def ioflg(self, incode, kper):
        """IOFLG values of one layer: 4, or 6 with transport. In fixed format
        (4I10) or (6I10) with INCODE = 0 and (5I10) with INCODE > 0, so with
        transport the sixth value is on the next line."""
        n = 6 if self.itrnsp else 4
        if self.fixed:
            per_line = n if incode == 0 else 5
            return self.fixed_ints(n, per_line, "IOFLG", kper, "IOFLG")
        return self.values(self.f.readline(), n, "IOFLG", kper)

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

    def finish(self, kwargs, stress_period_data, ihedun, nlay):
        """Once all ATS records are read: set NPTIMES, TIMOT and NPSTPS of
        the word form and return None, or return the records."""
        on = self.timot_on
        if any(on) and not all(on):
            if self.ff:
                # the TIMOT checks of the word form assume a run from time 0
                self.limit = True
            else:
                try:
                    self._check_nptimes_off()
                except NotImplementedError:
                    self.limit = True
        # the NPSTPS of a steady-state record does not act (ATS1AD outputs
        # every time step of a steady-state period)
        transient = {p[2] for p in self.periods if not p[0]}
        if len(transient) > 1:
            self.limit = True
        saves = any(
            "save head" in t.lower() for v in stress_period_data.values() for t in v
        )
        if self.itrnsp in (2, 4) and ihedun != 0 and not saves:
            # USG-T reads the heads from the head unit of the first line,
            # which the words write only with SAVE HEAD
            self.limit = True
        if self.limit:
            if self.npstps0 is not None:
                n, kper = self.npstps0
                raise NotImplementedError(
                    self.where(n, kper, "ATS record") + "NPSTPS 0: USG-T decides "
                    "the output with MOD(KSTP, NPSTPS) (ATS1AD), which is "
                    "undefined for 0 in Fortran"
                )
            self._check_lag()
            if kwargs.get("npsteps", 0) < 0:
                # USG-T reads NPSTPS < 0 on the first line (glo2basu1.f
                # 1074-1076) and leaves it (1152-1153); each ATS record
                # replaces it (ATS1RP 4235) before its only use (ATS1AD
                # 3266), as it replaces 0
                kwargs["npsteps"] = 0
            return {
                "format": "fixed" if self.fixed else "free",
                "itrnsp": self.itrnsp,
                "nlay": nlay,
                "periods": list(self.records),
            }
        if transient:
            kwargs["npsteps"] = transient.pop()
        else:
            kwargs["npsteps"] = self.npstps.pop() if len(self.npstps) == 1 else 0
        if on and not any(on) and kwargs["nptimes"] > 0:
            # TIMOT is read and checked (PTIMES1RP) but not used
            kwargs["nptimes"] = 0
            kwargs["timot"] = None
        return None

    def _check_lag(self):
        """Raise where USG-T can compute a negative time step because a TIMOT
        is pending behind TOTIM (glo2basu1.f, 2.8.1).

        ATS1AD (3270-3275) outputs at most one TIMOT per time step, the
        first pending one once TOTIM >= TIMOT - TMINAT, and only with
        NPTIMES on; TIMOT passed while NPTIMES is off stay pending. ATS1AJ
        sets the next time step from the converged one (6A-6B: at most
        TADJAT times longer, at most TMAXAT) and, from the third time step
        of a period on (6C, 3426-3430, KSTP > 1 with the KSTP of the step
        just converged, mfusg.f 692), caps it at the pending TIMOT: DELTAT =
        TIMOT(ITIMOT) - TOTIM, negative when that TIMOT is behind TOTIM,
        and USG-T then ends the run (mfusg.f 300-306). A period that ends at
        its first or second time step does not reach the cap (ATS1AJ 7,
        3466-3470), and its pending TIMOT go to the next period.

        For a transient period with NPTIMES on: its first time step is
        DELTAT, capped as ATS1RP does (4249-4252) and by PERLEN; the second
        is taken at its longest (TADJAT, TMAXAT, plus 5 TMINAT for the time
        series and the period end). When the longest second step reaches
        the period end, the period is taken to end there, with the TIMOT
        the two steps output; a second step shorter than the longest (6A
        gives DELT or DELT/TADJAT after slow convergence) is not taken into
        account then. Otherwise, when more TIMOT are reached by the end of
        the second step than the two steps output, the file is rejected
        (wider than needed when the second step is shorter), and if not,
        every TIMOT up to the period end is output, one per capped step. A
        steady-state period is a single time step (ATS1RP 4256) and outputs
        one TIMOT. A first time step cut by ATS1CT is not
        taken into account.

        FASTFORWARD: USG-T skips the periods before the fast-forward one
        (IFAST = 2, mfusg.f 280-286), and GWF2FASTFORWARD moves ITIMOT past
        the TIMOT before the time it reads only when the record of that
        period has NPTIMES on (2765-2774); the TIMOT up to its end are then
        taken as output. FASTFORWARDC alone moves only the TIMOT pointer of
        transport (2970-2976) and sets TOTIM to the time it reads (2985):
        a TIMOT not after the start of the fast-forward period, with
        NPTIMES on there, is rejected; the time read is not known to FloPy,
        so a TIMOT between the start and that time is not checked. With
        ITRNSP 2 USG-T reads the heads in every transient time step
        (mfusg.f 319, 341) and GWF2READHEADS moves ITIMOT past the TIMOT
        before TOTIM (2123-2131): no TIMOT stays pending, and nothing is
        checked."""
        if self.itrnsp == 2:
            return
        timot = self.timot[1:]  # TIMOT(1..NPTIMES) and the sentinel
        done = 0  # TIMOT(1..done) output before the period
        start = 0.0
        skip = max(self.ff_period, self.ffc_period)
        for kper, period in enumerate(self.periods):
            steady, on, _, deltat, tminat, tmaxat, tadjat = period
            end = start + float(np.float32(self.perlen[kper]))
            eps = 1.0e-9 * max(1.0, end)
            pending = timot[done:]

            def reached(time):
                return sum(x - tminat <= time + eps for x in pending)

            n = self.record_lines[kper]
            if kper + 1 < skip:
                pass  # not simulated
            elif kper + 1 == self.ff_period:
                if on:
                    done += reached(end)
            elif kper + 1 == self.ffc_period:
                if on and reached(start):
                    raise NotImplementedError(
                        self.where(n, kper, "ATS record") + f"TIMOT "
                        f"{pending[0]!r} is not after the start of the "
                        "FASTFORWARDC period, which moves only the TIMOT "
                        "pointer of transport: USG-T can then compute a "
                        "negative time step (ATS1AJ) and end the run there, "
                        "still with normal termination"
                    )
            elif on and steady:
                done += min(1, reached(end))
            elif on:
                kp = kper + 1
                cap = timot[0] if kp == 1 else timot[kp - 1] - timot[kp - 2]
                first = min(deltat, cap, end - start)
                end1 = start + first
                if end1 >= end - eps:
                    done += min(1, reached(end))  # a single time step
                else:
                    second = min(tmaxat, first * tadjat)
                    reach = min(end, end1 + second + 5.0 * tminat)
                    out = min(1, reached(end1))
                    out += min(1, reached(reach) - out)
                    if reach >= end - eps:
                        # the period ends at its second time step
                        done += out
                    elif reached(reach) > out:
                        raise NotImplementedError(
                            self.where(n, kper, "ATS record")
                            + f"TIMOT {pending[out]!r} can be pending at the "
                            "end of the second time step of this period (USG-T "
                            "outputs one TIMOT per time step and none while "
                            "NPTIMES is off): USG-T can then compute a negative "
                            "time step (ATS1AJ) and end the run there, still "
                            "with normal termination"
                        )
                    else:
                        done += reached(end)
            start = end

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
        Output every npsteps time steps (NPSTPS); 0 writes no NPSTPS. With
        ats_records it is the NPSTPS of the first line, written there; the
        records give their own NPSTPS.
    timot : sequence of float, optional keyword
        The nptimes output times (TIMOT), increasing by more than 1.0E-10.
        They are written once, after the first line, with their full double
        precision value.
    compact_aux : bool, optional keyword (default is True)
        COMPACT BUDGET is written with AUX (auxiliary data are saved in the
        budget files). False writes COMPACT BUDGET alone; load sets it from
        the file.
    ats_records : dict, optional keyword
        Numeric output control with ATS records, kept as the lines of the
        file (see Notes): "format" ("free" or "fixed"), "itrnsp", "nlay"
        and "periods", one tuple of lines per stress period. ATS is then on
        (atsa = 1) and stress_period_data must be None or the default
        {(0, 0): ["save head"]}, which is taken as none (a ValueError
        otherwise). The head, drawdown and concentration units of the first
        line are the units given in unitnumber.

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
    actions keep their REAL text. Numeric output control with ATS records
    (one ATS record and one set of flags per stress period) loads as words
    when the word form represents it, and otherwise as records
    (ats_records, below). In the word form the record NPTIMES switches TIMOT on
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
    as USG-T reads it (DOUBLE values of the ATS record), and loads as words
    only with ATS values that are exact in single precision (0.1 and 1.0E-5
    load as records). Known limit: when
    the run stops in a period with IHDDFL = 0
    (a steady-state period that does not converge, or a time step
    cut below TMINAT), USG-T sets IHDDFL = 1 (ATS1CT) and prints and saves
    as IOFLG asks the heads and drawdowns from before the failed step
    (ATS1CT restores HOLD), labeled with that step and the time at its
    start, also when INCODE < 0 reuses IOFLG; the word form writes none of
    them. A transient time step that fails and is retried writes nothing.

    Files the word form cannot represent load as records: ats_records
    holds, for each stress period, the lines USG-T reads (the comment lines
    before the ATS record, the record, the flags and IOFLG) as they are in
    the file, without the line end, and stress_period_data is empty. These
    are a TIMOT cap or a fixed-format value that is not a REAL value,
    ICBCFL other than 0 before the first ICBCFL = 2, NPSTPS that changes
    between transient records, NPTIMES off where a TIMOT can be pending or
    act (a check wider than needed, see _check_nptimes_off), a record
    NPTIMES larger than the one of the first line with FASTFORWARD(C) or
    ITRNSP 2, FASTFORWARD(C) with NPTIMES on and off, and ITRNSP 2 or 4
    without SAVE HEAD in any period (the words would lose the head unit
    USG-T reads the heads from). write_file writes the first line from the
    attributes (ihedfm, iddnfm, the units, ATSA, NPTIMES, npsteps,
    FASTFORWARD(C), BOOTSTRAPPING), then TIMOT and the lines of each period
    as they are. It raises ValueError when the model or the attributes no
    longer match the records (NPER, format, ITRNSP, NLAY, atsa 0,
    stress_period_data, a save format or saveibnd of the word form) or when
    load would reject the lines. Set ats_records to None to write
    stress_period_data as words instead. npsteps is the NPSTPS of the first
    line with ats_records and the NPSTPS of the records in the word form.

    Files USG-T does not run as written are rejected on load with the line,
    its stress period and the line as it is in the file: ValueError where
    USG-T stops (a record with a value that is not a number, a comment where
    USG-T reads a record, the flags, IOFLG or TIMOT, a blank line where it
    reads TIMOT, TIMOT that do not increase by more than TMINAT, 1.0E-10
    there), and NotImplementedError where USG-T crashes (NPTIMES in a record
    without TIMOT) or ends the run early with normal termination: a first
    time step beyond NPTIMES+1, a record NPTIMES smaller than the one of the
    first line with FASTFORWARD(C), and TIMOT left pending while NPTIMES is
    off that a time step can pass over (USG-T then computes a negative time
    step and ends the run, see _NumericAts._check_lag; files that load as
    words get no check of pending TIMOT). IHEDUN < 0 with ITRNSP 2 or 4
    raises ValueError (USG-T reads the heads from that unit and stops);
    without them it loads as no head unit (USG-T saves no heads to a unit
    below 1). NPSTPS < 0 on the first line of a file that loads as records
    loads as 0 (each record replaces it before USG-T uses it).
    NotImplementedError also where the output of USG-T is undefined: INCODE
    < 0 in stress period 1 (IOFLG not set), NPSTPS 0 in a file that loads as
    records and a record with fewer than the 5 REAL values (USG-T reads the
    missing values as 0 and evaluates MOD(KSTP,0)). A steady-state record
    with NPTIMES on beyond the last TIMOT loads: USG-T reads TIMOT(KPER)
    beyond NPTIMES there (ATS1RP) and then sets DELTAT to PERLEN.
    NotImplementedError also marks limits of FloPy where USG-T reads the
    file: BOOTSTRAPPING with DPF or DPT, INCODE > 0 with XSECTION and more
    than one layer (USG-T reads one IOFLG line for all layers), a record
    NPTIMES smaller than the one of the first line with ITRNSP 2 (wider than
    needed: files measured with the same results are rejected), a blank line
    where USG-T reads an ATS record (it reads every value as 0), a comma in
    a fixed-format ATS REAL field, a REAL value beyond the REAL range, and,
    in free format, a flag or IOFLG line with fewer leading integers than
    USG-T reads (USG-T goes on reading on the next line; a comment, '/' or
    an empty value after them is not read by FloPy; a full line followed by
    a comment is loaded), and an empty value between commas or a repeat
    count (4*1) among the values USG-T reads. A common NPSTPS of 0 in the
    word form is loaded as no output cadence; in the numeric file USG-T then
    evaluates MOD(KSTP,0) at every step, also for a 0 in a steady-state
    record. The engine tests of such files pass with local macOS arm64
    builds and did not end normally on Linux x86-64; the words FloPy writes
    have no NPSTPS 0 and are compared with a word control on every platform.
    Not checked with the official binary.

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

        # numeric output control with ATS records kept as the lines of the
        # file, written back as they are
        self.ats_records = kwargs.pop("ats_records", None)
        if self.ats_records is not None:
            _check_records_keys(self.ats_records)
            if stress_period_data is not None and stress_period_data != {
                (0, 0): ["save head"]
            }:
                raise ValueError(
                    "MfUsgOc: stress_period_data cannot be given with "
                    "ats_records (numeric output control with ATS records has "
                    "no stress_period_data); give None"
                )
            stress_period_data = {}
        elif stress_period_data is None:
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
        if self.ats_records is not None:
            self.atsa = 1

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

        if self.ats_records is not None:
            # the units of the first numeric line
            self.savehead = unitnumber[1] != 0
            self.saveddn = unitnumber[2] != 0
            self.savespc = unitnumber[5] != 0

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
        text = None
        if self.ats_records is not None:
            text = self._records_text(timot)
        with open(self.fn_path, "w") as f_oc:
            if text is not None:
                f_oc.write(f"{self.heading}\n{text}")
            else:
                self._write(f_oc, ats, timot)

    def _records_text(self, timot):
        """The numeric file of the ATS records: the first line from the
        attributes, TIMOT, and the lines of each stress period as they are.
        ValueError when the attributes or the model no longer match the
        records, or when MfUsgOc.load would reject them."""
        rec = self.ats_records
        model = self.parent
        nlay, nper = model.get_nrow_ncol_nlay_nper()[2:]
        _check_records_keys(rec)
        msg = "MfUsgOc: ats_records "
        if not self.atsa:
            raise ValueError(
                msg + "cannot be written with atsa = 0: numeric output control "
                "with ATS records starts with ATSA"
            )
        if self.stress_period_data:
            raise ValueError(
                msg + "and stress_period_data cannot both be given: numeric "
                "output control with ATS records has no stress_period_data"
            )
        for name, word in (
            ("chedfm", "HEAD SAVE FORMAT"),
            ("cddnfm", "DRAWDOWN SAVE FORMAT"),
            ("cboufm", "IBOUND SAVE FORMAT"),
            ("cspcfm", "CONC SAVE FORMAT"),
        ):
            if getattr(self, name) is not None:
                raise ValueError(
                    msg + f"cannot be written with {name}: numeric output "
                    f"control has no {word}"
                )
        if self.saveibnd:
            raise ValueError(
                msg + "cannot be written with saveibnd: numeric output control "
                "does not save IBOUND"
            )
        periods = rec["periods"]
        if len(periods) != nper:
            raise ValueError(
                msg + f"has {len(periods)} stress periods, but the model has NPER "
                f"{nper}"
            )
        fmt = "free" if model.free_format_input else "fixed"
        if rec["format"] != fmt:
            raise ValueError(
                msg + f"format {rec['format']!r} is not the format of the model "
                f"({fmt!r})"
            )
        if rec["itrnsp"] != model.itrnsp:
            raise ValueError(
                msg + f"ITRNSP {rec['itrnsp']} is not the ITRNSP {model.itrnsp} "
                "of the model"
            )
        if rec["nlay"] != nlay:
            raise ValueError(
                msg + f"NLAY {rec['nlay']} is not the NLAY {nlay} of the model"
            )
        ints = [self.ihedfm, self.iddnfm, self.iuhead, self.iuddn]
        if model.get_package("BCT") is not None:
            # 6 integers with BCT in the name file (glo2basu1.f 1190-1216)
            ints += [self.ispcfm, self.iuspc]
        if fmt == "fixed":
            first = "".join(f"{int(v):10d}" for v in ints)
        else:
            first = "".join(f" {int(v)}" for v in ints)
        first += " ATSA"
        if self.nptimes > 0:
            first += f" NPTIMES {self.nptimes}"
        if self.npsteps > 0:
            first += f" NPSTPS {self.npsteps}"
        ff, boot = self._first_options()
        lines = [first + (f" {ff}" if ff else "") + boot]
        # TIMOT follows the first record once (PTIMES1RP); repr keeps the
        # DOUBLE value
        for i in range(0, len(timot), 10):
            lines.append(" ".join(repr(t) for t in timot[i : i + 10]))
        body = [line for p in periods for line in p]
        # read the lines back as MfUsgOc.load reads them
        f = _Lines(io.StringIO("".join(f"{x}\n" for x in body)), len(lines) + 1)
        words = ["FASTFORWARD"] if self.fastforward else []
        words += ["FASTFORWARDC"] if self.fastforwardc else []
        kwargs = {
            "nptimes": self.nptimes,
            "timot": timot,
            "ispfast": self.ispfast,
            "ispfastc": self.ispfastc,
        }
        try:
            reader = _NumericAts(model, kwargs, words, f)
            spd = {(k, 0): reader.read_period(k, nlay) for k in range(nper)}
            reader.finish(kwargs, spd, self.iuhead, nlay)
            for k, p in enumerate(periods):
                if tuple(p) != reader.records[k]:
                    raise ValueError(
                        f"MfUsgOc: the lines of stress period {k + 1} are not "
                        "the lines USG-T reads for it"
                    )
        except (ValueError, NotImplementedError) as e:
            raise ValueError(
                f"MfUsgOc: the ATS records cannot be written: {e}"
            ) from None
        return "".join(f"{x}\n" for x in lines + body)

    def _first_options(self):
        """FASTFORWARD(C) and BOOTSTRAPPING words of the first line."""
        # BOOTSTRAPPING must sit on the first OC line (USG-T's SGWF2BAS7I
        # parses it there; SGWF2BAS7J rejects it as a standalone record)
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
        return ff, boot

    def _write(self, f_oc, ats, timot):
        f_oc.write(f"{self.heading}\n")

        # write options: BOOTSTRAPPING is appended to the ATSA line or
        # written as line 1
        ff, boot = self._first_options()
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
        # line numbers for the messages
        f = _Lines(f)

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

        nfirst = f.n
        ftext = f.text(nfirst)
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
                f"MfUsgOc: line {nfirst} (first line): {ftext!r}: USG-T "
                f"reads an OC file whose first word is {lnlst[0]} as numeric "
                "output control and stops; start the first line with ATSA"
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
                f"MfUsgOc: numeric OC with ATS records, line {nfirst} (first "
                f"line): {ftext!r}: BOOTSTRAPPING with "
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
                ntimot = f.n + 1
                kwargs["timot"] = _read_timot(f, kwargs["nptimes"])
                _check_timot_order(f, ntimot, kwargs["timot"])
            if kwargs["atsa"]:
                if ihedun < 0 and model.itrnsp in (2, 4):
                    # USG-T reads the heads from IHEDUN (glo2basu1.f 2032);
                    # without ITRNSP 2 or 4 a unit below 1 saves no heads
                    # (gwf2basu1.f 1196), as 0
                    raise ValueError(
                        f"MfUsgOc: numeric OC with ATS records, line {nfirst} "
                        f"(first line): {ftext!r}: IHEDUN {ihedun} with ITRNSP "
                        f"{model.itrnsp}: USG-T reads the heads from this unit "
                        "and stops"
                    )
                # one ATS record and one set of flags per stress period
                atsconv = _NumericAts(model, kwargs, lnlst, f)
                for iperoc in range(nper):
                    stress_period_data[iperoc, 0] = atsconv.read_period(iperoc, nlay)
                records = atsconv.finish(kwargs, stress_period_data, ihedun, nlay)
                if records is not None:
                    # the word form cannot represent the file: keep its lines
                    stress_period_data = None
                    kwargs["ats_records"] = records
                elif atsconv.compact:
                    compact = True
                    kwargs["compact_aux"] = False
            else:
                numflags = _NumericFlags(model, kwargs)
                # Item 3 is read for each time step
                for iperoc in range(nper):
                    for itsoc in range(nstp[iperoc]):
                        if numflags.skipped(iperoc, itsoc):
                            # USG-T reads no record up to the fast-forward step
                            continue
                        lines = []
                        line = f.readline()
                        lnlst = line.strip().split()
                        incode, ihddfl = int(lnlst[0]), int(lnlst[1])
                        ibudfl, icbcfl = int(lnlst[2]), int(lnlst[3])
                        ispcfl = type_from_iterable(lnlst, index=4)
                        numflags.flags(iperoc, itsoc, incode, ihddfl, icbcfl, ispcfl)
                        # set print and save budget flags
                        if ibudfl != 0:
                            lines.append("PRINT BUDGET")
                        if icbcfl != 0:
                            lines.append("SAVE BUDGET")
                        if incode < 0:
                            # USG-T reuses IOFLG; the other flags are read
                            lines += numflags.actions(ihddfl, ispcfl)
                            stress_period_data[iperoc, itsoc] = list(lines)
                            continue
                        nbud = len(lines)
                        rows = [
                            f.readline().strip().split()
                            for _ in range(nlay if incode > 0 else 1)
                        ]
                        lines += _ioflg_actions(rows, incode > 0)
                        lines[nbud:] = numflags.actions(ihddfl, ispcfl, lines[nbud:])
                        stress_period_data[iperoc, itsoc] = list(lines)
                if numflags.compact:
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
