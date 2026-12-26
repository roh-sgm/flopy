"""
mfusgsms module.  This is the solver for MODFLOW-USG.

Contains the MfUsgSms class. Note that the user can access
the MfUsgSms class as `flopy.mfusg.MfUsgSms`.
"""

import re
import warnings

import numpy as np

from ..pakbase import Package
from ..utils.flopy_io import line_parse
from .mfusg import MfUsg
from .mfusgdis import _real32, _stofrac_from_word, _stofrac_word

# The REAL reading/writing helpers of the DIS stress-period records (mfusgdis)
# are reused: they follow URWORD (E/D/Q exponents, words of at most 30
# characters, correctly rounded single precision) and write the shortest text
# that USG-T reads as the same REAL.

# SMS option words of record 1b (SMS7U1AR, glo2sms-u1.f): read with URWORD,
# so in any case; TRUNCATEDNEWTONCUTOFF is followed by a REAL.
_SMS_OPTIONS = (
    "SOLVEACTIVE",
    "DAMPBOT",
    "SHIFT",
    "TRUNCATEDNEWTON",
    "TRUNCATEDNEWTONCUTOFF",
    "STRESSPERIODSETTINGS",
)

# Words of the PERIOD blocks, in the order SMS_PERSP_READ checks them
# (glo2sms-u1.f:477-510); the three INTEGER ones are rounded with NINT when
# applied (SMS_PERSP_APPLY, :563, :573, :578).
_SPS_WORDS = (
    "HCLOSE",
    "HICLOSE",
    "MXITER",
    "ITER1",
    "THETA",
    "AKAPPA",
    "GAMMA",
    "AMOMENTUM",
    "NUMTRACK",
    "BTOL",
    "BREDUC",
    "RESLIM",
    "TRUNCATEDNEWTONCUTOFF",
    "RCLOSE",
)
_SPS_INTEGER = ("MXITER", "ITER1", "NUMTRACK")


def _real(word, name):
    """REAL value of a word of an SMS file as USG-T reads it."""
    try:
        return _stofrac_from_word(word, 0)
    except ValueError:
        raise ValueError(
            f"MfUsgSms: {name} {word!r} is not a finite REAL number USG-T can "
            "read (or it is beyond the REAL range)"
        )


def _check_real(value, name):
    """A finite value within the REAL range, before the file is opened."""
    if isinstance(value, (bool, np.bool_, str, bytes)) or value is None:
        raise ValueError(f"MfUsgSms: {name} must be a number, got {value!r}")
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"MfUsgSms: {name} must be a number, got {value!r}")
    except OverflowError:
        raise ValueError(f"MfUsgSms: {name}={value} is beyond the REAL range")
    if not np.isfinite(x) or _real32(x) is None:
        raise ValueError(f"MfUsgSms: {name}={x} is not a finite REAL value")
    return x


def _scan_options(words):
    """Option words of record 1b after LINMETH, read like SMS7U1AR.

    ``words`` are split like URWORD (spaces, tabs, commas) and compared in
    upper case. TRUNCATEDNEWTONCUTOFF takes the next word as a REAL (every
    occurrence is checked; a missing word is read as 0.0, another word stops
    USG-T), SOLVEROUTPUTFILE takes the next word as its unit, other words
    are ignored like in USG-T. Returns the (option, value) pairs in their
    order, duplicates included.
    """
    words = [w.upper() for w in words]
    found = []
    i = 0
    while i < len(words):
        word = words[i]
        i += 1
        if word in ("TRUNCATEDNEWTONCUTOFF", "SOLVEROUTPUTFILE"):
            value = 0.0 if word == "TRUNCATEDNEWTONCUTOFF" else ""
            if i < len(words):
                value = words[i]
                if word == "TRUNCATEDNEWTONCUTOFF":
                    value = _real(value, word)
                i += 1
            found.append((word, value))
        elif word in _SMS_OPTIONS:
            found.append((word, None))
    return found


def _real_text(value):
    """9.2e when it keeps the single-precision value, else the shortest
    text that USG-T reads as np.float32(value)."""
    text = f"{value:9.2e}"
    if np.float32(float(text)) == np.float32(value):
        return text
    return f"{_stofrac_word(value):>9s}"


def _words(line):
    """Words of a line split like URWORD: spaces, tabs and commas."""
    return line.replace(",", " ").replace("\t", " ").split()


_AZ = str.maketrans("abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def _upper_az(word):
    """Upper case of a-z only, as URWORD does (not other letters)."""
    return word.translate(_AZ)


def _urwords(line):
    """Words of a line as URWORD takes them (utl7u1.f:50-87): separated by
    spaces, commas and tabs; a word that starts with an apostrophe ends at
    the next apostrophe (or the end of the line) and may hold spaces and
    commas. Only a-z are put in upper case (NCODE 1), and trailing blanks
    are dropped, as the Fortran comparison ignores them."""
    line = line.rstrip("\r\n")
    words, i, n = [], 0, len(line)
    while i < n:
        if line[i] in " ,\t":
            i += 1
        elif line[i] == "'":
            j = line.find("'", i + 1)
            j = n if j < 0 else j
            words.append(_upper_az(line[i + 1 : j].rstrip(" ")))
            i = j + 1
        else:
            j = i
            while j < n and line[j] not in " ,\t":
                j += 1
            words.append(_upper_az(line[i:j]))
            i = j
    return words


def _blank(line):
    """True for a line USG-T skips as blank: spaces only (LEN_TRIM 0); the
    line end is not part of it. Tabs and commas are not blank."""
    return not line.rstrip("\r\n").strip(" ")


def _nint(value):
    """Fortran NINT of the REAL USG-T reads for value (half away from 0)."""
    x = float(np.float32(value))
    return int(np.copysign(np.floor(abs(x) + 0.5), x))


def _check_sps_value(word, value, iper):
    """Checks of a PERIOD block value shared by load and write_file:
    ValueError for an INTEGER word outside INTEGER after NINT (G6) and for
    MXITER <= 0 (G5); UserWarning for ITER1 <= 0 (G7) and for HICLOSE or
    RCLOSE <= 0 (G8)."""
    where = f"MfUsgSms: {word} {value} in PERIOD {iper}"
    if word in _SPS_INTEGER:
        n = _nint(value)
        if not -(2**31) <= n <= 2**31 - 1:
            raise ValueError(
                f"{where} is {n} as USG-T reads it (single-precision REAL "
                "rounded with NINT), outside the INTEGER range"
            )
        if word == "MXITER" and n <= 0:
            raise ValueError(
                f"{where} is {n} after NINT: USG-T makes no outer iteration "
                "and ends without solving that stress period"
            )
        if word == "ITER1" and n <= 0:
            warnings.warn(
                f"{where} is {n} after NINT: PCGU and IMS ignore it and keep "
                "their ITER1; XMD uses it and makes no inner iteration"
            )
    elif word in ("HICLOSE", "RCLOSE") and np.float32(value) <= 0:
        warnings.warn(
            f"{where} is <= 0 as the REAL USG-T reads: PCGU and IMS ignore "
            "it and keep their own value; XMD uses it"
        )


# range of the 4-byte INTEGER fields of the IMS line
_INT4 = (-(2**31), 2**31 - 1)

# attributes of the 8 fields of the IMS line, in their order: ACCEL ISCL
# IORD RCLOSE RELAX LEVEL DROPTOL NORTH
_IMS_ATTRIBUTES = (
    "clin",
    "iscl",
    "iord",
    "rclosepcgu",
    "relaxpcgu",
    "level",
    "epsrn",
    "north",
)


def _ims_values(clin, iscl, iord, rclose, relax, level, epsrn, north):
    """Checks of the 8 fields of the IMS line (LINMETH 5 without a preset)
    shared by load and write_file: ValueError for an ACCEL other than CG or
    BCGS, an INTEGER field that is not an int or is outside the 4-byte
    INTEGER range (USG-T stops), a REAL that is not finite or
    beyond the REAL range, and the values with which USG-T stops (IMS SETUP
    FAILURE): ISCL > 2, IORD > 2, NORTH < 0, RCLOSE == 0, RELAX < 0 or > 1.
    Negative ISCL and IORD (used as 0) and a negative RCLOSE run."""
    if not isinstance(clin, str) or clin.upper() not in ("CG", "BCGS"):
        raise ValueError(
            f"MfUsgSms: ACCEL (clin) {clin!r} of the IMS line must be CG or BCGS"
        )
    ints = {"ISCL": iscl, "IORD": iord, "LEVEL": level, "NORTH": north}
    for name, value in ints.items():
        if not isinstance(value, (int, np.integer)) or isinstance(
            value, (bool, np.bool_)
        ):
            raise ValueError(
                f"MfUsgSms: {name} ({name.lower()}) of the IMS line must be an "
                f"integer, got {value!r}"
            )
        if not _INT4[0] <= value <= _INT4[1]:
            raise ValueError(
                f"MfUsgSms: {name} ({name.lower()}) {value} of the IMS line is "
                "outside the 4-byte INTEGER range (-2147483648 to 2147483647): "
                "USG-T stops with ERROR CONVERTING"
            )
    rclose = _check_real(rclose, "RCLOSE (rclosepcgu)")
    relax = _check_real(relax, "RELAX (relaxpcgu)")
    _check_real(epsrn, "DROPTOL (epsrn)")
    stops = (
        (iscl > 2, f"ISCL (iscl) {iscl} is above 2"),
        (iord > 2, f"IORD (iord) {iord} is above 2"),
        (north < 0, f"NORTH (north) {north} is below 0"),
        (np.float32(rclose) == 0, f"RCLOSE (rclosepcgu) {rclose} is 0"),
        (np.float32(relax) < 0, f"RELAX (relaxpcgu) {relax} is below 0"),
        (np.float32(relax) > 1, f"RELAX (relaxpcgu) {relax} is above 1"),
    )
    for wrong, text in stops:
        if wrong:
            raise ValueError(f"MfUsgSms: {text}: USG-T stops with IMS SETUP FAILURE")


def _read_ims_line(readline):
    """IMS line read like IMS7U1AR (LINMETH 5 without a preset): URDCOM
    skips lines with '#' in column 1, then 8 URWORD fields ACCEL ISCL IORD
    RCLOSE RELAX LEVEL DROPTOL NORTH; a missing field is 0 (or 0.0) and a
    field that is not a number stops USG-T. Returns the values in the order
    of _ims_values, checked by it."""
    line = readline()
    while line and line[0] == "#":
        line = readline()
    if not line:
        raise ValueError(
            "MfUsgSms.load: the file ends before the IMS line of LINMETH 5 "
            "(ACCEL ISCL IORD RCLOSE RELAX LEVEL DROPTOL NORTH)"
        )
    words = _urwords(line)
    if _unclosed_quote(line) and 1 <= len(words) - 1 <= 7:
        raise ValueError(
            f"MfUsgSms.load: field {len(words)} of the IMS line starts with an "
            "apostrophe that is not closed: USG-T reads it up to the end of "
            "the line and stops with ERROR CONVERTING"
        )
    if not words:
        raise ValueError(
            "MfUsgSms.load: the IMS line of LINMETH 5 is blank (as FloPy wrote "
            "it before): USG-T reads RCLOSE 0 and stops with IMS SETUP "
            "FAILURE. Write the 8-field IMS line ACCEL ISCL IORD RCLOSE RELAX "
            "LEVEL DROPTOL NORTH (for example: BCGS 0 0 0.1 1.0 7 0.001 2) or "
            "use a preset (SIMPLE, MODERATE or COMPLEX) in record 1a"
        )
    if len(words) > 8:
        warnings.warn(
            f"MfUsgSms.load: the IMS line has {len(words)} words; USG-T reads "
            "the first 8 (ACCEL ISCL IORD RCLOSE RELAX LEVEL DROPTOL NORTH, "
            "not the 9 fields of MODFLOW 6) and FloPy keeps the same 8"
        )
    words = (words + [""] * 8)[:8]
    accel = words[0]
    clin = "BCGS" if accel[:4] == "BCGS" else "CG"
    if accel not in ("CG", "BCGS"):
        warnings.warn(
            f"MfUsgSms.load: ACCEL {accel!r} of the IMS line is read by USG-T "
            f"as {clin} (BCGS when it starts with BCGS, else CG); FloPy keeps "
            f"{clin}"
        )
    values = [clin]
    for k, name in enumerate(("ISCL", "IORD"), start=1):
        values.append(_ims_int(words[k], name))
    values.append(_ims_real(words[3], "RCLOSE"))
    values.append(_ims_real(words[4], "RELAX"))
    values.append(_ims_int(words[5], "LEVEL"))
    values.append(_ims_real(words[6], "DROPTOL"))
    values.append(_ims_int(words[7], "NORTH"))
    _ims_values(*values)
    return values


def _unclosed_quote(line):
    """True when the last word of the line starts with an apostrophe that
    is not closed (split as in _urwords)."""
    line = line.rstrip("\r\n")
    i, n = 0, len(line)
    while i < n:
        if line[i] in " ,\t":
            i += 1
        elif line[i] == "'":
            j = line.find("'", i + 1)
            if j < 0:
                return True
            i = j + 1
        else:
            while i < n and line[i] not in " ,\t":
                i += 1
    return False


def _ims_int(word, name):
    """INTEGER field of the IMS line (a missing word is 0)."""
    if not word:
        return 0
    if word != word.lstrip(" ") and re.fullmatch(r"[+-]?[0-9]+", word.lstrip(" ")):
        raise ValueError(
            f"MfUsgSms.load: {name} {word!r} of the IMS line has blanks before "
            "the number inside apostrophes: USG-T reads it, FloPy does not "
            "(write the number without them)"
        )
    # sign and ASCII digits, at most 30 characters, within INTEGER*4:
    # USG-T stops on 1.0 or on a longer word (ERROR CONVERTING)
    if len(word) > 30 or not re.fullmatch(r"[+-]?[0-9]+", word):
        raise ValueError(
            f"MfUsgSms.load: {name} {word!r} of the IMS line is not an INTEGER "
            "of sign and digits with at most 30 characters (USG-T stops with "
            "ERROR CONVERTING)"
        )
    value = int(word)
    if not _INT4[0] <= value <= _INT4[1]:
        raise ValueError(
            f"MfUsgSms.load: {name} {word!r} of the IMS line is outside the "
            "4-byte INTEGER range (-2147483648 to 2147483647): USG-T stops "
            "with ERROR CONVERTING"
        )
    return value


def _ims_real(word, name):
    """REAL field of the IMS line (a missing word is 0.0)."""
    try:
        return _stofrac_from_word(word or "0", 0)
    except ValueError:
        raise ValueError(
            f"MfUsgSms.load: {name} {word!r} of the IMS line is not a finite "
            "number within the REAL range as FloPy reads it. USG-T stops with "
            "ERROR CONVERTING on most such words; it reads Infinity, a value "
            "beyond the REAL range and a number with blanks before it inside "
            "apostrophes, which FloPy does not"
        )


def _read_periods(readline, nline, nper):
    """PERIOD blocks read like SMS_PERSP_READ (glo2sms-u1.f:451-517).

    ``readline`` reads the next line and counts it in ``nline[0]``. Blank
    lines (spaces only: LEN_TRIM 0, :453 and :471) and lines whose first
    word starts with '#' are skipped. A line of tabs or commas is not blank
    for USG-T and has no word. The first other line that is not BEGIN ends
    the reading (USG-T ignores it and the rest of the file): a UserWarning
    names it. Inside a block a line with no word stops USG-T (UNKNOWN
    KEYWORD): ValueError. BEGIN, END and the words are compared with only
    a-z in upper case, like URWORD. Returns {kper: {WORD: value}} with
    zero-based kper; a value is an int when its text is an integer.
    """
    settings = {}
    while True:
        line = readline()
        if not line:
            return settings
        if _blank(line):
            continue
        words = _words(line)
        if words and words[0].startswith("#"):
            continue
        if not words or _upper_az(words[0]) != "BEGIN":
            text = line.strip() or line.rstrip("\r\n")
            warnings.warn(
                f"MfUsgSms.load: line {nline[0]} {text!r} is not a "
                "BEGIN line: USG-T stops reading the PERIOD blocks there and "
                "ignores that line and the rest of the file. FloPy reads the "
                "same: what follows is not kept and is not written again"
            )
            return settings
        # the word after BEGIN is not checked by USG-T (:458)
        text = words[2] if len(words) > 2 else "0"
        # sign and ASCII digits (Python int() also reads 1_0 and digits of
        # other scripts, which stop USG-T)
        if not re.fullmatch(r"[+-]?[0-9]+", text):
            raise ValueError(
                f"MfUsgSms.load: line {nline[0]}: the PERIOD number {text!r} "
                "is not an INTEGER (USG-T stops)"
            )
        iper = int(text)
        if iper < 1 or (nper > 0 and iper > nper):
            raise ValueError(
                f"MfUsgSms.load: line {nline[0]}: PERIOD {iper} is out of "
                f"range 1 to NPER={nper} (USG-T stops)"
            )
        block = settings.setdefault(iper - 1, {})
        while True:
            line = readline()
            if not line:
                return settings
            if _blank(line):
                continue
            words = _words(line)
            if not words:
                text = line.rstrip("\r\n")
                raise ValueError(
                    f"MfUsgSms.load: line {nline[0]} {text!r} has no word: only "
                    "a line of spaces is blank for USG-T, which stops with "
                    "UNKNOWN KEYWORD"
                )
            if words[0].startswith("#"):
                continue
            word = _upper_az(words[0])
            if word == "END":
                break
            if word not in _SPS_WORDS:
                raise ValueError(
                    f"MfUsgSms.load: line {nline[0]}: {word} is not a word of "
                    f"a PERIOD block (USG-T stops): {', '.join(_SPS_WORDS)}"
                )
            if len(words) < 2:
                # USG-T reads a missing value as 0.0 without a message
                raise ValueError(
                    f"MfUsgSms.load: line {nline[0]}: {word} has no value "
                    "(USG-T would read 0.0 without a message)"
                )
            value = _real(words[1], word)
            if re.fullmatch(r"[+-]?\d+", words[1]):
                value = int(words[1])
            _check_sps_value(word, value, iper)
            block[word] = value


class MfUsgSms(Package):
    """
    MODFLOW Sms Package Class.

    Parameters
    ----------
    model : model object
        The model object (of type :class:`flopy.modflow.mf.Modflow`) to which
        this package will be added.
    hclose : float
        is the head change criterion for convergence of the outer (nonlinear)
        iterations, in units of length. When the maximum absolute value of the
        head change at all nodes during an iteration is less than or equal to
        HCLOSE, iteration stops. Commonly, HCLOSE equals 0.01.
    hiclose : float
        is the head change criterion for convergence of the inner (linear)
        iterations, in units of length. When the maximum absolute value of the
        head change at all nodes during an iteration is less than or equal to
        HICLOSE, the matrix solver assumes convergence. Commonly, HICLOSE is
        set an order of magnitude less than HCLOSE.
    mxiter : int
        is the maximum number of outer (nonlinear) iterations -- that is,
        calls to the solution routine. For a linear problem MXITER should be 1.
    iter1 : int
        is the maximum number of inner (linear) iterations. The number
        typically depends on the characteristics of the matrix solution
        scheme being used. For nonlinear problems, ITER1 usually ranges
        from 60 to 600; a value of 100 will be sufficient for most linear
        problems.
    iprsms : int
        is a flag that controls printing of convergence information from the
        solver: 0 is print nothing; 1 is print only the total number of
        iterations and nonlinear residual reduction summaries;  2 is print
        matrix solver information in addition to above.
    nonlinmeth : int
        is a flag that controls the nonlinear solution method and under-
        relaxation schemes. 0 is Picard iteration scheme is used without any
        under-relaxation schemes involved. > 0 is Newton-Raphson iteration
        scheme is used with under-relaxation. Note that the Newton-Raphson
        linearization scheme is available only for the upstream weighted
        solution scheme of the BCF and LPF packages. < 0 is Picard iteration
        scheme is used with under-relaxation. The absolute value of NONLINMETH
        determines the underrelaxation scheme used. 1 or -1, then
        Delta-Bar-Delta under-relaxation is used. 2 or -2 then Cooley
        under-relaxation scheme is used.
        Note that the under-relaxation schemes are used in conjunction with
        gradient based methods, however, experience has indicated that the
        Cooley under-relaxation and damping work well also for the Picard
        scheme with the wet/dry options of MODFLOW.
    linmeth : int
        is a flag that controls the matrix solution method. 1 is the XMD
        solver of Ibaraki (2005). 2 is the unstructured pre-conditioned
        conjugate gradient solver of White and Hughes (2011). 5 is the IMS
        linear solver of USG-T 2.8.1 (ported from MODFLOW 6), configured by
        the IMS line (see Notes) or by a preset.
    theta : float
        is the reduction factor for the learning rate (under-relaxation term)
        of the delta-bar-delta algorithm. The value of THETA is between zero
        and one. If the change in the variable (head) is of opposite sign to
        that of the previous iteration, the under-relaxation term is reduced
        by a factor of THETA. The value usually ranges from 0.3 to 0.9; a
        value of 0.7 works well for most problems.
    akappa : float
        is the increment for the learning rate (under-relaxation term) of the
        delta-bar-delta algorithm. The value of AKAPPA is between zero and
        one. If the change in the variable (head) is of the same sign to that
        of the previous iteration, the under-relaxation term is increased by
        an increment of AKAPPA. The value usually ranges from 0.03 to 0.3; a
        value of 0.1 works well for most problems.
    gamma : float
        is the history or memory term factor of the delta-bar-delta algorithm.
        Gamma is between zero and 1 but cannot be equal to one. When GAMMA is
        zero, only the most recent history (previous iteration value) is
        maintained. As GAMMA is increased, past history of iteration changes
        has greater influence on the memory term.  The memory term is
        maintained as an exponential average of past changes. Retaining some
        past history can overcome granular behavior in the calculated function
        surface and therefore helps to overcome cyclic patterns of
        non-convergence. The value usually ranges from 0.1 to 0.3; a value of
        0.2 works well for most problems.
    amomentum : float
        is the fraction of past history changes that is added as a momentum
        term to the step change for a nonlinear iteration. The value of
        AMOMENTUM is between zero and one. A large momentum term should only
        be used when small learning rates are expected. Small amounts of the
        momentum term help convergence. The value usually ranges from 0.0001
        to 0.1; a value of 0.001 works well for most problems.
    numtrack : int
        is the maximum number of backtracking iterations allowed for residual
        reduction computations. If NUMTRACK = 0 then the backtracking
        iterations are omitted. The value usually ranges from 2 to 20; a
        value of 10 works well for most problems.
    numtrack : int
        is the maximum number of backtracking iterations allowed for residual
        reduction computations. If NUMTRACK = 0 then the backtracking
        iterations are omitted. The value usually ranges from 2 to 20; a
        value of 10 works well for most problems.
    btol : float
        is the tolerance for residual change that is allowed for residual
        reduction computations. BTOL should not be less than one to avoid
        getting stuck in local minima. A large value serves to check for
        extreme residual increases, while a low value serves to control
        step size more severely. The value usually ranges from 1.0 to 1e6 ; a
        value of 1e4 works well for most problems but lower values like 1.1
        may be required for harder problems.
    breduce : float
        is the reduction in step size used for residual reduction
        computations. The value of BREDUC is between zero and one. The value
        usually ranges from 0.1 to 0.3; a value of 0.2 works well for most
        problems.
    reslim : float
        is the limit to which the residual is reduced with backtracking.
        If the residual is smaller than RESLIM, then further backtracking is
        not performed. A value of 100 is suitable for large problems and
        residual reduction to smaller values may only slow down computations.
    iacl : int
        is the flag for choosing the acceleration method. 0 is Conjugate
        Gradient; select this option if the matrix is symmetric. 1 is
        ORTHOMIN. 2 is BiCGSTAB.
        Not used with IMS (LINMETH 5).
    norder : int
        is the flag for choosing the ordering scheme.
        0 is original ordering
        1 is reverse Cuthill McKee ordering
        2 is Minimum degree ordering
        Not used with IMS (LINMETH 5).
    level : int
        is the level of fill for ILU decomposition. Higher levels of fill
        provide more robustness but also require more memory. For optimal
        performance, it is suggested that a large level of fill be applied
        (7 or 8) with use of drop tolerance. With IMS it is LEVEL, the
        number of levels of fill of the ILUT preconditioner: LEVEL > 0 or
        DROPTOL > 0 selects ILUT.
    north : int
        is the number of orthogonalizations for the ORTHOMIN acceleration
        scheme. A number between 4 and 10 is appropriate. Small values require
        less storage but more iteration may be required. This number should
        equal 2 for the other acceleration methods. With IMS it is NORTH,
        the number of orthogonalizations (must be >= 0).
    iredsys : int
        is the index for creating a reduced system of equations using the
        red-black ordering scheme.
        0 is do not create reduced system
        1 is create reduced system using red-black ordering
        Not used with IMS (LINMETH 5).
    rrctol : float
        is a residual tolerance criterion for convergence. The root mean
        squared residual of the matrix solution is evaluated against this
        number to determine convergence. The solver assumes convergence if
        either HICLOSE (the absolute head tolerance value for the solver) or
        RRCTOL is achieved. Note that a value of zero ignores residual
        tolerance in favor of the absolute tolerance (HICLOSE) for closure of
        the matrix solver.
        Not used with IMS (LINMETH 5).
    idroptol : int
        is the flag to perform drop tolerance.
        0 is do not perform drop tolerance
        1 is perform drop tolerance
        Not used with IMS (LINMETH 5).
    epsrn : float
        is the drop tolerance value. A value of 1e-3 works well for most
        problems. With IMS it is DROPTOL: a value > 0 selects the ILUT
        preconditioner without idroptol (the default 1e-3 does).
    clin : string
        an option keyword that defines the linear acceleration method used by
        the PCGU solver.
        CLIN is "CG", then preconditioned conjugate gradient method.
        CLIN is "BCGS", then preconditioned bi-conjugate gradient stabilized
        method. With IMS it is ACCEL (CG or BCGS, any case).
    ipc : int
        an integer value that defines the preconditioner.
        IPC = 0, No preconditioning.
        IPC = 1, Jacobi preconditioning.
        IPC = 2, ILU(0) preconditioning.
        IPC = 3, MILU(0) preconditioning (default).
        Not used with IMS (LINMETH 5).
    iscl : int
        is the flag for choosing the matrix scaling approach used.
        0 is no matrix scaling applied
        1 is symmetric matrix scaling using the scaling method by the POLCG
        preconditioner in Hill (1992).
        2 is symmetric matrix scaling using the l2 norm of each row of
        A (DR) and the l2 norm of each row of DRA.
        Also ISCL of IMS (at most 2; a negative value is used as 0).
    iord : int
        is the flag for choosing the matrix reordering approach used.
        0 = original ordering
        1 = reverse Cuthill McKee ordering
        2 = minimum degree ordering
        Also IORD of IMS (at most 2; a negative value is used as 0).
    rclosepcgu : float
        a real value that defines the flow residual tolerance for convergence
        of the PCGU linear solver. This value represents the maximum allowable
        residual at any single node. Value is in units of length cubed per
        time, and must be consistent with MODFLOW-USG length and time units.
        Usually a value of 1.0x10-1 is sufficient for the flow-residual
        criteria when meters and seconds are the defined MODFLOW-USG length
        and time. With IMS it is INNER_RCLOSE (must not be 0).
    relaxpcgu : float
        a real value that defines the relaxation factor used by the MILU(0)
        preconditioner. RELAXPCGU is unitless and should be greater than or
        equal to 0.0 and less than or equal to 1.0. RELAXPCGU values of about
        1.0 are commonly used, and experience suggests that convergence can
        be optimized in some cases with RELAXPCGU values of 0.97. A RELAXPCGU
        value of 0.0 will result in ILU(0) preconditioning. RELAXPCGU is only
        specified if IPC=3. If RELAXPCGU is not specified and IPC=3, then a
        default value of 0.97 will be assigned to RELAXPCGU. With IMS it is
        RELAX (from 0.0 to 1.0).
    extension : str, optional
        File extension (default is 'sms'.
    unitnumber : int, optional
        FORTRAN unit number for this package (default is None).
    filenames : str or list of str
        Filenames to use for the package. If filenames=None the package name
        will be created using the model name and package extension. If a
        single string is passed the package will be set to the string.
        Default is None.
    options : str or list of str, optional
        Preset of record 1a: SIMPLE, MODERATE or COMPLEX. With a preset the
        nonlinear (item 2) and XMD/PCGU parameter records are not written.
    options2 : str or list of str, optional
        Options of record 1b, after LINMETH: SOLVEACTIVE, DAMPBOT, SHIFT,
        TRUNCATEDNEWTON, TRUNCATEDNEWTONCUTOFF value and STRESSPERIODSETTINGS
        (case-insensitive in USG-T).
    stress_period_settings : dict, optional
        Solver settings by stress period, written as the PERIOD blocks of
        the STRESSPERIODSETTINGS option of USG-T 2.8.1:
        ``{kper: {word: value}}`` with zero-based kper (``{1: ...}`` is
        ``BEGIN PERIOD 2``) and the words HCLOSE, HICLOSE, MXITER, ITER1,
        THETA, AKAPPA, GAMMA, AMOMENTUM, NUMTRACK, BTOL, BREDUC, RESLIM,
        TRUNCATEDNEWTONCUTOFF and RCLOSE (any case). USG-T reads every value
        as a single-precision REAL and rounds MXITER, ITER1 and NUMTRACK with
        NINT. A word keeps its value in the next stress periods until another
        block changes it. None (default) writes no blocks and does not add
        the option; the option is still written when STRESSPERIODSETTINGS is
        in options2 (as after loading a file that has it): then None writes
        the option without blocks, like ``{}``. With a dict,
        STRESSPERIODSETTINGS is added to record 1b, before the options of
        options2, when it is not in options2. The Fortran calls the
        option name provisional; it is the one USG-T 2.8.1 reads.

    Attributes
    ----------

    Methods
    -------

    See Also
    --------

    Notes
    -----
    Loading follows SMS7U1AR (USG-T 2.8.1): option words of record 1b are
    read in any case and kept in their order (SHIFT included); other words
    of that record are ignored like in USG-T. SOLVEROUTPUTFILE n is not kept
    (warning: the separate solver output is not written).

    PERIOD blocks (STRESSPERIODSETTINGS) follow SMS_PERSP_READ and
    SMS_PERSP_APPLY of USG-T 2.8.1. They start after the lines USG-T takes
    for the solver records: PCGU reads one line also with a preset (so with
    SIMPLE, MODERATE or COMPLEX and LINMETH 2 a line must come before the
    first block; FloPy writes a blank one), IMS (LINMETH 5) one line without
    a preset. Blank lines (spaces only; a line of tabs or commas is not
    blank for USG-T) and lines whose first word starts with '#' are
    skipped; repeated blocks for a period are merged. STRESSPERIODSETTINGS
    in record 1b in these forms raises ValueError on load: after a comment
    character (#, ;, !), between apostrophes (closed or not, with trailing
    blanks), glued to other text, with letters other than a-z, or after
    SOLVEROUTPUTFILE (USG-T stops). This holds also when the file runs:
    FloPy is stricter than USG-T there so that the blocks are not lost
    without a message; the message says how to fix the file. USG-T
    compares whole words as URWORD takes them, so a longer word or a quoted
    text that holds the word does not turn the option on and loads without
    it. Errors that stop
    USG-T or that it reads without a message as another value (a period out
    of range, an unknown word, a missing value read as 0.0, a value that is
    not a number, MXITER <= 0 or an INTEGER word outside the INTEGER range
    after NINT) raise ValueError, on load and before the file is opened on
    write. The first line that is not BEGIN ends the reading without an
    error in USG-T, which ignores that line and the rest of the file:
    FloPy reads the same and warns, and does not write that part again.
    Warnings name what USG-T does with ITER1 <= 0, HICLOSE <= 0 or
    RCLOSE <= 0 (PCGU and IMS keep their own value, XMD uses it) and with a
    MXITER above the one of record 1b (USG-T uses that one). A
    TRUNCATEDNEWTONCUTOFF <= 0 turns the truncated Newton off for that
    stress period, and a THETA of a block is used as given (USG-T does not
    correct it). Values of words that are not INTEGER are written as REAL
    text, also when given as Python ints. USG-T 2.7 ignores the option and
    the blocks without an error (warning on write). Not handled: record 1b
    beyond column 200 (USG-T reads 200
    columns, glo2sms-u1.f:32 and :157; FloPy does not check it, and the
    option added on write takes 21 more), lines of 400 characters or more (USG-T drops
    column 400, FloPy reads the whole line), words between apostrophes in
    the blocks (a quoted BEGIN is taken as a line that is not BEGIN: FloPy
    warns and drops what USG-T reads; a quoted value raises ValueError)
    and HCLOSE <= 0 in a block (no check).

    IMS (LINMETH 5): without a preset USG-T 2.8.1 reads one free-format line
    after record 2 (lines with '#' in column 1 before it are skipped) with 8
    fields, not the 9 of MODFLOW 6: ACCEL ISCL IORD INNER_RCLOSE RELAX LEVEL
    DROPTOL NORTH, kept in clin, iscl, iord, rclosepcgu, relaxpcgu, level,
    epsrn and north. DVCLOSE is HICLOSE and ITER1 is the ITER1 of record 1b.
    A missing field is 0 (or 0.0); ACCEL is BCGS when it starts with BCGS,
    else CG (warning when it is not CG or BCGS); more than 8 words warn.
    With SIMPLE, MODERATE or COMPLEX no line is read or written. Values
    with which USG-T stops (ISCL or IORD > 2, NORTH < 0, RCLOSE 0, RELAX
    outside 0 to 1, a field that is not a number, an INTEGER field of more
    than 30 characters or outside -2147483648 to 2147483647, a number
    field that starts with an apostrophe that is not closed) raise
    ValueError on load and before the file is opened on write. Limits of
    FloPy: on load it also rejects some words USG-T reads: a number with
    blanks before it inside apostrophes (' 1'), Infinity and a REAL beyond
    the REAL range (1.0E+39). FloPy never writes them. On write clin must
    also be CG or BCGS (any case): USG-T reads any other ACCEL as CG,
    FloPy rejects it. A model built with XMD or PCGU values and changed to
    LINMETH 5 writes those values (level, north, epsrn, iscl, iord, ...)
    for IMS: they are checked the same way. Behaviour change: a file with LINMETH 5,
    no preset and a blank line in place of the IMS line (as FloPy wrote it
    before) no longer loads; USG-T stopped on it. Not checked: CG with an
    asymmetric GNCn (USG-T stops), as for XMD and PCGU; transport forces
    BCGS. USG-T 2.7.0 stops on every file with LINMETH 5 (Incorrect value
    for Linear solution method): warning on write.

    Order with the solver words of the OC file (MfUsgOc): without ATS the
    OC record of a time step is read after that step is solved, so an OC
    value applies from the next time step on, until the start of the next
    stress period, where each word set by a block of that or an earlier
    stress period is applied again (a word no block sets keeps the OC
    value); with ATS the OC is read at the start of the stress period,
    before the SMS settings, and the SMS value wins.
    BTOL, BREDUC and RES_LIM are read and written only when NUMTRACK > 0.
    REAL values accept E, D or Q exponents; they are written with 9.2e when
    that keeps the single-precision value USG-T reads, otherwise with the
    shortest text that does (helpers shared with the DIS stress-period
    records). Missing, non-finite or out-of-range REAL values are rejected
    before the file is opened.

    Examples
    --------

    >>> import flopy
    >>> m = flopy.modflow.Modflow()
    >>> sms = flopy.mfusg.MfUsgSms(m)
    """

    def __init__(
        self,
        model,
        hclose=1e-4,
        hiclose=1e-4,
        mxiter=100,
        iter1=20,
        iprsms=2,
        nonlinmeth=0,
        linmeth=2,
        theta=0.7,
        akappa=0.1,
        gamma=0.2,
        amomentum=0.001,
        numtrack=20,
        btol=1e4,
        breduc=0.2,
        reslim=100.0,
        iacl=2,
        norder=0,
        level=7,
        north=2,
        iredsys=0,
        rrctol=0.0,
        idroptol=0,
        epsrn=1.0e-3,
        clin="bcgs",
        ipc=3,
        iscl=0,
        iord=0,
        rclosepcgu=0.1,
        relaxpcgu=1.0,
        extension="sms",
        options=None,
        options2=None,
        unitnumber=None,
        filenames=None,
        stress_period_settings=None,
    ):
        msg = (
            "Model object must be of type flopy.mfusg.MfUsg\n"
            f"but received type: {type(model)}."
        )
        assert isinstance(model, MfUsg), msg

        # set default unit number of one is not specified
        if unitnumber is None:
            unitnumber = self._defaultunit()

        # call base package constructor
        super().__init__(
            model,
            extension=extension,
            name=self._ftype(),
            unit_number=unitnumber,
            filenames=self._prepare_filenames(filenames),
        )

        self._generate_heading()
        self.hclose = hclose
        self.hiclose = hiclose
        self.mxiter = mxiter
        self.iter1 = iter1
        self.iprsms = iprsms
        self.nonlinmeth = nonlinmeth
        self.linmeth = linmeth
        self.theta = theta
        self.akappa = akappa
        self.gamma = gamma
        self.amomentum = amomentum
        self.numtrack = numtrack
        self.btol = btol
        self.breduc = breduc
        self.reslim = reslim
        self.iacl = iacl
        self.norder = norder
        self.level = level
        self.north = north
        self.iredsys = iredsys
        self.rrctol = rrctol
        self.idroptol = idroptol
        self.epsrn = epsrn

        if clin is None:
            self.clin = "CG"
        else:
            self.clin = clin

        if relaxpcgu is None:
            self.relaxpcgu = 0.97
        else:
            self.relaxpcgu = relaxpcgu

        self.ipc = ipc
        self.iscl = iscl
        self.iord = iord
        self.rclosepcgu = rclosepcgu
        if options is None:
            self.options = []
        else:
            if not isinstance(options, list):
                options = [options]
            self.options = options

        if options2 is None:
            self.options2 = []
        else:
            if not isinstance(options2, list):
                options2 = [options2]
            self.options2 = options2
        self.stress_period_settings = stress_period_settings

        self.parent.add_package(self)
        return

    def write_file(self):
        """
        Write the package file.

        Returns
        -------
        None

        """
        nopt = len(self.options)
        blocks, ims = self._check_before_writing(nopt)
        # the added option goes first: after a TRUNCATEDNEWTONCUTOFF without
        # a value USG-T would read it as the cutoff REAL and stop
        options2 = self.options2
        if blocks is not None and not self._sps_in_options2():
            options2 = ["STRESSPERIODSETTINGS"] + options2
        # record 1b as written, read like load (before the file is opened)
        _scan_options(line_parse(" ".join(str(o) for o in options2)))
        f = open(self.fn_path, "w")
        f.write(f"{self.heading}\n")
        if nopt > 0:
            f.write(" ".join(self.options) + "\n")
        r = _real_text
        f.write(
            f" {r(self.hclose)} {r(self.hiclose)} {self.mxiter:9d} {self.iter1:9d}"
            f" {self.iprsms:9d} {self.nonlinmeth:9d} {self.linmeth:9d} "
        )
        if len(options2) > 0:
            f.write(" ".join(options2))
        f.write("\n")

        if self.nonlinmeth != 0 and nopt == 0:
            line = (
                f" {r(self.theta)} {r(self.akappa)} {r(self.gamma)}"
                f" {r(self.amomentum)} {self.numtrack:9d}"
            )
            # BTOL BREDUC RES_LIM are read only when NUMTRACK > 0
            if self.numtrack > 0:
                line += f" {r(self.btol)} {r(self.breduc)} {r(self.reslim)}"
            f.write(line + "\n")

        if self.linmeth == 1 and nopt == 0:
            f.write(
                f" {self.iacl:9d} {self.norder:9d} {self.level:9d} {self.north:9d}"
                f" {self.iredsys:9d} {r(self.rrctol)} {self.idroptol:9d}"
                f" {r(self.epsrn)}\n"
            )
        if self.linmeth == 2 and nopt == 0:
            f.write(
                f" {self.clin:9s} {self.ipc:9d} {self.iscl:9d} {self.iord:9d}"
                f" {r(self.rclosepcgu)} {r(self.relaxpcgu)}\n"
            )
        # the IMS line (LINMETH 5 without a preset) takes the place of the
        # blank line
        f.write("\n" if ims is None else ims + "\n")
        # PERIOD blocks, read by SMS_PERSP_READ after the records above
        for kper, words in (blocks or {}).items():
            f.write(f"BEGIN PERIOD {kper + 1}\n")
            for word, value in words.items():
                # a REAL word is written as REAL text also for an int (an int
                # of more than 30 characters stops USG-T, URWORD F30.0)
                if word in _SPS_INTEGER and isinstance(value, (int, np.integer)):
                    text = str(int(value))
                else:
                    text = _real_text(value).strip()
                f.write(f"  {word} {text}\n")
            f.write("END PERIOD\n")
        f.close()

    def _sps_in_options2(self):
        """True when options2 holds STRESSPERIODSETTINGS (read like load)."""
        words = line_parse(" ".join(str(o) for o in self.options2))
        return "STRESSPERIODSETTINGS" in [w for w, _ in _scan_options(words)]

    def _check_sps(self):
        """PERIOD blocks to write, checked before the file is opened: None
        without the option, else {kper: {WORD: value}} sorted by period and
        with the words in the order of USG-T. ValueError for guards G1, G2,
        G4, G5, G6 and G9; UserWarning for A1, A2, G7 and G8."""
        for option in self.options:
            if "STRESSPERIODSETTINGS" in [w.upper() for w in _words(str(option))]:
                raise ValueError(
                    "MfUsgSms: STRESSPERIODSETTINGS goes in options2 (record "
                    "1b); in options (record 1a) USG-T does not read it"
                )
        settings = self.stress_period_settings
        if settings is None:
            if not self._sps_in_options2():
                return None
            settings = {}
        if not isinstance(settings, dict):
            raise ValueError(
                "MfUsgSms: stress_period_settings must be None or a dict "
                f"{{kper: {{word: value}}}}, got {type(settings).__name__}"
            )
        nper = self.parent.nper
        blocks = {}
        for kper in sorted(settings, key=repr):
            words = settings[kper]
            if (
                not isinstance(kper, (int, np.integer))
                or isinstance(kper, (bool, np.bool_))
                or kper < 0
                or (nper > 0 and kper >= nper)
            ):
                raise ValueError(
                    f"MfUsgSms: stress_period_settings key {kper!r} is not a "
                    f"zero-based PERIOD number from 0 to nper-1={nper - 1}"
                )
            if not isinstance(words, dict):
                raise ValueError(
                    f"MfUsgSms: stress_period_settings[{kper}] (PERIOD "
                    f"{kper + 1}) must be a dict {{word: value}}"
                )
            block = {}
            for word, value in words.items():
                name = word.upper() if isinstance(word, str) else None
                if name not in _SPS_WORDS:
                    raise ValueError(
                        f"MfUsgSms: {word!r} in PERIOD {kper + 1} is not a word "
                        f"of a PERIOD block: {', '.join(_SPS_WORDS)}"
                    )
                _check_real(value, name)
                _check_sps_value(name, value, kper + 1)
                if name == "MXITER" and _nint(value) > self.mxiter:
                    warnings.warn(
                        f"MfUsgSms: MXITER {value} in PERIOD {kper + 1} is "
                        f"above the MXITER of record 1b ({self.mxiter}): "
                        "USG-T uses that one"
                    )
                block[name] = value
            blocks[int(kper)] = {w: block[w] for w in _SPS_WORDS if w in block}
        warnings.warn(
            "MfUsgSms: STRESSPERIODSETTINGS and its PERIOD blocks are read by "
            "USG-T 2.8.1; USG-T 2.7 ignores them without an error"
        )
        return dict(sorted(blocks.items()))

    def _check_before_writing(self, nopt):
        """Reject, before the file is opened, REAL values that are missing,
        not finite or beyond the REAL range in the records that will be
        written, wrong IMS values (_ims_values) and wrong PERIOD blocks;
        returns the blocks (_check_sps) and the IMS line (None when it is
        not written)."""
        # same reading as load (separators, every option with its value)
        _scan_options(line_parse(" ".join(str(o) for o in self.options2)))
        names = ["hclose", "hiclose"]
        if self.nonlinmeth != 0 and nopt == 0:
            names += ["theta", "akappa", "gamma", "amomentum"]
            if self.numtrack > 0:
                names += ["btol", "breduc", "reslim"]
        if self.linmeth == 1 and nopt == 0:
            names += ["rrctol", "epsrn"]
        if self.linmeth == 2 and nopt == 0:
            names += ["rclosepcgu", "relaxpcgu"]
        for name in names:
            _check_real(getattr(self, name), name.upper())
        ims = None
        if self.linmeth == 5 and nopt == 0:
            values = [getattr(self, name) for name in _IMS_ATTRIBUTES]
            _ims_values(*values)
            clin, iscl, iord, rclose, relax, level, epsrn, north = values
            r = _real_text
            ims = (
                f" {clin:9s} {iscl:9d} {iord:9d} {r(rclose)} {r(relax)}"
                f" {level:9d} {r(epsrn)} {north:9d}"
            )
        if self.linmeth == 5:
            warnings.warn(
                "MfUsgSms: LINMETH 5 (IMS) is read by USG-T 2.8.1; USG-T 2.7 "
                "stops with Incorrect value for Linear solution method"
            )
        return self._check_sps(), ims

    @classmethod
    def load(cls, f, model, ext_unit_dict=None):
        """
        Load an existing package.

        Parameters
        ----------
        f : filename or file handle
            File to load.
        model : model object
            The model object (of type :class:`flopy.modflow.mf.Modflow`) to
            which this package will be added.
        ext_unit_dict : dictionary, optional
            If the arrays in the file are specified using EXTERNAL,
            or older style array control records, then `f` should be a file
            handle.  In this case ext_unit_dict is required, which can be
            constructed using the function
            :class:`flopy.utils.mfreadnam.parsenamefile`.

        Returns
        -------
        sms : MfUsgSms object

        Examples
        --------

        >>> import flopy
        >>> m = flopy.modflow.Modflow()
        >>> sms = flopy.modflow.ModflowPcg.load('test.sms', m)
        """
        if not hasattr(f, "read"):
            # the file is closed also when a record cannot be read
            with open(f, "r") as fh:
                return cls.load(fh, model, ext_unit_dict=ext_unit_dict)
        msg = (
            "Model object must be of type flopy.mfusg.MfUsg\n"
            f"but received type: {type(model)}."
        )
        assert isinstance(model, MfUsg), msg

        if model.verbose:
            print("loading sms package file...")

        if model.version != "mfusg":
            print(
                f"Warning: model version was reset from '{model.version}' "
                "to 'mfusg' in order to load a SMS file"
            )
            model.version = "mfusg"

        openfile = not hasattr(f, "read")
        if openfile:
            filename = f
            f = open(filename, "r")

        # lines read so far, for the line numbers of the PERIOD blocks
        nline = [0]

        def readline():
            nline[0] += 1
            return f.readline()

        # dataset 0 -- header
        while True:
            line = readline()
            if line[0] != "#":
                break

        # Record 1a
        opts = ["simple", "moderate", "complex"]
        options = []
        firstentry = line.strip().split()[0]
        if firstentry.lower() in opts:
            options.append(firstentry.upper())
        nopt = len(options)

        if nopt > 0:
            line = readline()

        # Record 1b -- line will have already been read
        if model.verbose:
            print("   loading HCLOSE HICLOSE MXITER ITER1 IPRSMS NONLINMETH LINMETH...")
        ll = line_parse(line)
        hclose = _real(ll.pop(0), "HCLOSE")
        hiclose = _real(ll.pop(0), "HICLOSE")
        mxiter = int(ll.pop(0))
        iter1 = int(ll.pop(0))
        iprsms = int(ll.pop(0))
        nonlinmeth = int(ll.pop(0))
        linmeth = int(ll.pop(0))
        if model.verbose:
            print(
                f"   HCLOSE {hclose} HICLOSE {hiclose} MXITER {mxiter} ITER1 {iter1}"
                f" IPRSMS {iprsms} NONLINMETH {nonlinmeth} LINMETH {linmeth}"
            )

        # OPTIONS2
        options2 = []
        dropped = []
        scanned = _scan_options(ll)
        # STRESSPERIODSETTINGS where USG-T and the reading of options above
        # disagree (after a comment character, between apostrophes, glued
        # to other text): USG-T compares the whole words URWORD takes. Even
        # when the file runs, this is an error, so that the blocks are not
        # lost (or added) without a message
        found = "STRESSPERIODSETTINGS" in [w for w, _ in scanned]
        urwords = _urwords(line)
        if found != ("STRESSPERIODSETTINGS" in urwords):
            k = urwords.index("STRESSPERIODSETTINGS") if not found else 0
            if found:
                how = (
                    "USG-T does not read STRESSPERIODSETTINGS there (glued "
                    "to other text, or with letters other than a-z) and "
                    "FloPy would: remove the word or write it alone, in "
                    "letters a-z"
                )
            elif k > 0 and urwords[k - 1] == "SOLVEROUTPUTFILE":
                how = (
                    "USG-T stops there: after SOLVEROUTPUTFILE it reads "
                    "STRESSPERIODSETTINGS as the unit number; write the unit "
                    "number after SOLVEROUTPUTFILE"
                )
            else:
                how = (
                    "USG-T reads STRESSPERIODSETTINGS there and FloPy would "
                    "not: remove the comment character or the apostrophes "
                    "before or around the word"
                )
            raise ValueError(
                f"MfUsgSms.load: record 1b {line.strip()!r}: {how}. FloPy "
                "cannot keep the option and its PERIOD blocks in that form"
            )
        for word, value in scanned:
            if word == "TRUNCATEDNEWTONCUTOFF":
                options2.append(f" {word} {_real_text(value).strip()}")
            elif word == "SOLVEROUTPUTFILE":
                dropped.append(f"{word} {value}".strip())
            else:
                options2.append(f" {word}")
        if dropped:
            warnings.warn(
                f"MfUsgSms.load: {dropped} is not supported by MfUsgSms and is "
                "not kept: the separate solver output file is not written"
            )

        # Record 2
        theta = None
        akappa = None
        gamma = None
        amomentum = None
        numtrack = None
        btol = None
        breduc = None
        reslim = None
        if nonlinmeth != 0 and nopt == 0:
            if model.verbose:
                print(
                    "   loading THETA AKAPPA GAMMA AMOMENTUM "
                    "NUMTRACK BTOL BREDUC RESLIM..."
                )
            while True:
                line = readline()
                if line[0] != "#":
                    break
            ll = line_parse(line)
            theta = _real(ll.pop(0), "THETA")
            akappa = _real(ll.pop(0), "AKAPPA")
            gamma = _real(ll.pop(0), "GAMMA")
            amomentum = _real(ll.pop(0), "AMOMENTUM")
            numtrack = int(ll.pop(0))
            # BTOL BREDUC RES_LIM are read only when NUMTRACK > 0
            if numtrack > 0:
                btol = _real(ll.pop(0), "BTOL")
                breduc = _real(ll.pop(0), "BREDUC")
                reslim = _real(ll.pop(0), "RES_LIM")
            if model.verbose:
                print(
                    f" THETA {theta} AKAPPA{akappa} GAMMA{gamma} AMOMENTUM{amomentum}"
                    f" NUMTRACK {numtrack} BTOL {btol} BREDUC {breduc} RESLIM {reslim}"
                )

        iacl = None
        norder = None
        level = None
        north = None
        iredsys = None
        rrctol = None
        idroptol = None
        epsrn = None
        if linmeth == 1 and nopt == 0:
            if model.verbose:
                print(
                    "   loading IACL NORDER LEVEL NORTH IREDSYS RRCTOL IDROPTOL EPSRN"
                )
            while True:
                line = readline()
                if line[0] != "#":
                    break
            ll = line_parse(line)
            iacl = int(ll.pop(0))
            norder = int(ll.pop(0))
            level = int(ll.pop(0))
            north = int(ll.pop(0))
            iredsys = int(ll.pop(0))
            rrctol = _real(ll.pop(0), "RRCTOL")
            idroptol = int(ll.pop(0))
            epsrn = _real(ll.pop(0), "EPSRN")
            if model.verbose:
                print(
                    f" IACL {iacl} NORDER {norder} LEVEL {level} NORTH {north}"
                    f" IREDSYS{iredsys} RRCTOL{rrctol} IDROPTOL{idroptol}"
                    f" EPSRN{epsrn}"
                )

        clin = None
        ipc = None
        iscl = None
        iord = None
        rclosepcgu = None
        relaxpcgu = None
        if linmeth == 2 and nopt == 0:
            if model.verbose:
                print("   loading [CLIN] IPC ISCL IORD RCLOSEPCGU [RELAXPCGU]")
            while True:
                line = readline()
                if line[0] != "#":
                    break
            ll = line_parse(line)
            if "cg" in line.lower():  # this will get cg or bcgs
                clin = ll.pop(0)
            ipc = int(ll.pop(0))
            iscl = int(ll.pop(0))
            iord = int(ll.pop(0))
            rclosepcgu = _real(ll.pop(0), "RCLOSEPCGU")
            if len(ll) > 0:
                relaxpcgu = _real(ll.pop(0), "RELAXPCGU")
            if model.verbose:
                print(
                    f"   CLIN {clin} IPC {ipc} ISCL {iscl} IORD {iord} "
                    f"   RCLOSEPCGU {rclosepcgu}  RELAXPCGU {relaxpcgu}"
                )

        # IMS line (LINMETH 5 without a preset), mapped onto the PCGU and XMD
        # attributes of the same meaning
        if linmeth == 5 and nopt == 0:
            if model.verbose:
                print("   loading ACCEL ISCL IORD RCLOSE RELAX LEVEL DROPTOL NORTH")
            values = _read_ims_line(readline)
            clin, iscl, iord, rclosepcgu, relaxpcgu, level, epsrn, north = values
            if model.verbose:
                print(f"   IMS {values}")

        # PERIOD blocks (STRESSPERIODSETTINGS), read after the lines USG-T
        # takes for the solver records: PCGU reads one line also with a
        # preset (pcgu7.f:174); the IMS line is read above
        stress_period_settings = None
        if "STRESSPERIODSETTINGS" in [w for w, _ in scanned]:
            if linmeth == 2 and nopt > 0:
                while True:
                    line = readline()
                    if not line or line[0] != "#":
                        break
            stress_period_settings = _read_periods(readline, nline, model.nper)

        if openfile:
            f.close()

        # set package unit number
        unitnumber = None
        filenames = [None]
        if ext_unit_dict is not None:
            unitnumber, filenames[0] = model.get_ext_dict_attr(
                ext_unit_dict, filetype=cls._ftype()
            )

        return cls(
            model,
            hclose=hclose,
            hiclose=hiclose,
            mxiter=mxiter,
            iter1=iter1,
            iprsms=iprsms,
            nonlinmeth=nonlinmeth,
            linmeth=linmeth,
            theta=theta,
            akappa=akappa,
            gamma=gamma,
            amomentum=amomentum,
            numtrack=numtrack,
            btol=btol,
            breduc=breduc,
            reslim=reslim,
            iacl=iacl,
            norder=norder,
            level=level,
            north=north,
            iredsys=iredsys,
            rrctol=rrctol,
            idroptol=idroptol,
            epsrn=epsrn,
            clin=clin,
            ipc=ipc,
            iscl=iscl,
            iord=iord,
            rclosepcgu=rclosepcgu,
            options=options,
            options2=options2,
            relaxpcgu=relaxpcgu,
            unitnumber=unitnumber,
            filenames=filenames,
            stress_period_settings=stress_period_settings,
        )

    @staticmethod
    def _ftype():
        return "SMS"

    @staticmethod
    def _defaultunit():
        return 32
