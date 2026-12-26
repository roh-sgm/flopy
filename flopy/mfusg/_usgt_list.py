"""
Shared reader for MODFLOW list-control records at the start of a USG-T
stress-period list (the main lists of SGB, QRT, and DRT).

The USG-T Fortran list readers (`ULSTRDU`, `SGWF2QRT8LR`, `SGWF2DRT8LR`)
accept, before the data rows, the standard MODFLOW list controls::

    EXTERNAL <unit>      read the rows from another NAM-declared unit's file
    OPEN/CLOSE <fname>   read the rows from a named file
    SFAC <value>         scale the package's primary data column

`begin_list_block` consumes any of these and hands back the source the rows
should be read from, the scale factor, and the first already-read data line, so
the caller's row loop is identical whether or not controls were present.

Writes emit expanded inline rows (``Expanded valid write``): the in-memory
values are already final (SFAC applied on read), so no control records are
produced on output.
"""

import math
import os
import warnings

import numpy as np

from ..utils.flopy_io import line_parse, ulstrd
from ..utils.recarray_utils import create_empty_recarray


def load_is_free(model, ext_unit_dict):
    """Free format (FREE in BAS6) for a package being loaded: from the loaded
    BAS6 package, else from the BAS6 file of the name file, else
    ``model.free_format_input``. ``MfUsg.load`` may load a package before
    BAS6, and ``load_only`` may leave BAS6 out."""
    from .mfusgcln import MfUsgCln

    return MfUsgCln._is_free(model, ext_unit_dict)


def fixed_int_text(value, width=10):
    """Right-justified integer for an Iw field of a fixed-format record."""
    from .mfusgbcf import _fortran_int_field

    return _fortran_int_field(value, width)


def fixed_int_value(text, who):
    """Value of an Iw field of a fixed-format record: blanks ignored, an
    empty field is 0. Python digit separators (``0_0``) are rejected: USG-T
    does not read them."""
    from .mfusg import _fixed_field

    if "_" in text:
        raise ValueError(f"{who}: invalid fixed-format field {text!r}")
    return _fixed_field(text, None, who)


def fixed_real_value(text, decimals=0):
    """Value of a Fortran Fw.d field of a fixed-format record (F10.0 when
    ``decimals`` is 0, F10.3 when it is 3): blanks ignored, an empty field is
    0, and without a decimal point the last ``decimals`` digits are
    fractional."""
    from .mfusgbcf import _read_fixed_real

    return _read_fixed_real(text, decimals)


def fixed_real_text(value, name, width=10, double=False):
    """Right-justified text of at most ``width`` characters for a real field
    of a fixed-format record, with a decimal point in the mantissa and an
    exponent letter when there is an exponent.

    When ``double`` is true, the first text found (fewest digits) that reads
    back as the same double-precision value is used if it fits; otherwise,
    the shortest text that reads back as the same single-precision value.
    When no text of ``width`` characters keeps the single-precision value,
    the closest one is written and a UserWarning names the field. A value
    that is not finite raises ValueError, and so does a value beyond the
    single-precision range when ``double`` is false. USG-T stores these
    fields as REAL; rejecting such a value is a FloPy choice, since USG-T
    stops with it in some fields and runs with an infinite value in others.

    Limits: a text whose exponent has no letter (1.23457-4) is never written,
    so some values that such a text would keep exactly lose digits and warn;
    when no text is exact, the text written is not always the closest one
    (a positional text without decimals is not tried).
    """
    from .mfusgbcf import _fortran_real_field, _read_fixed_real

    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name}={value} cannot be written in a fixed-format field")
    if not double:
        with np.errstate(over="ignore"):
            if not np.isfinite(np.float32(value)):
                raise ValueError(
                    f"{name}={value} is beyond the single-precision range of "
                    "a USG-T REAL field"
                )
    if double:
        for digits in range(1, 18):
            mantissa, exponent = f"{value:.{digits - 1}E}".split("E")
            for text in (f"{value:.{digits}G}", f"{mantissa}E{exponent}"):
                if "E" not in text and "." not in text:
                    text += "."
                if len(text) <= width and _read_fixed_real(text) == value:
                    return text.rjust(width)
    try:
        return _fortran_real_field(value, width)
    except ValueError:
        pass
    # exponent without leading zeros (E-5), most digits first
    fitting = []
    for digits in range(width, 0, -1):
        mantissa, exponent = f"{value:.{digits - 1}E}".split("E")
        if "." not in mantissa:
            mantissa += "."
        text = f"{mantissa}E{int(exponent)}"
        if len(text) <= width:
            fitting.append(text)
    # positional without the leading zero (.001234567)
    candidates = list(fitting)
    for decimals in range(1, width):
        positional = f"{value:.{decimals}f}"
        if positional.startswith(("0.", "-0.")):
            positional = positional.replace("0.", ".", 1)
        if len(positional) <= width:
            candidates.append(positional)
    target = np.float32(value)
    exact = [t for t in candidates if np.float32(_read_fixed_real(t)) == target]
    if exact:
        return min(exact, key=len).rjust(width)
    text = min(candidates, key=lambda t: abs(_read_fixed_real(t) - value))
    warnings.warn(
        f"{name}={value!r} loses digits in a {width}-column fixed-format "
        f"field: written as {text}",
        UserWarning,
        stacklevel=3,
    )
    return text.rjust(width)


def parse_open_close(line):
    """Split an ``OPEN/CLOSE`` control line into ``(filename, rest_tokens)``.

    Supports an unquoted token or a single/double-quoted name (which may itself
    contain spaces), mirroring the MODFLOW ``URWORD`` quoted-word convention and
    FloPy's quote-stripping for ``OPEN/CLOSE`` array records. ``rest_tokens`` is
    whatever follows the filename on the record (e.g. a U1DINT
    ``ICNSTNT FMTIN IPRN``), so callers that need those fields do not re-parse
    the quoting.
    """
    parts = line.split(None, 1)  # ["OPEN/CLOSE", "<remainder>"]
    rest = parts[1].strip() if len(parts) > 1 else ""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        end = rest.find(quote, 1)
        if end != -1:
            return rest[1:end], rest[end + 1 :].split()
        return rest[1:].strip(), []  # unmatched quote: best effort
    tokens = rest.split()
    if not tokens:
        return "", []
    return tokens[0], tokens[1:]


def _open_close_filename(line):
    """Filename from an ``OPEN/CLOSE`` control line (see :func:`parse_open_close`)."""
    return parse_open_close(line)[0]


def _resolve_external_filename(model, ext_unit_dict, unit):
    """Best-effort filename for an EXTERNAL unit via ext_unit_dict."""
    if ext_unit_dict and unit in ext_unit_dict:
        fname = getattr(ext_unit_dict[unit], "filename", None)
        if fname:
            if model is not None and not os.path.isabs(fname):
                return os.path.join(model.model_ws, fname)
            return fname
    return None


def begin_list_block(f, model=None, ext_unit_dict=None, package="list"):
    """Consume leading SFAC / EXTERNAL / OPEN-CLOSE controls before list rows.

    Parameters
    ----------
    f : file-like
        Handle positioned at the line after the stress-period header.
    model : MfUsg, optional
        Used to resolve relative ``OPEN/CLOSE`` paths and ``EXTERNAL`` units.
    ext_unit_dict : dict, optional
        NAM external-unit dictionary (for ``EXTERNAL``).
    package : str
        Package name, for error messages.

    Returns
    -------
    (source, sfac, first_line, to_close)
        ``source`` is the handle the *remaining* rows (and, for QRT/DRT, the
        recipient ``U1DINT`` blocks) should be read from. ``sfac`` is the scale
        factor (1.0 if none). ``first_line`` is the first data row, already read
        from ``source``. ``to_close`` is a handle to close when finished
        (for ``EXTERNAL``/``OPEN/CLOSE``) or ``None``.
    """
    sfac = 1.0
    source = f
    to_close = None

    line = f.readline()
    tok = line.split()
    kw = tok[0].upper() if tok else ""

    if kw == "EXTERNAL":
        unit = int(tok[1])
        fname = _resolve_external_filename(model, ext_unit_dict, unit)
        if fname is None:
            raise NotImplementedError(
                f"{package}: EXTERNAL unit {unit} could not be resolved "
                "(no ext_unit_dict entry); EXTERNAL list input is unsupported "
                "without it."
            )
        source = open(fname, "r")
        to_close = source
        line = source.readline()
        tok = line.split()
        kw = tok[0].upper() if tok else ""
    elif kw == "OPEN/CLOSE":
        fname = _open_close_filename(line)
        if model is not None and not os.path.isabs(fname):
            fname = os.path.join(model.model_ws, fname)
        source = open(fname, "r")
        to_close = source
        line = source.readline()
        tok = line.split()
        kw = tok[0].upper() if tok else ""

    if kw == "SFAC":
        sfac = float(tok[1])
        line = source.readline()

    return source, sfac, line, to_close


def _parameter_word(line):
    """First word of ``line`` read as USG-T reads a parameter or instance name,
    and the rest of the line.

    URWORD (utl7u1.f 2.8.1:61-65) ends a word that starts with ``'`` at the
    next ``'`` (it may hold blanks) and any other word at a blank, comma or
    tab. UPARLSTRP, UINSRP and UPARLSTSUB compare the names without regard to
    case as CHARACTER*10 (parutl7.f:566-569, 727-731, 783-797, 818-832), so
    the name is returned lower case and cut to 10 characters.
    """
    text = line.lstrip(" ,\t")
    if text.startswith("'"):
        end = text.find("'", 1)
        end = len(text) if end == -1 else end
        word, rest = text[1:end], text[end + 1 :]
    else:
        n = len(text)
        end = min((text.find(c) for c in " ,\t\n" if c in text), default=n)
        word, rest = text[:end], text[end:]
    return word[:10].lower(), rest


def read_parameter_header(f, line):
    """Item 1 of a USG-T list package (UPARLSTAL, parutl7.f 2.8.1:539-546).

    If the first word of ``line`` is ``PARAMETER``, return the next line of
    ``f`` (item 2) and NPAR (a negative value counts as 0); otherwise return
    ``(line, 0)``.
    """
    tok = line.split()
    if tok and tok[0].upper() == "PARAMETER":
        return f.readline(), max(int(tok[1]), 0)
    return line, 0


def fixed_header_words(line, nint, package):
    """Words of item 2 of a USG-T list package in fixed format: ``nint`` I10
    fields (MXACT, and IxxxCB when ``nint`` is 2; a blank field is 0), then
    the option words from column 10*nint+1 (gwf2chd7u1.f:35-36,
    gwf2drn7u1.f:43-44, gwf2ghb7u1.f:44-45, gwf2riv7u1.f:42-43)."""
    from .mfusg import _fixed_ints

    words = [str(v) for v in _fixed_ints(line, nint, package)]
    return words + line[10 * nint :].split()


def _read_fixed_rows(f, nlist, dtype, model, sfac_columns, nfixed, ext_unit_dict):
    """Rows of a USG-T list on an unstructured grid in fixed format (ULSTRDU,
    utl7u1.f 2.8.1:503-591).

    The EXTERNAL, OPEN/CLOSE and SFAC records are read as ``ulstrd`` reads
    them. Each row is read as READ(LINE,'(I10,9F10.0)') for the ``nfixed``
    fields of the dtype (the node included), and the AUX values as words from
    column 10*(nfixed+2)+1 (LLOC=10*NREAD1+1, :567-569 and :586-591). Text
    in the 20 columns before that column is not read by USG-T: it is not
    loaded and a UserWarning is issued.

    Limit: AUX values are read with Python ``float``, so an AUX value with a
    D exponent (1.5D0), which USG-T reads, raises ValueError.
    """
    from .mfusg import _fixed_ints

    source, to_close = f, None
    line = f.readline()
    tok = line.split()
    kw = tok[0].upper() if tok else ""
    if kw == "EXTERNAL":
        unit = int(tok[1])
        if ext_unit_dict is None or unit not in ext_unit_dict:
            raise OSError(f"Could not find a file for unit {unit}")
        source = ext_unit_dict[unit].filehandle
        line = source.readline()
    elif kw == "OPEN/CLOSE":
        fname = os.path.join(model.model_ws, _open_close_filename(line))
        source = to_close = open(fname, "r")
        line = source.readline()
    try:
        tok = line.split()
        sfac = 1.0
        if tok and tok[0].upper() == "SFAC":
            sfac = float(tok[1])
            line = source.readline()

        rows = create_empty_recarray(nlist, dtype, default_value=0.0)
        names = dtype.names
        start = 10 * (nfixed + 2)
        unread = False
        for i in range(nlist):
            if i != 0:
                line = source.readline()
            line = line.rstrip("\r\n")
            rows[names[0]][i] = _fixed_ints(line, 1, "list row")[0]
            for k in range(1, nfixed):
                rows[names[k]][i] = fixed_real_value(line[10 * k : 10 * k + 10])
            unread = unread or line[10 * nfixed : start].strip() != ""
            for name, word in zip(names[nfixed:], line_parse(line[start:])):
                rows[name][i] = float(word)
    finally:
        if to_close is not None:
            to_close.close()

    for column in sfac_columns:
        rows[column] *= sfac
    if unread:
        warnings.warn(
            f"columns {10 * nfixed + 1}-{start} of a fixed-format list row are "
            "not read by USG-T; their values were not loaded",
            UserWarning,
            stacklevel=3,
        )
    return rows


def _fixed_aux_text(value, name):
    """Shortest word that reads back as the single-precision AUX value."""
    value = np.float32(value)
    if not np.isfinite(value):
        raise ValueError(f"{name}={value} cannot be written in a fixed-format list")
    return str(value)


def fixed_disu_list_lines(spd, nper, fields, aux_fields, write_np):
    """Stress-period records of a USG-T list package on an unstructured grid
    in fixed format, without line ends.

    ITMP is an I10 field, followed by NP = 0 in an I10 field when
    ``write_np`` is true; ITMP = -1 reuses the previous rows. Each row is the
    node in I10, ``fields`` in 10 columns each (read as F10.0), and, when
    there are ``aux_fields``, 20 blank columns and the AUX values as words
    (ULSTRDU reads them from column 10*NREAD1+1, utl7u1.f 2.8.1:567-591).
    A value that is not finite raises ValueError.
    """
    np_text = fixed_int_text(0) if write_np else ""
    lines = []
    for kper in range(nper):
        if kper in spd.data:
            kdata = spd[kper]
            itmp = fixed_int_text(len(kdata))
            lines.append(f"{itmp}{np_text}    Stress Period {kper + 1}")
            for rec in kdata:
                row = fixed_int_text(int(rec["node"]) + 1)
                row += "".join(fixed_real_text(rec[n], n) for n in fields)
                if aux_fields:
                    row += " " * 20
                    row += " ".join(_fixed_aux_text(rec[n], n) for n in aux_fields)
                lines.append(row)
        else:
            lines.append(f"{fixed_int_text(-1)}{np_text}    Stress Period {kper + 1}")
    return lines


def read_list_parameters(
    f, npar, dtype, model, sfac_columns, ext_unit_dict=None, nfixed=None
):
    """Parameter definitions of a USG-T list package on an unstructured grid
    (UPARLSTRP and UINSRP, parutl7.f 2.8.1:554-760).

    Each definition is ``PARNAM PARTYP Parval NLST [INSTANCES NUMINST]``,
    followed by NLST rows, or by an instance name and NLST rows for each
    instance. The rows are read with ``ulstrd`` and the package SFAC columns
    (by columns in fixed format, with the first ``nfixed`` fields of the
    dtype fixed): USG-T reads them with ULSTRDU, which applies SFAC there too
    (parutl7.f has no free/fixed branch of its own).

    Returns ``{name: (parval, {instance: recarray})}`` with lower-case names;
    a parameter without instances has the single instance ``None``. Node
    numbers are zero-based.
    """
    params = {}
    for _ in range(npar):
        name, rest = _parameter_word(f.readline())
        tok = line_parse(rest)  # PARTYP Parval NLST [INSTANCES NUMINST]
        nlst = int(tok[2])
        ninst = int(tok[4]) if len(tok) > 4 and tok[3].upper() == "INSTANCES" else 0
        instances = {}
        for _ in range(max(ninst, 1)):
            iname = _parameter_word(f.readline())[0] if ninst else None
            if nfixed is None:
                rows = create_empty_recarray(nlst, dtype, default_value=0.0)
                rows = ulstrd(f, nlst, rows, model, sfac_columns, ext_unit_dict)
            else:
                rows = _read_fixed_rows(
                    f, nlst, dtype, model, sfac_columns, nfixed, ext_unit_dict
                )
            rows["node"] -= 1
            instances[iname] = rows
        params[name] = (float(tok[1]), instances)
    return params


class _InlineValueCounter:
    """Pass ``readline`` through and keep the largest number of values on a
    line read from this handle (an EXTERNAL, OPEN/CLOSE or SFAC record has at
    most three). Rows that ``ulstrd`` reads from an OPEN/CLOSE file or an
    EXTERNAL unit do not pass through it and are not counted."""

    def __init__(self, f):
        self._f = f
        self.max_values = 0

    def readline(self):
        line = self._f.readline()
        self.max_values = max(self.max_values, len(line_parse(line)))
        return line


def read_disu_stress_lists(
    f,
    model,
    nper,
    dtype,
    sfac_columns,
    par_columns,
    params=None,
    ext_unit_dict=None,
    nfixed=None,
):
    """Stress-period lists of a USG-T list package on an unstructured grid
    (GWF2CHD7U1RP, GWF2DRN7U1RP, GWF2GHB7U1RP and GWF2RIV7U1RP with ULSTRDU
    and UPARLSTSUB, parutl7.f 2.8.1:761-900).

    Each period starts with ``ITMP`` (``ITMP NP`` when the package defines
    parameters). The ITMP > 0 rows are read with ``ulstrd`` (EXTERNAL,
    OPEN/CLOSE and SFAC); ITMP < 0 reuses the previous non-parameter rows.
    In fixed format ITMP and NP are I10 fields and the rows are read by
    columns, with the first ``nfixed`` fields of the dtype fixed.
    Then NP lines ``Pname [Iname]`` activate parameters: their rows, with
    ``par_columns`` multiplied by the parameter value (the PVAL value when the
    model has one), follow the non-parameter rows. The definitions in
    ``params`` are not modified.

    Returns ``(spd, max_values)``: ``spd`` maps each period to its recarray (a
    period with ITMP < 0, no earlier rows and no parameter is left out), and
    ``max_values`` is the largest number of values found on a row read from
    ``f`` itself (rows from OPEN/CLOSE files or EXTERNAL units are not seen;
    0 in fixed format, where the rows are read by columns).
    """
    from .mfusg import _fixed_ints

    counter = _InlineValueCounter(f)
    pval = model.mfpar.pval
    spd = {}
    current = None
    for kper in range(nper):
        line = f.readline()
        if not line:
            break
        if nfixed is None:
            tok = line.split()
            itmp = int(tok[0])
            npar = int(tok[1]) if params else 0
        else:
            # '(2I10)' ITMP NP with parameters, '(I10)' ITMP without
            ints = _fixed_ints(line, 2 if params else 1, "ITMP")
            itmp, npar = ints[0], ints[1] if params else 0
        if itmp > 0:
            if nfixed is None:
                rows = create_empty_recarray(itmp, dtype, default_value=0.0)
                current = ulstrd(
                    counter, itmp, rows, model, sfac_columns, ext_unit_dict
                )
            else:
                current = _read_fixed_rows(
                    f, itmp, dtype, model, sfac_columns, nfixed, ext_unit_dict
                )
            current["node"] -= 1
        elif itmp == 0:
            current = create_empty_recarray(0, dtype, default_value=0.0)
        parts = [] if current is None else [current]
        for _ in range(npar):
            name, rest = _parameter_word(f.readline())
            value, instances = params[name]
            if pval is not None and name in pval.pval_dict:
                value = float(pval.pval_dict[name])
            iname = None if None in instances else _parameter_word(rest)[0]
            rows = instances[iname].copy()
            for column in par_columns:
                rows[column] *= value
            parts.append(rows)
        if parts:
            spd[kper] = np.concatenate(parts).view(np.recarray)
    return spd, counter.max_values
