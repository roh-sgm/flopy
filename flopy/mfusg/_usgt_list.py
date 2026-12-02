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

import os

import numpy as np

from ..utils.flopy_io import line_parse, ulstrd
from ..utils.recarray_utils import create_empty_recarray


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


def read_list_parameters(f, npar, dtype, model, sfac_columns, ext_unit_dict=None):
    """Parameter definitions of a USG-T list package on an unstructured grid
    (UPARLSTRP and UINSRP, parutl7.f 2.8.1:554-760).

    Each definition is ``PARNAM PARTYP Parval NLST [INSTANCES NUMINST]``,
    followed by NLST rows, or by an instance name and NLST rows for each
    instance. The rows are read with ``ulstrd`` and the package SFAC columns:
    USG-T reads them with ULSTRDU, which applies SFAC there too.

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
            rows = create_empty_recarray(nlst, dtype, default_value=0.0)
            rows = ulstrd(f, nlst, rows, model, sfac_columns, ext_unit_dict)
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
    f, model, nper, dtype, sfac_columns, par_columns, params=None, ext_unit_dict=None
):
    """Stress-period lists of a USG-T list package on an unstructured grid
    (GWF2CHD7U1RP, GWF2DRN7U1RP, GWF2GHB7U1RP and GWF2RIV7U1RP with ULSTRDU
    and UPARLSTSUB, parutl7.f 2.8.1:761-900).

    Each period starts with ``ITMP`` (``ITMP NP`` when the package defines
    parameters). The ITMP > 0 rows are read with ``ulstrd`` (EXTERNAL,
    OPEN/CLOSE and SFAC); ITMP < 0 reuses the previous non-parameter rows.
    Then NP lines ``Pname [Iname]`` activate parameters: their rows, with
    ``par_columns`` multiplied by the parameter value (the PVAL value when the
    model has one), follow the non-parameter rows. The definitions in
    ``params`` are not modified.

    Returns ``(spd, max_values)``: ``spd`` maps each period to its recarray (a
    period with ITMP < 0, no earlier rows and no parameter is left out), and
    ``max_values`` is the largest number of values found on a row read from
    ``f`` itself (rows from OPEN/CLOSE files or EXTERNAL units are not seen).
    """
    counter = _InlineValueCounter(f)
    pval = model.mfpar.pval
    spd = {}
    current = None
    for kper in range(nper):
        line = f.readline()
        if not line:
            break
        tok = line.split()
        itmp = int(tok[0])
        npar = int(tok[1]) if params else 0
        if itmp > 0:
            rows = create_empty_recarray(itmp, dtype, default_value=0.0)
            current = ulstrd(counter, itmp, rows, model, sfac_columns, ext_unit_dict)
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
