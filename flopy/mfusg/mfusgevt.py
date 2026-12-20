"""
mfusgevt module.  Contains the MfUsgEvt class. Note that the user can access
the MfUsgEvt class as `flopy.mfusg.MfUsgEvt`.

"""

import re
import warnings
from itertools import pairwise

import numpy as np

from ..modflow.mfparbc import ModflowParBc as mfparbc
from ..pakbase import Package
from ..utils import Transient2d, Util2d
from ..utils.utils_def import (
    get_pak_vals_shape,
    type_from_iterable,
)
from ._usgt_parameters import (
    build_array_parameter_bc_parms,
    read_active_array_parameters,
    write_active_array_parameters,
    write_array_parameter_defs,
)
from .mfusg import (
    _factor_text,
    _fixed_ints,
    _read_fixed_values,
    _read_free_values,
    _transport_factors,
)
from .mfusgrch import _array_keys, _as_transient2d, _is_int, _period_flags, _words


def _ini_values(model, nop, value, nper, name, opt):
    """Check inievt / iniets (NEVTOP / NETSOP = 2 only; values >= 0 only on
    a structured grid, where they are the count written) and return them as
    {kper: int}."""
    values = _period_flags(value, nper, name)
    if value is not None and nop != 2:
        raise ValueError(f"{name} needs {opt}=2")
    if not model.structured:
        given = {k: n for k, n in values.items() if n >= 0}
        if given:
            raise ValueError(
                f"{name} {given} on an unstructured grid: {name.upper()} is the "
                f"size of the ievt array of the period; {name} only takes "
                "values < 0 (reuse ievt)"
            )
    return values


def _ini_plan(model, ievt, values, nper, header, count, cite):
    """[count, kper of the ievt written or None] of every stress period with
    NEVTOP (NETSOP) = 2, and the [kper, count] of the periods that, with
    transport (header), have a structured count below NROW*NCOL or reuse
    the indicator array.

    USG-T RP: a count >= 0 reads the indicator array (structured: the
    NROW*NCOL cells whatever the count, gwf2evt8u1.f :369-387, gwf2ets8u1.f
    :353-371; unstructured: count nodes, :389, :374), < 0 reuses it (:361-365,
    :346-350). Transport covers the first count cells and none for a count
    <= 0 (gwt2bndsu1.f :3177-3181, :3220-3224). A period with ievt data
    writes the value given or read (structured), else NROW*NCOL or the
    array size; a period without data writes the value (< 0), else, with
    transport, the current ievt again with its full count and -1 without."""
    nrow, ncol = model.nrow_ncol_nlay_nper[:2]
    ncpl = nrow * ncol if model.structured else None
    keys = ievt.transient_2ds
    first = min(keys) if keys else 0
    plan, low, reuse = [], [], []
    src = None
    for kper in range(nper):
        n = values.get(kper)
        if kper in keys or kper < first:
            src = kper
            if n is not None and n < 0:
                raise ValueError(
                    f"ievt is given for stress period {kper + 1} but {count} "
                    f"{n} does not read it"
                )
            if ncpl is None:
                n = ievt[kper].array.size
            elif n is None:
                n = ncpl
            elif header and n > ncpl:
                raise ValueError(
                    f"{count} {n} in stress period {kper + 1} is above "
                    f"NROW*NCOL = {ncpl}: USG-T transport would read "
                    f"indicator positions that do not exist ({cite})"
                )
            if ncpl is not None and header and n < ncpl:
                low.append([kper, n])
            plan.append([n, src])
        elif n is not None and n >= 0:
            raise ValueError(f"{count} {n} in stress period {kper + 1} needs ievt data")
        elif n is None and header:
            plan.append([ncpl or ievt[kper].array.size, src])
        else:
            n = -1 if n is None else n
            if header:
                reuse.append([kper, n])
            plan.append([n, None])
    return plan, low, reuse


def _ini_warning(who, name, count, array, cite, low, reuse, ncpl):
    """Warn about the periods that leave cells without the transport term."""
    parts = []
    if low:
        periods = ", ".join(f"{k + 1} ({count} {n})" for k, n in low)
        parts.append(f"{count} below NROW*NCOL = {ncpl} in stress period {periods}")
    if reuse:
        periods = ", ".join(str(k + 1) for k, _ in reuse)
        parts.append(f"{array} reused ({count} < 0) in stress period {periods}")
    warnings.warn(
        f"{who}: transport with "
        + " and ".join(parts)
        + f": USG-T applies the transport term only to the first {count} cells "
        f"and to none for {count} <= 0 ({cite}), so the water of the other "
        f"cells leaves without mass. Remove those values from {name} to write "
        f"{array} with its full count."
    )


def _word_int(words, word, kper, f):
    """The integer after word (0 when no word follows, as URWORD reads a
    blank field); f is closed before a ValueError."""
    rest = words[words.index(word) + 1 :]
    try:
        return int(rest[0]) if rest else 0
    except ValueError:
        if f is not None:
            f.close()
        where = f" in stress period {kper}" if kper else ""
        raise ValueError(
            f"MfUsgEvt.load: {word}{where} must be followed by an integer, "
            f"got {rest[0]!r}"
        )


def _item2_words(line):
    """Upper-case words of the NEVTOP line that USG-T scans for ETS: the
    line is read into 400 characters, the last one blanked, and URWORD looks
    for the next word while the search starts before column 200 (LLOC < 200,
    gwf2evt8u1.f :33, :74-96); after a word that ends at column e the search
    goes on from e + 2, and the word after ETS is always read (its count)."""
    text = line.rstrip("\r\n")[:399].upper()
    tokens = [(m.group(), m.end()) for m in re.finditer(r"[^ ,\t]+", text)]
    words = []
    i = 0
    while i < len(tokens):
        word, end = tokens[i]
        words.append(word)
        i += 1
        if word == "ETS" and i < len(tokens):
            word, end = tokens[i]
            words.append(word)
            i += 1
        if end + 2 >= 200:
            break
    return words


def _short_inievt_warning(model, inievt):
    """Warn when a loaded EVT with ETS and NEVTOP 2 has an INIEVT that is
    not the full count in some stress period."""
    nrow, ncol = model.nrow_ncol_nlay_nper[:2]
    ncpl = nrow * ncol if model.structured else None
    short = [
        (k, n)
        for k, n in sorted(inievt.items())
        if n < 0 or (ncpl is not None and n != ncpl)
    ]
    if not short:
        return
    periods = ", ".join(f"{k + 1} (INIEVT {n})" for k, n in short)
    warnings.warn(
        f"MfUsgEvt.load: ETS with NEVTOP 2 and stress period {periods}: "
        "USG-T applies the ET series records read after the first one only to "
        "the first INIEVT cells of IEVT, and to none for INIEVT < 0 "
        "(glo2basu1.f :3392), so the other EVT cells keep the rate of an "
        "earlier record. write_file raises ValueError until inievt of those "
        "periods is None (ievt with its full count).",
        UserWarning,
    )


def _ievt_reread(model, nevtop, arrays):
    """Stress periods after the first that read, on an unstructured grid
    with nevtop=2, an ievt of the same size as the current one with other
    nodes (arrays: {kper: ndarray}). USG-T sets EVTR(NN) of IEVT position
    NN from the zone of its node only when it reads zones (gwf2evt8u1.f
    :452-457) or a series record, so with INEVTZONES < 0 each position keeps
    the rate of its old node (Gate 5, N-1). On a structured grid position
    NN is always the same row and column."""
    if model.structured or nevtop != 2:
        return set()
    out = set()
    keys = sorted(arrays)
    for prev, kper in pairwise(keys):
        a, b = np.asarray(arrays[prev]), np.asarray(arrays[kper])
        if a.shape == b.shape and not np.array_equal(a, b):
            out.add(kper)
    return out


def _not_given(value):
    """None for a value not given: None or the scalar 0 of the signature."""
    if value is None or (_is_int(value) and value == 0):
        return None
    return value


def _zone_shape(model, nevtop, ievt, kper):
    """Shape of IZNEVT in stress period kper: NROW x NCOL on a structured
    grid; on an unstructured one NIEVT nodes, NODLAY(1) or, with NEVTOP 2,
    the size of the current ievt array (gwf2evt8u1.f :436-438)."""
    nrow, ncol = model.nrow_ncol_nlay_nper[:2]
    if model.structured:
        return (nrow, ncol)
    if nevtop != 2:
        return (1, ncol[0])
    keys = ievt.transient_2ds
    src = max((k for k in keys if k <= kper), default=min(keys, default=None))
    return None if src is None else tuple(keys[src].shape)


def _ets_zone_plan(
    model, nevtop, ievt, mxetzones, iznevt, inznevt, evtr_read=(), strict=True
):
    """Check the ETS option (mxetzones), the zones (iznevt) and INEVTZONES
    (inznevt), and return INEVTZONES of every stress period, or None
    without the option.

    USG-T RP (gwf2evt8u1.f): with ETS every period has INEVTZONES c, 0 when
    the keyword is missing (:213); c >= 0 reads IZNEVT and sets the number
    of zones to c, c < 0 reuses IZNEVT (:428-438). The series values are
    allocated with the period 1 count (:440-450), so period 1 must read
    zones (with c < 0 there USG-T runs with no ET and no message, probe E3)
    and later values >= 0 must keep that count. A period after the first
    that reads EVTR or, with nevtop=2 on an unstructured grid, an ievt of
    the same size with other nodes (evtr_read) and has no iznevt data
    writes the current zones again: with c < 0 USG-T keeps that EVTR in
    place of the series (:273-300, :428-433; probe o9a7), with the zones it
    applies the current record (:452-457). Without values: a period that
    writes zones writes the period 1 count (mxetzones in period 1), any
    other period -1.

    With strict (write_file) two more forms raise ValueError: a value < 0
    given for a period after the first in evtr_read, and a period without
    iznevt data whose zone shape (the ievt of the period with nevtop=2 on
    an unstructured grid) is not that of the current zones (IZNEVT holds
    the values read with the earlier NIEVT, :105, :438); with more ievt
    nodes the message says FloPy cannot write that ievt at all.
    Without strict (the constructor, so load keeps what it reads) both are
    let through."""
    nper = model.nrow_ncol_nlay_nper[3]
    if not _is_int(mxetzones) or mxetzones < 0:
        raise ValueError(f"mxetzones = {mxetzones!r} must be an integer >= 0")
    izn = _period_flags(inznevt, nper, "inznevt")
    if mxetzones == 0:
        if iznevt is not None or izn:
            raise ValueError("iznevt/inznevt need the ETS option (mxetzones > 0)")
        return None
    defined = set()
    if iznevt is not None:
        for kper, u2d in iznevt.transient_2ds.items():
            shape = _zone_shape(model, nevtop, ievt, kper)
            if tuple(u2d.shape) != shape:
                raise ValueError(
                    f"iznevt of stress period {kper + 1} has shape {u2d.shape}, "
                    f"EVTR {shape}"
                )
            if u2d.array.size and u2d.array.min() < 0:
                raise ValueError(
                    f"iznevt of stress period {kper + 1} has a zone below 0"
                )
            defined.add(kper)
    plan = []
    count = None  # number of zones set in period 1
    current = None  # stress period of the current zones
    for kper in range(nper):
        if kper in defined:
            current = kper
        again = kper > 0 and kper not in defined and kper in evtr_read
        new = kper in defined or again
        default = (mxetzones if count is None else count) if new else -1
        n = izn.get(kper, default)
        if n >= 0:
            if not new:
                raise ValueError(
                    f"INEVTZONES {n} in stress period {kper + 1} needs iznevt data"
                )
            if count is None:
                count = n
            elif n != count:
                raise ValueError(
                    f"INEVTZONES {n} in stress period {kper + 1}: the number of "
                    f"ETS zones is fixed in stress period 1 to {count}"
                )
        elif again:
            if strict:
                raise ValueError(
                    f"INEVTZONES {n} in stress period {kper + 1}, which reads "
                    "EVTR or IEVT with other nodes: USG-T keeps the EVTR of "
                    "each IEVT position in place of the ET series until it "
                    "reads the next series record (gwf2evt8u1.f :273-300, "
                    ":428-433, :452-457). Leave the value of that period out "
                    "of inznevt (the current zones are then written again) "
                    f"or give iznevt for stress period {kper + 1}."
                )
        elif new:
            raise ValueError(
                f"iznevt is given for stress period {kper + 1} but INEVTZONES "
                f"{n} does not read it"
            )
        elif kper == 0:
            raise ValueError(
                "ETS needs iznevt and INEVTZONES >= 0 in stress period 1: with "
                "INEVTZONES < 0 there USG-T reuses zones never read and runs "
                "with no ET (probe E3)"
            )
        if strict and kper not in defined and current is not None:
            shape = _zone_shape(model, nevtop, ievt, kper)
            zshape = tuple(iznevt.transient_2ds[current].shape)
            if shape is not None and shape[-1] > zshape[-1]:
                raise ValueError(
                    f"stress period {kper + 1} has no iznevt and takes the zones "
                    f"of stress period {current + 1}, with {zshape[-1]} "
                    f"positions, but its ievt has {shape[-1]} nodes: USG-T "
                    "looks up the zone of a larger IEVT node at a position of "
                    "IZNEVT that was not read (gwf2evt8u1.f :105, :438, "
                    ":453-455). FloPy cannot write an ievt that grows on an "
                    "unstructured grid with ETS (Transient2d keeps the shape of "
                    "the first ievt array), with or without iznevt."
                )
            if zshape != shape:
                raise ValueError(
                    f"stress period {kper + 1} has no iznevt and takes the zones "
                    f"of stress period {current + 1}, with shape "
                    f"{iznevt.transient_2ds[current].shape}, but its ievt has "
                    f"{shape}: USG-T looks up the zone of an IEVT node at a "
                    "position of IZNEVT that may not have been read "
                    "(gwf2evt8u1.f :105, :438, :453-455); give iznevt for "
                    f"stress period {kper + 1}"
                )
        plan.append(n)
    return plan


class MfUsgEvt(Package):
    """
    MODFLOW Evapotranspiration Package Class.

    Parameters
    ----------
    model : model object
        The model object (of type :class:`flopy.mfusg.MfUsgEvt`) to which
        this package will be added.
    ipakcb : int
        A flag that is used to determine if cell-by-cell budget data should be
        saved. If ipakcb is non-zero cell-by-cell budget data will be saved.
        (default is 0).
    nevtop : int
        is the recharge option code.
        1: ET is calculated only for cells in the top grid layer
        2: ET to layer defined in ievt
        3: ET to highest active cell (default is 3).
    surf : float or filename or ndarray or dict keyed on kper (zero-based)
        is the ET surface elevation. (default is 0.0, which is used for all
        stress periods).
    evtr: float or filename or ndarray or dict keyed on kper (zero-based)
        is the maximum ET flux (default is 1e-3, which is used for all
        stress periods).
    exdp : float or filename or ndarray or dict keyed on kper (zero-based)
        is the ET extinction depth (default is 1.0, which is used for all
        stress periods).
    ievt : int or filename or ndarray or dict keyed on kper (zero-based)
        is the layer indicator variable (default is 1, which is used for all
        stress periods).
        A period without surf, evtr, exdp or ievt data writes INSURF, INEVTR,
        INEXDP or INIEVT = -1 and USG-T reuses the array (gwf2evt8u1.f
        :250-254, :273-277, :336-340, :361-365). Load keeps that: a period
        with a flag < 0 has no data for that array, so the file is written
        again with the same reuse (upstream ModflowEvt.load keeps the arrays
        as data of every period). With NEVTOP=2 see inievt for the count.
    etfactor : float, list or array of MCOMPT values (default is 0.0)
        fraction of mass of the component that leaves with water
        0 = chemical component left behind in groundwater
        1 = chemical component leaves with water
        between 0 and 1 = fraction of mass of the component leaves.
        ETFACTOR(MCOMPT) covers the mobile components and temperature
        (IHEAT=1), not immobile components. Written only when ietfactor > 0
        (ietfactor 0 means 0.0 and a negative ietfactor 1.0 for every
        component). A scalar is used for every component; a list or array
        needs exactly MCOMPT values. IETFACTOR and ETFACTOR are written when
        a BCT package is registered (USG-T reads them only with BCT in the
        name file, even with ITRNSP=0), or when no BCT was ever added and
        ``model.itrnsp`` is not 0 (manual-count mode, for writing the package
        file on its own; such a model is not runnable without BCT). The
        package can be built before BCT; the factors are checked again
        before the file is opened, and writing raises ValueError, before
        anything is written, if ietfactor > 0 and the BCT package was removed
        or does not match the model counts. The values are written with
        3 significant digits (format 10.2e). On load, null values (empty
        fields between commas, ``r*``) and ``/`` in a free-format factor
        record are not supported and raise ValueError.
    mxetzones : int
        > 0 writes the ETS option ('ETS mxetzones' after NEVTOP IEVTCB
        [IETFACTOR]): the maximum ET rate of each EVT cell comes from the
        zone values of an EVS time-series file (:class:`MfUsgEvs`) instead
        of EVTR (gwf2evt8u1.f :452-457, glo2basu1.f :3392-3397). USG-T only
        prints the number; the number of zones is INEVTZONES of stress
        period 1 (see inznevt). The option needs adaptive time stepping
        (ATSA, NPTIMES or NPSTPS in OC): without it USG-T stops (:80-85);
        check() warns (also without an OC package, or with an OC that is not
        MfUsgOc), writing is not refused (default is 0). USG-T sets the
        option on the word ETS whatever its number (:78, :93): load reads
        'ETS', 'ETS 0' or a negative number as the option with mxetzones =
        INEVTZONES of stress period 1, or 1 when that count is not > 0
        (USG-T runs the file then); the file is written again with
        'ETS mxetzones'.
    inznevt : dict {kper: int} or one int per stress period, optional
        INEVTZONES of each stress period (ETS option). With ETS every period
        writes 'INEVTZONES c' after the flags: c >= 0 reads iznevt of the
        period and sets the number of zones to c, c < 0 reuses the zones
        (:212-227, :428-438). A period with iznevt data and without a value
        writes the number of zones (mxetzones in period 1), a period without
        iznevt data -1. A period after the first that reads EVTR (evtr data,
        or evtr_parm records with parameters) or, with nevtop=2 on an
        unstructured grid, an ievt of the same size with other nodes (USG-T
        sets the rate of each IEVT position from the zone of its node only
        when it reads zones or a series record, :452-457, so with c < 0 each
        position keeps the rate of its old node; Gate 5 probe: 0.04 instead
        of 0.05) and has no iznevt data writes the number of zones and the
        current zones again: with c < 0 USG-T
        keeps that EVTR in place of the series until it reads the next
        series record (:273-300, :428-433; probe o9a7: 0.90 instead of
        0.30), so write_file raises ValueError, before the file is opened,
        for a value < 0 given for such a period (FloPy rejects more than
        needed there: when a series record starts just at the beginning of
        that period USG-T applies it at once and the result is the same).
        Load keeps the values read and warns, naming the period, for c < 0
        in a period that reads EVTR; leave that value out of inznevt, or
        give iznevt, to write the file. With nevtop=2 on an unstructured
        grid a period without iznevt data whose ievt has another number of
        nodes than the current zones also raises ValueError in write_file
        (USG-T keeps the IZNEVT values read with the earlier NIEVT and looks
        up a larger node at a position never read, :105, :438; with fewer
        nodes the positions were read, and FloPy rejects more than needed).
        Give iznevt for such a period when its ievt has fewer nodes; FloPy
        cannot write an ievt that grows on an unstructured grid with ETS
        (Transient2d keeps the shape of the first ievt array), with or
        without iznevt.
        Period 1 must read zones (with INEVTZONES < 0 there
        USG-T runs with no ET and no message, probe E3) and later values
        >= 0 must keep the period 1 number (the series values are allocated
        then, :440-450). c = 0 is what USG-T reads when the keyword is
        missing (load keeps it): the records of the series then have no
        zone values and the series is not applied (EVTR is kept until the
        first gap of the series, see :class:`MfUsgEvs`). A ValueError is
        raised before the file is opened otherwise. 0 or None as the whole
        value means no values (default is 0).
    iznevt : int or ndarray or dict keyed on kper (zero-based), optional
        ETS zone of each EVT cell (0 = no zone), with the shape of EVTR:
        NROW x NCOL, or on an unstructured grid NODLAY(1) nodes or, with
        nevtop=2, the nodes of ievt of the period (:436-438). With nevtop=2
        on an unstructured grid USG-T takes the zone of IEVT node n from
        position n of IZNEVT, not from the position of the entry. Needs
        mxetzones > 0; 0 or None means no zones (default is 0). A zone below
        0 raises ValueError, although USG-T runs it as zone 0 (the cell keeps
        EVTR, :455; probe o9a9): FloPy rejects more than USG-T there. A zone
        above INEVTZONES is written, and check() warns (USG-T also leaves
        that cell on EVTR).

        USG-T finds the words ETS and INEVTZONES on their line, in any case
        and also after '#' (URWORD); FloPy writes no such word in its
        comments. The flags line is read into 200 characters and the last
        one is blanked, so INEVTZONES and its value count up to column 199
        (probes K1-K4c); USG-T reads INEVTZONES with or without ETS and
        stops on a value that is not an integer, and load raises ValueError
        then. On the NEVTOP line (400 characters) USG-T looks for the next
        word while the search starts before column 200: after a word that
        ends at column 198 or later the search stops, and an ETS after it is
        not seen (probe v9_item2, both engines); load reads both lines in
        the same way.

        With nevtop=2 and ETS two forms are not written
        (NotImplementedError, before the file is opened): an ievt layer
        above 1 on a structured grid (IZNEVT has NROW*NCOL positions and
        USG-T looks up the zone of that cell at a position outside that
        array, :453-455, so the result depends on the build: the gfortran
        builds measured give no ET there, probe E5b), and an ievt node above
        the number of ievt nodes of the period on an unstructured grid (the
        zone of that node is read outside the array, probe E7). See also
        inievt.
    extension : string
        Filename extension (default is 'evt')
    unitnumber : int
        File unit number (default is None).
    filenames : str or list of str
        Filenames to use for the package and the output files. If
        filenames=None the package name will be created using the model name
        and package extension and the cbc output name will be created using
        the model name and .cbc extension (for example, mfusgtest.cbc),
        if ipakcbc is a number greater than zero. If a single string is passed
        the package will be set to the string and cbc output names will be
        created using the model name and .cbc extension, if ipakcbc is a
        number greater than zero. To define the names for all package files
        (input and output) the length of the list of strings should be 2.
        Default is None.
    inievt : dict {kper: int} or one int per stress period, optional
        INIEVT of each stress period, nevtop=2 only: >= 0 reads ievt of the
        period, < 0 reuses it (gwf2evt8u1.f :361-365). Load keeps the values
        read: every period on a structured grid, the values < 0 (reuse) on
        an unstructured grid, where INIEVT is the size of the ievt array, so
        there inievt only takes values < 0 (a value >= 0 raises ValueError).
        On a structured grid the flow uses NROW*NCOL cells whatever INIEVT
        is (:387), but transport applies the EVT term only to the first
        INIEVT cells and to none for INIEVT <= 0 (gwt2bndsu1.f :3177-3181).
        A period with ievt data and without a value writes NROW*NCOL (the
        array size on an unstructured grid). A period without ievt data and
        without a value writes -1 (a reuse), or, with transport (the
        IETFACTOR field is written, see etfactor), the current ievt again
        with its full count. With transport a negative value, or a
        structured value below NROW*NCOL, gives a warning at write time. A
        negative value in a period with ievt data, a value >= 0 in a period
        without it, or, with transport, a value above NROW*NCOL raises
        ValueError at write time (default is None).
        With the ETS option (mxetzones > 0) the periods without ievt data
        also write the current ievt again with its full count, and a value
        < 0, or on a structured grid a value other than NROW*NCOL, raises
        ValueError at write time: USG-T applies the series records read
        after the first one only to the first INIEVT cells of IEVT and to
        none for INIEVT < 0 (glo2basu1.f :3392), so the other cells keep the
        rate of an earlier record (probes X3: 1 x 3 grid, INIEVT 1 gives
        0.06 / 0.05 / 0.08 where the full count gives 0.02 / 0 / 0.06).
        Load keeps the values read and warns. The check also rejects files
        where the count does not change the result, such as a series of one
        record.

    Attributes
    ----------

    Methods
    -------

    See Also
    --------

    Notes
    -----
    Parameters are not supported in FloPy.

    Examples
    --------

    >>> import flopy
    >>> m = flopy.mfusg.MfUsg()
    >>> evt = flopy.mfusg.MfUsgEvt(m, nevtop=3, evtr=1.2e-4)

    ETS option, one zone on every cell of a 2 x 2 grid (the model needs
    an EVS file and ATS in OC):

    >>> m = flopy.mfusg.MfUsg()
    >>> dis = flopy.modflow.ModflowDis(m, nrow=2, ncol=2)
    >>> evt = flopy.mfusg.MfUsgEvt(m, nevtop=1, mxetzones=1, iznevt=1)

    """

    def __init__(
        self,
        model,
        nevtop=3,
        ipakcb=None,
        surf=0.0,
        evtr=1e-3,
        exdp=1.0,
        ievt=1,
        mxetzones=0,
        ietfactor=0,
        etfactor=0.0,
        inznevt=0,
        iznevt=0,
        npevt=0,
        parameters=None,
        evtr_parm=None,
        extension="evt",
        unitnumber=None,
        filenames=None,
        external=True,
        inievt=None,
    ):
        # factors are checked now when the component counts are known; else
        # (no BCT yet, removed or unsynchronized BCT) when the file is written
        if (ietfactor or 0) > 0 and model._transport_context()[0] in ("bct", "manual"):
            _transport_factors(
                "MfUsgEvt etfactor", etfactor, model._transport_mcompt("MfUsgEvt")
            )

        # set default unit number of one is not specified
        if unitnumber is None:
            unitnumber = MfUsgEvt._defaultunit()

        # set filenames
        filenames = self._prepare_filenames(filenames, 2)

        # cbc output file
        self.set_cbc_output_file(ipakcb, model, filenames[1])

        # call base package constructor
        super().__init__(
            model,
            extension=extension,
            name=self._ftype(),
            unit_number=unitnumber,
            filenames=filenames[0],
        )

        nrow, ncol, nlay, nper = self.parent.nrow_ncol_nlay_nper
        self._generate_heading()
        self.url = "evt.html"
        self.nevtop = nevtop
        if nevtop not in (1, 2, 3):
            raise ValueError(
                f"EVT NEVTOP must be 1, 2, or 3 (gwf2evt8u1.f); got {nevtop}."
            )
        _ini_values(self.parent, nevtop, inievt, nper, "inievt", "nevtop")
        self.inievt = inievt

        self.mxetzones = 0 if mxetzones is None else mxetzones
        iznevt = _not_given(iznevt)
        _array_keys(iznevt, nper, "iznevt")
        try:
            self.iznevt = _as_transient2d(model, iznevt, np.int32, "iznevt")
        except Exception as e:  # Transient2d raises Exception on a bad shape
            raise ValueError(f"iznevt: {e}") from e
        self.inznevt = _not_given(inznevt)

        self.ietfactor = int(ietfactor or 0)
        # kept as given (scalar or sequence); expanded to MCOMPT values when
        # the file is written (USG-T reads MCOMPT values when ietfactor > 0;
        # ietfactor 0 -> implicit 0.0, ietfactor < 0 -> implicit 1.0)
        self.etfactor = etfactor

        self.external = external
        if self.external is False:
            load = True
        else:
            load = model.load

        surf_u2d_shape = get_pak_vals_shape(model, surf)
        evtr_u2d_shape = get_pak_vals_shape(model, evtr)
        exdp_u2d_shape = get_pak_vals_shape(model, exdp)
        ievt_u2d_shape = get_pak_vals_shape(model, ievt)

        self.surf = Transient2d(model, surf_u2d_shape, np.float32, surf, name="surf")
        self.evtr = Transient2d(model, evtr_u2d_shape, np.float32, evtr, name="evtr")
        self.exdp = Transient2d(model, exdp_u2d_shape, np.float32, exdp, name="exdp")
        self.ievt = Transient2d(model, ievt_u2d_shape, np.int32, ievt, name="ievt")

        # NPEVT array parameters (preserved from load, or authored from scratch).
        # Like ETS, EVT parameterizes only the EVTR (max ET-rate) array via the
        # MODFLOW array-parameter machinery (UPARARRAL/UPARARRRP/UPARARRSUB2,
        # PARTYP='EVT'); evtr_parm holds the per-SP active-parameter records.
        self.npevt = npevt
        self.parameters = parameters
        self.evtr_parm = evtr_parm if evtr_parm is not None else {}
        self.np = 0
        # the ETS option is checked now and again, with the forms of
        # _ets_zone_plan(strict=True), when the file is written
        self._ets_plan(strict=False)
        self.parent.add_package(self)

    def _ets_plan(self, strict=True):
        """INEVTZONES of every stress period, or None without ETS; strict
        is False in the constructor (see _ets_zone_plan)."""
        return _ets_zone_plan(
            self.parent,
            self.nevtop,
            self.ievt,
            self.mxetzones,
            self.iznevt,
            self.inznevt,
            (self._evtr_periods() | self._ievt_periods()) if self.mxetzones else (),
            strict,
        )

    def _evtr_periods(self):
        """Stress periods that read EVTR: with parameters the periods with
        active records (INEVTR = their count), else the periods with evtr
        data (INEVTR >= 0)."""
        if self.parameters is not None:
            recs = self.evtr_parm if isinstance(self.evtr_parm, dict) else {}
            return {k for k, r in recs.items() if r}
        nper = self.parent.nrow_ncol_nlay_nper[3]
        return {k for k in range(nper) if self.evtr.get_kper_entry(k)[0] >= 0}

    def _ievt_periods(self):
        """Stress periods that read an ievt of the same size with other
        nodes (see _ievt_reread)."""
        keys = self.ievt.transient_2ds
        arrays = {k: u2d.array for k, u2d in keys.items()}
        return _ievt_reread(self.parent, self.nevtop, arrays)

    def _zone_entry(self, kper):
        """File entry of the zones written in stress period kper: its iznevt
        data, else the current zones (a period that reads EVTR)."""
        keys = self.iznevt.transient_2ds
        return keys[max(k for k in keys if k <= kper)].get_file_entry()

    def _ets_count(self):
        """INEVTZONES of stress period 1 with ETS (the number of values per
        record of the EVS file), else None."""
        try:
            plan = self._ets_plan(strict=False)
        except (ValueError, AttributeError):
            return None
        return plan[0] if plan else None

    def _ets_ievt_checks(self, values):
        """With ETS and NEVTOP 2: an IEVT cell whose zone USG-T reads outside
        the IZNEVT array raises NotImplementedError, and an INIEVT that is
        not the full count raises ValueError."""
        structured = self.parent.structured
        for kper, u2d in sorted(self.ievt.transient_2ds.items()):
            arr = u2d.array
            if not arr.size:
                continue
            if structured and arr.max() > 0:
                raise NotImplementedError(
                    "MfUsgEvt: ETS with NEVTOP 2 and an IEVT layer above 1 in "
                    f"stress period {kper + 1}: IZNEVT has NROW*NCOL positions "
                    "(gwf2evt8u1.f :436) and USG-T looks up the zone of a cell "
                    "below layer 1 at a position outside that array (:453-455), "
                    "so the result depends on the build (the gfortran builds "
                    "measured give no ET there, probe E5b)"
                )
            if not structured and arr.max() + 1 > arr.size:
                raise NotImplementedError(
                    f"MfUsgEvt: ETS with NEVTOP 2 and IEVT node {arr.max() + 1} "
                    f"above the NIEVT = {arr.size} nodes of stress period "
                    f"{kper + 1}: USG-T takes the zone of IEVT node n from "
                    "position n of IZNEVT, which has NIEVT positions, so it "
                    "reads the zone of that node outside the array "
                    "(gwf2evt8u1.f :438, :453-455) and the result depends on "
                    "the build (probe E7)"
                )
        nrow, ncol = self.parent.nrow_ncol_nlay_nper[:2]
        ncpl = nrow * ncol if structured else None
        keys = self.ievt.transient_2ds
        first = min(keys) if keys else 0
        for kper, n in sorted(values.items()):
            if n >= 0 and (ncpl is None or n == ncpl):
                continue
            # a count >= 0 in a period without ievt data needs that data
            data = kper in keys or kper < first
            fix = "None" if ncpl is None or n < 0 or not data else f"{ncpl} or None"
            raise ValueError(
                f"MfUsgEvt: ETS with NEVTOP 2 and INIEVT {n} in stress period "
                f"{kper + 1}: USG-T applies the ET series records read after "
                "the first one only to the first INIEVT cells of IEVT, and to "
                "none for INIEVT < 0 (glo2basu1.f :3392), so the other EVT "
                "cells keep the rate of an earlier record. Set inievt of "
                f"stress period {kper + 1} to {fix} (None writes ievt with its "
                "full count)."
            )

    def check(self, f=None, verbose=True, level=1, checktype=None):
        """Check package data; with the ETS option also warn when the model
        has no adaptive time stepping: no OC package, an OC that is not
        MfUsgOc (it cannot write ATS) or an MfUsgOc without ATSA, NPTIMES or
        NPSTPS (USG-T stops, gwf2evt8u1.f :80-85), and when an ETS zone is
        above INEVTZONES (USG-T leaves that cell on EVTR, as zone 0, :455).
        See :meth:`flopy.pakbase.Package.check`."""
        from .mfusgoc import MfUsgOc

        chk = super().check(f=f, verbose=verbose, level=level, checktype=checktype)
        if not self.mxetzones:
            return chk
        oc = self.parent.get_package("OC")
        need = (
            "MfUsgEvt: the ETS option needs adaptive time stepping (ATSA, "
            "NPTIMES or NPSTPS in OC); "
        )
        if oc is None:
            warnings.warn(
                need + "the model has no OC package, and USG-T without OC "
                "stops (the gfortran builds measured with a runtime error)",
                UserWarning,
            )
        elif not isinstance(oc, MfUsgOc):
            warnings.warn(
                need + f"the model OC is {type(oc).__name__}, not MfUsgOc, and "
                "cannot write ATS: USG-T stops (gwf2evt8u1.f :80-85)",
                UserWarning,
            )
        elif not (oc.atsa or oc.nptimes > 0 or oc.npsteps > 0):
            warnings.warn(
                need + "without it USG-T stops (gwf2evt8u1.f :80-85)",
                UserWarning,
            )
        count = self._ets_count()
        if count is not None and self.iznevt is not None:
            for kper, u2d in sorted(self.iznevt.transient_2ds.items()):
                top = int(u2d.array.max()) if u2d.array.size else 0
                if top > count:
                    warnings.warn(
                        f"MfUsgEvt: iznevt of stress period {kper + 1} has zone "
                        f"{top} above INEVTZONES {count}: USG-T applies the ET "
                        "series only to zones 1 to INEVTZONES (gwf2evt8u1.f "
                        ":455) and leaves those cells on EVTR, as zone 0",
                        UserWarning,
                    )
        return chk

    def _ncells(self):
        """Maximum number of cells that have evapotranspiration (developed for
        MT3DMS SSM package).

        Returns
        -------
        ncells: int
            maximum number of evt cells

        """
        nrow, ncol, nlay, nper = self.parent.nrow_ncol_nlay_nper
        return nrow * ncol

    def _check_evtr_parm(self):
        """Validate the ``evtr_parm`` container/record structure before any use,
        so a malformed input fails with an actionable ``ValueError`` instead of an
        ``AttributeError`` (a list/string where a dict is expected) or a
        tuple-unpack error (a record that is not a ``(name, instance)`` pair).
        Semantic checks (range, duplicates, defined names, instances) are done in
        :meth:`_validate_active_params` once the structure is known to be sound.
        """
        if not isinstance(self.evtr_parm, dict):
            raise ValueError(
                "MfUsgEvt.write_file: evtr_parm must be a dict keyed by 0-based "
                f"stress period; got {type(self.evtr_parm).__name__}."
            )
        for kper, recs in self.evtr_parm.items():
            if isinstance(kper, bool) or not isinstance(kper, (int, np.integer)):
                raise ValueError(
                    f"MfUsgEvt.write_file: evtr_parm key {kper!r} must be an "
                    "integer stress period (0-based)."
                )
            if isinstance(recs, str) or not isinstance(recs, (list, tuple)):
                raise ValueError(
                    f"MfUsgEvt.write_file: evtr_parm[{kper}] must be a list of "
                    f"(name, instance) pairs; got {type(recs).__name__}."
                )
            for rec in recs:
                if (
                    isinstance(rec, str)
                    or not isinstance(rec, (list, tuple))
                    or len(rec) != 2
                ):
                    raise ValueError(
                        f"MfUsgEvt.write_file: evtr_parm[{kper}] record {rec!r} "
                        "must be a (name, instance_or_None) pair."
                    )
                name, instance = rec
                if not isinstance(name, str) or not name.strip():
                    raise ValueError(
                        f"MfUsgEvt.write_file: evtr_parm[{kper}] parameter name "
                        f"{name!r} must be a non-empty string."
                    )
                if instance is not None and not isinstance(instance, str):
                    raise ValueError(
                        f"MfUsgEvt.write_file: evtr_parm[{kper}] instance "
                        f"{instance!r} must be a string or None."
                    )

    def _resolve_parameters(self):
        """Resolve + validate EVT array parameters (EVTR) for a write.

        Accepts ``self.parameters`` as an ergonomic dict (built into a
        :class:`ModflowParBc` via the shared array-parameter machinery) or as an
        already-canonical :class:`ModflowParBc` (preserved from :meth:`load`).
        Returns ``(ModflowParBc or None, npevt)`` with ``npevt`` auto-computed
        from the definitions when omitted/0. Mirrors ``MfUsgEts`` (EVT uses the
        same UPARARRAL/UPARARRRP/UPARARRSUB2 machinery, PARTYP='EVT').
        """
        self._check_evtr_parm()
        if self.parameters is None:
            if any(self.evtr_parm.values()):
                raise ValueError(
                    "MfUsgEvt.write_file: evtr_parm activates parameters but none "
                    "are defined. Pass parameters={name: {...}} to author EVT "
                    "(EVTR) array parameters from scratch."
                )
            if self.npevt:
                raise ValueError(
                    f"MfUsgEvt.write_file: npevt={self.npevt} but no parameters "
                    "are defined; pass parameters={name: {...}} or npevt=0."
                )
            return None, 0

        # An empty parameters dict carries no definitions: fail directly rather
        # than building an empty ModflowParBc and tripping the first-period check.
        if isinstance(self.parameters, dict) and not self.parameters:
            raise ValueError(
                "MfUsgEvt.write_file: parameters is empty (no parameter "
                "definitions). Pass parameters={name: {...}} or parameters=None."
            )

        if isinstance(self.parameters, dict):
            bc_parms = build_array_parameter_bc_parms(
                self.parameters, "evt", prefix="MfUsgEvt.write_file"
            )
            params = mfparbc(bc_parms)
        else:
            params = self.parameters  # preserved ModflowParBc

        npevt = self.npevt if self.npevt else len(params.bc_parms)
        if npevt != len(params.bc_parms):
            raise ValueError(
                f"MfUsgEvt.write_file: NPEVT ({npevt}) must equal the number of "
                f"parameter definitions ({len(params.bc_parms)})."
            )
        self._validate_active_params(params)
        return params, npevt

    def _validate_active_params(self, params):
        """Validate ``evtr_parm`` activations against the (canonical) definitions.

        The first stress period must activate at least one parameter (USG-T
        reuses the previous period's EVTR when ``INEVTR<0``, so a first parametric
        period with ``INEVTR<0`` would reuse an uninitialized EVTR). Per period:
        no duplicate activation, the name must be defined, a time-varying
        parameter must name a known instance, a static one must not.
        """
        nper = self.parent.nrow_ncol_nlay_nper[3]
        if not self.evtr_parm.get(0):
            raise ValueError(
                "MfUsgEvt.write_file: the first stress period must activate EVTR "
                "parameters (evtr_parm[0]); USG-T cannot reuse a previous EVTR on "
                "the first parametric period."
            )
        for kper, recs in self.evtr_parm.items():
            if not 0 <= kper < nper:
                raise ValueError(
                    f"MfUsgEvt.write_file: evtr_parm stress period {kper} is out "
                    f"of range 0..{nper - 1}."
                )
            lowered = [name.lower() for name, _ in recs]
            if len(set(lowered)) != len(lowered):
                raise ValueError(
                    f"MfUsgEvt.write_file: a parameter is activated more than once "
                    f"in stress period {kper}: {recs}."
                )
            for name, instance in recs:
                pdef = params.bc_parms.get(name.lower())
                if pdef is None:
                    raise ValueError(
                        f"MfUsgEvt.write_file: active parameter '{name}' (stress "
                        f"period {kper}) is not defined in parameters."
                    )
                timevarying = pdef[0]["timevarying"]
                pinst = pdef[1]
                if timevarying:
                    if instance is None:
                        raise ValueError(
                            f"MfUsgEvt.write_file: parameter '{name}' is "
                            "time-varying (INSTANCES); activation must name an "
                            f"instance (stress period {kper})."
                        )
                    if str(instance).lower() not in pinst:
                        raise ValueError(
                            f"MfUsgEvt.write_file: parameter '{name}' has no "
                            f"instance '{instance}' (stress period {kper}); "
                            f"defined instances: {sorted(pinst)}."
                        )
                elif instance is not None and str(instance).lower() != "static":
                    raise ValueError(
                        f"MfUsgEvt.write_file: parameter '{name}' is static but is "
                        f"activated with instance '{instance}' (stress period "
                        f"{kper}); use None."
                    )

    def write_file(self, f=None):
        """
        Write the package file.

        Returns
        -------
        None

        """
        # Resolve + validate EVT array parameters before opening the file, so a
        # PARAMETER NPEVT header is never written without a complete, consistent
        # body (no partial file). ``params`` is a ModflowParBc (authored or
        # preserved); ``npevt`` is auto-computed when omitted.
        params, npevt = self._resolve_parameters()
        preserve = params is not None
        # transport items, checked before the file is opened
        header = self.parent._transport_header()
        factors = None
        if self.ietfactor > 0:
            if header:
                factors = _factor_text(
                    _transport_factors(
                        "MfUsgEvt etfactor",
                        self.etfactor,
                        self.parent._transport_mcompt("MfUsgEvt"),
                    ),
                    self.parent.free_format_input,
                    "10.2e",
                    "MfUsgEvt etfactor",
                )
            elif self.parent._transport_context()[0] == "removed":
                self.parent._transport_mcompt("MfUsgEvt")  # raises ValueError
        nrow, ncol, nlay, nper = self.parent.nrow_ncol_nlay_nper
        # INEVTZONES of every period with the ETS option, else None
        zones = self._ets_plan()
        # INIEVT of every period, checked before the file is opened; with
        # transport (header: IETFACTOR is written) or ETS the periods without
        # data write IEVT again
        if self.nevtop == 2:
            values = _ini_values(
                self.parent, self.nevtop, self.inievt, nper, "inievt", "nevtop"
            )
            if zones is not None:
                self._ets_ievt_checks(values)
            plan, low, reuse = _ini_plan(
                self.parent,
                self.ievt,
                values,
                nper,
                header or zones is not None,
                "INIEVT",
                "IEVT(MXNDEVT), MXNDEVT = NODLAY(1), gwf2evt8u1.f :101, :137; "
                "DO L=1,INIEVT, gwt2bndsu1.f :3177-3182",
            )
            if low or reuse:
                _ini_warning(
                    "MfUsgEvt",
                    "inievt",
                    "INIEVT",
                    "IEVT",
                    "gwt2bndsu1.f :3177-3181",
                    low,
                    reuse,
                    nrow * ncol if self.parent.structured else None,
                )
        if f is not None:
            f_evt = f
        else:
            f_evt = open(self.fn_path, "w")
        f_evt.write(f"{self.heading}\n")
        # Item 1: optional PARAMETER NPEVT line (UPARARRAL) before item 2.
        if preserve:
            f_evt.write(f"PARAMETER {npevt:10d}\n")
        f_evt.write(f"{self.nevtop:10d}{self.ipakcb:10d}")

        # USG-T's reader takes 3 integers (NEVTOP IEVTCB IETFACTOR) whenever
        # BCT is in the name file, so IETFACTOR must always be present then.
        if header:
            f_evt.write(f"{self.ietfactor:10d}")
        # ETS option: USG-T finds the word anywhere on the line (:75-96)
        if zones is not None:
            f_evt.write(f" ETS {self.mxetzones}")
        f_evt.write("\n")

        if self.nevtop == 2:
            # USG-T validates the IEVT index: a structured layer in 1..NLAY,
            # or an unstructured node in 1..NODES (1-based in the file). Internal
            # values are 0-based, so check [0, NLAY-1] / [0, NODES-1].
            if self.parent.structured:
                hi, kind = nlay, "layer"
            else:
                from ._tabrich import node_count

                hi, kind = node_count(self.parent), "node"
            ievt = {}
            for kper, u2d in self.ievt.transient_2ds.items():
                arr = u2d.array  # 0-based internal
                if arr.size and (arr.min() < 0 or arr.max() > hi - 1):
                    raise ValueError(
                        f"EVT ievt (0-based {kind}) must be in [0, {hi - 1}] for "
                        f"NEVTOP=2; stress period {kper} is out of range."
                    )
                ievt[kper] = arr + 1  # 1-based file
            ievt = Transient2d(
                self.parent,
                self.ievt.shape,
                self.ievt.dtype,
                ievt,
                self.ievt.name,
            )
            if not self.parent.structured:
                mxndevt = np.max(
                    [u2d.array.size for kper, u2d in self.ievt.transient_2ds.items()]
                )
                f_evt.write(f"{mxndevt:10d}\n")

        # USG-T reads the MCOMPT ETFACTOR values only when ietfactor>0.
        if factors is not None:
            f_evt.write(factors)

        # EVT parameter definitions (preserved from load or authored from scratch)
        if preserve:
            write_array_parameter_defs(f_evt, params)

        for n in range(nper):
            insurf, surf = self.surf.get_kper_entry(n)
            if preserve:
                # EVTR is defined by active parameters: INEVTR = count (>=1),
                # or -1 to reuse the previous period's EVTR.
                recs = self.evtr_parm.get(n)
                inevtr = len(recs) if recs else -1
                evtr = None
            else:
                inevtr, evtr = self.evtr.get_kper_entry(n)
            inexdp, exdp = self.exdp.get_kper_entry(n)
            inievt = -1
            if self.nevtop == 2:
                # the count of the plan, and IEVT written again with transport
                inievt, src = plan[n]
                if src is not None:
                    file_entry_ievt = ievt.get_kper_entry(src)[1]
            comment = f"Evapotranspiration dataset 5 for stress period {n + 1}"
            f_evt.write(f"{insurf:10d}{inevtr:10d}{inexdp:10d}{inievt:10d} ")
            # with ETS the keyword goes in every period: without it USG-T
            # reads IZNEVT with 0 zones (gwf2evt8u1.f :213, :434)
            if zones is not None:
                f_evt.write(f"INEVTZONES {zones[n]} ")
            f_evt.write(f"#{comment}\n")

            if insurf >= 0:
                f_evt.write(surf)
            if inevtr >= 0:
                if preserve:
                    # active-parameter records replace the EVTR array
                    write_active_array_parameters(f_evt, self.evtr_parm[n])
                else:
                    f_evt.write(evtr)
            if inexdp >= 0:
                f_evt.write(exdp)
            if self.nevtop == 2 and inievt >= 0:
                f_evt.write(file_entry_ievt)
            # IZNEVT after IEVT (gwf2evt8u1.f :435-438); a period that reads
            # EVTR without iznevt data writes the current zones
            if zones is not None and zones[n] >= 0:
                f_evt.write(self._zone_entry(n))

        f_evt.close()

    @classmethod
    def load(cls, f, model, nper=None, ext_unit_dict=None, expand_parameters=False):
        """
        Load an existing package.

        Parameters
        ----------
        f : filename or file handle
            File to load.
        model : model object
            The model object (of type :class:`flopy.mfusg.mf.MfUsg`) to
            which this package will be added.
        nper : int
            The number of stress periods.  If nper is None, then nper will be
            obtained from the model object. (default is None).
        ext_unit_dict : dictionary, optional
            If the arrays in the file are specified using EXTERNAL,
            or older style array control records, then `f` should be a file
            handle.  In this case ext_unit_dict is required, which can be
            constructed using the function
            :class:`flopy.utils.mfreadnam.parsenamefile`.

        Returns
        -------
        evt : MfUsgEvt object
            MfUsgEvt object.

        Examples
        --------

        >>> import flopy
        >>> m = flopy.mfusg.MfUsg()
        >>> evt = flopy.mfusg.mfevt.load('test.evt', m)

        """
        if model.verbose:
            print("loading evt package file...")

        openfile = not hasattr(f, "read")
        if openfile:
            filename = f
            f = open(filename, "r")

        # Dataset 0 -- header
        while True:
            line = f.readline()
            if line[0] != "#":
                break
        npar = 0
        if line.strip().lower().split()[:1] == ["parameter"]:
            raw = line.strip().split()
            if len(raw) < 2:
                raise ValueError(
                    "MfUsgEvt.load: PARAMETER line must be 'PARAMETER <NPEVT>'; "
                    f"got {line.strip()!r}."
                )
            try:
                npar = int(raw[1])
            except ValueError:
                raise ValueError(
                    "MfUsgEvt.load: PARAMETER line must be 'PARAMETER <NPEVT>' "
                    f"with an integer count; got {raw[1]!r}."
                )
            if npar > 0:
                if model.verbose:
                    print("  Parameters detected. Number of parameters = ", npar)
            line = f.readline()
        # Dataset 2: NEVTOP IEVTCB [IETFACTOR with BCT in the name file]
        t = line.strip().split()
        header = model._transport_header()
        if model.free_format_input:
            nevtop = int(t[0])
            ipakcb = int(t[1])
            ietfactor = type_from_iterable(t, 2) if header else 0
        else:  # FORMAT(3I10) with BCT, (2I10) without
            ints = _fixed_ints(line, 3 if header else 2, "MfUsgEvt.load")
            nevtop, ipakcb = ints[0], ints[1]
            ietfactor = ints[2] if header else 0

        # ETS option: URWORD finds the word ETS on the line, comments
        # included, in any case, while the search starts before column 200
        # (gwf2evt8u1.f :74-96); the word sets the option whatever its number
        # (:78, :93), which only USG-T prints: without a number > 0 the number
        # of zones is INEVTZONES of stress period 1 (:434)
        words = _item2_words(line)
        ets = "ETS" in words
        mxetzones = _word_int(words, "ETS", 0, f if openfile else None) if ets else 0

        # dataset 2b for mfusg
        if not model.structured and nevtop == 2:
            line = f.readline()
            t = line.strip().split()
            mxndevt = int(t[0])

        # dataset 2c for mfusg: ETFACTOR(MCOMPT) when ietfactor > 0 (0 -> 0.0,
        # < 0 -> 1.0 for every component, no record)
        etfactor = 1.0 if ietfactor < 0 else 0.0
        if header and ietfactor > 0:
            try:
                mcompt = model._transport_mcompt("MfUsgEvt.load")
                read = (
                    _read_free_values if model.free_format_input else _read_fixed_values
                )
                etfactor = read(f, mcompt, "MfUsgEvt.load ETFACTOR")
            except ValueError:
                if openfile:
                    f.close()
                raise

        # Dataset 3 and 4 - parameters data
        pak_parms = None
        if npar > 0:
            pak_parms = mfparbc.loadarray(f, npar, model.verbose)

        if nper is None:
            nrow, ncol, nlay, nper = model.get_nrow_ncol_nlay_nper()
        else:
            nrow, ncol, nlay, _ = model.get_nrow_ncol_nlay_nper()

        u2d_shape = (nrow, ncol)

        # Read data for every stress period
        surf = {}
        evtr = {}
        exdp = {}
        ievt = {}
        evtr_parm_d = {}
        iznevt = {}
        inznevt = {}
        current_surf = []
        current_evtr = []
        current_exdp = []
        current_ievt = []
        # NEVTOP=2: the INIEVT read in every period
        inievt_read = {}
        # stress periods that read EVTR (an array or parameter records)
        evtr_read = set()
        for iper in range(nper):
            line = f.readline()
            t = line.strip().split()
            # INEVTZONES c (0 without the word): RP reads the line into 200
            # characters and URWORD blanks the last one, so the word counts up
            # to column 199 (gwf2evt8u1.f :195, :212-227); USG-T reads the
            # value with or without ETS and stops if it is not an integer,
            # and without ETS does not use it (:427)
            words = _words(line[:199])
            if "INEVTZONES" in words:
                n = _word_int(words, "INEVTZONES", iper + 1, f if openfile else None)
                if ets:
                    inznevt[iper] = n
            elif ets:
                inznevt[iper] = 0
            if ets and iper == 0 and mxetzones <= 0:
                # USG-T only prints the number after ETS; the number of
                # zones is INEVTZONES (gwf2evt8u1.f :434)
                mxetzones = inznevt[0] if inznevt[0] > 0 else 1
            insurf = int(t[0])
            inevtr = int(t[1])
            inexdp = int(t[2])

            if nevtop == 2:
                inievt = int(t[3])
                inievt_read[iper] = inievt
                if (not model.structured) and (inievt >= 0):
                    u2d_shape = (1, inievt)
            elif not model.structured:
                u2d_shape = (1, ncol[0])

            if insurf >= 0:
                if model.verbose:
                    print(f"   loading surf stress period {iper + 1:3d}...")
                t = Util2d.load(f, model, u2d_shape, np.float32, "surf", ext_unit_dict)
                current_surf = t
                # a period that reuses an array (flag < 0) has no data
                surf[iper] = current_surf

            if inevtr >= 0:
                evtr_read.add(iper)
                if npar == 0:
                    if model.verbose:
                        print(f"   loading evtr stress period {iper + 1:3d}...")
                    t = Util2d.load(
                        f,
                        model,
                        u2d_shape,
                        np.float32,
                        "evtr",
                        ext_unit_dict,
                    )
                else:
                    records = read_active_array_parameters(f, inevtr, pak_parms)
                    evtr_parm_d[iper] = records
                    # ModflowParBc keeps names and instances in lower case
                    # (mfparbc.py :102), as ModflowEvt.load reads them
                    parm_dict = {
                        name.lower(): (inst.lower() if inst else "static")
                        for name, inst in records
                    }
                    t = mfparbc.parameter_bcfill(model, u2d_shape, parm_dict, pak_parms)

                current_evtr = t
                evtr[iper] = current_evtr
            if inexdp >= 0:
                if model.verbose:
                    print(f"   loading exdp stress period {iper + 1:3d}...")
                t = Util2d.load(f, model, u2d_shape, np.float32, "exdp", ext_unit_dict)
                current_exdp = t
                exdp[iper] = current_exdp
            if nevtop == 2:
                if inievt >= 0:
                    if model.verbose:
                        print(f"   loading ievt stress period {iper + 1:3d}...")
                    t = Util2d.load(
                        f, model, u2d_shape, np.int32, "ievt", ext_unit_dict
                    )
                    current_ievt = Util2d(
                        model, u2d_shape, np.int32, t.array - 1, "ievt"
                    )
                    ievt[iper] = current_ievt
            if ets and inznevt[iper] >= 0:
                if model.verbose:
                    print(f"   loading iznevt stress period {iper + 1:3d}...")
                try:
                    iznevt[iper] = Util2d.load(
                        f, model, u2d_shape, np.int32, "iznevt", ext_unit_dict
                    )
                except Exception:
                    if openfile:
                        f.close()
                    raise

        if openfile:
            f.close()

        # create evt object
        args = {}
        args["ievt"] = ievt
        args["nevtop"] = nevtop
        args["evtr"] = evtr
        args["surf"] = surf
        args["exdp"] = exdp
        args["ipakcb"] = ipakcb

        args["mxetzones"] = mxetzones
        args["ietfactor"] = ietfactor
        args["etfactor"] = etfactor
        # inievt: every period on a structured grid; on DISU only the reuse
        # (INIEVT < 0), the other counts come from the ievt arrays
        if nevtop == 2 and model.structured:
            args["inievt"] = inievt_read
        elif nevtop == 2:
            args["inievt"] = {k: n for k, n in inievt_read.items() if n < 0} or None
        if ets:
            # a period after the first that reads EVTR, or IEVT with other
            # nodes, and reuses the zones keeps that EVTR in place of the
            # series (gwf2evt8u1.f :273-300, :428-433, :452-457): the value
            # is kept, and write_file rejects it until it is left out of
            # inznevt or iznevt is given
            reread = _ievt_reread(model, nevtop, {k: u.array for k, u in ievt.items()})
            again = sorted(k for k in evtr_read | reread if k > 0 and inznevt[k] < 0)
            if again:
                periods = ", ".join(str(k + 1) for k in again)
                warnings.warn(
                    f"MfUsgEvt.load: ETS and stress period {periods} read EVTR "
                    "or IEVT with other nodes, with INEVTZONES < 0: USG-T keeps "
                    "the EVTR of each IEVT position in place of the ET series "
                    "until it reads the next series record (gwf2evt8u1.f "
                    ":273-300, :428-433, :452-457). The values are kept "
                    "and write_file rejects them (ValueError) until they are "
                    "left out of inznevt (the current zones are then written) "
                    "or iznevt is given for those periods.",
                    UserWarning,
                )
            args["iznevt"] = iznevt
            args["inznevt"] = inznevt
            if nevtop == 2:
                _short_inievt_warning(model, inievt_read)

        # If the file is parameterized, either preserve the parameter syntax
        # (default) or expand it to concrete EVTR arrays (expand_parameters=True
        # -> legacy "Expanded valid write", NPEVT=0 on output).
        if pak_parms is not None and not expand_parameters:
            args["npevt"] = npar
            args["parameters"] = pak_parms
            args["evtr_parm"] = evtr_parm_d

        # determine specified unit number
        unitnumber = None
        filenames = [None, None]
        if ext_unit_dict is not None:
            unitnumber, filenames[0] = model.get_ext_dict_attr(
                ext_unit_dict, filetype=cls._ftype()
            )
            _, filenames[1] = model.get_ext_dict_attr(ext_unit_dict, unit=ipakcb)

        # return evt object
        return cls(model, unitnumber=unitnumber, filenames=filenames, **args)

    @staticmethod
    def _ftype():
        return "EVT"

    @staticmethod
    def _defaultunit():
        return 22
