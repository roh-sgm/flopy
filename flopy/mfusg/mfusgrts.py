"""
mfusgrts module.

Contains the MfUsgRts class (USG-T recharge time-series file, name-file type
RTS) and the base class shared with MfUsgEvs. Note that the user can access
the MfUsgRts class as `flopy.mfusg.MfUsgRts`.
"""

import os
import re
import warnings
from pathlib import Path

import numpy as np

from ..pakbase import Package
from ..utils.utils_def import get_unitnumber_from_ext_unit_dict

# list-directed REAL: optional sign, digits with an optional point, optional
# exponent with E or D (READ(unit,*))
_NUM_RE = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eEdD][+-]?\d+)?")
_REPEAT_RE = re.compile(r"(\d+)\*(.*)")
# characters a package line of the name file cannot carry (no quoting)
_NAM_UNSAFE = " ,\t'\""


# items of a scanned line that are not number texts
_NULL, _COMMENT, _SLASH = object(), object(), object()


def _number(token, ln, who):
    if not _NUM_RE.fullmatch(token):
        raise ValueError(f"{who}: line {ln}: {token!r} is not a number")
    return float(token.replace("d", "e").replace("D", "e"))


def _line_tokens(line, starts_record, after_comma):
    """Items of one line as READ(unit,*) scans them, not yet checked: number
    texts, _NULL, and _COMMENT or _SLASH last (the line is not scanned past
    them). Blanks and commas separate values; a comma at the end of the line
    only separates; a comma that starts the line is a null value when the
    line starts a record or the line before ended with a comma, else it only
    separates. Returns the items and whether the line ends with a comma."""
    cut = len(line)
    for mark in "#/":
        if mark in line:
            cut = min(cut, line.index(mark))
    stop = [_COMMENT if line[cut] == "#" else _SLASH] if cut < len(line) else []
    text = line[:cut].strip()
    if not text:
        return stop, False
    ends_comma = text.endswith(",") and not stop
    raw = re.split(r"\s*,\s*|\s+", text)
    if ends_comma:
        raw = raw[:-1]
    if raw and raw[-1] == "" and stop:
        raw = raw[:-1]  # "value, /": the comma only separates
    if raw and raw[0] == "" and not (starts_record or after_comma):
        raw = raw[1:]
    items = []
    for token in raw:
        m = _REPEAT_RE.fullmatch(token)
        if not token:
            items.append(_NULL)
        elif m and int(m.group(1)) > 0:
            items += [m.group(2) or _NULL] * int(m.group(1))
        else:
            items.append(token)
    return items + stop, ends_comma


def _values_after(items, lines):
    """Number of values (numbers, nulls or other words) in items and in the
    lines that follow, up to a comment or a slash on each line."""
    count = sum(1 for i in items if i is not _COMMENT and i is not _SLASH)
    for line in lines:
        items, _ = _line_tokens(line, False, False)
        count += sum(1 for i in items if i is not _COMMENT and i is not _SLASH)
    return count


def _read_records(lines, nzones, who):
    """Records as USG-T reads them with READ(unit,*): each record takes the
    next 3 + nzones values, from as many lines as needed; the rest of its
    last line is not read (dropped, with a warning). Blank lines are skipped.
    Before the last value of a record, a comment, a slash and a null value
    are rejected. Lines after the last complete record that do not make a
    complete record are rejected as such."""
    n = 3 + nzones
    records, spans, dropped = [], [], []
    pending, start, used, after_comma = [], None, 0, False

    def reject(ln, msg, rest=None):
        """Raise msg, or the message for lines after the last complete
        record when no complete record can follow (rest: the items of line
        ln from the rejected one on; None at the end of the file)."""
        left = 0 if rest is None else _values_after(rest, lines[ln:])
        if records and len(pending) + left < n:
            last, tend = spans[-1][0], records[-1][1]
            raise ValueError(
                f"{who}: line {ln} is after the last complete record (line "
                f"{last}) and does not make a complete record. USG-T does not "
                "read it when the tend of that record "
                f"({tend!r}) is far after the end of the simulated time, but "
                "reads it as a record when a time step of the run is planned "
                "past that tend. Remove it"
            )
        raise ValueError(f"{who}: line {ln}{msg}")

    for ln, line in enumerate(lines, 1):
        if not line.strip():
            continue
        items, ends_comma = _line_tokens(line, not pending, after_comma)
        if not pending:
            start, used = ln, 0
        used += 1
        for k, item in enumerate(items):
            if item is _COMMENT:
                reject(
                    ln,
                    " has a comment ('#') before the last value of a record; "
                    "USG-T reads it as a number and stops ('Bad real number'). "
                    "Remove the comment or put it after the last value of the "
                    "record",
                    items[k:],
                )
            if item is _SLASH:
                reject(
                    ln,
                    " has '/' before the last value of a record, which ends the "
                    "record early; USG-T then keeps the values of the previous "
                    "record. Write every value of the record",
                    items[k:],
                )
            if item is _NULL:
                if not pending and k == 0 and line.strip().startswith(","):
                    reject(
                        ln,
                        " starts a record with a comma, which USG-T reads as "
                        "a null value: the values that follow are read one "
                        "place later (after the first record, tstart keeps "
                        "the value of the previous record). Write every value "
                        "of the record",
                        items[k:],
                    )
                reject(
                    ln,
                    " has a null value (',,' or 'r*') before the last value of a "
                    "record; USG-T keeps the value of the previous record. Write "
                    "every value of the record",
                    items[k:],
                )
            if not _NUM_RE.fullmatch(item):
                reject(ln, f": {item!r} is not a number", items[k:])
            pending.append(_number(item, ln, who))
            if len(pending) == n:
                if k + 1 < len(items):
                    dropped.append(ln)
                break
        after_comma = ends_comma and bool(pending) and len(pending) < n
        if len(pending) == n:
            records.append(pending)
            spans.append((start, used))
            pending = []
    if pending:
        reject(
            start,
            " starts an incomplete record at the end of the file: "
            f"{len(pending)} of {n} values (tstart, tend, factor and {nzones} "
            "zone values); USG-T stops at the end of the file",
        )
    if not records:
        raise ValueError(f"{who}: the file has no record")
    for i in range(1, len(records)):
        (start, used), tstart, prev_tend = spans[i], records[i][0], records[i - 1][1]
        if used > 1 and tstart > prev_tend:
            raise ValueError(
                f"{who}: the record at line {start} is on {used} lines and starts "
                f"after a gap (tstart {tstart!r} > previous tend {prev_tend!r}); "
                "USG-T rereads it after BACKSPACE, which goes back one line "
                "only, and reads wrong values. Write one record per line"
            )
    multi = [s for s, u in spans if u > 1]
    if multi:
        warnings.warn(
            f"{who}: records on more than one line (first at line {multi[0]}) "
            "are read as USG-T reads them and are written back on one line",
            UserWarning,
            stacklevel=3,
        )
    if dropped:
        warnings.warn(
            f"{who}: text after the last value of a record (lines {dropped}) "
            "is not read by USG-T and is dropped",
            UserWarning,
            stacklevel=3,
        )
    return records


class _MfUsgSeries(Package):
    """Base class of the USG-T time-series files RTS and EVS.

    Subclasses set ``_who``, ``_min_zones``, ``_ftype``, ``_defaultunit``,
    ``_model_nzones`` and ``_model_messages``.
    """

    _who = "MfUsgSeries"
    _min_zones = 0
    _extension = "txt"

    def __init__(
        self,
        model,
        data,
        extension=None,
        unitnumber=None,
        filenames=None,
    ):
        data = self._checked_data(data)
        if extension is None:
            extension = self._extension
        if unitnumber is None:
            unitnumber = self._defaultunit()
        super().__init__(
            model,
            extension=extension,
            name=self._ftype(),
            unit_number=unitnumber,
            filenames=filenames,
        )
        self.data = data
        self.parent.add_package(self)

    @classmethod
    def _checked_data(cls, data):
        """data as a float64 table (nrec, 3 + nzones), checked; a copy."""
        who = cls._who
        try:
            arr = np.array(data, dtype=np.float64)
        except (TypeError, ValueError) as err:
            raise ValueError(
                f"{who}: data must be a table of numbers (one row per record)"
            ) from err
        ncol = 3 + cls._min_zones
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < ncol:
            raise ValueError(
                f"{who}: data must be a 2-D table with at least one record and "
                f"{ncol} or more columns (tstart, tend, factor and one value per "
                f"zone); got shape {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{who}: data has values that are not finite")
        return arr

    @property
    def nzones(self):
        """Number of zone values per record."""
        return np.asarray(self.data).shape[1] - 3

    @property
    def tstart(self):
        """Start time of each record."""
        return np.asarray(self.data)[:, 0]

    @property
    def tend(self):
        """End time of each record."""
        return np.asarray(self.data)[:, 1]

    @property
    def factor(self):
        """Factor of each record."""
        return np.asarray(self.data)[:, 2]

    @property
    def values(self):
        """Zone values of each record (nrec, nzones)."""
        return np.asarray(self.data)[:, 3:]

    def write_file(self, check=True, f=None):
        """
        Write the package file: one record per line.

        Parameters
        ----------
        check : bool
            Run check() first (it only warns). Default True.
        f : str or file handle, optional
            File to write instead of the package file. A file handle is left
            open.

        Returns
        -------
        None

        """
        data = self._checked_data(self.data)
        if check:
            self.check(verbose=False)
        text = "".join(" ".join(repr(float(v)) for v in row) + "\n" for row in data)
        if f is not None and hasattr(f, "write"):
            f.write(text)
            return
        fn = self.fn_path if f is None else f
        folder = os.path.dirname(fn)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(fn, "w") as fh:
            fh.write(text)

    def check(self, f=None, verbose=True, level=1, checktype=None):
        """
        Check the series against the model: it only warns (UserWarning and
        the check summary).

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
        check object
        """
        chk = self._get_check(f, verbose, level, checktype)
        data = self._checked_data(self.data)
        tstart, tend = data[:, 0], data[:, 1]
        msgs = list(self._model_messages(data.shape[1] - 3))
        for i in np.nonzero(tend <= tstart)[0]:
            msgs.append(
                f"record {i + 1}: tend {tend[i]!r} is not after tstart {tstart[i]!r}"
            )
        for i in np.nonzero(tend[1:] <= tend[:-1])[0]:
            msgs.append(
                f"record {i + 2}: tend {tend[i + 1]!r} is not after the tend of "
                f"record {i + 1} ({tend[i]!r}); USG-T stops the run early with "
                "a negative time step and still reports normal termination"
            )
        total = self._simulated_time()
        if total is not None and tend.max() <= total:
            msgs.append(
                f"the largest tend ({tend.max()!r}) is not after the end of the "
                f"simulated time ({total!r}); USG-T reads one more record there "
                "and stops at the end of the file"
            )
        if tstart[0] > 0:
            msgs.append(
                f"the first record (tstart {tstart[0]!r}) applies from the start "
                "of the simulation: USG-T reads it in stress period 1 whatever "
                "its tstart"
            )
        for msg in msgs:
            warnings.warn(f"{self._who}: {msg}", UserWarning, stacklevel=2)
            chk._add_to_summary("Warning", package=self._ftype(), desc=msg)
        chk.summarize()
        return chk

    def _simulated_time(self):
        dis = self.parent.get_package("DIS") or self.parent.get_package("DISU")
        if dis is None:
            return None
        return float(np.sum(dis.perlen.array))

    def _model_messages(self, nzones):
        return []

    @classmethod
    def _model_nzones(cls, model):
        return None

    @classmethod
    def load(
        cls,
        f,
        model,
        nzones=None,
        ext_unit_dict=None,
        unitnumber=None,
        filenames=None,
        check=True,
    ):
        """
        Load a series file.

        Parameters
        ----------
        f : filename or file handle
            File to load. A file handle given by the caller is left open.
        model : model object
            The model object (of type :class:`flopy.mfusg.MfUsg`) to
            which this package will be added.
        nzones : int, optional
            Number of zone values per record (INRCHZONES / INEVTZONES of
            stress period 1). See the class for the default.
        ext_unit_dict : dictionary, optional
            If the arrays in the file are specified using EXTERNAL,
            or older style array control records, then `f` should be a file
            handle.  In this case ext_unit_dict is required, which can be
            constructed using the function
            :class:`flopy.utils.mfreadnam.parsenamefile`.
        unitnumber, filenames : optional
            Unit and file name of the package (default: see the class).
        check : bool
            Run check() after loading (it only warns). Default True.

        Returns
        -------
        package object

        """
        who = f"{cls._who}.load"
        if nzones is None:
            nzones = cls._model_nzones(model)
        if nzones is None:
            raise ValueError(
                f"{who}: the number of zones is not known; pass nzones "
                "(INRCHZONES / INEVTZONES of stress period 1)"
            )
        if (
            isinstance(nzones, bool)
            or not isinstance(nzones, (int, np.integer))
            or nzones < cls._min_zones
        ):
            raise ValueError(
                f"{who}: the number of zones must be an integer >= "
                f"{cls._min_zones}, got {nzones!r}"
            )
        openfile = not hasattr(f, "read")
        if openfile:
            with open(f) as fh:
                lines = fh.read().splitlines()
        else:
            lines = f.read().splitlines()
        records = _read_records(lines, int(nzones), who)

        if ext_unit_dict is not None:
            unit, fname = get_unitnumber_from_ext_unit_dict(model, cls, ext_unit_dict)
            unitnumber = unit if unitnumber is None else unitnumber
            filenames = fname[0] if filenames is None else filenames
        if openfile:
            unitnumber, filenames = cls._adopt(model, f, unitnumber, filenames, who)
        pkg = cls(
            model,
            data=records,
            unitnumber=unitnumber,
            filenames=filenames,
        )
        if check:
            pkg.check(verbose=False)
        return pkg

    @classmethod
    def _adopt(cls, model, path, unitnumber, filenames, who):
        """Unit and file name of the name-file entry kept for this file (the
        package takes its place, see MfUsg)."""
        entries = getattr(model, "_preserved_nam_entries", [])
        real = os.path.realpath(path)
        for e in entries:
            if e["filetype"] != cls._ftype() or os.path.realpath(e["source"]) != real:
                continue
            if unitnumber is None:
                unitnumber = e["unit"]
            if filenames is None:
                rel = Path(os.path.relpath(e["source"], e["source_ws"])).as_posix()
                if e["inside_ws"] and not any(c in rel for c in _NAM_UNSAFE):
                    filenames = rel
                    warnings.warn(
                        f"{who}: the {cls._ftype()} file {rel} of the name file "
                        "is now written by this package: write_input replaces "
                        "it, rewritten with FloPy's format (one record per line)",
                        UserWarning,
                        stacklevel=3,
                    )
                else:
                    warnings.warn(
                        f"{who}: the {cls._ftype()} file {e['path']} cannot be "
                        "written in a package line of the name file (spaces, "
                        "commas, quotes or outside the workspace); the package "
                        f"uses the default name {model.name}.{cls._extension}",
                        UserWarning,
                        stacklevel=3,
                    )
            if e["options"]:
                warnings.warn(
                    f"{who}: the options {e['options']} of the {cls._ftype()} "
                    "name-file entry are dropped (a package line of the name "
                    "file has no options)",
                    UserWarning,
                    stacklevel=3,
                )
            break
        return unitnumber, filenames


class MfUsgRts(_MfUsgSeries):
    """
    USG-T recharge time-series file (name-file type RTS).

    RCH reads it when its first record has the RTS option and ATS is on in
    OC (without ATS USG-T stops). Each record, read with READ(unit,*), is::

        tstart tend factor value(1) ... value(nzones)

    nzones is INRCHZONES of stress period 1 of RCH, not the number given with
    the RTS option (gwf2rch8u1.f:408). USG-T reads the first record in
    stress period 1 and applies it from the start, whatever its tstart; it
    reads the next record when the time reaches tend. A record whose tstart
    is later gives zero series recharge until tstart (a gap). The recharge of
    a node is the RECH of the period plus value(zone) * area * factor
    (glo2basu1.f:3357). USG-T reads the next record when a time step is
    planned past tend (glo2basu1.f:3433-3436), also at the last time step:
    when the last tend does not reach the end of the simulated time, or is
    only a little after it (1 day after the end of a 10-day run, for
    example), USG-T reads one more record and stops at the end of the file.
    Write a last tend far after the end of the simulated time (1.0e6 for a
    10-day run, for example); check() warns only when the last tend does not
    reach the end. When the end of a stress period cuts such a planned step
    short, the next record is already read, and with a tstart after the end
    of the period the series gives no recharge (a gap) from the end of the
    period to that tstart. Probe 5a, DISU, records 0-6 and 6-1e6 with two
    periods of 5 days: series recharge 0 from day 5 to 6 instead of the
    rate of the first record (the same with EVS). Records whose tend falls
    on the end of a stress period avoid it; FloPy does not check it. The
    first tend must be after the end of the first time
    step (DELTAT of OC): with a first tend before it USG-T reports a negative
    time step and ends the run early with normal termination, and with a
    first tend equal to it the gfortran builds of USG-T stop with an error;
    check() does not warn about it.

    Text after the last value of a record (a comment, for example) is not
    read; '#', '/' or a null value before it are rejected (USG-T stops on
    '#' and keeps values of the previous record for the others). Lines after
    the last complete record that do not make a complete record (a comment,
    '/', text or part of a record) are rejected, although USG-T does not
    read them when the last tend is far after the end of the simulated
    time. A number with an exponent but no exponent letter (1.0-3) is
    rejected, although USG-T reads it.

    The class keeps one nzones for the whole file. USG-T sets the count again
    in each stress period with INRCHZONES n > 0 (gwf2rch8u1.f:408); MfUsgRch
    writes it for period 1 only, but a hand-written RCH that changes it
    between periods reads records of another length, and this class cannot
    read that file.

    FloPy writes one record per line (USG-T rereads a record after a gap with
    BACKSPACE, which goes back one line). MfUsg.load loads the RTS file as a
    package when it loads the model RCH with the RTS option and the entry is
    a relative path inside the workspace without options (see load_only of
    :meth:`flopy.mfusg.MfUsg.load`); any other entry stays an opaque
    reference. :meth:`load` without nzones takes INRCHZONES of stress
    period 1 of the model RCH with the RTS option. A series package added to a
    model takes the place of the RTS entry kept from the loaded name file;
    loaded from that file, it takes its unit and relative path, and
    write_input then rewrites the file with FloPy's format.

    Parameters
    ----------
    model : model object
        The model object (of type :class:`flopy.mfusg.MfUsg`) to which
        this package will be added.
    data : array_like (nrec, 3 + nzones)
        Records: tstart, tend, factor and one value per zone (nzones >= 1).
    extension : str, optional
        File extension (default is 'rts').
    unitnumber : int, optional
        FORTRAN unit number for this package (default is 161).
    filenames : str or list of str, optional
        File name of the package (default is the model name and the
        extension). write_input writes the file of a package built with
        this constructor and replaces a file of that name without a warning
        (for example the RTS file of a loaded name file with the default
        name); :meth:`load` warns.

    Attributes
    ----------
    data : numpy.ndarray of float64

    Examples
    --------

    >>> import flopy
    >>> ml = flopy.mfusg.MfUsg(structured=False)
    >>> rts = flopy.mfusg.MfUsgRts(
    ...     ml, data=[[0.0, 4.0, 1.0, 1.0e-3, 2.0e-3], [4.0, 1.0e6, 1.0, 0.0, 0.0]]
    ... )
    >>> rts.nzones
    2
    """

    _who = "MfUsgRts"
    _min_zones = 1
    _extension = "rts"

    @staticmethod
    def _ftype():
        return "RTS"

    @staticmethod
    def _defaultunit():
        return 161

    @classmethod
    def _model_nzones(cls, model):
        rch = model.get_package("RCH")
        if rch is None or not getattr(rch, "mxrtzones", 0):
            return None
        return _rch_zone_count(rch)

    def _model_messages(self, nzones):
        rch = self.parent.get_package("RCH")
        if rch is None:
            return []
        if not getattr(rch, "mxrtzones", 0):
            return ["the model RCH has no RTS option: USG-T does not read this file"]
        count = _rch_zone_count(rch)
        if count is not None and count != nzones:
            return [
                f"{nzones} zone values per record, but RCH reads {count} RTS "
                "zones in stress period 1 (INRCHZONES); USG-T reads "
                f"{count} values after tstart, tend and factor"
            ]
        return []


def _rch_zone_count(rch):
    """INRCHZONES of stress period 1 of an MfUsgRch with RTS, or None."""
    from .mfusgrch import _rts_seepelev_plan

    try:
        plan = _rts_seepelev_plan(
            rch.parent.nrow_ncol_nlay_nper[3],
            rch.rech.shape,
            rch.mxrtzones,
            rch.seepelev,
            rch.iznrch,
            rch.selev,
            rch.iniznrch,
            rch.inselev,
        )
    except (ValueError, AttributeError):
        return None
    return plan[0][0] if plan else None
