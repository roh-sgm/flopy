"""
Mfusgsfr module.

Contains the MfUsgSfr class. Note that the user can access
the MfUsgSfr class as `flopy.mfusg.MfUsgSfr`.
"""

import io
import math
import warnings

import numpy as np

from ..modflow.mfsfr2 import (
    ModflowSfr2,
    _get_dataset,
    _parse_1c,
    _parse_6a,
)
from ..utils.flopy_io import line_parse
from ..utils.optionblock import OptionBlock

# option words that ModflowSfr2.load looks for on the first line
_OPTION_WORDS = (
    "reachinput",
    "transroute",
    "tabfiles",
    "lossfactor",
    "strhc1kh",
    "strhc1kv",
)


def _walk(lines, nper, has_4g):
    """Follow the records of an SFR file as USG-T reads them with BCT.

    One line per record, as ModflowSfr2.load reads them: comment lines at
    the top, the option lines, data set 1c, the reaches, then for each
    period data set 5 and ITMP segments (6a; 6b and 6c unless ISFROPT 1-3
    with ICALC >= 2 or ISFROPT 2-3 with ICALC 1 after period 1; 6d for
    ICALC 2 in period 1 or with ISFROPT <= 1; 6e for ICALC 4; then 4g), and
    the TABFILES rows after the segments of period 1 (gwf2sfr7u1.f
    SGWF2SFR7RDSEG :5407-5720 and :1878-1882). A line past the end of the
    file reads as an empty line, except data set 5 when has_4g is True,
    which raises ValueError.

    Parameters
    ----------
    lines : list of str
        Lines of the file.
    nper : int
        Number of stress periods.
    has_4g : bool
        True if the lines hold the 4g records (load): each one is checked
        and its values are returned, and NSFRPAR > 0 raises
        NotImplementedError. False if they do not (write).

    Returns
    -------
    list of tuple
        (kper, nseg, icalc, iupseg, index, values) for each segment, with
        the zero-based period, the line index of the 4g record (or where it
        goes) and its values (None when has_4g is False).
    """

    def line(n):
        return lines[n] if n < len(lines) else ""

    n = 0
    while line(n).startswith("#"):
        n += 1

    reachinput = transroute = tabfiles = False
    numtab = 0
    if any(word in line(n).lower() for word in _OPTION_WORDS):
        options = OptionBlock(line(n).lower().strip(), ModflowSfr2, block=False)
        n += 1
        if "tabfile" in line(n).lower():
            t = line(n).strip().split()
            options.tabfiles = True
            options.numtab = int(t[1])
            options.maxval = int(t[2])
            n += 1
        transroute = options.transroute
        reachinput = options.reachinput
        tabfiles = isinstance(options.tabfiles, np.ndarray)
        numtab = options.numtab if tabfiles else 0

    c1 = _parse_1c(line(n), reachinput=reachinput, transroute=transroute)
    nstrm, nsfrpar, isfropt, option = c1[0], c1[2], c1[8], c1[16]
    if has_4g and nsfrpar > 0:
        raise NotImplementedError(
            "MfUsgSfr: SFR parameters (NSFRPAR > 0) with BCT are not supported"
        )
    n += 1 + abs(nstrm)

    segments = []
    for kper in range(nper):
        if has_4g and n >= len(lines):
            where = ""
            if segments:
                k, s = segments[-1][:2]
                where = f" after the records of segment {s} in stress period {k + 1}"
            raise ValueError(
                f"MfUsgSfr: data set 5 of stress period {kper + 1} is past the "
                f"end of the file{where}; a 4g record is missing or the file "
                "has fewer stress periods than the model"
            )
        try:
            itmp = _get_dataset(line(n), [-1, 0, 0, 0])[0]
        except IndexError:
            if not segments:
                raise
            k, s = segments[-1][:2]
            raise ValueError(
                f"MfUsgSfr: data set 5 of stress period {kper + 1} has more "
                f"than four numbers (line {n + 1}): the records of segment "
                f"{s} in stress period {k + 1} do not end where expected; "
                "data set 4g is missing or misplaced"
            ) from None
        n += 1
        for _ in range(max(itmp, 0)):
            a = _parse_6a(line(n), option)
            nseg, icalc, iupseg = a[0], a[1], a[3]
            n += 1
            if not (isfropt in {2, 3} and icalc == 1 and kper > 0) and not (
                isfropt in {1, 2, 3} and icalc >= 2
            ):
                n += 2
            if icalc == 2 and (kper == 0 or isfropt <= 1):
                n += 2
            if icalc == 4:
                n += 3
            values = None
            if has_4g:
                need = 3 if iupseg == 0 else 2
                values = []
                for tok in line_parse(line(n)):
                    try:
                        values.append(float(tok))
                    except ValueError:
                        break
                if len(values) < need:
                    raise ValueError(
                        f"MfUsgSfr: data set 4g of segment {nseg} in stress "
                        f"period {kper + 1} needs {need} numbers with BCT, "
                        f"found {len(values)} on line {n + 1}; the record is "
                        "missing or in a form that FloPy does not read (see "
                        "the MfUsgSfr notes)"
                    )
                values = values[:need]
            segments.append((kper, nseg, icalc, iupseg, n, values))
            if has_4g:
                n += 1
        if tabfiles and kper == 0:
            n += numtab
    return segments


class MfUsgSfr(ModflowSfr2):
    """MODFLOW-USG Transport Streamflow-Routing (SFR2) Package Class.

    Same as :class:`flopy.modflow.ModflowSfr2`, plus data set 4g (CONCQ,
    CONCRUN, CONCPPT) that USG-T reads when the model has a BCT package.

    Parameters
    ----------
    model : model object
        The model object (of type :class:`flopy.mfusg.MfUsg`) to which this
        package will be added.
    conc_data : dict, optional
        Data set 4g by stress period (zero-based) and segment number:
        ``{kper: {nseg: [concq, concrun, concppt]}}``, always three values.
        For a segment with IUPSEG != 0 CONCQ is not written (and is 0.0
        after :meth:`load`). A segment without an entry is written with
        zeros. Default None (no values: zeros for every segment). Keyword
        only.
    **kwargs
        All other parameters are those of :class:`flopy.modflow.ModflowSfr2`.

    Notes
    -----
    With BCT in the name file, USG-T reads one list-directed 4g record per
    segment after data sets 6a-6e, also with MCOMP = 2, since NSOL is fixed
    to 1 (gwf2sfr7u1.f:5691-5701, mfusg.f:68 and :107-108): CONCQ CONCRUN
    CONCPPT when IUPSEG = 0, CONCRUN CONCPPT otherwise. Without BCT the
    record is not read. The values are read and echoed in the listing file
    but do not change heads or concentrations (measured with USG-T 2.8.1
    and 2.7.0 on macOS arm64), so no warning is given about them.

    - With BCT, :meth:`write_file` writes a 4g record for every segment of
      every period with ITMP > 0, with zeros where `conc_data` has no
      entry. Without BCT nothing is added and a non-empty `conc_data` gives
      a UserWarning; the file is the one of
      :class:`flopy.modflow.ModflowSfr2`.
    - With BCT, :meth:`load` reads each 4g record from one line, numbers
      separated by blanks, tabs or commas; numbers past those USG-T reads
      and text after them are ignored. It raises ValueError, naming the
      segment and the period, when a 4g record has fewer numbers than
      needed, when a missing 4g record makes the records after it run past
      the end of the file (also the record of the last segment of a
      period followed by a reused period), or when the records do not
      line up with what :class:`flopy.modflow.ModflowSfr2` reads. A
      missing 4g record is found this way only when the records reach the
      end of the file: if the model (or the `nper` given to :meth:`load`)
      has fewer stress periods than the file, the next record can be read
      as the 4g record with no error, as USG-T reads it.
    - Limit of FloPy: these forms of a 4g record, which USG-T reads and
      FloPy never writes, give that ValueError: a record split over two
      lines, a blank line before it, a repeat count (``3*5.0``), a ``d``
      exponent (``1.0d0``) and a ``/`` that ends it early.
    - SFR parameters (NSFRPAR > 0) with BCT raise NotImplementedError in
      :meth:`load`. This is a limit of FloPy: USG-T runs such files.
    - Limit inherited from :class:`flopy.modflow.ModflowSfr2`: with
      ISFROPT 2 or 3 and ICALC 1 it reads data sets 6b and 6c from stress
      period 2 on, where USG-T does not read them, with no error. What it
      reads then depends on the file: a value can go to the wrong field
      (WIDTH1 of period 2 read as 0), IRDFLG and IPTFLG of a later period
      can be lost (with ISFROPT 3), or fewer periods are kept. `conc_data`
      keeps only the periods and segments that `segment_data` holds. With
      BCT this gives the ValueError above when the segments it reads no
      longer line up with the 4g records.
    - A :class:`flopy.modflow.ModflowSfr2` used directly in an MfUsg with
      BCT does not write data set 4g, and USG-T does not read that file.
    - Also: a period key of `conc_data` that is not an integer gives
      TypeError in :meth:`write_file`; a ``nan`` 4g value is loaded but
      not written (ValueError); and if the file written by
      :class:`flopy.modflow.ModflowSfr2` cannot be read back (for example a
      heading with a line break) the error comes from that reading and the
      file is left without 4g records.

    Examples
    --------

    >>> import flopy
    >>> m = flopy.mfusg.MfUsg()
    >>> sfr = flopy.mfusg.MfUsgSfr(m, conc_data={0: {1: [1.0, 0.0, 0.0]}})

    """

    def __init__(self, model, *args, conc_data=None, **kwargs):
        super().__init__(model, *args, **kwargs)
        self.conc_data = {} if conc_data is None else conc_data

    @classmethod
    def load(cls, f, model, nper=None, gwt=False, nsol=1, ext_unit_dict=None):
        """
        Load an existing package.

        Without BCT in the model this is :meth:`flopy.modflow.ModflowSfr2.load`.
        With BCT the 4g records are read into `conc_data` and taken out of
        the text that :meth:`flopy.modflow.ModflowSfr2.load` reads.

        Parameters
        ----------
        f : filename or file handle
            File to load. A file handle stays open.
        model : model object
            The model object (of type :class:`flopy.mfusg.MfUsg`) to which
            this package will be added.
        nper : int, optional
            Number of stress periods (default is None: the periods of the
            model).
        gwt : bool, optional
            Accepted and not used.
        nsol : int, optional
            Accepted and not used: USG-T reads one 4g record per segment.
        ext_unit_dict : dictionary, optional
            For each file listed in the name file, a
            :class:`flopy.utils.mfreadnam.NamData` instance, keyed by unit
            number.

        Returns
        -------
        sfr : MfUsgSfr object

        Raises
        ------
        ValueError
            With BCT, when a 4g record has too few numbers, a missing 4g
            record makes the records run past the end of the file, or the
            records do not line up (see the notes of the class). With
            fewer stress periods than the file, a missing 4g record may
            not reach the end of the file and is then read with no error.
        NotImplementedError
            With BCT and NSFRPAR > 0.
        """
        if model.get_package("BCT") is None:
            return super().load(
                f,
                model,
                nper=nper,
                gwt=gwt,
                nsol=nsol,
                ext_unit_dict=ext_unit_dict,
            )
        if hasattr(f, "read"):
            text = f.read()
        else:
            with open(f) as fh:
                text = fh.read()
        if nper is None:
            nper = model.nper
            nper = 1 if nper == 0 else nper
        lines = io.StringIO(text).readlines()
        segments = _walk(lines, nper, has_4g=True)
        drop = {s[4] for s in segments}
        kept = "".join(ln for n, ln in enumerate(lines) if n not in drop)
        sfr = super().load(
            io.StringIO(kept),
            model,
            nper=nper,
            gwt=gwt,
            nsol=nsol,
            ext_unit_dict=ext_unit_dict,
        )

        walked = {}
        for kper, nseg, icalc, _, _, _ in segments:
            walked.setdefault(kper, []).append((nseg, icalc))
        for kper, sd in sfr.segment_data.items():
            itmp = sfr.dataset_5[kper][0]
            if itmp <= 0:
                continue
            read = [(int(s), int(c)) for s, c in zip(sd.nseg[:itmp], sd.icalc[:itmp])]
            mine = walked.get(kper, [])
            for j, rec in enumerate(read):
                if j >= len(mine) or mine[j] != rec:
                    raise ValueError(
                        f"MfUsgSfr: the 4g records do not line up with the "
                        f"segment data at segment {rec[0]} in stress period "
                        f"{kper + 1}"
                    )

        conc_data = {}
        for kper, nseg, _, iupseg, _, values in segments:
            sd = sfr.segment_data.get(kper)
            if sd is None or sfr.dataset_5[kper][0] <= 0 or nseg not in sd.nseg:
                continue
            conc_data.setdefault(kper, {})[nseg] = (
                values if iupseg == 0 else [0.0, *values]
            )
        sfr.conc_data = conc_data
        return sfr

    def write_file(self, filename=None):
        """
        Write the package file.

        With BCT in the model a 4g record is written for each segment of
        each period with ITMP > 0. `conc_data` is checked before the file
        is opened.

        Parameters
        ----------
        filename : str, optional
            Path of the file (default is None: the package file).

        Returns
        -------
        None

        Raises
        ------
        ValueError
            When `conc_data` names a period that is not written (ITMP <= 0)
            or a segment that the period does not hold, or a value is not
            three finite numbers; or when the written file does not line up
            with the segment data (the file is then left as
            :meth:`flopy.modflow.ModflowSfr2.write_file` wrote it).
        """
        nper = self.nper
        for kper, d in self.conc_data.items():
            if not (0 <= kper < nper and self.dataset_5[kper][0] > 0):
                raise ValueError(
                    f"MfUsgSfr: conc_data names stress period {kper + 1}, "
                    "which is not written (ITMP <= 0 or out of range)"
                )
            itmp = self.dataset_5[kper][0]
            nsegs = {int(s) for s in self.segment_data[kper].nseg[:itmp]}
            for nseg, values in d.items():
                if nseg not in nsegs:
                    raise ValueError(
                        f"MfUsgSfr: conc_data names segment {nseg} in stress "
                        f"period {kper + 1}, which is not in segment_data"
                    )
                try:
                    ok = len(values) == 3 and all(
                        math.isfinite(float(v)) for v in values
                    )
                except (TypeError, ValueError):
                    ok = False
                if not ok:
                    raise ValueError(
                        f"MfUsgSfr: conc_data of segment {nseg} in stress "
                        f"period {kper + 1} must be three finite numbers, "
                        f"got {values!r}"
                    )

        if self.parent.get_package("BCT") is None:
            if self.conc_data:
                warnings.warn(
                    "MfUsgSfr: conc_data is not written without BCT in the "
                    "model (USG-T reads data set 4g only with BCT)",
                    UserWarning,
                )
            super().write_file(filename)
            return

        expected = []
        for kper in range(nper):
            itmp = self.dataset_5[kper][0]
            for j in range(max(itmp, 0)):
                row = self.segment_data[kper][j]
                nseg, icalc = int(row["nseg"]), int(row["icalc"])
                values = self.conc_data.get(kper, {}).get(nseg, (0.0, 0.0, 0.0))
                values = [float(v) for v in values]
                if int(row["iupseg"]) != 0:
                    values = values[1:]
                record = " ".join(repr(v) for v in values) + "\n"
                expected.append((kper, nseg, icalc, record))

        super().write_file(filename)
        with open(self.fn_path) as f:
            lines = f.readlines()
        segments = _walk(lines, nper, has_4g=False)
        if [s[:3] for s in segments] != [e[:3] for e in expected]:
            raise ValueError(
                "MfUsgSfr: the written file does not line up with the "
                "segment data; data set 4g was not added"
            )
        for seg, exp in zip(reversed(segments), reversed(expected)):
            lines.insert(seg[4], exp[3])
        with open(self.fn_path, "w") as f:
            f.write("".join(lines))

    def renumber_segments(self):
        """
        Renumber segments as :meth:`flopy.modflow.ModflowSfr2.renumber_segments`
        does, and the segment keys of `conc_data` with them.

        Returns
        -------
        r : dictionary mapping old segment numbers to new

        Raises
        ------
        ValueError
            When `conc_data` names a segment that is not in the network;
            nothing is renumbered.
        """
        for kper, d in self.conc_data.items():
            for nseg in d:
                if nseg not in self.graph:
                    raise ValueError(
                        f"MfUsgSfr: conc_data names segment {nseg} in stress "
                        f"period {kper + 1}, which is not in the network"
                    )
        r = super().renumber_segments()
        self.conc_data = {
            kper: {r[s]: v for s, v in d.items()} for kper, d in self.conc_data.items()
        }
        return r
