"""
Mfusgfhb module.

Contains the MfUsgFhb class. Note that the user can access
the MfUsgFhb class as `flopy.mfusg.MfUsgFhb`.
"""

from ..modflow.mffhb import ModflowFhb
from .mfusglak import _itrss
from .mfusgoc import MfUsgOc

# USG-T reads record 1 into a CHARACTER*400 line and scans its words while
# the next scan column is below 200.
_LINE_LENGTH = 400
_LAST_SCAN_COLUMN = 200
_SEPARATORS = " ,\t"
_LOWER_TO_UPPER = str.maketrans(
    "abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
)


def _reads_staircase(line):
    """Return True if USG-T would read STAIRCASE from record 1 `line`.

    Follows the word scan of URWORD (NCODE = 1): words are separated by
    blanks, commas or tabs, a word that starts with a quote ends at the next
    quote, letters a-z are made upper case, and the scan goes on while the
    next column is below 200. The last character of the 400-character line
    is always blank. A quoted word with no closing quote runs to the end of
    the line. As in a Fortran comparison, blanks at the end of the word are
    ignored, so 'STAIRCASE  ' and 'STAIRCASE with no closing quote count.
    """
    line = line.rstrip("\r\n")[:_LINE_LENGTH].ljust(_LINE_LENGTH)
    linlen = _LINE_LENGTH - 1
    line = line[:linlen] + " "
    icol = 1
    while True:
        word = ""
        if 1 <= icol <= linlen:
            i = icol
            while i <= linlen and line[i - 1] in _SEPARATORS:
                i += 1
            if i > linlen:
                icol = linlen + 1
            else:
                if line[i - 1] == "'":
                    i += 1
                    j = i
                    while j <= linlen and line[j - 1] != "'":
                        j += 1
                else:
                    j = i
                    while j <= linlen and line[j - 1] not in _SEPARATORS:
                        j += 1
                icol = j + 1
                if j - 1 >= i:
                    word = line[i - 1 : j - 1].translate(_LOWER_TO_UPPER)
        if word.rstrip(" ") == "STAIRCASE":
            return True
        if icol >= _LAST_SCAN_COLUMN:
            return False


def _check_staircase(staircase):
    if not isinstance(staircase, bool):
        raise ValueError(f"MfUsgFhb: staircase must be a bool, got {staircase!r}")


class MfUsgFhb(ModflowFhb):
    """MODFLOW-USG Transport Flow and Head Boundary Package Class.

    Same as :class:`flopy.modflow.ModflowFhb`, plus the USG-T keyword
    ``STAIRCASE`` on record 1.

    Parameters
    ----------
    model : model object
        The model object (of type :class:`flopy.mfusg.MfUsg`) to which this
        package will be added.
    staircase : bool, default False
        If True, ``STAIRCASE`` is written at the end of record 1. USG-T then
        holds each flow rate and head from its time in BDTIME until the next
        time, instead of interpolating between times. The head of a time
        step is the value given for the first time of the interval of BDTIME
        that holds the end of the step: a step that ends exactly at a time of
        BDTIME takes the value of the interval before that time, and a step
        that ends after the last time takes the value of the time before the
        last one. In a time step that crosses a time of BDTIME, the flow rate
        comes from
        the trapezoid rule of USG-T applied to the held values, which is not
        the average of the two values weighted by time. The value given for
        the last time is never used. IFHBSS counts only when all stress
        periods are steady state: with IFHBSS = 0 they use the values of the
        first time, and with IFHBSS = 1 they follow the same rule as a
        transient period. In a model with steady-state and transient periods
        IFHBSS is ignored and a steady-state period follows the same rule as
        a transient one. NBDTIM = 1 gives constant values with or without the
        keyword.
        With adaptive time stepping (ATS) USG-T cuts the time steps at the
        times of BDTIME. With ATS and STAIRCASE, USG-T 2.8.1 and 2.7.0
        compute a negative time step and still report normal termination
        when NFLW = 0, when NBDTIM = 1, or when all stress periods are
        steady state with IFHBSS = 0 (the time of the next cut is then never
        set). With a single stress period that is steady state and no BCT
        package in the model, USG-T takes one time step, no negative step
        occurs and the result is the same with or without the keyword. With
        BCT in the name file (any ITRNSP, also 0) USG-T gives that period up
        to 1000000 steps under ATS, and the second step is negative when the
        first one is shorter than PERLEN; this case is rejected even with
        DELTAT >= PERLEN, since a step that does not converge is cut and the
        next one can then be negative (read in the USG-T source, not
        measured). In exactly these three cases, except a single
        steady-state period in a model without a BCT package,
        :meth:`write_file` raises NotImplementedError when the model holds an
        :class:`flopy.mfusg.MfUsgOc` with ATS; without a DIS or DISU package
        only NFLW = 0 and NBDTIM = 1 are checked. "All steady state" follows
        ``dis.itrss`` (USG-T 2.8.1); USG-T 2.7.0 runs right with steady-state
        and TRTOSS periods only, but :class:`flopy.mfusg.MfUsgDis` and
        :class:`flopy.mfusg.MfUsgDisU` do not accept those periods. An ATS
        set up with a base ``ModflowOc`` is not detected, nor is a BCT file
        listed in the name file without a BCT package in the model, and
        :meth:`load` does not check ATS.
    **kwargs
        All other parameters are those of :class:`flopy.modflow.ModflowFhb`.

    Notes
    -----
    USG-T reads ``STAIRCASE`` anywhere on record 1, in any letter case, and
    also as a quoted word (blanks before the closing quote, or no closing
    quote at the end of the line, still count), as long as the word before
    it ends at column 197 or before. :meth:`load` reads it by the same rule,
    and :meth:`write_file` raises ValueError, before the file is opened, when
    the seven integers of record 1 are so long that USG-T would not read the
    keyword.

    Limits inherited from :class:`flopy.modflow.ModflowFhb`: auxiliary
    variables (NFHBX1, NFHBX2) are dropped, and an unstructured file is
    loaded only when NFLW is 0. Record 1 with commas between its integers
    (``3,1,1,0,0,0,0``), or with ``STAIRCASE`` glued to an integer by a
    comma (``0,STAIRCASE``), is read by USG-T but fails to load with a
    ValueError from ``int()``.

    Examples
    --------

    >>> import flopy
    >>> m = flopy.mfusg.MfUsg()
    >>> fhb = flopy.mfusg.MfUsgFhb(m, staircase=True)

    """

    def __init__(self, model, *args, staircase=False, **kwargs):
        _check_staircase(staircase)
        super().__init__(model, *args, **kwargs)
        self.staircase = staircase

    def _record_1(self):
        values = (
            self.nbdtim,
            self.nflw,
            self.nhed,
            self.ifhbss,
            self.ipakcb,
            self.nfhbx1,
            self.nfhbx2,
        )
        return " ".join(str(v) for v in values) + " STAIRCASE"

    def write_file(self):
        """
        Write the package file.

        Returns
        -------
        None

        """
        _check_staircase(self.staircase)
        if not self.staircase:
            super().write_file()
            return

        oc = self.parent.get_package("OC")
        if isinstance(oc, MfUsgOc) and (oc.atsa or oc.nptimes > 0 or oc.npsteps > 0):
            dis = self.parent.get_package("DIS")
            if dis is None:
                dis = self.parent.get_package("DISU")
            single_ss = (
                dis is not None
                and dis.nper == 1
                and bool(dis.steady.array[0])
                and self.parent.get_package("BCT") is None
            )
            if not single_ss and (
                self.nflw == 0
                or self.nbdtim == 1
                or (dis is not None and self.ifhbss == 0 and _itrss(dis) == 0)
            ):
                raise NotImplementedError(
                    "MfUsgFhb: STAIRCASE with ATS is not supported when "
                    "NFLW = 0, NBDTIM = 1, or all stress periods are steady "
                    "state with IFHBSS = 0; USG-T computes a negative time step"
                )
        if not _reads_staircase(self._record_1()):
            raise ValueError(
                "MfUsgFhb: record 1 is too long for STAIRCASE; USG-T reads "
                "the keyword only if the word before it ends at column 197 "
                "or before"
            )

        super().write_file()
        with open(self.fn_path, "rb") as f:
            text = f.read()
        end = text.index(b"\n")
        if end > 0 and text[end - 1 : end] == b"\r":
            end -= 1
        with open(self.fn_path, "wb") as f:
            f.write(text[:end] + b" STAIRCASE" + text[end:])

    @classmethod
    def load(cls, f, model, nper=None, ext_unit_dict=None):
        """
        Load an existing package.

        Parameters
        ----------
        f : filename or file handle
            File to load.
        model : model object
            The model object (of type :class:`flopy.mfusg.MfUsg`) to which
            this package will be added.
        nper : int, optional
            Number of stress periods (default is None).
        ext_unit_dict : dictionary, optional
            If the arrays in the file are specified using EXTERNAL,
            or older style array control records, then `f` should be a file
            handle. In this case ext_unit_dict is required, which can be
            constructed using the function
            :class:`flopy.utils.mfreadnam.parsenamefile`.

        Returns
        -------
        fhb : MfUsgFhb object

        """
        openfile = not hasattr(f, "read")
        if openfile:
            f = open(f, "r")
        try:
            pos = f.tell()
            line = f.readline()
            while line and line[0] == "#":
                line = f.readline()
            staircase = _reads_staircase(line)
            f.seek(pos)
            try:
                fhb = super().load(f, model, nper=nper, ext_unit_dict=ext_unit_dict)
            except Exception:
                f.seek(pos)
                raise
        finally:
            if openfile:
                f.close()
        fhb.staircase = staircase
        return fhb
