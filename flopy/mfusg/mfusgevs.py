"""
mfusgevs module.

Contains the MfUsgEvs class (USG-T evapotranspiration time-series file,
name-file type EVS). Note that the user can access the MfUsgEvs class as
`flopy.mfusg.MfUsgEvs`.
"""

from ..pakbase import Package
from .mfusgrts import _MfUsgSeries


class MfUsgEvs(_MfUsgSeries):
    """
    USG-T evapotranspiration time-series file (name-file type EVS).

    EVT reads it when its first record has the ETS option and ATS is on in
    OC (without ATS USG-T stops). Each record, read with READ(unit,*), is::

        tstart tend factor value(1) ... value(nzones)

    nzones is INEVTZONES of stress period 1 of EVT (0 when the keyword is
    missing), not the number given with the ETS option (gwf2evt8u1.f:434).
    USG-T reads the first record in stress period 1 and applies it from the
    start, whatever its tstart; it reads the next record when the time
    reaches tend. A record whose tstart is later gives zero ET until tstart
    (a gap). The maximum ET rate of a node is value(zone) * area * factor:
    the series replaces EVTR (glo2basu1.f:3396). Nodes without a zone of the
    series (zone 0 or above nzones) keep the EVTR of the EVT file until the
    first gap: a gap sets EVTR to 0 in every EVT node (glo2basu1.f:3382-3384)
    and those nodes keep 0 for the rest of the run. The first and the last
    tend, the text after the last value of a record, lines after the last
    complete record and numbers are as in :class:`MfUsgRts`.

    The class keeps one nzones for the whole file. USG-T sets the count again
    in each stress period of EVT: 0 when INEVTZONES is missing there, kept
    only when it is negative (gwf2evt8u1.f:213, :428-434). A hand-written
    EVT that changes it between periods reads records of another length,
    and this class cannot read that file.

    MfUsgEvt does not support the ETS option, so a FloPy model reads an EVS
    file only with an EVT file written outside FloPy; check() cannot compare
    the number of zones with EVT. FloPy writes one record per line (USG-T
    rereads a record after a gap with BACKSPACE, which goes back one line).
    MfUsg.load keeps the EVS file as an opaque reference; load it with
    :meth:`load`, giving nzones. A series package added to a model takes the
    place of the EVS entry kept from the loaded name file; loaded from that
    file, it takes its unit and relative path, and write_input then rewrites
    the file with FloPy's format.

    Parameters
    ----------
    model : model object
        The model object (of type :class:`flopy.mfusg.MfUsg`) to which
        this package will be added.
    data : array_like (nrec, 3 + nzones)
        Records: tstart, tend, factor and one value per zone (nzones >= 0).
    extension : str, optional
        File extension (default is 'evs').
    unitnumber : int, optional
        FORTRAN unit number for this package (default is 162).
    filenames : str or list of str, optional
        File name of the package (default is the model name and the
        extension). write_input writes the file of a package built with
        this constructor and replaces a file of that name without a warning
        (for example the EVS file of a loaded name file with the default
        name); :meth:`load` warns.

    Attributes
    ----------
    data : numpy.ndarray of float64

    Examples
    --------

    >>> import flopy
    >>> ml = flopy.mfusg.MfUsg(structured=False)
    >>> evs = flopy.mfusg.MfUsgEvs(
    ...     ml, data=[[0.0, 6.0, 1.0, 5.0e-4], [6.0, 1.0e6, 1.0, 1.0e-4]]
    ... )
    >>> evs.nzones
    1
    """

    _who = "MfUsgEvs"
    _min_zones = 0
    _extension = "evs"

    @staticmethod
    def _ftype():
        return "EVS"

    @staticmethod
    def _defaultunit():
        return 162

    def _model_messages(self, nzones):
        if isinstance(self.parent.get_package("EVT"), Package):
            return [
                "the model EVT package has no ETS option (MfUsgEvt does not "
                "support it): USG-T does not read this file"
            ]
        return []
