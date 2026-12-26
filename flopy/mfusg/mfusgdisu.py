"""
mfdisu module.  Contains the MfUsgDisU class. Note that the user can access
the MfUsgDisU class as `flopy.mfusg.MfUsgDisU`.
"""

import warnings

import numpy as np

from ..discretization.unstructuredgrid import UnstructuredGrid
from ..pakbase import Package
from ..utils import Util2d, Util3d, read1d
from ..utils.flopy_io import line_parse

# todo: check
# from ..utils.reference import TemporalReference
from .mfusg import MfUsg
from .mfusgdis import (
    _check_period_types,
    _check_real8_binary,
    _itrss,
    _parse_period_flag,
    _period_flags,
    _period_record,
    _real8_entry,
    _renew_real8,
    _set_real8,
    _trtoss_array,
    _trtoss_list,
)

ITMUNI = {"u": 0, "s": 1, "m": 2, "h": 3, "d": 4, "y": 5}
LENUNI = {"u": 0, "f": 1, "m": 2, "c": 3}

_IDSYMRD_MATRIX_MSG = (
    "IDSYMRD = 1 with CLN or with GNC with ISYMGNCn = 0: USG-T 2.7.0 and "
    "2.8.1 can distribute the symmetric connection arrays (IVC, CL1, CL2, "
    "FAHL, ANGLEX, KSAT) wrongly (the run stops, or gives wrong results "
    "without a message); use IDSYMRD = 0"
)


def _connection_array_size(dis):
    """Number of values of a connection array (IVC, FAHL, ANGLEX, KSAT):
    NJAGS = (NJAG - NODES) / 2 when ``dis.idsymrd`` is 1, NJAG otherwise."""
    if getattr(dis, "idsymrd", 0) == 1:
        return (dis.njag - dis.nodes) // 2
    return dis.njag


def _gnc_isymgncn(filename):
    """ISYMGNCn (6th value of item 1) of a GNC file; None if it cannot be
    read."""
    try:
        with open(filename, errors="replace") as f:
            for line in f:
                if line.strip() and not line.lstrip().startswith("#"):
                    return int(line.split()[5])
    except (OSError, IndexError, ValueError):
        return None
    return None


class MfUsgDisU(Package):
    """
    MODFLOW Unstructured Discretization Package Class.

    Parameters
    ----------
    model : model object
        The model object (of type :class:`flopy.mfusg.MfUsg`) to which
        this package will be added.
    nodes : int
        Number of nodes in the model grid (default is 2).
    nlay : int
        Number of layers in the model grid (default is 1).
    njag : int
        Total number of connections of an unstructured grid. njag is used to
        dimension the sparse matrix in a compressed row storage format. For
        symmetric arrays, only the upper triangle of the matrix may be
        entered. For that case, the symmetric portion (minus the diagonal
        terms) is dimensioned as njags = (njag - nodes) / 2.
        (default is None).
    ivsd : int
        is the vertical sub-discretization index. For purposes of this flag,
        vertical sub-discretization is defined to occur when all layers are
        not a stacked representation of each other.
        If IVSD = 0 there is no sub-discretization of layers within the model
        domain. That is, grids are not nested in the vertical direction.
        However, one layer may have a different grid structure from the next
        due to different sub-gridding structures within each layer.
        If IVSD = 1 there could be sub-discretization of layers with
        vertically nested grids (as shown in Figure 5c in the MODFLOW-USG
        document) within the domain. For this case, the vertical connection
        index IVC is required to determine the vertical connections of every
        node. Otherwise, the vertical connections are internally computed and
        IVC is not read.
        If IVSD = -1 there is no vertical sub-discretization of layers, and
        further, the horizontal discretization of all layers is the same. For
        this case, the cell areas (AREA) are read only for one layer and are
        computed to be the same for all the stacked layers. A structured
        finite-difference grid is an example of this condition.
        (default is 0).
    nper : int
        Number of model stress periods (the default is 1).
    itmuni : int
        Time units, default is days (4)
    lenuni : int
        Length units, default is meters (2)
    idsymrd : int
        A flag indicating if the finite-volume connectivity information of an
        unstructured grid is input as a full matrix or as a symmetric matrix
        in the input file.
        If idsymrd is 0 the finite-volume connectivity information is provided
        for the full matrix of the porous matrix grid-block connections of an
        unstructured grid. The code internally stores only the symmetric
        portion of this information. This input structure (IDSYMRD=0) is easy
        to organize but contains unwanted information which is parsed out
        when the information is stored.
        If idsymrd is 1 then finite-volume connectivity information is
        provided only for the upper triangular portion of the porous matrix
        grid-block connections within the unstructured grid. This input
        structure (IDSYMRD=1) is compact but is slightly more complicated to
        organize. Only the non-zero upper triangular items of each row are
        read in sequence for all symmetric matrices.
        (default is 0).
        With idsymrd = 1, IVC, CL1, CL2 and FAHL here, ANGLEX and KSAT of
        the LPF and BCF packages and ANGLEX of the BCT package have
        njags = (njag - nodes) / 2 values. The k-th value belongs to the
        k-th connection (n, m) with m > n, taking n = 1 to nodes and,
        within node n, the order of JA (not the order of the node numbers).
        To write the same model with idsymrd = 0, give each array njag
        values in the order of JA: USG-T uses only the entries with m > n
        of IVC, FAHL, ANGLEX and KSAT (the entries with m < n and the
        diagonal entries are read but not used), and CL12 takes CL1 for
        the entries with m > n (upper triangle) and CL2 for the entries
        with m < n (lower triangle). FloPy does not convert between the
        two forms.
        With CLN, or with GNC with ISYMGNCn = 0, USG-T 2.7.0 and 2.8.1 can
        distribute the symmetric arrays wrongly: the run stops, or gives
        wrong results without a message. ``write_file`` then raises
        NotImplementedError (use idsymrd = 0) and ``load`` warns. The
        check also refuses two cases that the engine reads correctly: GNC
        with ISYMGNCn = 0 that adds no connection, and CL1, CL2 and FAHL
        given as CONSTANT with CLN. ``load`` warns only when it gets
        ``ext_unit_dict``. It reads ISYMGNCn as the sixth value of the
        first line of the GNC file that is not blank and does not start
        with "#", split at blanks, as ``MfUsgGnc.load`` reads item 1; a
        GNC file it cannot read that way (commas, a short item 1) gives
        no warning, and ``MfUsgGnc.load`` does not load it either.
        Limit: the check is made when the DISU file is written. Writing
        other packages without DISU does not make it, and ``write_input``
        writes the packages placed before DISU (for example a CLN package
        added first) before it raises. The check may move to the writing
        of the whole model later.
    laycbd : int or array of ints (nlay), optional
        An array of flags indicating whether or not a layer has a Quasi-3D
        confining bed below it. 0 indicates no confining bed, and not zero
        indicates a confining bed. LAYCBD for the bottom layer must be 0. (the
        default is 0)
    nodelay : int or array of ints (nlay)
        The number of cells in each layer. (the default is None, which means
        the number of cells in a layer is equal to nodes / nlay).
    top : float or array of floats (nodes), optional
        An array of the top elevation for every cell. For the situation in
        which the top layer represents a water-table aquifer, it may be
        reasonable to set Top equal to land-surface elevation (the default is
        1.0). Stored in single precision; see Notes for how it is written.
    bot : float or array of floats (nodes), optional
        An array of the bottom elevation for each model cell (the default is
        0.). Stored in single precision; see Notes for how it is written.
    area : float or array of floats
        Surface area for model cells.  Area is for only one layer if IVSD = -1
        to indicate that the grid is vertically stacked. Otherwise, area is
        required for each layer in the model grid. Note that there may be
        different number of nodes per layer (ndslay) for an unstructured grid.
        (default is 1.0)
    iac : array of integers
        is a vector indicating the number of connections plus 1 for each
        node. Note that the IAC array is only supplied for the GWF cells;
        the IAC array is internally expanded to include CLN or GNC nodes if
        they are present in a simulation.
        (default is None. iac must be provided).
    ja : array of integers
        is a list of cell number (n) followed by its connecting cell numbers
        (m) for each of the m cells connected to cell n. This list is
        sequentially provided for the first to the last GWF cell. Note that
        the cell and its connections are only supplied for the GWF cells and
        their connections to the other GWF cells. This connectivity is
        internally expanded if CLN or GNC nodes are present in a simulation.
        Also note that the JA list input may be chopped up to have every node
        number and its connectivity list on a separate line for ease in
        readability of the file. To further ease readability of the file, the
        node number of the cell whose connectivity is subsequently listed,
        may be expressed as a negative number the sign of which is
        subsequently corrected by the code.
        (default is None.  ja must be provided).
    ivc : int or array of integers
        is an index array indicating the direction between a node n and all
        its m connections. IVC = 0 if the connection between n and m is
        horizontal.  IVC = 1 if the connecting node m is vertically oriented
        to node n.  Note that if the CLN Process is active, the connection
        between two CLN cells has IVC = 2 and the connection between a CLN
        cell and a GWF cell has IVC = 3.
        ivc has njag values, or njags values if idsymrd = 1.
        (default is None.  ivc must be provided if ivsd = 1)
    cl1 : float or array of floats
        is the perpendicular length between the center of a node (node 1) and
        the interface between the node and its adjoining node (node 2).
        (default is None.  cl1 and cl2 must be specified, or cl12 must be
        specified)
    cl2 : float or array of floats
        is the perpendicular length between node 2 and the interface between
        nodes 1 and 2, and is at the symmetric location of CL1.
        (default is None.  cl1 and cl2 must be specified, or cl12 must be
        specified)
    cl12 : float or array of floats
        is the array containing CL1 and CL2 lengths, where CL1 is the
        perpendicular length between the center of a node (node 1) and the
        interface between the node and its adjoining node (node 2). CL2,
        which is the perpendicular length between node 2 and the interface
        between nodes 1 and 2 is at the symmetric location of CL1. The array
        CL12 reads both CL1 and CL2 in the upper and lower triangular
        portions of the matrix respectively. Note that the CL1 and CL2 arrays
        are only supplied for the GWF cell connections and are internally
        expanded if CLN or GNC nodes exist in a simulation.
        (default is None.  cl1 and cl2 must be specified, or cl12 must be
        specified)
    fahl : float or array of floats
        Area of the interface Anm between nodes n and m. For a vertical
        connection (IVC = 1) it is the area of the shared horizontal face.
        For a horizontal connection it is the face width times a thickness:
        MODFLOW-USG and USG-Transport read FAHL as an area and divide it by
        the mean thickness of the two nodes, 0.5 * ((TOP - BOT)n +
        (TOP - BOT)m), or by the smaller thickness when IVC = 2, to get the
        face width back (FILLGFU, gwf2basu1.f lines 975-991 of
        USG-Transport 2.8.1). This
        differs from HWVA of the MODFLOW 6 DISU package, which is the width.
        (default is None.  fahl must be specified.)
    perlen : float or array of floats (nper)
        An array of the stress period lengths.
    nstp : int or array of ints (nper)
        Number of time steps in each stress period (default is 1).
    tsmult : float or array of floats (nper)
        Time step multiplier (default is 1.0).
    steady : bool or array of bool (nper)
        True or False indicating whether or not stress period is steady state
        (default is True). A TRTOSS period (see ``trtoss``) has False.
    extension : string
        Filename extension (default is 'dis')
    unitnumber : int
        File unit number (default is None).
    filenames : str or list of str
        Filenames to use for the package. If filenames=None the package name
        will be created using the model name and package extension. If a
        single string is passed the package will be set to the string.
        Default is None.
    trtoss : None, float or sequence of float/None (nper), optional
        Storage fraction (STOFRAC) of the USG-T ``TRTOSS`` stress periods: a
        period with a value is run as transient until the storage rate is
        below this fraction of the total budget rate, then ends. None or NaN
        means the period is not TRTOSS (SS or TR from ``steady``). A scalar
        applies to every period, a sequence must have ``nper`` values. A
        TRTOSS period needs ``steady=False`` for that period (the default
        ``steady=True`` must be changed). Default is None (no TRTOSS).
        Stored as ``self.trtoss``, a list (float, or None for other periods).


    Attributes
    ----------
    heading : str
        Text string written to top of package input file.

    Methods
    -------

    See Also
    --------

    Notes
    -----
    Now works for multi-layer USG models since u3d was modified to handle
    multiple u2d instances of different size.

    USG-T ``TRTOSS`` periods (``trtoss``): the period ends early only with
    adaptive time stepping (OC ``ATS``/``ATSA``); without it the period runs
    like ``TR``. A fraction <= 0 never ends the period early (it is kept as
    given). The value is written so that USG-T reads the same REAL number
    (single precision) as ``numpy.float32`` of the value; a value loaded
    from a file keeps the REAL number USG-T reads from that file. SS and
    TRTOSS periods without any TR period are rejected: USG-T 2.8.1 then
    reads no storage arrays (ITRSS=0) although the TRTOSS period is
    transient, while USG-T 2.7.0 reads them. ``period_type`` and ``itrss``
    are read-only views; ``itrss`` follows the USG-T 2.8.1 rule.

    USG-T reads TOP and BOT by layer in double precision (U1DREL8), with or
    without BAS DPIN/DPIO; CONSTANT and the multiplier are read as REAL.
    ``top`` and ``bot`` keep single precision, as in FloPy, so
    ``modelgrid`` and ``check`` are not changed. A private double-precision
    copy of each layer holds the numbers given to the constructor or
    assigned to ``top`` or ``bot`` that are not exact in single precision,
    or the values ``load`` read in double precision, and is written as
    described for :class:`flopy.mfusg.MfUsgDis` (same rule: a layer given
    with values exact in single precision is written as single-precision
    FloPy writes it, and a layer changed in place is written whole from the
    array; same limit: a change in place that keeps the single-precision
    value of every element is not seen).
    ``load`` reads REAL*8 binary records of TOP and BOT on a negative unit,
    without the multiplier, as U1DREL8 does, and writes them back as text;
    ``(BINARY)`` on a positive unit or with OPEN/CLOSE, which U1DREL8 does
    not read as binary, raises ValueError. Binary output of TOP or BOT
    raises NotImplementedError before the file is opened.

    Examples
    --------

    >>> import flopy
    >>> m = flopy.mfusg.MfUsg()
    >>> disu = flopy.mfusg.MfUsgDisU(m)
    """

    def __init__(
        self,
        model,
        nodes=2,
        nlay=1,
        njag=None,
        ivsd=0,
        nper=1,
        itmuni=4,
        lenuni=2,
        idsymrd=0,
        laycbd=0,
        nodelay=None,
        top=1,
        bot=0,
        area=1.0,
        iac=None,
        ja=None,
        ivc=None,
        cl1=None,
        cl2=None,
        cl12=None,
        fahl=None,
        perlen=1,
        nstp=1,
        tsmult=1,
        steady=True,
        extension="disu",
        unitnumber=None,
        filenames=None,
        start_datetime=None,
        trtoss=None,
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
        # double-precision copies of the TOP and BOT layers (see Notes)
        self._real8 = {}
        self._real8_ref = {}

        # Set values of all parameters
        self._generate_heading()

        # model.structured = False # todo: why?

        self.nodes = nodes
        self.nlay = nlay
        self.njag = njag
        self.ivsd = ivsd
        self.nper = nper
        try:
            self.itmuni = int(itmuni)
        except:
            self.itmuni = ITMUNI[itmuni.lower()[0]]
        try:
            self.lenuni = int(lenuni)
        except:
            self.lenuni = LENUNI[lenuni.lower()[0]]
        self.idsymrd = idsymrd

        # LAYCBD
        self.laycbd = Util2d(model, (self.nlay,), np.int32, laycbd, name="laycbd")
        self.laycbd[-1] = 0  # bottom layer must be zero

        # NODELAY
        if nodelay is None:
            npl = int(nodes / nlay)
            nodelay = []
            for k in range(self.nlay):
                nodelay.append(npl)
        self.nodelay = Util2d(
            model,
            (self.nlay,),
            np.int32,
            nodelay,
            name="nodelay",
            locat=self.unit_number[0],
        )

        # set ncol and nrow for array readers
        nrow = None
        ncol = self.nodelay.array[:]

        # Top and bot are both 1d arrays of size nodes

        self.top = Util3d(
            model,
            (nlay, nrow, ncol),
            np.float32,
            top,
            name="top",
            locat=self.unit_number[0],
        )
        self.bot = Util3d(
            model,
            (nlay, nrow, ncol),
            np.float32,
            bot,
            name="bot",
            locat=self.unit_number[0],
        )
        _renew_real8(self, "top", top)
        _renew_real8(self, "bot", bot)

        # Area is Util2d if ivsd == -1, otherwise it is Util3d
        if ivsd == -1:
            self.area = Util2d(
                model,
                (self.nodelay[0],),
                np.float32,
                area,
                "area",
                locat=self.unit_number[0],
            )
        else:
            self.area = Util3d(
                model,
                (nlay, nrow, ncol),
                np.float32,
                area,
                name="area",
                locat=self.unit_number[0],
            )

        # Connectivity and ivc
        if iac is None:
            raise Exception("iac must be provided")
        self.iac = Util2d(
            model, (self.nodes,), np.int32, iac, name="iac", locat=self.unit_number[0]
        )
        assert self.iac.array.sum() == njag, "The sum of iac must equal njag."
        if ja is None:
            raise Exception("ja must be provided")
        if ja[0] == 0:
            # convert from zero-based to one-based
            ja += 1
        self.ja = Util2d(
            model, (self.njag,), np.int32, ja, name="ja", locat=self.unit_number[0]
        )
        self.ivc = None
        if self.ivsd == 1:
            if ivc is None:
                raise Exception("ivc must be provided if ivsd is 1.")
            self.ivc = Util2d(
                model,
                (_connection_array_size(self),),
                np.int32,
                ivc,
                name="ivc",
                locat=self.unit_number[0],
            )

        # Connection lengths
        if idsymrd == 1:
            njags = int((njag - nodes) / 2)
            if cl1 is None:
                raise Exception("idsymrd is 1 but cl1 was not specified.")
            if cl2 is None:
                raise Exception("idsymrd is 1 but cl2 was not specified.")
            self.cl1 = Util2d(
                model, (njags,), np.float32, cl1, name="cl1", locat=self.unit_number[0]
            )
            self.cl2 = Util2d(
                model, (njags,), np.float32, cl2, name="cl2", locat=self.unit_number[0]
            )

        if idsymrd == 0:
            if cl12 is None:
                raise Exception("idsymrd is 0 but cl12 was not specified")
            self.cl12 = Util2d(
                model,
                (self.njag,),
                np.float32,
                cl12,
                name="cl12",
                locat=self.unit_number[0],
            )

        # Flow area (set size of array to njag or njags depending on idsymrd)
        if fahl is None:
            raise Exception("fahl must be provided")
        if idsymrd == 1:
            n = njags
        elif idsymrd == 0:
            n = self.njag
        self.fahl = Util2d(
            model, (n,), np.float32, fahl, name="fahl", locat=self.unit_number[0]
        )

        # Stress period information
        self.perlen = Util2d(model, (self.nper,), np.float32, perlen, name="perlen")
        self.nstp = Util2d(model, (self.nper,), np.int32, nstp, name="nstp")
        self.tsmult = Util2d(model, (self.nper,), np.float32, tsmult, name="tsmult")
        self.steady = Util2d(model, (self.nper,), bool, steady, name="steady")
        trtoss = _trtoss_array(trtoss, self.nper)
        _check_period_types(self.steady.array, trtoss, self.nper)
        self.trtoss = _trtoss_list(trtoss)

        self.itmuni_dict = {
            0: "undefined",
            1: "seconds",
            2: "minutes",
            3: "hours",
            4: "days",
            5: "years",
        }

        if start_datetime is None:
            start_datetime = model._start_datetime

        if model.modelgrid is None:
            model.modelgrid = UnstructuredGrid(
                ncpl=self.nodelay.array,
                top=self.top.array,
                botm=self.bot.array,
                lenuni=self.lenuni,
            )

        # todo: check
        # self.tr = TemporalReference(itmuni=self.itmuni, start_datetime=start_datetime)

        self.start_datetime = start_datetime

        # get neighboring nodes
        self._get_neighboring_nodes()

        # Add package and return
        self.parent.add_package(self)
        return

    def __setattr__(self, key, value):
        super().__setattr__(key, value)
        if key in ("top", "bot"):
            _renew_real8(self, key, value)

    def checklayerthickness(self):
        """
        Check layer thickness.

        """
        return (self.parent.modelgrid.cell_thickness > 0).all()

    def get_cell_volumes(self):
        """
        Get an array of cell volumes.

        Returns
        -------
        vol : array of floats (nodes)

        """
        vol = np.empty((self.nodes,))
        for n in range(self.nodes):
            nn = n
            if self.ivsd == -1:
                nn = n % self.nodelay[0]
            area = self.area[nn]
            vol[n] = area * (self.top[n] - self.bot[n])
        return vol

    @property
    def zcentroids(self):
        """
        Return an array of size nodes that contains the vertical cell center
        elevation.

        """
        z = np.empty((self.nodes,))
        z[:] = (self.top.array - self.bot.array) / 2.0
        return z

    @property
    def ncpl(self):
        return self.nodes // self.nlay

    @property
    def period_type(self):
        """Stress-period types, "SS", "TR" or "TRTOSS" (read-only view)."""
        trtoss = _trtoss_array(self.trtoss, self.nper, exact=False)
        steady = _check_period_types(self.steady.array, trtoss, self.nper, exact=False)
        return _period_flags(steady, trtoss)

    @property
    def itrss(self):
        """ITRSS as USG-T 2.8.1 sets it: 1 with TR and no SS periods, 0 with
        SS and no TR periods, -1 otherwise (TRTOSS counts as neither; USG-T
        2.7.0 counts TRTOSS as TR)."""
        return _itrss(self.period_type)

    @classmethod
    def load(cls, f, model, ext_unit_dict=None, check=True):
        """
        Load an existing package.

        Parameters
        ----------
        f : filename or file handle
            File to load.
        model : model object
            The model object (of type :class:`flopy.mfusg.MfUsg`) to
            which this package will be added.
        ext_unit_dict : dictionary, optional
            If the arrays in the file are specified using EXTERNAL,
            or older style array control records, then `f` should be a file
            handle.  In this case ext_unit_dict is required, which can be
            constructed using the function
            :class:`flopy.utils.mfreadnam.parsenamefile`.
        check : bool
            Check package data for common errors. (default False; not setup yet)

        Returns
        -------
        dis : MfUsgDisU object
            MfUsgDisU object.

        Examples
        --------

        >>> import flopy
        >>> m = flopy.mfusg.MfUsg()
        >>> disu = flopy.mfusg.MfUsgDisU.load('test.disu', m)
        """
        msg = (
            "Model object must be of type flopy.mfusg.MfUsg\n"
            f"but received type: {type(model)}."
        )
        assert isinstance(model, MfUsg), msg

        if model.verbose:
            print("loading disu package file...")

        if model.version != "mfusg":
            print(
                f"Warning: model version was reset from '{model.version}' "
                "to 'mfusg' in order to load a DISU file"
            )
            model.version = "mfusg"

        openfile = not hasattr(f, "read")
        if openfile:
            filename = f
            f = open(filename, "r")

        # dataset 0 -- header
        while True:
            line = f.readline()
            if line[0] != "#":
                break

        # dataset 1
        if model.verbose:
            print(
                "   loading NODES, NLAY, NJAG, IVSD, NPER, ITMUNI, LENUNI, IDSYMRD..."
            )
        ll = line.strip().split()
        nodes = int(ll.pop(0))
        nlay = int(ll.pop(0))
        njag = int(ll.pop(0))
        ivsd = int(ll.pop(0))
        nper = int(ll.pop(0))
        # mimic urword behavior in case these values aren't present on line
        if len(ll) > 0:
            itmuni = int(ll.pop(0))
        else:
            itmuni = 0
        if len(ll) > 0:
            lenuni = int(ll.pop(0))
        else:
            lenuni = 0
        if len(ll) > 0:
            idsymrd = int(ll.pop(0))
        else:
            idsymrd = 0
        if model.verbose:
            print(f"   NODES {nodes}")
            print(f"   NLAY {nlay}")
            print(f"   NJAG {njag}")
            print(f"   IVSD {ivsd}")
            print(f"   NPER {nper}")
            print(f"   ITMUNI {itmuni}")
            print(f"   LENUNI {lenuni}")
            print(f"   IDSYMRD {idsymrd}")

        # Calculate njags
        njags = int((njag - nodes) / 2)
        if model.verbose:
            print(f"   NJAGS calculated as {njags}")

        # dataset 2 -- laycbd
        if model.verbose:
            print("   loading LAYCBD...")
        laycbd = np.empty((nlay,), np.int32)
        laycbd = read1d(f, laycbd)
        if model.verbose:
            print(f"   LAYCBD {laycbd}")

        # dataset 3 -- nodelay
        if model.verbose:
            print("   loading NODELAY...")
        nodelay = Util2d.load(f, model, (nlay,), np.int32, "nodelay", ext_unit_dict)
        if model.verbose:
            print(f"   NODELAY {nodelay}")

        # dataset 4 -- top
        if model.verbose:
            print("   loading TOP...")
        # TOP and BOT are read in double precision by layer as U1DREL8 does
        # (binary data only through a negative unit, without the multiplier);
        # the arrays keep single precision and the values read are kept for
        # writing
        u1drel8 = {"binary_multiplier": False, "binary_negative_unit_only": True}
        top = [0] * nlay
        for k in range(nlay):
            tpk = Util2d.load(
                f, model, (1, nodelay[k]), np.float64, "top", ext_unit_dict, **u1drel8
            )
            top[k] = tpk.array.squeeze()
        if model.verbose:
            for k, tpk in enumerate(top):
                print(f"   TOP layer {k}: {tpk}")

        # dataset 5 -- bot
        if model.verbose:
            print("   loading BOT...")
        bot = [0] * nlay
        for k in range(nlay):
            btk = Util2d.load(
                f, model, (1, nodelay[k]), np.float64, "btk", ext_unit_dict, **u1drel8
            )
            bot[k] = btk.array.squeeze()
        if model.verbose:
            for k, btk in enumerate(bot):
                print(f"   BOT layer {k}: {btk}")

        # dataset 6 -- area
        if model.verbose:
            print("   loading AREA...")
        if ivsd == -1:
            area = Util2d.load(
                f, model, (nodelay[0],), np.float32, "area", ext_unit_dict
            )
        else:
            area = [0] * nlay
            for k in range(nlay):
                ak = Util2d.load(
                    f, model, (nodelay[k],), np.float32, "ak", ext_unit_dict
                )
                area[k] = ak.array.squeeze()
        if model.verbose:
            for k, ak in enumerate(area):
                print(f"   AREA layer {k}: {ak}")

        # dataset 7 -- iac
        if model.verbose:
            print("   loading IAC...")
        iac = Util2d.load(f, model, (nodes,), np.int32, "iac", ext_unit_dict)
        if model.verbose:
            print(f"   IAC {iac}")

        # dataset 8 -- ja
        if model.verbose:
            print("   loading JA...")
        ja = Util2d.load(f, model, (njag,), np.int32, "ja", ext_unit_dict)
        if model.verbose:
            print(f"   JA {ja}")

        # dataset 9 -- ivc
        ivc = None
        if ivsd == 1:
            if model.verbose:
                print("   loading IVC...")
            n = njags if idsymrd == 1 else njag
            ivc = Util2d.load(f, model, (n,), np.int32, "ivc", ext_unit_dict)
            if model.verbose:
                print(f"   IVC {ivc}")

        # dataset 10a -- cl1
        cl1 = None
        if idsymrd == 1:
            if model.verbose:
                print("   loading CL1...")
            cl1 = Util2d.load(f, model, (njags,), np.float32, "cl1", ext_unit_dict)
            if model.verbose:
                print(f"   CL1 {cl1}")

        # dataset 10b -- cl2
        cl2 = None
        if idsymrd == 1:
            if model.verbose:
                print("   loading CL2...")
            cl2 = Util2d.load(f, model, (njags,), np.float32, "cl2", ext_unit_dict)
            if model.verbose:
                print(f"   CL2 {cl2}")

        # dataset 11 -- cl12
        cl12 = None
        if idsymrd == 0:
            if model.verbose:
                print("   loading CL12...")
            cl12 = Util2d.load(f, model, (njag,), np.float32, "cl12", ext_unit_dict)
            if model.verbose:
                print(f"   CL12 {cl12}")

        # dataset 12 -- fahl
        fahl = None
        if idsymrd == 0:
            n = njag
        elif idsymrd == 1:
            n = njags
        if model.verbose:
            print("   loading FAHL...")
        fahl = Util2d.load(f, model, (n,), np.float32, "fahl", ext_unit_dict)
        if model.verbose:
            print(f"   FAHL {fahl}")

        # dataset 7 -- stress period info
        if model.verbose:
            print("   loading stress period data...")
        perlen = []
        nstp = []
        tsmult = []
        steady = []
        trtoss = []
        for k in range(nper):
            line = f.readline()
            words = line_parse(line)
            a1 = float(words[0])
            a2 = int(words[1])
            a3 = float(words[2])
            a4, stofrac = _parse_period_flag(words, k)
            trtoss.append(stofrac)
            perlen.append(a1)
            nstp.append(a2)
            tsmult.append(a3)
            steady.append(a4)
        if model.verbose:
            print(f"   PERLEN {perlen}")
            print(f"   NSTP {nstp}")
            print(f"   TSMULT {tsmult}")
            print(f"   STEADY {steady}")

        if openfile:
            f.close()

        # set package unit number
        unitnumber = None
        filenames = [None]
        if ext_unit_dict is not None:
            unitnumber, filenames[0] = model.get_ext_dict_attr(
                ext_unit_dict, filetype=cls._ftype()
            )

        if idsymrd == 1 and ext_unit_dict is not None:
            entries = [e for e in ext_unit_dict.values() if hasattr(e, "filetype")]
            if any(e.filetype == "CLN" for e in entries) or any(
                e.filetype == "GNC" and _gnc_isymgncn(e.filename) == 0 for e in entries
            ):
                warnings.warn(_IDSYMRD_MATRIX_MSG, UserWarning, stacklevel=2)

        # create dis object instance
        disu = cls(
            model,
            nodes=nodes,
            nlay=nlay,
            njag=njag,
            ivsd=ivsd,
            nper=nper,
            itmuni=itmuni,
            lenuni=lenuni,
            idsymrd=idsymrd,
            laycbd=laycbd,
            nodelay=nodelay,
            top=top,
            bot=bot,
            area=area,
            iac=iac,
            ja=ja,
            ivc=ivc,
            cl1=cl1,
            cl2=cl2,
            cl12=cl12,
            fahl=fahl,
            perlen=perlen,
            nstp=nstp,
            tsmult=tsmult,
            steady=steady,
            unitnumber=unitnumber,
            filenames=filenames,
            trtoss=trtoss,
        )
        # the values read are written back even when exact in single precision
        _set_real8(disu, "top", [np.ravel(a).astype(np.float64) for a in top])
        _set_real8(disu, "bot", [np.ravel(a).astype(np.float64) for a in bot])

        # return dis object instance
        return disu

    def write_file(self):
        """
        Write the package file.

        Returns
        -------
        None

        """
        # checked before the file is opened (steady/trtoss may have changed)
        trtoss = _trtoss_array(self.trtoss, self.nper, exact=False)
        steady = _check_period_types(self.steady.array, trtoss, self.nper, exact=False)
        flags = _period_flags(steady, trtoss)
        if self.idsymrd == 1:
            gnc = self.parent.get_package("GNC")
            if self.parent.get_package("CLN") is not None or (
                gnc is not None and gnc.isymgncn == 0
            ):
                raise NotImplementedError(_IDSYMRD_MATRIX_MSG)
        _check_real8_binary(self, ("top", "bot"))

        # Open file for writing
        f_dis = open(self.fn_path, "w")

        # Item 0: heading
        f_dis.write(f"{self.heading}\n")

        # Item 1: NODES NLAY NJAG IVSD NPER ITMUNI LENUNI IDSYMRD
        s = ""
        for var in [
            self.nodes,
            self.nlay,
            self.njag,
            self.ivsd,
            self.nper,
            self.itmuni,
            self.lenuni,
            self.idsymrd,
        ]:
            s += f"{var} "
        f_dis.write(s + "\n")

        # Item 2: LAYCBD
        for k in range(self.nlay):
            f_dis.write(f"{self.laycbd[k]:3d}")
        f_dis.write("\n")

        # Item 3: NODELAY
        f_dis.write(self.nodelay.get_file_entry())

        # Item 4: TOP
        f_dis.write(_real8_entry(self, "top"))

        # Item 5: BOT
        f_dis.write(_real8_entry(self, "bot"))

        # Item 6: AREA
        f_dis.write(self.area.get_file_entry())

        # Item 7: IAC
        f_dis.write(self.iac.get_file_entry())

        # Item 8: JA
        f_dis.write(self.ja.get_file_entry())

        # Item 9: IVC
        if self.ivsd == 1:
            f_dis.write(self.ivc.get_file_entry())

        # Item 10a: CL1
        if self.idsymrd == 1:
            f_dis.write(self.cl1.get_file_entry())

        # Item 10b: CL2
        if self.idsymrd == 1:
            f_dis.write(self.cl2.get_file_entry())

        # Item 11: CL12
        if self.idsymrd == 0:
            f_dis.write(self.cl12.get_file_entry())

        # Item 12: FAHL
        f_dis.write(self.fahl.get_file_entry())

        # Item 13: NPER, NSTP, TSMULT, Ss/tr/Trtoss [stofrac]
        for t in range(self.nper):
            f_dis.write(
                _period_record(
                    self.perlen[t], self.nstp[t], self.tsmult[t], flags[t], trtoss[t]
                )
            )

        # Close and return
        f_dis.close()
        return

    @staticmethod
    def _ftype():
        return "DISU"

    @staticmethod
    def _defaultunit():
        return 11

    def _get_neighboring_nodes(self):
        """
        For each node, get node numbers for all neighbors.

        Returns
        -------
        Jagged list of numpy arrays for each node.
        Each array contains base-1 neighboring node indices.
        """
        ja = self.ja.array
        iac_sum = np.cumsum(self.iac.array)
        ja_slices = np.asarray(
            [
                np.s_[iac_sum[i - 1] + 1 : x] if i > 0 else np.s_[1:x]
                for i, x in enumerate(iac_sum)
            ]
        )  # note: this removes the diagonal - neighbors only
        self._neighboring_nodes = [ja[sl] for sl in ja_slices]
        return
