"""
Mfusgcln module.

Contains the MfUsgCln class. Note that the user can
access the MfUsgCln class as `flopy.mfusg.MfUsgCln`.

Compatible with USG-Transport Version 1.7.0. which can be download from
https://www.gsi-net.com/en/software/free-software/modflow-usg.html

Additional information for this MODFLOW package can be found at the `Online
MODFLOW Guide
Panday, S., 2021; USG-Transport Version 1.7.0: The Block-Centered Transport
Process for MODFLOW-USG, GSI Environmental, March, 2021

Panday, Sorab, Langevin, C.D., Niswonger, R.G., Ibaraki, Motomu, and Hughes,
J.D., 2013, MODFLOW-USG version 1: An unstructured grid version of MODFLOW
for simulating groundwater flow and tightly coupled processes using a control
volume finite-difference formulation: U.S. Geological Survey Techniques and
Methods, book 6, chap. A45, 66 p.
"""

import codecs
import re
import warnings
from collections.abc import Iterable, Mapping, Set

import numpy as np

from ..pakbase import Package
from ..utils import Util2d
from ..utils.utils_def import get_open_file_object
from ._usgt_returnflow import write_u1dint_list
from .cln_dtypes import MfUsgClnDtypes
from .mfusg import MfUsg, fmt_string
from .mfusgdpf import MfUsgDpf

# blanks written before a well name, after the six coordinates of a CLN node
WELL_NAME_SEP = "    "


class MfUsgCln(Package):
    """Connected Linear Network (CLN) Package class for MODFLOW-USG.

    Parameters
    ----------
    model : flopy.mfusg.MfUsg
        The model object to which this package will be added.
    ncln : int, optional
        A flag or number of CLN segments.

        * If NCLN = 0, this flag indicates that the CLN domain connectivity is
          input in a general IA-JA manner as is used for the GWF Process.
        * If NCLN > 0, linear CLN segments (for instance multi-aquifer wells)
          or simple CLN networks are simulated and NCLN is the total number of
          CLN segments in the domain.
    iclnnds : int, optional
        A flag or number of CLN-nodes simulated in the model. Multiple
        CLN-nodes constitute a segment.

        * If ICLNNDS < 0, the CLN-nodes are ordered in a sequential manner from
          the first CLN node to the last CLN node. Therefore, only linear
          CLN segments are simulated since a CLN segment does not share any of
          its nodes with another CLN segment.
        * If ICLNNDS > 0, CLN networks can be simulated and ICLNNDS is
          the total number of CLN-nodes simulated by the model (NCLNNDS).
        CLN nodes can be shared among CLN segments and therefore, the CLN-nodal
        connectivity for the network is also required as input.
    nndcln : int, optional
        The number of CLN-nodes that are associated with each CLN segment.
        Only read if NCLN > 0. If ICLNNDS < 0, sum of nndcln is the total number
        of CLN-nodes (NCLNNDS).
    clncon : list of list, optional
        The CLN-node numbers associated with each CLN segment. Only read
        if NCLN > 0 and ICLNNDS > 0. It is read NCLN times, once for each CLN
        segment. The number of entries for each sublist is the number of CLN
        cells (NNDCLN) associated with each CLN segment. Node numbers are
        1-based, between 1 and ICLNNDS (ValueError otherwise). Each segment
        is written with (200I10), as USG-T reads it in fixed format; in free
        format USG-T reads the values of a segment across lines
        (cln2basu1.f 2.8.1:255-265).
    nja_cln : int, optional
        The total number of connections of the CLN domain. NJA_CLN is used
        to dimension the sparse matrix in a compressed row storage format.
    iac_cln : list of int, optional
        A matrix indicating the number of connections plus 1 for each CLN
        node to another CLN node. Note that the IAC_CLN array is only supplied
        for the CLN cells; the IAC_CLN array is internally expanded to include
        other domains if present in a simulation. sum(IAC)=NJAG
    ja_cln : list of list, optional
        A list of CLN cell number (n) followed by its connecting CLN cell
        numbers (m) for each of the m CLN cells connected to CLN cell n. This
        list is sequentially provided for the first to the last CLN cell.
        Note that the cell and its connections are only supplied for the CLN
        cells and their connections to the other CLN cells using the local CLN
        cell numbers.
    node_prop : matrix, optional
        [IFNO IFTYP IFDIR FLENG FELEV FANGLE IFLIN ICCWADI X1 Y1 Z1 X2 Y2 Z2]
        A table of the node properties. Total rows equal the total number
        of CLN-nodes (NCLNNDS). The first 6 fields is required for running
        model. Rest of fields have default value of 0.
    nclngwc : int, optional
        is the number of CLN to porous-medium grid-block connections present
        in the model. A CLN node need not be connected to any groundwater node.
        Conversely, a CLN node may be connected to multiple groundwater nodes,
        or multiple CLN nodes may be connected to the same porous medium mode.
    cln_gwc : matrix, optional
        * unstructured: [IFNOD IGWNOD IFCON FSKIN FLENGW FANISO ICGWADI]
        * structured: [IFNOD IGWLAY IGWROW IGWFCOL IFCON FSKIN FLENGW FANISO ICGWADI]
        A table define connections between CLN nodes and groundwater cells.
        Total rows of the table equals nclngwc.
    nconduityp : int, default 1
        The number of circular conduit-geometry types.
    cln_circ : optional
        [ICONDUITYP FRAD CONDUITK TCOND TTHK TCFLUID TCONV]
        A table that defines the circular conduit properties. Total rows of the
        table equals nconduityp. Last 4 fields only needed for heat transport
        simulation.
    ibound : int or array_like, default 1
        The boundary array for CLN-nodes. Length equal NCLNNDS.
    strt : float or array_like, default 1.0
        Initial head at the beginning of the simulation in CLN nodes.
        Length equal NCLNNDS.
    transient : bool, default False
        Specifies if there is transient IBOUND for each stress period.
    transient_ibound : dict, optional (keyword argument)
        The records USG-T reads in each stress period with ``transient=True``
        (CLN1RP), keyed by zero-based ``kper``, in the form of
        ``MfUsgTib`` ``stress_period_data``: ``{kper: {"ib0": [node, ...],
        "ib1": [(node, head), ...], "ibm1": [(node, head), ...]}}``. In each
        period the ``ib0`` nodes are made inactive (IBOUND 0), then the
        ``ib1`` nodes active (IBOUND 1), then the ``ibm1`` nodes prescribed
        head (IBOUND -1). ``head`` is a float (written ``HEAD`` value),
        ``"AVHEAD"`` (average head of the connected active cells) or None (no
        keyword; the node must not be inactive). Nodes are CLN node numbers,
        1-based like ``node_prop`` (``MfUsgTib`` uses 0-based groundwater
        nodes). A missing key or period means none: the period is written
        ``0 0 0`` and IBOUND and heads stay as they are. Required with
        ``transient=True`` (``{}`` for no change); after construction or load
        it holds only the non-empty keys and periods.
    printiaja : bool, default False
        Whether to print IA_CLN and JA_CLN to listing file.
    nrectyp : int, default 0
        The number of rectangular conduit-geometry types.
    cln_rect : rectangular fracture properties, optional
        [IRECTYP FLENGTH FHEIGHT CONDUITK TCOND TTHK TCFLUID TCONV]
        Read for each rectangular conduit.  Total rows of the table equals
        nrectyp. The last 4 fields are written with BHEDETAIL, but USG-T
        2.8.1 does not read them (cln2props1.f :103-129): with BHEDETAIL and
        heat it uses the cln_circ row of the node type number for every
        node, whatever its shape (glo2btnu1.f :5487, :5519, :5547-5550).
    bhe : bool, default False
        A flag indicating that bhe details are also included in a heat transport
        model. Specifically, the thermal conductance and bhe tube thickness are
        included in transfer of heat between groundwater and CLN cells along with
        the heat conductivity of the bhe fluid and the convective heat transfer
        coefficient.
    grav : float, optional
        is the gravitational acceleration constant in model simulation units.
        The value of the constant follows the keyword GRAVITY. Note that the
        constant value is 9.81 m/s2 in SI units; 32.2 ft/s2 in fps units.
    visk : float, optional
        The kinematic viscosity of water in model simulation units [L2/T].
        The value of kinematic viscosity follows the keyword VISCOSITY. Note
        that the constant value is 1.787 x 10-6 m2/s in SI units;
        1.924 x 10-5 ft2/s in fps units. GRAVITY and VISCOSITY go together:
        with only one of them the package warns (UserWarning), as USG-T
        2.8.1 and 2.7.0 stopped with such a file in the probes.
    extension : list of str, default ['cln', 'clncb', 'clnhd', 'clndd', \
    'clnib', 'clncn', 'clnmb']
        List of seven output file extensions.
    unitnumber : list of int, optional
        File unit number for the package and the seven output files.
        Default None uses ``[71, 0, 0, 0, 0, 0, 0]``.
    filenames : list of str, optional
        Filenames to use for the package and the output files. If filenames
        is None, the package name will be created using the model name and
        package extensions.
    well_names : list of str, optional (keyword argument)
        The well name of each CLN node, in the order of the node_prop rows
        (None or "" for a node without a name; several nodes may have the
        same name). Blanks at the ends are not kept. Written after the six
        coordinates of the node record, four blanks before the name, as
        Groundwater Vistas writes it; USG-T does not read past ICCWADI
        (cln2basu1.f :336-375), in free and fixed format. A list, a tuple,
        an array or another iterable (taken as a list). ValueError for a
        str, a mapping (dict), a set, an object that is not iterable, a
        length other than the number of CLN nodes, an entry that is not a
        str or None, a line break in a name, or a name that starts with a
        comma (load would read it as a separator); ``write_file`` raises
        ValueError, before it writes the first line, for a name the encoding
        of the file cannot write. After construction or load, a list with a
        str or None for each node.

    Notes
    -----
    With a BCT package registered (create it before the CLN package), the
    transport data of the CLN nodes are the keyword arguments ``icbund``
    (BCT icbndflg=0), ``dll`` and ``dlm`` (BCT idisp not 0), and per
    component, as USG-T 2.8.1 reads them (glo2btnu1.f, SGWT2BCT1CLN):

    - ``conc``: one entry for each of the ``model.ntcomp`` components, in the
      order species, temperature (iheat=1), immobile components;
    - ``zodrw`` and ``fodrw``: one entry per species (mcomp), only with BCT
      izod or ifod equal to 1 or 3 (none for temperature and immobile
      components);
    - ``sptlrct`` (BCT spatialreact): one entry for each of the ntcomp
      components. An entry that is a scalar, an array, a Util2d or a flat
      list of values is one array (constant or per node) used for the mcomp
      parent positions of that component; a list whose items are arrays
      (lists, tuples, arrays of one or more dimensions or Util2d) gives one
      array per parent position (the factor of the 1st, 2nd... parent) and
      must have exactly mcomp items.

    A scalar is used for all entries. A shorter list of components or species
    raises ValueError; extra components or species are not written. After
    construction or load, ``conc`` is a list of ntcomp Util2d, ``zodrw`` and
    ``fodrw`` lists of mcomp entries (Util2d when read, else 0) and
    ``sptlrct`` a list of ntcomp lists of mcomp Util2d (0 entries without
    spatialreact). ``write_file`` raises ValueError, before
    the file is opened, if the BCT package or the model counts no longer give
    the arrays the package was built with. Not supported (NotImplementedError,
    a guard, not support): BCT spatialreact without chaindecay, and izod or
    ifod equal to 3 with iadsorb=0, which USG-T 2.8.1 and 2.7.0 cannot read
    for CLN nodes (the arrays are not allocated). With BAS DPIN, USG-T
    2.8.1 does not use the CLN ``conc`` values it reads (limitation of USG-T,
    glo2btnu1.f :2152-2157; also seen with USG-T 2.7.0).

    The ``transient_ibound`` records follow the CLN transport data in the
    file. ``write_file`` raises ValueError, before the file is opened, for
    records without ``transient=True``, ``transient=True`` without records,
    a period outside 0 to nper - 1 or a model without DIS or DISU, a node
    outside 1 to the number of CLN nodes, and a node made active or
    prescribed head without HEAD or AVHEAD while it is inactive (USG-T 2.8.1
    stops, cln2basu1.f :874-881, :956-963). That last check follows the CLN
    ``ibound`` and the records; it is not applied when the model has a TIB
    package, which can change the IBOUND of CLN nodes too. Not checked:
    AVHEAD for a node without any active connected cell, which stops USG-T
    (:862-871, :944-953). ``load`` reads the records as USG-T does (fixed
    format: I10 fields, blanks ignored) and raises ValueError when the file
    ends before the record of a period and for a counter or node that is
    not an integer. The inactive
    node list is always written inline (INTERNAL); one read from EXTERNAL or
    OPEN/CLOSE is written inline too. Not read as USG-T reads it: a HEAD
    value with an exponent without a letter, such as 1.0+1, which USG-T
    reads with F30.0 (utl7u1.f :106) and ``load`` rejects.

    Integer arrays (nndcln, iac_cln, ja_cln, ibound, icbund and the inactive
    node list) read with a fixed control record with a negative LOCAT, or
    with EXTERNAL and a negative unit, are the constant ICNSTNT and the unit
    is not read, as USG-T 2.8.1 does (U1DINT, utl7u1.f :957-958, :973,
    :987-994); ``load`` warns (UserWarning) and they are written as
    CONSTANT. Comment lines are lines with a "#" in column 1 (URDCOM,
    utl7u1.f :335-348); OPTIONS may follow blanks, and its words are
    separated at blanks and commas (URWORD).

    Not supported (NotImplementedError on write, a guard, not support): a
    RECTANGULAR section in fixed format (BAS without FREE), with which
    USG-T 2.8.1 and 2.7.0 stopped in the probes (cln2props1.f :106, :114,
    :121), and, with BHEDETAIL and BCT heat (IHEAT=1), a rectangular or
    general section node with a type above nconduityp (the CLN temperatures
    changed from run to run in the probes). Such files load.

    In fixed format (BAS without FREE) ``load`` reads the records by
    columns, as USG-T does: item 1 (8I10, keywords after column 80), NJA_CLN
    (I10), nodes, CLN-GW connections and the conduit, rectangular and
    general section types (I10 and F10.3 fields; cln2basu1.f :87-90,
    :283-284, :338-363, :572-633; cln2props1.f :35-41, :105-106, :167-184).
    Blanks in a field are ignored and a blank field is 0; an F10.3 field
    without a decimal point has three implied decimals (10 is read as
    0.010). Numbers after these columns are kept. The format is the FREE
    option of the BAS package, or of the BAS file in the name file when
    BAS is not loaded yet (its options separated at blanks and commas, as
    URWORD does); without either, ``model.free_format_input``.
    Fixed format records are written with three significant digits
    (%10.2e).

    Real arrays (strt, dll, dlm, sptlrct, zodrw, fodrw and conc) read with
    a negative unit (EXTERNAL or a fixed format LOCAT) are read as USG-T
    reads them: binary data with a header, without the multiplier (``load``
    warns when it is not 1), REAL*8 for strt and conc with BAS DPIN or DPIO
    (U1DREL and U1DREL8, utl7u1.f :714-733, :852-871; cln2basu1.f
    :690-705). Binary data through OPEN/CLOSE or a positive unit raises
    ValueError: USG-T 2.8.1 and 2.7.0 stopped with this record in the
    probes (utl7u1.f :692, :757, :830, :894). With BAS DPIN or DPIO, strt and
    conc are float64. Arrays read from a binary file are written as text.

    Numbering. ``node_prop`` (IFNO), ``cln_gwc`` (CLN node and groundwater
    cell, or layer, row and column), ``clncon`` and ``transient_ibound``
    are 1-based, as in the file. The CLN node of ``cln_stress_period_data``
    of MfUsgWel is 0-based: FloPy adds 1 when it writes it. The well table
    gives both numberings in columns named ``*_0based`` and ``*_1based``.

    Well names. ``load`` reads the fields USG-T reads (8 words, or 9 with
    RECTANGULAR or GENERAL_SEC, in free format; columns 1-80 or 1-90 in
    fixed format), then up to six coordinates X1 to Z2 (0 when missing) and
    the rest of the line as the name, inner blanks included. In free format
    the fields are read as URWORD reads them (utl7u1.f :1-149): in columns
    1-399, words separated by blanks, commas or tabs, a word in single
    quotes, a real with an exponent E, D or Q or with only a sign, as USG-T
    2.8.1 and 2.7.0 read them (forms such as +, E, 1E-, --1 or a Q exponent
    are read as the gfortran builds of USG-T that were tested read them;
    builds made with another compiler were not tested); the rest of the line
    starts after the last field (after its closing quote), and is not cut at
    column 400. In the rest, in both formats, the words are separated by
    blanks, commas or tabs; a word written as a number (digits, a sign, a
    point, an exponent E or D) is a coordinate, and the name starts at the
    first other word (also NaN, Inf, 1_2 or a quoted word) and keeps its
    inner commas and quotes; so a name cannot start with a comma (ValueError
    in the constructor). Any text there is a name, also descriptive text
    such as column headers. ValueError, in free format, for a word in a
    field that USG-T 2.8.1 and 2.7.0 stop at (for example abc, 1..0, a tab
    inside quotes, an unclosed quote, a decimal number in an integer field
    written with D, or a quoted word of more than 30 characters); earlier
    versions of FloPy dropped it. An unquoted word that Python's float()
    reads (NaN, Inf, 1_0, a word of more than 30 characters, a decimal
    number in an integer field) is read as earlier versions of FloPy read
    it, although USG-T stops at it. Limits: with fewer than six coordinates,
    a name that starts with a number gives that number as a coordinate
    (FloPy always writes the six); in fixed format, coordinates written
    without a blank between them are not numbers and go into the name; with
    a file name, a name the encoding cannot write leaves an empty file.

    ``get_well_table`` returns a DataFrame with one row for each CLN node
    and connected groundwater cell (``cln_gwc``), in the order of
    ``node_prop`` and then of ``cln_gwc``; a node without a connection has
    one row with empty cell columns. A node in several segments of a CLN
    network has one row for each segment and cell (the product). Columns:
    ``well_name``, ``cln_node_0based``, ``cln_node_1based``,
    ``segment_0based``, ``segment_1based`` (empty with NCLN = 0),
    ``gw_node_0based``, ``gw_node_1based`` and, for DIS, ``layer_*``,
    ``row_*`` and ``column_*`` in both numberings; the DIS cell number is
    the one USG-T computes (cln2basu1.f :595). ``write_well_table`` writes
    it as CSV.

    A comma or a tab inside a fixed format field raises ValueError. For a
    comma this is a limit of FloPy, which does not implement the Fortran rule
    that a comma ends a fixed format field. USG-T ends a fixed format field
    at a comma (the next field starts after it) and stopped at a tab in the
    probes.

    Examples
    --------
    >>> import flopy
    >>> ml = flopy.mfusg.MfUsg()
    >>> node_prop = [
    ...     [1, 1, 0, 10.0, -110.0, 1.57, 0, 0],
    ...     [2, 1, 0, 10.0, -130.0, 1.57, 0, 0],
    ... ]
    >>> cln_gwc = [
    ...     [1, 1, 50, 50, 0, 0, 10.0, 1.0, 0],
    ...     [2, 2, 50, 50, 0, 0, 10.0, 1.0, 0],
    ... ]
    >>> cln_circ = [[1, 0.5, 3.23e10]]
    >>> cln = flopy.mfusg.MfUsgCln(ml, ncln=1, iclnnds=-1, nndcln=2,
    ...     nclngwc=2, node_prop=node_prop, cln_gwc=cln_gwc, cln_circ=cln_circ,
    ...     well_names=["PW-1", "PW-1"])
    >>> table = cln.get_well_table()
    >>> table[["well_name", "cln_node_0based", "cln_node_1based"]].values.tolist()
    [['PW-1', 0, 1], ['PW-1', 1, 2]]

    The CLN wells of MfUsgWel (0-based CLN node) by well name:

    >>> import pandas as pd
    >>> wel = flopy.mfusg.MfUsgWel(ml, cln_stress_period_data={0: [[1, -50.0]]})
    >>> q = wel.cln_stress_period_data.data[0]
    >>> rates = pd.DataFrame({"cln_node_0based": q["node"], "flux": q["flux"]})
    >>> table.merge(rates, on="cln_node_0based")[["well_name", "flux"]]
      well_name  flux
    0      PW-1 -50.0
    """

    def __init__(
        self,
        model,
        ncln=None,  # number of CLNs
        iclnnds=None,  # number of nodes
        nndcln=None,  # number of nodes in each CLN segments
        clncon=None,  # node IDs in each CLN segments
        nja_cln=None,  # total number of node-node connections (NJAG)
        iac_cln=None,  # number of connections for each node (sum(IAC)=NJAG
        ja_cln=None,  # node connections
        node_prop=None,  # node properties
        nclngwc=None,  # number of CLN-GW connections
        cln_gwc=None,  # CLN-GW connections
        nconduityp=1,  # number of circular conduit types
        cln_circ=None,  # circular conduit properties
        ibound=1,  # boundary condition types
        strt=1.0,  # initial head in CLN cells
        transient=False,  # OPTIONS: transient IBOUND for each stress period
        printiaja=False,  # OPTIONS: print IA_CLN and JA_CLN to listing file
        processccf=False,  # OPTIONS: save CLN-GWF CCF budget separately
        iclngwcb=None,  # OPTIONS PROCESSCCF unit number
        nrectyp=0,  # OPTIONS2: number of rectangular fracture types
        cln_rect=None,  # rectangular fracture properties
        ngenshptyp=0,  # OPTIONS2: number of general-section types
        ngentabrows=0,  # OPTIONS2: rows in each general-section table
        cln_gen=None,  # general-section type properties
        bhe=False,  # OPTIONS2: borehole heat exchanger (BHE)
        grav=None,  # OPTIONS2: gravitational acceleration constant
        visk=None,  # OPTIONS2: kinematic viscosity of water
        extension=[
            "cln",
            "clncb",
            "clnhd",
            "clndd",
            "clnib",
            "clncn",
            "clnmb",
            "clngwcb",
        ],
        unitnumber=None,
        filenames=None,
        **kwargs,
    ):
        """Package constructor."""
        msg = (
            "Model object must be of type flopy.mfusg.MfUsg\n"
            f"but received type: {type(model)}."
        )
        assert isinstance(model, MfUsg), msg

        # checked before the model is changed
        layout = self._transport_layout(model)
        if ncln is not None and ncln > 0 and iclnnds is not None and iclnnds > 0:
            clncon = self._check_clncon(ncln, iclnnds, nndcln, clncon)

        # set default unit number of one is not specified
        if unitnumber is None:
            unitnumber = self._defaultunit()
        elif isinstance(unitnumber, list):
            if len(unitnumber) < len(extension):
                for idx in range(len(unitnumber), len(extension)):
                    unitnumber.append(0)
        if (
            processccf
            and iclngwcb is not None
            and isinstance(unitnumber, list)
            and unitnumber[7] == 0
        ):
            unitnumber[7] = iclngwcb

        # set filenames
        filenames = self._prepare_filenames(filenames, num=len(extension))

        # Call ancestor's init to set self.parent, extension, name and unit number
        super().__init__(
            model,
            extension=list(extension),
            name=self._ftype(),
            unit_number=unitnumber,
            filenames=filenames,
        )

        self._generate_heading()

        # Options
        self.transient = transient
        self.transient_ibound = self._transient_ibound(
            kwargs.pop("transient_ibound", None)
        )
        self.printiaja = printiaja
        self.processccf = processccf

        for idx, attr in enumerate(extension[1:]):
            # unit may be None when a CLN-declared output unit is missing from the
            # NAM file's ext_unit_dict (common with GMS/GV8 exports). Treat as 0.
            unit = unitnumber[idx + 1]
            setattr(self, f"i{attr}", int(unit) if unit is not None else 0)
            if getattr(self, f"i{attr}") > 0:
                model.add_output_file(
                    getattr(self, f"i{attr}"),
                    fname=filenames[idx + 1],
                    extension=attr,
                    binflag=True,
                    package=self._ftype(),
                )

        # Define CLN networks and connections
        self.ncln = ncln
        self.iclnnds = iclnnds
        self.nndcln = nndcln
        self.clncon = clncon
        self.iac_cln = iac_cln
        self.nja_cln = nja_cln
        self.ja_cln = ja_cln
        self._define_cln_networks(model)

        self.well_names = self._well_names(kwargs.pop("well_names", None), self.nclnnds)

        # Define CLN node properties
        if node_prop is None:
            raise Exception("mfcln: Node properties must be provided")

        if len(node_prop) != self.nclnnds:
            raise Exception(
                "mfcln: Length of Node properties must equal number of nodes"
            )

        self.node_prop = self._make_recarray(
            node_prop,
            dtype=MfUsgClnDtypes.get_clnnode_dtype(
                has_shape=(nrectyp > 0 or ngenshptyp > 0)
            ),
        )

        # Define CLN groundwater connections
        if nclngwc is None:
            raise Exception("mfcln: Number of CLN-GW connections not defined")
        self.nclngwc = nclngwc

        if cln_gwc is None:
            raise Exception("mfcln: CLN-GW connections not provided")

        if len(cln_gwc) != nclngwc:
            raise Exception("mfcln: Number of CLN-GW connections not equal to nclngwc")

        structured = self.parent.structured

        self.cln_gwc = self._make_recarray(
            cln_gwc, dtype=MfUsgClnDtypes.get_gwconn_dtype(structured)
        )

        # Define CLN geometry types
        self.nconduityp = nconduityp
        self.cln_circ = cln_circ
        self.nrectyp = nrectyp
        self.cln_rect = cln_rect
        self.ngenshptyp = ngenshptyp
        self.ngentabrows = ngentabrows
        self.cln_gen = cln_gen
        self.bhe = bhe
        self.grav = grav
        self.visk = visk
        if (grav is None) != (visk is None):
            given, missing = ("GRAVITY", "VISCOSITY")[:: 1 if visk is None else -1]
            warnings.warn(
                f"MfUsgCln: {given} is given without {missing}; USG-T 2.8.1 and "
                "2.7.0 stopped with only one of them in the probes: give both.",
                UserWarning,
                stacklevel=2,
            )

        self._define_cln_geometries()

        # Define CLN ibound and initial heads properties
        self.ibound = Util2d(
            model,
            (self.nclnnds,),
            np.int32,
            ibound,
            name="ibound",
            locat=self.unit_number[0],
        )

        # strt and conc are read with U1DREL8 with BAS DPIN or DPIO (IDPIN=1,
        # cln2basu1.f :690-705, glo2btnu1.f :2147-2154); a Util2d keeps its own
        real8 = MfUsgDpf._hnewim_dtype(model)
        self.strt = Util2d(
            model,
            (self.nclnnds,),
            real8,
            strt,
            name="strt",
            locat=self.unit_number[0],
        )

        # Transport parameters
        self._built_layout = layout
        if layout is not None:
            mcomp, _, _, read_icbund, read_disp, read_sptlrct, read_zod, read_fod = (
                layout
            )
            ntcomp = self._ntcomp(layout)
            if read_icbund:
                icbund = kwargs.pop("icbund", None)
                self.icbund = Util2d(
                    model,
                    (self.nclnnds,),
                    np.int32,
                    icbund,
                    name="icbund",
                    locat=self.unit_number[0],
                )
            if read_disp:
                dll = kwargs.pop("dll", None)
                self.dll = Util2d(
                    model,
                    (self.nclnnds,),
                    np.float32,
                    dll,
                    name="dll",
                    locat=self.unit_number[0],
                )
                dlm = kwargs.pop("dlm", None)
                self.dlm = Util2d(
                    model,
                    (self.nclnnds,),
                    np.float32,
                    dlm,
                    name="dlm",
                    locat=self.unit_number[0],
                )

            self.sptlrct = [0] * ntcomp
            self.zodrw = [0] * mcomp
            self.fodrw = [0] * mcomp
            self.conc = [0] * ntcomp

            order = "species, temperature (iheat=1), immobile components"
            if read_sptlrct:
                sptlrct = self._entries(
                    kwargs.pop("sptlrct", None), ntcomp, "sptlrct", order
                )
                sptlrct = [
                    self._parents(s, mcomp, f"sptlrct[{i}]")
                    for i, s in enumerate(sptlrct)
                ]
            if read_zod:
                zodrw = self._entries(
                    kwargs.pop("zodrw", None), mcomp, "zodrw", "species"
                )
            if read_fod:
                fodrw = self._entries(
                    kwargs.pop("fodrw", None), mcomp, "fodrw", "species"
                )
            conc = self._entries(kwargs.pop("conc", None), ntcomp, "conc", order)

            for icomp in range(ntcomp):
                if read_sptlrct:
                    self.sptlrct[icomp] = [
                        Util2d(
                            model,
                            (self.nclnnds,),
                            np.float32,
                            value,
                            name="sptlrct",
                            locat=self.unit_number[0],
                        )
                        for value in sptlrct[icomp]
                    ]
                # no decay data for the temperature and immobile components
                if read_zod and icomp < mcomp:
                    self.zodrw[icomp] = Util2d(
                        model,
                        (self.nclnnds,),
                        np.float32,
                        zodrw[icomp],
                        name="zodrw",
                        locat=self.unit_number[0],
                    )
                if read_fod and icomp < mcomp:
                    self.fodrw[icomp] = Util2d(
                        model,
                        (self.nclnnds,),
                        np.float32,
                        fodrw[icomp],
                        name="fodrw",
                        locat=self.unit_number[0],
                    )
                self.conc[icomp] = Util2d(
                    model,
                    (self.nclnnds,),
                    real8,
                    conc[icomp],
                    name="conc",
                    locat=self.unit_number[0],
                )

        self.parent.add_package(self)

    @staticmethod
    def _get_default_extension():
        """Gets default package file extensions."""
        return [
            "cln",
            "clncb",
            "clnhd",
            "clndd",
            "clnib",
            "clncn",
            "clnmb",
            "clngwcb",
        ]

    def _define_cln_networks(self, model):
        """Initialises CLN networks."""
        if self.ncln is None:
            raise Exception("mfcln: CLN network not defined")

        if self.ncln < 0:
            raise Exception("mfcln: negative number of CLN segments in CLN package")

        if self.ncln > 0:  # Linear CLN segments
            if self.nndcln is None:
                raise Exception(
                    "mfcln: number of nodes for each CLN segment must be provided"
                )
            self.nndcln = Util2d(
                model,
                (self.ncln,),
                np.int32,
                self.nndcln,
                name="nndcln",
                locat=self.unit_number[0],
            )

            # consecutive node number. No connection between segments
            if self.iclnnds < 0:
                self.nclnnds = self.nndcln.array.sum()
                self.nodeno = np.array(range(self.nclnnds), dtype=int) + 1
            # Node number provided for each segment to simulate CLN networks
            elif self.iclnnds > 0:
                self.nclnnds = self.iclnnds
                self.nodeno = np.array(range(self.nclnnds), dtype=int) + 1
            else:
                raise Exception("mfcln: Node number = 0")

        elif self.ncln == 0:  # CLN network defined by IA-JA connection matrix
            if self.iclnnds <= 0:
                raise Exception("mfcln: Negative or zero number of nodes")

            self.nclnnds = self.iclnnds

            self.nodeno = np.array(range(self.nclnnds), dtype=int) + 1

            if self.iac_cln is None:
                raise Exception("mfcln: iac_cln must be provided")
            self.iac_cln = Util2d(
                model,
                (self.nclnnds,),
                np.int32,
                self.iac_cln,
                name="iac_cln",
                locat=self.unit_number[0],
            )

            msg = "mfcln: The sum of iac_cln must equal nja_cln."
            assert self.iac_cln.array.sum() == self.nja_cln, msg

            if self.ja_cln is None:
                raise Exception("mfcln: ja_cln must be provided")
            if abs(self.ja_cln[0]) != 1:
                raise Exception("mfcln: first ja_cln entry (node 1) is not 1 or -1.")
            self.ja_cln = Util2d(
                model,
                (self.nja_cln,),
                np.int32,
                self.ja_cln,
                name="ja_cln",
                locat=self.unit_number[0],
            )

    @staticmethod
    def _check_clncon(ncln, iclnnds, nndcln, clncon):
        """CLNCON of a CLN network (NCLN > 0, ICLNNDS > 0) as a list of NCLN
        lists of node numbers; ValueError if it is not what USG-T reads
        (cln2basu1.f 2.8.1:255-265)."""
        if clncon is None:
            raise ValueError(
                "MfUsgCln: clncon must be given for a CLN network (ncln > 0 and "
                "iclnnds > 0): the CLN node numbers of each segment."
            )
        if len(clncon) != ncln:
            raise ValueError(
                f"MfUsgCln: clncon has {len(clncon)} segments; ncln is {ncln}."
            )
        if nndcln is None:
            return clncon
        counts = np.ravel(nndcln.array if isinstance(nndcln, Util2d) else nndcln)
        if counts.size == 1:
            counts = np.repeat(counts, ncln)
        out = []
        for icln, (seg, count) in enumerate(zip(clncon, counts)):
            seg = [int(node) for node in np.ravel(seg)]
            if len(seg) != count:
                raise ValueError(
                    f"MfUsgCln: clncon segment {icln + 1} has {len(seg)} nodes; "
                    f"nndcln gives {count}."
                )
            for node in seg:
                if not 1 <= node <= iclnnds:
                    raise ValueError(
                        f"MfUsgCln: clncon segment {icln + 1} node {node} is not "
                        f"between 1 and iclnnds ({iclnnds})."
                    )
            out.append(seg)
        return out

    def _define_cln_geometries(self):
        """Initialises CLN geometry types."""
        # Circular conduit geometry types
        if self.nconduityp <= 0 or self.cln_circ is None:
            raise Exception("mfcln: Circular conduit properties must be provided")

        if len(self.cln_circ) != self.nconduityp:
            raise Exception("mfcln: Number of circular properties not equal nconduityp")

        self.cln_circ = self._make_recarray(
            self.cln_circ, dtype=MfUsgClnDtypes.get_clncirc_dtype(self.bhe)
        )

        # Rectangular conduit geometry types
        if self.nrectyp > 0:
            if self.cln_rect is None or len(self.cln_rect) != self.nrectyp:
                raise Exception(
                    "mfcln: Number of rectangular properties not equal nrectyp"
                )
            self.cln_rect = self._make_recarray(
                self.cln_rect, dtype=MfUsgClnDtypes.get_clnrect_dtype(self.bhe)
            )

        if self.ngenshptyp > 0:
            if self.cln_gen is None:
                raise Exception("mfcln: General-section properties must be provided")
            self.cln_gen = self._make_cln_gen(self.cln_gen)

    @property
    def cln_nodes(self):
        """Returns the total number of CLN nodes."""

        return self.nclnnds

    def write_file(self, f=None, check=False):
        """
        Write the package file.

        Parameters
        ----------
        f : filename or file handle
            File to write to.

        Returns
        -------
        None

        """
        # checked before the file is opened
        layout = self._transport_layout(self.parent)
        built = getattr(self, "_built_layout", None)
        if layout is not None and layout != built:
            raise ValueError(
                "MfUsgCln: the BCT package or the model component counts changed "
                "after this package was built (CLN transport layout (mcomp, iheat, "
                "imcomp, icbund, dll/dlm, sptlrct, zodrw, fodrw) "
                f"{built} -> {layout}); build the CLN package again after the "
                "BCT package."
            )
        self._check_transient_ibound()
        self._check_sections(layout)
        well_names = self._well_names(self.well_names, self.nclnnds)
        if f is None:
            f = self.fn_path
        f_cln = get_open_file_object(f, "w")
        self._check_name_encoding(f_cln, f_cln is not f, well_names)

        if check:
            print("Warning: mfcln package check not yet implemented.")

        f_cln.write(f"{self.heading}\n")

        # write items 0 and 1
        self._write_items_0_1(f_cln)

        if self.ncln > 0:
            f_cln.write(self.nndcln.get_file_entry())
            if self.iclnnds > 0:
                # (200I10) for each segment (cln2basu1.f 2.8.1:260)
                for seg in self.clncon:
                    for i in range(0, len(seg), 200):
                        f_cln.write("".join(f"{v:10d}" for v in seg[i : i + 200]))
                        f_cln.write("\n")
        elif self.ncln == 0:
            f_cln.write(f" {self.nja_cln:9d}\n")
            f_cln.write(self.iac_cln.get_file_entry())
            f_cln.write(self.ja_cln.get_file_entry())

        free = self.parent.free_format_input
        fmt = fmt_string(self.node_prop, free)
        if all(name is None for name in well_names):
            np.savetxt(f_cln, self.node_prop, fmt=fmt, delimiter="")
        else:
            # the record np.savetxt writes, then the name (not read by USG-T)
            for row, name in zip(self.node_prop, well_names):
                name = "" if name is None else f"{WELL_NAME_SEP}{name}"
                f_cln.write(f"{fmt % tuple(row)}{name}\n")

        np.savetxt(
            f_cln, self.cln_gwc, fmt=fmt_string(self.cln_gwc, free), delimiter=""
        )

        if self.nconduityp > 0:
            np.savetxt(
                f_cln, self.cln_circ, fmt=fmt_string(self.cln_circ, free), delimiter=""
            )

        if self.nrectyp > 0:
            np.savetxt(
                f_cln, self.cln_rect, fmt=fmt_string(self.cln_rect, free), delimiter=""
            )

        if self.ngenshptyp > 0:
            self._write_cln_gen(f_cln)

        f_cln.write(self.ibound.get_file_entry())
        f_cln.write(self.strt.get_file_entry())

        self._write_transport(f_cln, layout)
        self._write_transient_ibound(f_cln)

        f_cln.close()

    def _check_sections(self, layout):
        """NotImplementedError (a guard, not support) for CLN sections that
        USG-T 2.8.1 does not read or use as given."""
        if self.nrectyp > 0 and not self.parent.free_format_input:
            raise NotImplementedError(
                "MfUsgCln: a RECTANGULAR section is not supported in fixed "
                "format (BAS without FREE): in fixed format USG-T 2.8.1 reads "
                "the rectangular record with (I10,3F10.3) (cln2props1.f :106, "
                ":114, :121); with this record the 2.8.1 and 2.7.0 builds tested "
                "stopped (SIGILL). Use BAS FREE (model.free_format_input = True)."
            )
        if not (self.bhe and layout is not None and layout[1] == 1):
            return
        if "ishape" not in self.node_prop.dtype.names:
            return
        other = self.node_prop["ishape"] != 1
        above = other & (self.node_prop["iftyp"] > self.nconduityp)
        if above.any():
            nodes = self.node_prop["ifno"][above].tolist()
            raise NotImplementedError(
                "MfUsgCln: BHEDETAIL with heat (BCT IHEAT=1) is not supported "
                "for rectangular or general-section nodes with a type above "
                f"nconduityp ({self.nconduityp}), nodes {nodes}: USG-T 2.8.1 "
                "reads BHEPROP (dimension NCONDUITYP) with the node type "
                "(glo2btnu1.f :5487, :5519, :5547-5550); in the probes the CLN "
                "temperatures changed from run to run for such nodes."
            )

    def _write_items_0_1(self, f_cln):
        """Writes cln items 0 and 1."""
        if self.transient or self.printiaja or self.processccf:
            f_cln.write("OPTIONS   ")
            if self.transient:
                f_cln.write("TRANSIENT ")
            if self.printiaja:
                f_cln.write("PRINTIAJA ")
            if self.processccf:
                f_cln.write(f"PROCESSCCF {self.iclngwcb:d} ")
            f_cln.write("\n")

        f_cln.write(
            f" {self.ncln:9d} {self.iclnnds:9d} {self.iclncb:9d}"
            f" {self.iclnhd:9d} {self.iclndd:9d} {self.iclnib:9d}"
            f" {self.nclngwc:9d} {self.nconduityp:9d}"
        )

        if self.nrectyp > 0:
            f_cln.write(f" RECTANGULAR {self.nrectyp:d}")
        if self.ngenshptyp > 0:
            f_cln.write(f" GENERAL_SEC {self.ngenshptyp:d} {self.ngentabrows:d}")
        if self.bhe:
            f_cln.write(" BHEDETAIL ")
        if self.iclncn != 0:
            f_cln.write(f" SAVECLNCON {self.iclncn:d}")
        if self.iclnmb != 0:
            f_cln.write(f" SAVECLNMAS {self.iclnmb:d}")
        if self.grav is not None:
            f_cln.write(f" GRAVITY {self.grav:.9G}")
        if self.visk is not None:
            f_cln.write(f" VISCOSITY {self.visk:.9G}")
        f_cln.write("\n")

    def _write_transport(self, f_cln, layout):
        if layout is not None:
            mcomp, _, _, read_icbund, read_disp, read_sptlrct, read_zod, read_fod = (
                layout
            )
            if read_icbund:
                f_cln.write(self.icbund.get_file_entry())
            if read_disp:
                f_cln.write(self.dll.get_file_entry())
                f_cln.write(self.dlm.get_file_entry())
            for icomp in range(self._ntcomp(layout)):
                if read_sptlrct:
                    for util in self.sptlrct[icomp]:
                        f_cln.write(util.get_file_entry())
                # no decay data for the temperature and immobile components
                if read_zod and icomp < mcomp:
                    f_cln.write(self.zodrw[icomp].get_file_entry())
                if read_fod and icomp < mcomp:
                    f_cln.write(self.fodrw[icomp].get_file_entry())
                f_cln.write(self.conc[icomp].get_file_entry())

    @staticmethod
    def _transport_layout(model):
        """Transport data of the CLN nodes that USG-T 2.8.1 reads, or None.

        None without a registered BCT package: USG-T reads the CLN transport
        data only for BCT (glo2btnu1.f 2.8.1:465-467). Otherwise the tuple
        (mcomp, iheat, imcomp, icbund, disp, sptlrct, zod, fod): the component
        counts of the model, and whether SGWT2BCT1CLN (:2034-2165) reads
        ICBUND (IC_IBOUND_FLG=0), DLX and ATXY (IDISP not 0), SPTLRCT
        (SPATIALREACT), ZODRW (IZOD 1 or 3) and FODRW (IFOD 1 or 3).

        Raises ValueError if the BCT package did not set the model counts,
        and NotImplementedError for data that USG-T reads into arrays it did
        not allocate (USG-T 2.8.1 and 2.7.0 stop with a segmentation fault)."""
        bct = model.get_package("BCT")
        if bct is None:
            return None
        state, counts = model._transport_context()
        if state != "bct":
            reason = bct._counts_mismatch() or (
                "it was added without setting the model counts"
            )
            raise ValueError(
                "MfUsgCln: the registered BCT package does not match the model "
                f"component counts ({reason}); build or load the BCT package "
                "with its constructor."
            )
        if bct.spatialreact and not bct.chaindecay:
            raise NotImplementedError(
                "MfUsgCln: BCT SPATIALREACT without CHAINDECAY is not supported "
                "with CLN: USG-T allocates SPTLRCT only with CHAINDECAY but reads "
                "it for the CLN nodes (glo2btnu1.f 2.8.1:412-419, 2107). "
                "SPTLRCT is only used with CHAINDECAY: remove SPATIALREACT."
            )
        for name, array, line in (("izod", "ZODRW", 2124), ("ifod", "FODRW", 2134)):
            if getattr(bct, name) == 3 and not bct.iadsorb > 0:
                raise NotImplementedError(
                    f"MfUsgCln: BCT {name.upper()}=3 with IADSORB=0 is not "
                    f"supported with CLN: USG-T allocates {array} for "
                    f"{name.upper()}=3 only with IADSORB > 0 but reads it for the "
                    f"CLN nodes (glo2btnu1.f 2.8.1:305-355, {line}). Without "
                    "adsorption USG-T applies no decay on soil, so use "
                    f"{name.upper()}=1 (decay in water only)."
                )
        return (
            *counts,
            bct.icbndflg == 0,
            bool(bct.idisp),
            bool(bct.spatialreact),
            bct.izod in (1, 3),
            bct.ifod in (1, 3),
        )

    @staticmethod
    def _ntcomp(layout):
        """NTCOMP: species, temperature (IHEAT=1) and immobile components."""
        mcomp, iheat, imcomp = layout[:3]
        return mcomp + (1 if iheat == 1 else 0) + imcomp

    @staticmethod
    def _entries(value, n, name, order):
        """n entries: a scalar for all of them, or the first n entries of a
        sequence (ValueError if it has fewer)."""
        if isinstance(value, (int, float)):
            return [value] * n
        if value is None or len(value) < n:
            got = "no" if value is None else len(value)
            raise ValueError(
                f"MfUsgCln: {name} has {got} entries; USG-T reads {n} ({order})."
            )
        return list(value[:n])

    @staticmethod
    def _parents(entry, mcomp, name):
        """The mcomp SPTLRCT arrays of one component.

        A list or tuple whose items include arrays (lists, tuples, ndarrays
        of one or more dimensions or Util2d) gives one array per parent
        position and must have exactly mcomp items; any other entry (scalar,
        ndarray, Util2d or a flat list of values, 0-d ndarrays included) is
        one array, used for all mcomp parent positions."""

        def is_array(item):
            if isinstance(item, np.ndarray):
                return item.ndim > 0  # a 0-d ndarray is one value
            return isinstance(item, (list, tuple, Util2d))

        if isinstance(entry, (list, tuple)) and any(is_array(i) for i in entry):
            if len(entry) != mcomp:
                raise ValueError(
                    f"MfUsgCln: {name} has {len(entry)} arrays, one per parent "
                    f"position; USG-T reads {mcomp} (mcomp)."
                )
            # Util2d does not take a tuple
            return [list(i) if isinstance(i, tuple) else i for i in entry]
        if isinstance(entry, tuple):
            entry = list(entry)  # Util2d does not take a tuple
        return [entry] * mcomp

    @classmethod
    def load(cls, f, model, pak_type="cln", ext_unit_dict=None, **kwargs):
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
        cln : MfUsgCln object

        Examples
        --------

        >>> import flopy
        >>> m = flopy.modflow.Modflow()
        >>> cln = flopy.mfusg.MfUsgCln.load('test.cln', m)
        """
        msg = (
            "Model object must be of type flopy.mfusg.MfUsg\n"
            f"but received type: {type(model)}."
        )
        assert isinstance(model, MfUsg), msg

        # checked before the file is opened or read
        layout = cls._transport_layout(model)

        if model.verbose:
            print("loading CLN package file...\n")

        own_file = not hasattr(f, "read")
        if not hasattr(f, "read"):
            filename = f
            f = open(filename, "r")

        # IFREFM: fixed format records are read by columns
        free = cls._is_free(model, ext_unit_dict)

        # Items 0 and 1
        (
            transient,
            printiaja,
            ncln,
            iclnnds,
            iclncb,
            iclnhd,
            iclndd,
            iclnib,
            nclngwc,
            nconduityp,
            processccf,
            iclngwcb,
            nrectyp,
            cln_rect,
            ngenshptyp,
            ngentabrows,
            bhe,
            iclncn,
            iclnmb,
            grav,
            visk,
        ) = cls._load_items_0_1(f, model, free)

        # Items 3, or 4/5/6
        (nndcln, clncon, nja_cln, iac_cln, ja_cln, nclnnds) = cls._load_items_3to6(
            f, model, ncln, iclnnds, ext_unit_dict, free
        )

        # fixed format layouts (cln2basu1.f :338-363, :572-633; cln2props1.f
        # :35-41, :105-106, :167-184); None reads the records as words
        shape = nrectyp > 0 or ngenshptyp > 0
        if model.verbose:
            print("  Reading node_prop...")
        node_prop, kwargs["well_names"] = cls._read_node_prop(f, nclnnds, shape, free)

        if model.verbose:
            print("   Reading cln_gwc...")
        cln_gwc = cls._read_prop(
            f,
            nclngwc,
            None if free else ("IIIIIFFFI" if model.structured else "IIIFFFI"),
        )
        if model.verbose:
            print("   Reading cln_circ...")
        cln_circ = cls._read_prop(
            f, nconduityp, None if free else ("IFFFFFF" if bhe else "IFF")
        )

        cln_rect = None
        if nrectyp > 0:
            if model.verbose:
                print("   Reading cln_rect...")
            cln_rect = cls._read_prop(f, nrectyp, None if free else "IFFF")

        cln_gen = None
        if ngenshptyp > 0:
            if model.verbose:
                print("   Reading cln_gen...")
            cln_gen = cls._read_cln_gen(f, ngenshptyp, ngentabrows, free)

        if model.verbose:
            print("   Reading ibound...")
        ibound = cls._load_int(f, model, (nclnnds, 1), "ibound", ext_unit_dict)

        if model.verbose:
            print("   Reading strt...")
        strt = cls._load_real(f, model, nclnnds, "strt", ext_unit_dict, real8=True)

        if layout is not None:
            if model.verbose:
                print("loading transport parameters...")
            (
                kwargs["icbund"],
                kwargs["dll"],
                kwargs["dlm"],
                kwargs["sptlrct"],
                kwargs["zodrw"],
                kwargs["fodrw"],
                kwargs["conc"],
            ) = cls._load_transport(f, model, nclnnds, layout, ext_unit_dict)

        if transient:
            try:
                kwargs["transient_ibound"] = cls._load_transient_ibound(
                    f, model, ext_unit_dict
                )
            except Exception:
                if own_file:
                    f.close()
                raise

        if hasattr(f, "read"):
            f.close()

        # set package unit number
        # reset unit numbers
        unitnumber = MfUsgCln._defaultunit()
        filenames = [None] * len(unitnumber)
        if ext_unit_dict is not None:
            unitnumber[0], filenames[0] = model.get_ext_dict_attr(
                ext_unit_dict, filetype=cls._ftype()
            )
            file_unit_items = [
                iclncb,
                iclnhd,
                iclndd,
                iclnib,
                iclncn,
                iclnmb,
                iclngwcb,
            ]
            funcs = [abs] + [int] * 3 + [abs] * 3
            for idx, (item, func) in enumerate(zip(file_unit_items, funcs)):
                if item > 0:
                    (unitnumber[idx + 1], filenames[idx + 1]) = model.get_ext_dict_attr(
                        ext_unit_dict, unit=func(item)
                    )
                    model.add_pop_key_list(func(item))

        # create dis object instance
        cln = cls(
            model,
            ncln=ncln,
            iclnnds=iclnnds,
            nndcln=nndcln,
            clncon=clncon,
            nja_cln=nja_cln,
            iac_cln=iac_cln,
            ja_cln=ja_cln,
            node_prop=node_prop,
            nclngwc=nclngwc,
            cln_gwc=cln_gwc,
            nconduityp=nconduityp,
            cln_circ=cln_circ,
            ibound=ibound,
            strt=strt,
            transient=transient,
            printiaja=printiaja,
            processccf=processccf,
            iclngwcb=iclngwcb,
            nrectyp=nrectyp,
            cln_rect=cln_rect,
            ngenshptyp=ngenshptyp,
            ngentabrows=ngentabrows,
            cln_gen=cln_gen,
            grav=grav,
            visk=visk,
            bhe=bhe,
            unitnumber=unitnumber,
            filenames=filenames,
            **kwargs,
        )

        # return dis object instance
        return cln

    @staticmethod
    def _load_items_0_1(f_obj, model, free=None):
        """Loads items 0 and 1 from filehandle f. In fixed format item 1 is
        (8I10) and the keywords follow column 80 (cln2basu1.f :87-90)."""
        if free is None:
            free = model.free_format_input
        # Options
        transient = False
        printiaja = False
        processccf = False
        iclngwcb = 0
        line = MfUsgCln._urdcom(f_obj).upper()
        # URWORD separates words by blanks, commas and tabs (utl7u1.f :52-54)
        if line.replace(",", " ").split()[:1] == ["OPTIONS"]:
            line_text = line.replace(",", " ").split()
            transient = bool("TRANSIENT" in line_text)
            printiaja = bool("PRINTIAJA" in line_text)
            processccf = bool("PROCESSCCF" in line_text)
            if processccf:
                idx = line_text.index("PROCESSCCF")
                iclngwcb = int(line_text[idx + 1])
            line = MfUsgCln._urdcom(f_obj).upper()

        if free:
            line_text = line.strip().split()
        else:
            values, rest = _fixed_fields(line, "IIIIIIII", "item 1")
            line_text = values + rest.split()

        line_text[:8] = [int(item) for item in line_text[:8]]
        (ncln, iclnnds, iclncb, iclnhd, iclndd, iclnib, nclngwc, nconduityp) = (
            line_text[:8]
        )

        # Options keywords
        nrectyp = 0
        cln_rect = None
        if "RECTANGULAR" in line_text:
            idx = line_text.index("RECTANGULAR")
            nrectyp = int(line_text[idx + 1])

        ngenshptyp = 0
        ngentabrows = 0
        if "GENERAL_SEC" in line_text:
            idx = line_text.index("GENERAL_SEC")
            ngenshptyp = int(line_text[idx + 1])
            ngentabrows = int(line_text[idx + 2])

        bhe = bool("BHEDETAIL" in line_text)

        iclncn = 0
        if "SAVECLNCON" in line_text:
            idx = line_text.index("SAVECLNCON")
            iclncn = int(line_text[idx + 1])

        iclnmb = 0
        if "SAVECLNMAS" in line_text:
            idx = line_text.index("SAVECLNMAS")
            iclnmb = int(line_text[idx + 1])

        grav = None
        if "GRAVITY" in line_text:
            idx = line_text.index("GRAVITY")
            grav = float(line_text[idx + 1])

        visk = None
        if "VISCOSITY" in line_text:
            idx = line_text.index("VISCOSITY")
            visk = float(line_text[idx + 1])

        if model.verbose:
            print(
                f"   ncln {ncln}\n   iclnnds {iclnnds}\n",
                f"   iclncb {iclncb}\n   iclnhd {iclnhd}\n",
                f"   iclndd {iclndd}\n   iclnib {iclnib}\n",
                f"   nclngwc {nclngwc}\n   TRANSIENT {transient}\n",
                f"   PRINTIAJA {printiaja}\n   PROCESSCCF {processccf}\n",
                f"   ICLNGWCB {iclngwcb}\n   RECTANGULAR {nrectyp}\n",
                f"   GENERAL_SEC {ngenshptyp} {ngentabrows}\n",
                f"   BHEDETAIL {bhe}\n   SAVECLNCON {iclncn}\n",
                f"   SAVECLNMAS {iclnmb}\n   GRAVITY {grav}\n",
                f"   VISCOSITY {visk}",
            )

        return (
            transient,
            printiaja,
            ncln,
            iclnnds,
            iclncb,
            iclnhd,
            iclndd,
            iclnib,
            nclngwc,
            nconduityp,
            processccf,
            iclngwcb,
            nrectyp,
            cln_rect,
            ngenshptyp,
            ngentabrows,
            bhe,
            iclncn,
            iclnmb,
            grav,
            visk,
        )

    @staticmethod
    def _load_items_3to6(f_obj, model, ncln, iclnnds, ext_unit_dict, free=None):
        """Loads cln items 3, or 4,5,6 from filehandle f."""
        if free is None:
            free = model.free_format_input
        nndcln = None
        clncon = None
        nja_cln = None
        iac_cln = None
        ja_cln = None
        if ncln > 0:
            if model.verbose:
                print("   Reading nndcln...")
            nndcln = MfUsgCln._load_int(
                f_obj, model, (ncln, 1), "nndcln", ext_unit_dict
            )
            nclnnds = nndcln.array.sum()
            if iclnnds > 0:
                if model.verbose:
                    print("   Reading clncon...")
                nclnnds = iclnnds
                clncon = MfUsgCln._read_clncon(f_obj, np.ravel(nndcln.array), free)
        elif ncln == 0:
            if model.verbose:
                print("   Reading nja_cln...")
            line = f_obj.readline()
            if free:
                nja_cln = int(line.strip().split()[0])
            else:
                # (I10), cln2basu1.f :283-284
                nja_cln = _fixed_fields(line, "I", "nja_cln")[0][0]

            if model.verbose:
                print("   Reading iac_cln...")
            nclnnds = abs(iclnnds)
            iac_cln = MfUsgCln._load_int(
                f_obj, model, (nclnnds, 1), "iac_cln", ext_unit_dict
            )

            if model.verbose:
                print("   Reading ja_cln...")
            ja_cln = MfUsgCln._load_int(
                f_obj, model, (nja_cln, 1), "ja_cln", ext_unit_dict
            )
        else:
            raise Exception("mfcln: negative number of CLN segments")

        return nndcln, clncon, nja_cln, iac_cln, ja_cln, nclnnds

    @staticmethod
    def _read_clncon(f_obj, counts, free):
        """CLNCON as USG-T 2.8.1 reads it for each segment (cln2basu1.f
        :258-264): a list-directed READ in free format (values across lines,
        separated by blanks or commas; the rest of the last line is not
        read) or (200I10) in fixed format (a short record is padded with
        blanks, read as 0)."""
        clncon = []
        for icln, count in enumerate(counts):
            words = []
            while len(words) < count:
                line = f_obj.readline()
                if not line:
                    raise ValueError(
                        "MfUsgCln: the CLN file ends in the clncon records of "
                        f"segment {icln + 1}."
                    )
                line = line.rstrip("\r\n")
                if free:
                    words += line.replace(",", " ").split()
                else:
                    # blanks are ignored (BLANK=NULL): a blank field is 0
                    nfield = min(200, count - len(words))
                    words += [
                        line[10 * i : 10 * i + 10].replace(" ", "") or "0"
                        for i in range(nfield)
                    ]
            try:
                clncon.append([int(word) for word in words[:count]])
            except ValueError:
                raise ValueError(
                    f"MfUsgCln: clncon of segment {icln + 1} is not a list of "
                    f"integers: {words[:count]!r}."
                ) from None
        return clncon

    def _load_transport(f_obj, model, nclnnds, layout, ext_unit_dict):
        """Loads cln items 3, or 4,5,6 from filehandle f."""
        mcomp, _, _, read_icbund, read_disp, read_sptlrct, read_zod, read_fod = layout
        ntcomp = MfUsgCln._ntcomp(layout)

        icbund = None
        if read_icbund:
            icbund = MfUsgCln._load_int(
                f_obj, model, (nclnnds, 1), "icbund", ext_unit_dict
            )

        dll = None
        dlm = None
        if read_disp:
            dll = MfUsgCln._load_real(f_obj, model, nclnnds, "dll", ext_unit_dict)
            dlm = MfUsgCln._load_real(f_obj, model, nclnnds, "dlm", ext_unit_dict)

        sptlrct = [0] * ntcomp
        zodrw = [0] * mcomp
        fodrw = [0] * mcomp
        conc = [0] * ntcomp

        for icomp in range(ntcomp):
            if read_sptlrct:
                sptlrct[icomp] = [
                    MfUsgCln._load_real(f_obj, model, nclnnds, "sptlrct", ext_unit_dict)
                    for _ in range(mcomp)
                ]
            # no decay data for the temperature and immobile components
            if read_zod and icomp < mcomp:
                zodrw[icomp] = MfUsgCln._load_real(
                    f_obj, model, nclnnds, "zodrw", ext_unit_dict
                )
            if read_fod and icomp < mcomp:
                fodrw[icomp] = MfUsgCln._load_real(
                    f_obj, model, nclnnds, "fodrw", ext_unit_dict
                )
            conc[icomp] = MfUsgCln._load_real(
                f_obj, model, nclnnds, "conc", ext_unit_dict, real8=True
            )

        return icbund, dll, dlm, sptlrct, zodrw, fodrw, conc

    @staticmethod
    def _transient_ibound(spd):
        """OPTIONS TRANSIENT records in the form {kper: {"ib0": [node, ...],
        "ib1": [(node, head), ...], "ibm1": [(node, head), ...]}} with only
        the non-empty keys and periods, or None; ValueError for other forms."""
        if spd is None:
            return None
        if not isinstance(spd, dict):
            raise ValueError(
                "MfUsgCln: transient_ibound must be a dict {kper: {'ib0': ..., "
                "'ib1': ..., 'ibm1': ...}}."
            )
        out = {}
        for kper, rec in spd.items():
            kper = MfUsgCln._integer(kper, "transient_ibound stress period")
            if not isinstance(rec, dict):
                raise ValueError(
                    f"MfUsgCln: transient_ibound[{kper}] must be a dict with the "
                    "keys 'ib0', 'ib1' and 'ibm1'."
                )
            unknown = sorted(set(rec) - {"ib0", "ib1", "ibm1"}, key=str)
            if unknown:
                raise ValueError(
                    f"MfUsgCln: transient_ibound[{kper}] keys {unknown} are not "
                    "read for CLN nodes; the keys are 'ib0', 'ib1' and 'ibm1'."
                )
            period = {}
            ib0 = rec.get("ib0")
            if ib0 is not None and len(ib0) > 0:
                period["ib0"] = [
                    MfUsgCln._integer(node, f"transient_ibound[{kper}] ib0 node")
                    for node in np.ravel(ib0)
                ]
            for key in ("ib1", "ibm1"):
                entries = rec.get(key)
                if entries is not None and len(entries) > 0:
                    period[key] = [
                        MfUsgCln._head_entry(entry, f"transient_ibound[{kper}] {key}")
                        for entry in entries
                    ]
            if period:
                out[kper] = period
        return out

    @staticmethod
    def _integer(value, name):
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            return int(value)
        raise ValueError(f"MfUsgCln: {name} {value!r} is not an integer.")

    @staticmethod
    def _head_entry(entry, name):
        """(node, head): head a float, "AVHEAD" or None."""
        if not isinstance(entry, (list, tuple, np.ndarray)) or len(entry) != 2:
            raise ValueError(
                f"MfUsgCln: {name} entries are (node, head) pairs; got {entry!r}."
            )
        node = MfUsgCln._integer(entry[0], f"{name} node")
        head = entry[1]
        if head is None:
            return node, None
        if isinstance(head, str) and head.upper() == "AVHEAD":
            return node, "AVHEAD"
        if isinstance(head, (int, float, np.integer, np.floating)) and not isinstance(
            head, bool
        ):
            return node, float(head)
        raise ValueError(
            f"MfUsgCln: {name} head of node {node} must be a number, 'AVHEAD' or "
            f"None; got {head!r}."
        )

    @staticmethod
    def _nper(model):
        nper = model.nper
        if not nper:
            raise ValueError(
                "MfUsgCln: the OPTIONS TRANSIENT records need the number of "
                "stress periods of a DIS or DISU package in the model."
            )
        return nper

    def _check_transient_ibound(self):
        """ValueError for OPTIONS TRANSIENT records that USG-T 2.8.1 would not
        read or would stop on (CLN1RP, cln2basu1.f :742-978)."""
        spd = self.transient_ibound
        if not self.transient:
            if spd:
                raise ValueError(
                    "MfUsgCln: transient_ibound is given but transient is False; "
                    "USG-T reads the records only with OPTIONS TRANSIENT "
                    "(cln2basu1.f 2.8.1:54-56, 764)."
                )
            return
        if spd is None:
            raise ValueError(
                "MfUsgCln: transient=True needs transient_ibound: USG-T reads a "
                "record in every stress period and stops at the end of the file "
                "(cln2basu1.f 2.8.1:766, 970-972). Use {} for no change."
            )
        nper = self._nper(self.parent)
        outside = sorted(kper for kper in spd if not 0 <= kper < nper)
        if outside:
            raise ValueError(
                f"MfUsgCln: transient_ibound stress period(s) {outside} are "
                f"outside 0 to {nper - 1} (nper={nper})."
            )
        # IBOUND of the CLN nodes as CLN1RP changes it; TIB can change it too
        # (GWF2TIB1RP, glo2basu1.f 2.8.1:3777-3778, 3821-3823); Util2d.array
        # leaves out a 0 multiplier, as U1DINT does (utl7u1.f 2.8.1:1018)
        ibound = np.ravel(self.ibound.array).copy()
        check_state = self.parent.get_package("TIB") is None
        for kper in range(nper):
            rec = spd.get(kper, {})
            for node in rec.get("ib0", []):
                self._check_node(node, kper, "ib0")
                ibound[node - 1] = 0
            for key, value in (("ib1", 1), ("ibm1", -1)):
                for node, head in rec.get(key, []):
                    self._check_node(node, kper, key)
                    if check_state and head is None and ibound[node - 1] == 0:
                        raise ValueError(
                            f"MfUsgCln: transient_ibound[{kper}] {key} node {node} "
                            "is inactive and has no HEAD or AVHEAD: USG-T stops "
                            "(cln2basu1.f 2.8.1:874-881, 956-963)."
                        )
                    ibound[node - 1] = value

    def _check_node(self, node, kper, key):
        if not 1 <= node <= self.nclnnds:
            raise ValueError(
                f"MfUsgCln: transient_ibound[{kper}] {key} node {node} is not "
                f"between 1 and the number of CLN nodes ({self.nclnnds}): USG-T "
                "stops (cln2basu1.f 2.8.1:789-795, 824-830, 906-912)."
            )

    def _write_transient_ibound(self, f_cln):
        """Writes NIB0 NIB1 NIBM1 and the records for every stress period."""
        if not self.transient:
            return
        for kper in range(self.parent.nper):
            rec = self.transient_ibound.get(kper, {})
            ib0 = rec.get("ib0", [])
            ib1 = rec.get("ib1", [])
            ibm1 = rec.get("ibm1", [])
            f_cln.write(f" {len(ib0):9d} {len(ib1):9d} {len(ibm1):9d}\n")
            if ib0:
                write_u1dint_list(f_cln, ib0)
            for node, head in ib1 + ibm1:
                if head is None:
                    f_cln.write(f" {node:9d}\n")
                elif head == "AVHEAD":
                    f_cln.write(f" {node:9d} AVHEAD\n")
                else:
                    f_cln.write(f" {node:9d} HEAD {head!r}\n")

    @staticmethod
    def _load_transient_ibound(f_obj, model, ext_unit_dict):
        """Reads the OPTIONS TRANSIENT records of every stress period as
        USG-T 2.8.1 does (CLN1RP, cln2basu1.f :766-967)."""
        nper = MfUsgCln._nper(model)
        free = MfUsgCln._is_free(model, ext_unit_dict)
        spd = {}
        for kper in range(nper):
            # plain READ: no comment lines (:766)
            line = f_obj.readline()
            if not line:
                raise ValueError(
                    "MfUsgCln: the CLN file ends before the OPTIONS TRANSIENT "
                    f"record of stress period {kper + 1}: USG-T stops "
                    "(cln2basu1.f 2.8.1:766, 970-972)."
                )
            nib0, nib1, nibm1 = MfUsgCln._counters(line, free, kper)
            rec = {}
            if nib0 > 0:
                u1d = MfUsgCln._load_int(f_obj, model, (nib0, 1), "ib0", ext_unit_dict)
                # Util2d.array leaves out a 0 multiplier, as U1DINT does
                # (utl7u1.f 2.8.1:1018)
                values = u1d.array
                rec["ib0"] = [int(v) for v in np.ravel(values)]
            for key, count in (("ib1", nib1), ("ibm1", nibm1)):
                if count > 0:
                    rec[key] = [
                        MfUsgCln._node_line(f_obj, free, kper) for _ in range(count)
                    ]
            if rec:
                spd[kper] = rec
        return spd

    @staticmethod
    def _fixed_field(text):
        """One I10 field as Fortran reads it: blanks are ignored (BLANK=NULL),
        so a blank field is 0 and '1 0' is 10."""
        return text.replace(" ", "") or "0"

    @staticmethod
    def _counters(line, free, kper):
        """NIB0 NIB1 NIBM1: free format (missing words are 0) or (3I10)."""
        line = line.rstrip("\r\n")
        if free:
            words = line.replace(",", " ").replace("\t", " ").split()[:3]
            words += ["0"] * (3 - len(words))
        else:
            words = [MfUsgCln._fixed_field(line[i : i + 10]) for i in (0, 10, 20)]
        try:
            return [int(word) for word in words]
        except ValueError:
            raise ValueError(
                f"MfUsgCln: the OPTIONS TRANSIENT counters of stress period "
                f"{kper + 1} are not integers: {line!r}."
            ) from None

    @staticmethod
    def _node_line(f_obj, free, kper):
        """``node [HEAD h | AVHEAD]``; comment lines are skipped (URDCOM)."""
        line = f_obj.readline()
        while line.startswith("#"):
            line = f_obj.readline()
        if not line:
            raise ValueError(
                "MfUsgCln: the CLN file ends in the OPTIONS TRANSIENT node lines "
                f"of stress period {kper + 1}."
            )
        line = line.rstrip("\r\n")
        if free:
            words = line.replace(",", " ").replace("\t", " ").split()
            node, words = (words[0] if words else "0"), words[1:]
        else:
            node = MfUsgCln._fixed_field(line[:10])
            words = line[10:].replace(",", " ").replace("\t", " ").split()
        try:
            node = int(node)
            head = None
            if words and words[0].upper() == "HEAD":
                # a missing value is read as 0 (URWORD)
                value = words[1] if len(words) > 1 else "0"
                head = float(value.upper().replace("D", "E"))
            elif words and words[0].upper() == "AVHEAD":
                head = "AVHEAD"
        except ValueError:
            raise ValueError(
                "MfUsgCln: OPTIONS TRANSIENT node line of stress period "
                f"{kper + 1} is not 'node [HEAD h | AVHEAD]' with an integer "
                f"node: {line!r}."
            ) from None
        return node, head

    @staticmethod
    def _load_int(f_obj, model, shape, name, ext_unit_dict):
        """An integer array read as U1DINT does (utl7u1.f 2.8.1:957-958,
        973, 987-994): a fixed control record with a negative LOCAT, or
        EXTERNAL with a negative unit, gives the constant ICNSTNT and the
        unit is not read. FloPy does the same, with a UserWarning; the
        array is written as CONSTANT. Other records go to Util2d.load."""
        line = f_obj.readline()
        try:
            cr_dict = Util2d.parse_control_record(line, dtype=np.int32)
        except (ValueError, IndexError):
            cr_dict = None  # Util2d.load reports it
        if cr_dict is not None and cr_dict["negative_unit"]:
            value = cr_dict["cnstnt"]
            warnings.warn(
                f"MfUsgCln: {name} is read with a negative unit "
                f"({-cr_dict['nunit']}): USG-T reads it as the constant {value} "
                "and does not read the unit (U1DINT, utl7u1.f 2.8.1:957-958, "
                "973, 987-994); it is loaded and written as CONSTANT.",
                UserWarning,
            )
            return Util2d(model, shape, np.int32, value, name=name)
        return Util2d.load(
            _LineBack(f_obj, line), model, shape, np.int32, name, ext_unit_dict
        )

    @staticmethod
    def _load_real(f_obj, model, nclnnds, name, ext_unit_dict, real8=False):
        """A real CLN array as U1DREL (or U1DREL8 with real8 and BAS DPIN or
        DPIO) reads it: binary data only through a negative unit, with a
        header of REAL (REAL*8) times, and without CNSTNT (utl7u1.f
        :714-733, :852-871)."""
        dtype = MfUsgDpf._hnewim_dtype(model, ext_unit_dict) if real8 else np.float32
        return Util2d.load(
            f_obj,
            model,
            (nclnnds, 1),
            dtype,
            name,
            ext_unit_dict,
            binary_multiplier=False,
            binary_negative_unit_only=True,
        )

    @staticmethod
    def _is_free(model, ext_unit_dict=None):
        """IFREFM of USG-T: the FREE option of BAS. Uses the BAS6 package when
        it is loaded, else the options line of the BAS6 file of the name file
        (BAS6 later in the name file or not loaded); without either, the
        format FloPy writes with (model.free_format_input)."""
        bas = model.get_package("BAS6")
        if bas is not None:
            return bool(bas.ifrefm)
        for item in (ext_unit_dict or {}).values():
            fh = getattr(item, "filehandle", None)
            if item.filetype.upper() == "BAS6" and fh is not None and not fh.closed:
                start = fh.tell()
                line = fh.readline()
                while line.startswith("#"):
                    line = fh.readline()
                fh.seek(start)
                # URWORD separates words by blanks, commas and tabs
                return "FREE" in line.upper().replace(",", " ").split()
        return bool(model.free_format_input)

    @staticmethod
    def _urdcom(f_obj):
        """The next line that is not a comment: only a "#" in column 1 starts
        a comment line (URDCOM, utl7u1.f 2.8.1:335-348)."""
        line = f_obj.readline()
        while line.startswith("#"):
            line = f_obj.readline()
        return line

    @staticmethod
    def _ftype():
        return "CLN"

    @staticmethod
    def _defaultunit():
        return [71, 0, 0, 0, 0, 0, 0, 0]

    @staticmethod
    def _is_float(string):
        """
        Test whether the string is a float number.
        """
        try:
            float(string)
        except ValueError:
            return False
        else:
            return True

    @staticmethod
    def _make_cln_gen(cln_gen):
        """Normalise general-section properties.

        Each entry is ``(type_id, conduitk, table)`` where table rows are
        ``depth, area, wetted_perimeter, top_width``.
        """
        normalised = []
        for entry in cln_gen:
            if isinstance(entry, dict):
                type_id = entry.get(
                    "type_id",
                    entry.get("itype", entry.get("ifno", entry.get("igenty"))),
                )
                conduitk = entry.get("conduitk")
                table = entry.get("table")
            else:
                type_id, conduitk, table = entry

            if type_id is None or conduitk is None or table is None:
                raise ValueError(
                    "mfcln: general-section entries need type_id, conduitk, and table"
                )

            normalised.append(
                (int(type_id), float(conduitk), np.asarray(table, dtype=np.float32))
            )
        return normalised

    def _write_cln_gen(self, f_cln):
        """Write GENERAL_SEC type properties; in fixed format with 10-column
        fields ((I10,F10.3) and (4F10.3), cln2props1.f :167-184), written as
        the other fixed format records (%10d and %10.2e)."""
        free = self.parent.free_format_input
        for type_id, conduitk, table in self.cln_gen:
            if table.shape != (self.ngentabrows, 4):
                raise ValueError(
                    "mfcln: general-section table shape must be "
                    f"({self.ngentabrows}, 4)"
                )
            if not free:
                f_cln.write(f"{type_id:10d}{conduitk:10.2e}\n")
                for row in table:
                    f_cln.write("".join(f"{v:10.2e}" for v in row) + "\n")
                continue
            f_cln.write(f" {type_id:9d} {conduitk:16.9G}\n")
            for row in table:
                f_cln.write(
                    f" {row[0]:16.9G} {row[1]:16.9G} {row[2]:16.9G} {row[3]:16.9G}\n"
                )

    @classmethod
    def _read_cln_gen(cls, f_obj, ngenshptyp, ngentabrows, free=True):
        """Read GENERAL_SEC type properties ((I10,F10.3) and (4F10.3) in fixed
        format, cln2props1.f :167-184)."""
        cln_gen = []
        for _ in range(ngenshptyp):
            header = cls._read_prop(f_obj, 1, None if free else "IF")[0]
            table = cls._read_prop(f_obj, ngentabrows, None if free else "FFFF")
            cln_gen.append((int(header[0]), float(header[1]), table))
        return cln_gen

    @staticmethod
    def _well_names(names, nclnnds):
        """A str or None for each CLN node: blanks at the ends removed, an
        empty name is None; ValueError for a length other than nclnnds, an
        entry that is not a str or None, a line break and a name that
        starts with a comma (after its blanks); also for a str, a
        mapping, a set and an object that is not iterable (a generator or
        another iterable is taken as a list)."""
        if names is None:
            return [None] * nclnnds
        if isinstance(names, (str, Mapping, Set)) or not isinstance(names, Iterable):
            kind = type(names).__name__
            raise ValueError(
                f"MfUsgCln: well_names is a {kind}; give a list with a str or "
                f"None for each of the {nclnnds} CLN nodes."
            )
        names = list(names)
        if len(names) != nclnnds:
            got = f"{len(names)} entries"
            raise ValueError(
                f"MfUsgCln: well_names has {got}; give a list with a str or "
                f"None for each of the {nclnnds} CLN nodes."
            )
        out = []
        for node, name in enumerate(names, start=1):
            if name is None:
                out.append(None)
                continue
            if not isinstance(name, str):
                raise ValueError(
                    f"MfUsgCln: the well name of CLN node {node} is not a str "
                    f"or None: {name!r}."
                )
            if "\n" in name or "\r" in name:
                raise ValueError(
                    f"MfUsgCln: the well name of CLN node {node} has a line "
                    f"break: {name!r}."
                )
            if name.strip().startswith(","):
                raise ValueError(
                    f"MfUsgCln: the well name of CLN node {node} starts with a "
                    f"comma: {name!r}; load reads a comma there as a separator "
                    "(URWORD) and would drop it."
                )
            out.append(name.strip() or None)
        return out

    @staticmethod
    def _check_name_encoding(f_cln, opened, well_names):
        """ValueError, before the first line is written, for a well name the
        encoding of the file cannot write; the file is closed if write_file
        opened it (it is left empty)."""
        encoding = getattr(f_cln, "encoding", None)
        if not isinstance(encoding, str):
            return
        for node, name in enumerate(well_names, start=1):
            if name is None:
                continue
            try:
                name.encode(encoding, getattr(f_cln, "errors", None) or "strict")
            except UnicodeEncodeError:
                if opened:
                    f_cln.close()
                encoding = codecs.lookup(encoding).name
                hint = "change the name"
                if encoding != "utf-8":
                    hint = (
                        "open the file with another encoding (for example "
                        "utf-8) or change the name"
                    )
                raise ValueError(
                    f"MfUsgCln: the well name of CLN node {node} {name!r} cannot "
                    f"be written in the encoding of the file ({encoding}); {hint}."
                ) from None

    @classmethod
    def _read_node_prop(cls, f_obj, nrec, shape, free):
        """Node records and well names: the fields USG-T reads (cln2basu1.f
        :336-375), up to six numbers (X1 to Z2) and the rest of the line as
        the name. In free format the fields are the words URWORD finds in
        columns 1-399 (_urword_fields); ValueError for a word USG-T 2.8.1
        and 2.7.0 stop at (_urword_value)."""
        fields = ["IFNO", "ISHAPE", "IFTYPE", "IFDIR"] if shape else ["IFNO"]
        if not shape:
            fields += ["IFTYP", "IFDIR"]
        fields += ["FLENG", "FELEV", "FANGLE", "IFLIN", "ICCWADI"]
        kinds = "I" * (len(fields) - 5) + "FFFII"
        rows, names = [], []
        for irec in range(nrec):
            line = cls._urdcom(f_obj).rstrip("\r\n")
            if free:
                words, start = _urword_fields(line, len(fields))
                prop = []
                for i, (word, quoted) in enumerate(words):
                    value = _urword_value(word, quoted, kinds[i])
                    if value is None:
                        shown = f"'{word}'" if quoted else word
                        raise ValueError(
                            f"MfUsgCln: CLN node record {irec + 1}: field {i + 1} "
                            f"({fields[i]}) {shown!r} is not a number USG-T reads: "
                            "USG-T 2.8.1 and 2.7.0 stop at it (URWORD, utl7u1.f "
                            ":100-149)."
                        )
                    prop.append(value)
            else:
                layout = ("IIII" if shape else "III") + "FFFII"
                prop, _ = _fixed_fields(line, layout, "property record")
                start = 10 * len(layout)
            coords, name = _coords_and_name(line[start:])
            # missing coordinates are 0 (_make_recarray)
            rows.append(prop + coords)
            names.append(name)  # "" is no name (_well_names)
        return rows, names

    def _node_segments(self):
        """The 1-based segments of each 1-based CLN node, {} with NCLN = 0
        (cln2basu1.f :240-265)."""
        segments = {}
        if self.ncln == 0:
            return segments
        if self.iclnnds > 0:
            for iseg, nodes in enumerate(self.clncon, start=1):
                for node in nodes:
                    segments.setdefault(int(node), []).append(iseg)
            return segments
        node = 0
        for iseg, count in enumerate(np.ravel(self.nndcln.array), start=1):
            for _ in range(int(count)):
                node += 1
                segments[node] = [iseg]
        return segments

    def get_well_table(self):
        """The well table: well name, CLN node, segment and connected
        groundwater cell, 0-based and 1-based (see Notes of MfUsgCln).

        Returns
        -------
        pandas.DataFrame
        """
        import pandas as pd

        names = self._well_names(self.well_names, self.nclnnds)
        segments = self._node_segments()
        gwc = self.cln_gwc
        structured = "igwlay" in gwc.dtype.names
        keys = ["cln_node", "segment", "gw_node"]
        if structured:
            keys += ["layer", "row", "column"]
            nrow, ncol = self.parent.nrow, self.parent.ncol
        records = []
        for name, ifno in zip(names, self.node_prop["ifno"]):
            ifno = int(ifno)
            cells = []
            for conn in gwc[gwc["ifnod"] == ifno]:
                if structured:
                    lay, row, col = (
                        int(conn[k]) for k in ("igwlay", "igwrow", "igwfcol")
                    )
                    node = (lay - 1) * nrow * ncol + (row - 1) * ncol + col
                    cells.append([node, lay, row, col])
                else:
                    cells.append([int(conn["igwnod"])])
            cells = cells or [[None] * (len(keys) - 2)]
            for seg in segments.get(ifno) or [None]:
                for cell in cells:
                    records.append([name, ifno, seg, *cell])
        columns = ["well_name"]
        for key in keys:
            columns += [f"{key}_0based", f"{key}_1based"]
        if structured:  # layer, row and column 0-based, then 1-based
            columns = columns[:7] + [
                f"{k}_{b}"
                for b in ("0based", "1based")
                for k in ("layer", "row", "column")
            ]
        data = {"well_name": [r[0] for r in records]}
        for i, key in enumerate(keys, start=1):
            one = pd.array([r[i] for r in records], dtype="Int64")
            data[f"{key}_0based"] = one - 1
            data[f"{key}_1based"] = one
        return pd.DataFrame(data, columns=columns)

    def write_well_table(self, f):
        """Write the well table (get_well_table) as CSV: comma separated,
        with a header line and without the index. A missing value (no name,
        segment or cell) is an empty field: read it back with
        ``pandas.read_csv(f, keep_default_na=False, na_values=[""])`` so that
        a well named, for instance, "NA" stays a name.

        Parameters
        ----------
        f : str, os.PathLike or file handle
            File to write to; an open handle is not closed.
        """
        self.get_well_table().to_csv(f, index=False, lineterminator="\n")

    @staticmethod
    def _make_recarray(array, dtype):
        """
        Returns a empty recarray based on dtype.
        """
        nprop = len(dtype.names)
        ptemp = []
        for item in array:
            if len(item) < nprop:
                item = item + (nprop - len(item)) * [0.0]
            else:
                item = item[:nprop]
            ptemp.append(tuple(item))

        return np.array(ptemp, dtype)

    @classmethod
    def _read_prop(cls, f_obj, nrec, fixed=None):
        """
        Read the property tables (node_prop, cln_gwc, cln_circ, cln_rect).

        Parameters
        ----------
        f_obj : package file handle
        nrec : number of rows in the table
        fixed : str, optional
            fixed format layout, one "I" (I10) or "F" (F10.3) per field read
            by USG-T; the numbers after these columns are kept as words.
            None (default) reads the whole record as words.

        Returns
        -------
        A list of lists with length of nrec
        """
        ptemp = []

        for _ in range(nrec):
            line = cls._urdcom(f_obj)
            prop = []
            if fixed is not None:
                prop, line = _fixed_fields(line, fixed, "property record")
            line_text = line.strip().split()
            prop += [float(item) for item in line_text if cls._is_float(item)]
            ptemp.append(prop)

        return ptemp


# F10.3 input with blanks removed: sign, digits with an optional point, and
# an exponent with a letter or only with its sign (Fortran F editing)
_F_FIELD = re.compile(
    r"(?P<sign>[+-]?)(?P<ip>[0-9]*)(?:\.(?P<fp>[0-9]*))?"
    r"(?:[EeDdQq](?P<ex1>[+-]?[0-9]+)|(?P<ex2>[+-][0-9]+))?"
)


def _fixed_fields(line, layout, name):
    """Values of the leading 10-column fields of a fixed format record, as
    a READ with I10 and F10.3 edit descriptors reads them (BLANK=NULL:
    blanks are ignored, a blank field is 0; a short record is padded with
    blanks; an F10.3 field without a decimal point has three implied
    decimals). Returns the values and the rest of the line."""
    line = line.rstrip("\r\n")
    values = []
    for i, kind in enumerate(layout):
        field = line[10 * i : 10 * i + 10]
        if "," in field:
            raise ValueError(
                f"MfUsgCln: {name}: field {i + 1} {field!r} has a comma: FloPy "
                "does not implement the Fortran rule that a comma ends a fixed "
                "format field; write the record in 10-column fields or use BAS "
                "FREE"
            )
        if "\t" in field:
            raise ValueError(
                f"MfUsgCln: {name}: field {i + 1} {field!r} has a tab: FloPy "
                "does not read a tab in a fixed format field; write the record in "
                "10-column fields or use BAS FREE"
            )
        text = field.replace(" ", "")
        if kind == "I":
            try:
                values.append(int(text) if text else 0)
            except ValueError:
                raise ValueError(
                    f"MfUsgCln: {name}: field {i + 1} {field.strip()!r} is not "
                    "an I10 integer"
                ) from None
            continue
        match = _F_FIELD.fullmatch(text)
        if match is None or (text and not re.search("[0-9]", text)):
            raise ValueError(
                f"MfUsgCln: {name}: field {i + 1} {field.strip()!r} is not an "
                "F10.3 number"
            )
        if not text:
            values.append(0.0)
            continue
        exponent = int(match["ex1"] or match["ex2"] or 0)
        if match["fp"] is not None:
            number = f"{match['ip'] or '0'}.{match['fp'] or '0'}e{exponent}"
        else:
            # no decimal point: the last three digits are decimals
            number = f"{match['ip'] or '0'}e{exponent - 3}"
        values.append(float(match["sign"] + number))
    return values, line[10 * len(layout) :]


# URWORD ends a word at a blank, a comma or a tab (utl7u1.f :52-54, :72-73)
_URWORD_SEP = " ,\t"
# a word read by URWORD with F30.0 and I30 (utl7u1.f :100-107), as USG-T
# 2.8.1 and 2.7.0 (built with gfortran) read it: a sign, digits with one
# point, and an exponent with E, D or Q and a sign, or only a sign; a
# missing part is 0, so "+", ".", "E", "1E-" and "--1" are read
_F30_WORD = re.compile(
    r"(?P<sign>[+-]?)(?P<ip>[0-9]*)(?:\.(?P<fp>[0-9]*))?"
    r"(?:(?:[EeDdQq](?P<es1>[+-]?)|(?P<es2>[+-]))(?P<ex>[0-9]*))?"
)
_I30_WORD = re.compile(r"[+-]?[0-9]+")
# a coordinate X1 to Z2 as a file writes it (exponent E or D)
_COORD_WORD = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[EeDd][+-]?[0-9]+)?")


def _urword_fields(line, n):
    """The first n words URWORD reads from a free format record, as (text,
    quoted) pairs, and the index where the rest of the line starts, after
    the last word (utl7u1.f :43-87). URWORD sees columns 1-399 of the 400
    character LINE, padded with blanks: a word starts at a character that
    is not a blank, comma or tab and ends at one; a word that starts with a
    quote ends at the next quote, or at column 399 without one; a missing
    word is blank."""
    text = line[:399].ljust(399)
    words, i = [], 0
    for _ in range(n):
        while i < 399 and text[i] in _URWORD_SEP:
            i += 1
        if i >= 399:
            words.append(("", False))
            continue
        if text[i] == "'":
            j = text.find("'", i + 1)
            if j < 0:
                words.append((text[i + 1 :], True))
                i = 399
                continue
            words.append((text[i + 1 : j], True))
            i = j + 1
        else:
            j = i
            while j < 399 and text[j] not in _URWORD_SEP:
                j += 1
            words.append((text[i:j], False))
            i = j
    return words, i


def _urword_value(word, quoted, kind):
    """The value USG-T reads from a URWORD word with I30 (kind "I") or F30.0
    (kind "F"), as USG-T 2.8.1 and 2.7.0 read it: a word of
    more than 30 characters stops USG-T; inside a quoted word blanks are
    ignored and a comma ends the number; an empty number is 0. None for a
    word USG-T stops at. An unquoted word that Python's float() reads (NaN,
    Inf, 1_0, more than 30 characters, a decimal number in an integer
    field) is read as earlier versions of FloPy read it, although USG-T
    stops at it or, with NaN and Inf, stops later."""
    number = word.replace(" ", "").split(",")[0]
    if len(word) <= 30:
        if kind == "I":
            if not number:
                return 0
            if _I30_WORD.fullmatch(number):
                return int(number)
        elif number in ("+", "-"):
            return 0.0  # USG-T reads a sign alone as +0 ("--1" as -0)
        else:
            m = _F30_WORD.fullmatch(number)
            if m is not None:
                sign = m["es1"] or m["es2"] or ""
                exponent = int(sign + m["ex"]) if m["ex"] else 0
                mantissa = f"{m['ip'] or '0'}.{m['fp'] or '0'}"
                return float(f"{m['sign']}{mantissa}e{exponent}")
    if not quoted:
        try:
            return float(word)
        except ValueError:
            pass
    return None


def _coords_and_name(rest):
    """Up to six coordinates (X1 to Z2, 0 when missing) and the well name
    from the rest of a node record. Its words are separated as URWORD
    separates them (blank, comma, tab); a word written as a number
    (_COORD_WORD) is a coordinate, and the name is the text from the first
    other word to the end of the line, blanks at the ends removed."""
    coords = []
    for m in re.finditer(r"[^ ,\t]+", rest):
        if len(coords) == 6 or not _COORD_WORD.fullmatch(m.group()):
            return coords + [0.0] * (6 - len(coords)), rest[m.start() :].strip()
        coords.append(float(m.group().replace("D", "E").replace("d", "e")))
    return coords + [0.0] * (6 - len(coords)), ""


class _LineBack:
    """A file object that gives back one line already read, then reads on
    from the file: no tell or seek is needed."""

    def __init__(self, f_obj, line):
        self._f_obj = f_obj
        self._line = line

    def readline(self, *args):
        if self._line is None:
            return self._f_obj.readline(*args)
        line, self._line = self._line, None
        return line

    def __getattr__(self, name):
        return getattr(self._f_obj, name)
