"""
Mfusgbct module.

Contains the MfUsgBct class. Note that the user can
access the MfUsgBct class as `flopy.mfusg.MfUsgBct`.
"""

import re
import warnings

import numpy as np

from ..pakbase import Package
from ..utils import Util2d
from ..utils.utils_def import (
    get_open_file_object,
    get_util2d_shape_for_layer,
    type_from_iterable,
)
from ._usgt_list import (
    fixed_int_text,
    fixed_int_value,
    fixed_real_text,
    fixed_real_value,
)
from .mfusg import MfUsg
from .mfusgcln import MfUsgCln
from .mfusgdis import _stofrac_word
from .mfusgdisu import _connection_array_size
from .mfusgdpf import MfUsgDpf

# item 1 option words (glo2btnu1.f lines 64-141)
_OPTION_WORDS = (
    "MULTIFILE",
    "TIMEWEIGHT",
    "CHAINDECAY",
    "SPATIALREACT",
    "SOLUBILITY",
    "VARIABLE_SOLUBILITY",
    "ONLY_SATADSORB",
    "A-W_ADSORB",
    "WRITE_GWMASS",
    "REACTION1",
)


class MfUsgBct(Package):
    """Block Centered Transport (BCT) Package Class for MODFLOW-USG Transport.

    Parameters
    ----------
    model : model object
        The model object (of type :class:`flopy.modflow.Modflow`) to which
        this package will be added.
    itrnsp : int (0,1,2,3,4,5,-1), (default is 1)
        transport simulation flag
    ipakcb : int (0,1,-1), (default is 0)
        a flag and a unit number >0 .
    mcomp : int (default is 1)
        number of mobile component species simulated
    icbndflg : int (default is 1)
        a flag that determines if active domain for transport the same as  for flow
    itvd : int (default is 3)
        0  : upstream weighted scheme is used for simulating the advective term
        >0 : number of TVD correction iterations used for simulating the advective term
    iadsorb : int (default is 0)
        adsorption flag (0: no adsorption, 1: linear isotherm, 2: Freundlich isotherm,
        3: Langmuir isotherm)
    ict : int (default is 0)
        transport solution scheme (0:water phase concentration, 1:total concentration)
        USG-T 2.8.1 and 2.7.0 stop while reading BCT with ICT = 1 (glo2btnu1.f
        lines 279-283); with values other than 0 and 1 they run their unfinished
        total concentration branches, which ignore porosity, adsorption and decay
        (glo2btnu1.f lines 3666-3669 and 3893-3896; gwt2dptu1.f lines 1409-1412),
        also without DPT. write_file raises NotImplementedError for 1 and ValueError
        for any value other than 0 and 1; construction and load accept them, so
        a loaded file can be corrected (ict set to 0) before it is written.
    cinact : float (default is -1.0)
        concentration value that will be output at inactive nodes
    ciclose : float (default is 1e-6)
        concentration tolerance for convergence of the matrix solver
    idisp : int (default is 1)
        flag of dispersion (0: no dispersion, 1: isotropic, 2: anisotropic)
    ixdisp : int (default is 0)
        flag of cross-dispersion (0: no cross-dispersion, 1: cross-dispersion)
    diffnc : float (default is 0.57024)
        molecular diffusion coefficient
    izod : int (default is 0)
        flag of zero-order decay (0: no zero-order decay, 1: in water
        2: on soil, 3: on water and soil,  4: on air-water interface)
    ifod : int (default is 0)
        flag of first-order decay (0: no first-order decay, 1: in water
        2: on soil, 3: on water and soil,  4: on air-water interface)
    ifmbc : int (default is 0)
        flag of flux mass balance errors (0: not considered, 1: computed and reported)
    iheat : int (default is 0)
        flag of energy balance equation (0: not considered, 1: computed)
    imcomp : int (default is 0)
        number of immobile component species simulated. With imcomp > 0 the
        per-species arrays hold one entry per mobile species and per immobile
        component; see Notes.
    idispcln : int (default is 0)
        index connection between GWF and CLN cells (0: finite difference approximation
        1: Thiem solution, 2: Thiem solution with local borehole thermal resistance)
    nseqitr : int (default is 0)
        an index or count for performing sequential iterations (0/1: no iterations
        >1: number of iterations of the transport and reaction modules)
    icbund : int or array of ints (nlay, nrow, ncol)
        is the cell-by-cell flag for the transport simulation
    prsity : float or array of floats (nlay, nrow, ncol), default is 0.15
        is the porosity of the porous medium
    bulkd : float or array of floats (nlay, nrow, ncol), default is 157.0
        is the bulk density of the porous medium
    anglex : float or array of floats (njag, or njags if idsymrd = 1 in DISU)
        is the angle (in radians) between the horizontal x-axis and the outward
        normal to the face between a node and its connecting nodes. The angle
        varies between zero and 6.283185 (two pi being 360 degrees).
    dl : float or array of floats (nlay, nrow, ncol), default is 1.0
        longitudinal dispersivity
    dt : float or array of floats (nlay, nrow, ncol), default is 0.1
        transverse dispersivity
    dlx : float or array of floats (nlay-1, nrow, ncol), default is 1.0
        x-direction longitudinal dispersivity
    dly : float or array of floats (nlay, nrow, ncol), default is 1.0
        y-direction longitudinal dispersivity
    dlz : float or array of floats (nlay, nrow, ncol), default is 0.1
        z-direction longitudinal dispersivity
    dtxy : float or array of floats (nlay, nrow, ncol), default is 0.1
        xy-direction transverse dispersivity
    dtyz : float or array of floats (nlay, nrow, ncol), default is 0.1
        yz-direction transverse dispersivity
    dtxz : float or array of floats (nlay, nrow, ncol), default is 0.1
        xz-direction transverse dispersivity
    adsorb : float or array of floats (nlay, nrow, ncol), default is none
        adsorption coefficient of a contaminant species
    flich : float or array of floats (nlay, nrow, ncol), default is none
        Freundlich adsorption isotherm exponent
    zodrw : float or array of floats (nlay, nrow, ncol), default is none
        zero-order decay coefficient in water
    zodrs : float or array of floats (nlay, nrow, ncol),default is none
        zero-order decay coefficient on soil
    zodraw : float or array of floats (nlay, nrow, ncol), default is none
        zero-order decay coefficient on air-water interface
    fodrw : float or array of floats (nlay, nrow, ncol), default is none
        first-order decay coefficient in water
    fodrs : float or array of floats (nlay, nrow, ncol), default is none
        first-order decay coefficient on soil
    fodraw : float or array of floats (nlay, nrow, ncol), default is none
        first-order decay coefficient on air-water interface
    conc : float or array of floats (nlay, nrow, ncol), default is 0.0
        initial concentration of each contaminant species
    imconc : float or list of imcomp values, required when imcomp > 0
        initial concentration of each immobile component (keyword argument);
        a scalar is used for every immobile component.
        With BAS DPIN or DPIO, USG-T reads CONC and IMCONC in double
        precision (U2DREL8, or U1DREL8 on DISU grids) and they are stored
        as float64 (create the BAS package first): a scalar that is not
        exact in single precision is written as INTERNAL, CONSTANT and the
        multiplier being read as REAL; REAL*8 binary records are loaded
        and written back as text, and binary output raises
        NotImplementedError before the file is opened. Writing warns when
        the stored precision no longer follows DPIN/DPIO. HTCONDW, RHOW and
        HTCAPW (item 1c) are written with 3 digits when USG-T reads the
        same REAL value from them, otherwise with the shortest text that it
        does.
    extension : string
        mbegwunf  : flow imbalance information
        mbegwunt  : transport mass imbalance information
        mbeclnunf : flow imbalance information for CLN domain
        mbeclnunt : transport mass imbalance information for the CLN domain
        (default is ['bct','mbegwunf','mbegwunt','mbeclnunf','mbeclnunt']).
    unitnumber : int
        File unit number and the output files.
        (default is [59, 0, 0, 0, 0, 0, 0] ).
    filenames : str or list of str
        Filenames to use for the package and the output files.
    add_package : bool, default is True
        Flag to add the initialised package object to the parent model object.

    Methods
    -------

    See Also
    --------

    Notes
    -----
    When the package is added to the model, it sets the model counts
    ``mcomp``, ``iheat`` and ``imcomp`` (and the derived ``mcompt`` and
    ``ntcomp``); with ``add_package=False`` the model counts are not changed.
    Removing the package from the model does not reset the model counts.

    The counts cannot be changed after construction: ``write_file`` raises
    ValueError, before the file is opened or anything is written, if
    ``mcomp``, ``iheat`` or ``imcomp`` of the package differ from the values
    its arrays were built with (for example ``iheat`` changed from 0 to 1 or
    from 1 to 0), or if the package and the model counts differ. Build or
    load a new BCT package instead. Array values (for example ``conc``) can
    still be changed.

    Immobile components (imcomp > 0):

    - USG-T 2.8.1 reads the per-species data (CHAINDECAY, ADSORB, FLICH and
      the decay arrays) also for each immobile component, in the species
      loop DO ICOMP=1,NTCOMP (glo2btnu1.f lines 1146 and 1732): the mobile
      species, the temperature (iheat=1, only HEAT), then the immobile
      components, each with its data before its IMCONC. The per-species
      lists (``adsorb``, ``flich``, ``zodrw`` ... ``fodraw``, ``nparent``,
      ``jparent``, ``stotio``, ``sptlrct``) have mcomp + imcomp entries:
      the mobile species first, then the immobile components. ``conc``
      (mcomp entries) and ``imconc`` (imcomp entries) are unchanged.
    - These per-species data of immobile components are USG-T 2.8.1 input:
      USG-T 2.7.0 reads only the concentration of an immobile component, so
      it reads such a file without an error but takes the first
      per-species array of each immobile component as its concentration.
      ``write_file`` warns (UserWarning) when it writes these data.
    - A-W_ADSORB with imcomp > 0 raises NotImplementedError (on
      construction, load and write): USG-T 2.8.1 reads the A-W data of
      immobile components into arrays sized for the mobile species
      (gwt2aw_adsorb.f lines 19, 58 and 70), and the results of the mobile
      species change.
    - CHAINDECAY and SPATIALREACT with a component with nparent > mcomp
      (only possible with immobile parents) and a CLN package raise
      NotImplementedError when the file is written (the CLN package is
      added after the BCT package): USG-T 2.8.1 reads SPTLRCT of the CLN
      nodes only for the first MCOMP parents (glo2btnu1.f lines 2107-2118)
      but uses it for every parent (lines 3932-3939) and does not
      initialize it (lines 418-422), so the CLN results depend on the order
      of the parents.
    - In fixed format (no FREE in BAS6) USG-T only adds IMCOMP to the
      number of components in the free-format branch, so the immobile
      arrays would not be read: imcomp > 0 with fixed format raises
      NotImplementedError. On load with ``ext_unit_dict`` the format is
      the one of the BAS6 file of the name file (MfUsg.load reads BCT
      before BAS6), else the model's ``free_format_input``.
    - In fixed format item 1a takes columns 1-190 (glo2btnu1.f line 174)
      and USG-T reads only the first option word after them (lines
      64-141): writing two or more option words raises ValueError, and on
      load an option word after the first one is not loaded (UserWarning).

    The zero-order and first-order decay arrays follow the USG-T 2.8.1
    readers: ``izod=1`` zodrw; ``izod=2`` zodrs and ``izod=3`` zodrw and
    zodrs, both only with ``iadsorb > 0``; ``izod=4`` zodrw, zodrs and zodraw
    only with ``aw_adsorb``; ``ifod`` likewise. An array that USG-T does not
    read is not required and, if passed, is neither kept as an attribute nor
    written.

    ``solubility=True`` (keyword argument) writes the SOLUBILITY option and
    the keyword arguments ``sollim`` and ``solslope`` (one value per mobile
    component) once, before the per-species arrays.

    ``variable_solubility=True`` or ``solubility=2`` (keyword arguments)
    writes the VARIABLE_SOLUBILITY option (ISOLUBILITY=2) and, for each
    mobile species after ADSORB and FLICH and before the decay arrays,
    ``sollimvar`` and then ``solslopevar`` (one entry per mobile species,
    each a per-layer value as for ``prsity``): all layers of the limit, then
    all layers of the slope (glo2btnu1.f, SGWT2BCT1S lines 1236-1258,
    SGWT2BCT1G lines 1816-1837). The attribute ``solubility`` is
    ISOLUBILITY (None, 1 or 2). ``solubility=True`` together with
    ``variable_solubility=True`` raises ValueError. USG-T 2.7.0 reads
    VARIABLE_SOLUBILITY as USG-T 2.8.1 does. On load the last of the words
    SOLUBILITY and VARIABLE_SOLUBILITY in item 1 wins, as in USG-T (lines
    90-98).

    VARIABLE_SOLUBILITY raises NotImplementedError (guards, not support)
    with:

    - ``imcomp > 0`` (construction, load and write): USG-T 2.8.1 reads the
      two arrays also for each immobile component into SOLLIMVAR and
      SOLSLOPEVAR, sized for the mobile species (lines 405-409), and the
      results of the mobile species change;
    - ``iheat=1`` (construction, load and write): the mass budget also
      reads SOLLIMVAR for the temperature (line 2649), outside the array
      (probe vs19);
    - a CLN package (on write): USG-T 2.8.1 fills the arrays only for the
      groundwater nodes (lines 1825 and 1835) but applies the solubility
      limit to the CLN nodes too (lines 2446-2453);
    - a DPT package (on write): the immobile domain uses SOLLIM
      (gwt2dptu1.f lines 2711-2712), which is not allocated with
      VARIABLE_SOLUBILITY; USG-T 2.8.1 and 2.7.0 stop with a segmentation
      fault.

    ``reaction1=True`` (keyword argument) writes the REACTION1 option and
    the reaction block USG-T 2.8.1 reads (GWT2RXN1AR, glo2btnu1.f line 431;
    gwt2rxnu1.f lines 42-168) after the item 1 records and the A-W zone
    data and before ICBUND: IRXNCB NRXN, then for each reaction AKRXN,
    NPARTL, IPARTL, ASTOL, NPARTR, IPARTR and ASTOR, then AMWCOMP. Keyword
    arguments:

    - ``reactions``: a list of one or more reactions (with two or more
      reactions, one participant per side: see below), each a dict with
      ``k`` (AKRXN > 0), ``reactants`` and ``products``, lists of
      ``(component, coefficient)`` with 1 to NTCOMP entries, USG-T component
      numbers from 1 to NTCOMP (the mobile species, the temperature with
      iheat=1, then the immobile components, as for ``jparent``) and
      coefficients > 0;
    - ``amwcomp``: NTCOMP molecular weights, > 0 for every component of a
      reaction;
    - ``irxncb`` (default 0): with IRXNCB > 0 USG-T writes the reaction
      fluxes to this unit, added to the name file as DATA(BINARY).

    USG-T 2.8.1 integrates each reaction with the rate ``k`` divided by
    FVOL (gwt2rxnu1.f lines 223-235): for a mobile species in a groundwater
    node FVOL is the porosity times the saturation (PRSITY * Sn), so the
    effective first-order rate is k / (PRSITY * Sn); in CLN nodes and in the
    immobile domain FVOL is 1. Data USG-T 2.8.1 stops on (NRXN < 1, AKRXN <= 0, a
    number of participants or a component outside 1 to NTCOMP, a
    coefficient <= 0, AMWCOMP <= 0 of a participant) raise ValueError, on
    construction, load and write (before the file is opened). On load,
    AKRXN, NPARTL and NPARTR are list-directed reads of one value: blank
    lines are skipped, the rest of the line is ignored and a D exponent is
    read. USG-T 2.7.0 does not read REACTION1 and stops while reading the
    block: ``write_file`` warns (UserWarning).

    With two or more reactions each side has one participant: USG-T 2.8.1
    reads a side with U1DINT(IPARTL(IR,1), ...) into IPARTL(NRXN, NRXPART),
    which is stored by columns, so with NRXN >= 2 a second participant goes
    to another reaction and the engine stops (gwt2rxnu1.f lines 90-140);
    NotImplementedError on construction, load and write. One reaction may
    have several participants on each side.

    Item 1 is read word by word while the word before ends before column
    198 (glo2btnu1.f lines 64-141 and URWORD). ``write_file`` writes
    VARIABLE_SOLUBILITY and REACTION1 before the other option words and,
    when one of them is in item 1, raises ValueError before the file is
    opened if a word of item 1 would not be read. In fixed format the 19
    fields take columns 1 to 190, so one of the two words is then the only
    option word that fits. Item 1 without these two words is not checked (a
    FloPy limit). On load, the words of item 1 and of IRXNCB NRXN (free
    format) end at a blank, a comma or a tab, as URWORD reads them (FloPy
    does not read quoted words), and a blank line where the reaction block
    has an array control record raises ValueError (USG-T 2.8.1 stops there).
    VARIABLE_SOLUBILITY and REACTION1 are loaded only where USG-T reads them,
    in free and fixed format; after the limit they are left out with a
    UserWarning, and so is a SOLUBILITY after the limit that would override
    a VARIABLE_SOLUBILITY read before it. The other option words, SOLUBILITY
    otherwise included, are taken from the whole line (a FloPy limit).

    The REACTION1 and VARIABLE_SOLUBILITY words are set when the package is
    built: ``reaction1`` turned on or off afterwards, or ``solubility``
    changed to or from 2, raises ValueError on write, before the file is
    opened. Other attributes changed after the build are not rechecked
    against the option words (a FloPy limit); for example an ``irxncb``
    changed afterwards is written to the BCT file but the name file keeps
    the unit given when the package was built.

    ``chaindecay=True`` (keyword argument) writes the CHAINDECAY option and,
    first for each mobile component, NPARENT and, with NPARENT > 0, NPARENT
    values of JPARENT and of STOTIO (USG-T 2.8.1 glo2btnu1.f, SGWT2BCT1S and
    SGWT2BCT1G). ``nparent`` (one integer per mobile component, 0 to
    ``mcomp``) is required; ``jparent[i]`` (parent component numbers, 1 to
    ``mcomp``) and ``stotio[i]`` hold ``nparent[i]`` values, a scalar counting
    as one value. With ``spatialreact=True`` STOTIO is not read: for each
    parent, ``sptlrct[i]`` holds one per-layer value (as for ``prsity``)
    instead. Without immobile components, parents outside 1 to ``mcomp``
    are rejected although the engine dimensions JPARENT with all components
    (a FloPy limit). With imcomp > 0 these data are also given for each
    immobile component (mcomp + imcomp entries), ``nparent`` is 0 to NTCOMP
    and ``jparent`` holds USG-T component numbers from 1 to NTCOMP: the
    mobile species 1 to mcomp, the temperature mcomp + 1 (iheat=1), then the
    immobile components.

    On a structured grid, writing CHAINDECAY with a component with
    NPARENT > 0 warns: SGWT2BCT1S reads JPARENT into ITEMP (line 1165), which
    is only allocated while ICBUND is read (lines 912-923) and is not
    allocated at that point; compiled with gfortran, USG-T 2.8.1 and 2.7.0
    stop with a segmentation fault while reading the file. The unstructured
    reader is not affected. In the structured reader every STOTIO
    coefficient of a component also takes the last value read (line 1176);
    this is read in the source and not observed,
    as the reader stops before.

    ``aw_adsorb=True`` (keyword argument) writes the A-W_ADSORB option with
    ``iarea_fn`` (1, 2, 4 or 5) and ``ikawi_fn`` (1 to 4) and the data USG-T
    2.8.1 reads for them (gwt2aw_adsorb.f), as keyword arguments:

    - ``iarea_fn=5`` or ``ikawi_fn=4``: ``nazones`` and ``natabrows``
      (integers >= 1) and ``iawizonmap`` (zone numbers 1 to ``nazones``,
      one value or one per node), after the IHEAT record;
    - ``ikawi_fn=3``: ``sigma_rt``, after them;
    - ``iarea_fn=5``: ``awi_area_tab``, an array (nazones, natabrows, 2) of
      saturation and area rows, after them;
    - ``iarea_fn=1``: ``awamax``; ``iarea_fn=2``: ``grain_dia``;
      ``iarea_fn=4``: ``awarea_x2``, ``awarea_x1`` and ``awarea_x0``
      (per-layer values, as for ``prsity``), after the heat arrays;
    - per species: ``alangaw`` and ``blangaw`` with ``ikawi_fn`` 1 to 3, or,
      with ``ikawi_fn=4``, ``awi_kawi_tab``: one array (nazones, natabrows, 2)
      of concentration and K_AW rows for every species, or a list with one
      per species.

    ``iarea_fn=3`` raises ValueError: USG-T 2.8.1 and 2.7.0 stop after
    reading it (glo2btnu1.f lines 119-122). Other values out of range,
    missing data and tables of another shape raise ValueError, on
    construction, load and write (before the file is opened). On load, the
    tables and NAZONES NATABROWS are list-directed reads (a record may span
    lines); the first column of a table is not checked to increase.

    ``crootname`` (keyword argument) writes the MULTIFILE option with this
    root name; USG-T reads the root name in upper case, and so does ``load``.

    Rejected with NotImplementedError (guard, not support): ``iheat=1`` with
    ``iadsorb=0`` on a structured grid, on load and on write: the structured
    reader of USG-T 2.8.1 reads BULKD only with IADSORB but uses it for the
    heat capacity term.

    Examples
    --------

    >>> import flopy
    >>> ml = flopy.mfusg.MfUsg(exe_name='USGs_1.exe')
    >>> disu = flopy.mfusg.MfUsgDisU(model=ml, nlay=1, nodes=1,
                 iac=[1], njag=1,ja=np.array([0]), fahl=[1.0], cl12=[1.0])
    >>> bct = flopy.mfusg.MfUsgBct(ml)"""

    def __init__(
        self,
        model,
        itrnsp=1,
        ipakcb=0,
        mcomp=1,
        icbndflg=1,
        itvd=1,
        iadsorb=0,
        ict=0,
        cinact=-999.0,
        ciclose=1.0e-6,
        idisp=1,
        ixdisp=0,
        diffnc=0.0,
        izod=0,
        ifod=0,
        ifmbc=0,
        iheat=0,
        imcomp=0,
        idispcln=0,
        nseqitr=0,
        icbund=1,
        prsity=0.15,
        bulkd=1.0,
        anglex=0.0,
        dl=1.0,
        dt=0.1,
        dlx=1.0,
        dly=1.0,
        dlz=0.1,
        dtxy=0.1,
        dtyz=0.1,
        dtxz=0.1,
        conc=0.0,
        extension=["bct", "cbt", "mbegwf", "mbegwt", "mbeclnf", "mbeclnt"],
        unitnumber=None,
        filenames=None,
        add_package=True,
        **kwargs,
    ):
        """Constructs the MfUsgBct object."""
        msg = (
            "Model object must be of type flopy.mfusg.MfUsg\n"
            f"but received type: {type(model)}."
        )
        assert isinstance(model, MfUsg), msg

        # checked before the model or any array is changed
        MfUsgBct._check_counts(
            mcomp, imcomp, model.free_format_input, kwargs.get("aw_adsorb")
        )
        nspec = mcomp + imcomp  # components with per-species data
        if kwargs.get("aw_adsorb"):
            iarea_fn, ikawi_fn = kwargs.get("iarea_fn"), kwargs.get("ikawi_fn")
            MfUsgBct._check_aw_flags(iarea_fn, ikawi_fn)
            MfUsgBct._check_aw_data(
                iarea_fn, ikawi_fn, kwargs.get, MfUsgBct._nodes(model), nspec
            )
        isol = MfUsgBct._isolubility(
            kwargs.get("solubility"), kwargs.get("variable_solubility")
        )
        if isol == 2:
            MfUsgBct._check_variable_solubility(iheat, imcomp)
            missing = [n for n in ("sollimvar", "solslopevar") if kwargs.get(n) is None]
            if missing:
                raise ValueError(
                    f"BCT VARIABLE_SOLUBILITY requires {', '.join(missing)}"
                )
        reactions = None
        if kwargs.get("reaction1"):
            reactions = MfUsgBct._check_reactions(
                kwargs.get("reactions"),
                kwargs.get("amwcomp"),
                mcomp + iheat + imcomp,
            )
        sptlrct_arrays = None
        if kwargs.get("chaindecay"):
            MfUsgBct._check_chaindecay(
                mcomp,
                kwargs.get("nparent"),
                kwargs.get("jparent"),
                kwargs.get("stotio"),
                kwargs.get("sptlrct"),
                kwargs.get("spatialreact"),
                imcomp=imcomp,
                iheat=iheat,
            )
            if kwargs.get("spatialreact"):
                # built before the model is changed: a per-layer value that
                # _build_prop_arrays rejects leaves the model as it was
                sptlrct_arrays = MfUsgBct._sptlrct_arrays(
                    model, kwargs["nparent"], kwargs.get("sptlrct")
                )
        if imcomp > 0:
            if "imconc" not in kwargs:
                raise ValueError(f"BCT imcomp={imcomp} requires imconc")
            imconc = kwargs["imconc"]
            if isinstance(imconc, (list, tuple)) and len(imconc) != imcomp:
                raise ValueError(
                    f"BCT imconc has {len(imconc)} values for imcomp={imcomp}"
                )

        if unitnumber is None:
            unitnumber = MfUsgBct._defaultunit()
        elif isinstance(unitnumber, list):
            if len(unitnumber) < 6:
                for idx in range(len(unitnumber), 6):
                    unitnumber.append(0)

        # set filenames
        filenames = self._prepare_filenames(filenames, 6)

        # cbc output file
        self.set_cbc_output_file(ipakcb, model, filenames[1])

        super().__init__(
            model,
            extension,
            self._ftype(),
            unitnumber,
            filenames,
        )

        self._generate_heading()
        self.itrnsp = itrnsp
        self.ipakcb = ipakcb
        self.mcomp = mcomp
        self.icbndflg = icbndflg
        self.itvd = itvd
        self.iadsorb = iadsorb
        self.ict = ict
        self.cinact = cinact
        self.ciclose = ciclose
        self.idisp = idisp
        self.ixdisp = ixdisp
        self.diffnc = diffnc
        self.izod = izod
        self.ifod = ifod
        self.ifmbc = ifmbc
        self.iheat = iheat
        self.imcomp = imcomp
        self.idispcln = idispcln
        self.nseqitr = nseqitr

        structured = self.parent.structured
        nrow, ncol, nlay, nper = self.parent.nrow_ncol_nlay_nper

        # Options; VARIABLE_SOLUBILITY and REACTION1 are written first (item 1
        # is read only while the word before ends before column 198)
        opts, lead = [], []
        self.timeweight = None
        if "timeweight" in kwargs:
            self.timeweight = float(kwargs.pop("timeweight"))
            opts.append(f" TIMEWEIGHT {self.timeweight} ")

        self.chaindecay = None
        if kwargs.get("chaindecay"):
            self.chaindecay = 1
            opts.append(" CHAINDECAY ")

        self.only_satadsorb = None
        if kwargs.get("only_satadsorb"):
            self.only_satadsorb = 1
            opts.append(" ONLY_SATADSORB ")

        self.spatialreact = None
        if kwargs.get("spatialreact"):
            self.spatialreact = 1
            opts.append(" SPATIALREACT ")

        if self.chaindecay:
            self.nparent = [int(n) for n in kwargs["nparent"]]
            jparent = kwargs.get("jparent")
            stotio = kwargs.get("stotio")
            self.jparent = [0] * nspec
            self.stotio = [0] * nspec
            self.sptlrct = sptlrct_arrays or [0] * nspec
            for icomp in range(nspec):
                npar = self.nparent[icomp]
                if npar > 0:
                    self.jparent[icomp] = self._chain_array(
                        model, npar, np.int32, jparent[icomp], "jparent"
                    )
                    if not self.spatialreact:
                        self.stotio[icomp] = self._chain_array(
                            model, npar, np.float32, stotio[icomp], "stotio"
                        )

        self.solubility = None
        if isol == 2:
            self.solubility = 2
            lead.append(" VARIABLE_SOLUBILITY ")
        elif isol == 1:
            self.sollim = Util2d(
                model, (mcomp,), np.float32, kwargs["sollim"], name="sollim"
            )
            self.solslope = Util2d(
                model, (mcomp,), np.float32, kwargs["solslope"], name="solslope"
            )
            self.solubility = 1
            opts.append(" SOLUBILITY ")

        self.aw_adsorb = None
        if kwargs.get("aw_adsorb"):
            self.iarea_fn = kwargs["iarea_fn"]
            self.ikawi_fn = kwargs["ikawi_fn"]
            self.aw_adsorb = 1
            opts.append(f" A-W_ADSORB {self.iarea_fn} {self.ikawi_fn}")

        self.reaction1 = None
        if reactions is not None:
            self.reaction1 = 1
            self.irxncb = int(kwargs.get("irxncb", 0))
            self.reactions = reactions
            amwcomp = kwargs["amwcomp"]
            if not isinstance(amwcomp, Util2d):
                amwcomp = Util2d(
                    model, (len(amwcomp),), np.float32, amwcomp, name="amwcomp"
                )
            self.amwcomp = amwcomp
            if self.irxncb > 0:
                model.add_output_file(
                    self.irxncb, extension="rxn", package=self._ftype()
                )
            lead.append(" REACTION1 ")

        if kwargs.get("imasswr"):
            opts.append(f" WRITE_GWMASS {kwargs['imasswr']} ")

        if "crootname" in kwargs:
            opts.append(f" MULTIFILE {kwargs['crootname']} ")

        self.options = " ".join(lead + opts)

        # Assign input parameter array values
        if self.iheat:
            self.htcondw = kwargs["htcondw"]
            self.rhow = kwargs["rhow"]
            self.htcapw = kwargs["htcapw"]
            self.htcaps = self._build_prop_arrays(
                model, nlay, np.float32, kwargs["htcaps"], "htcaps"
            )
            self.htconds = self._build_prop_arrays(
                model, nlay, np.float32, kwargs["htconds"], "htconds"
            )
            self.heat = self._build_prop_arrays(
                model, nlay, np.float32, kwargs["heat"], "heat"
            )

        if self.icbndflg == 0:
            self.icbund = self._build_prop_arrays(
                model, nlay, np.int32, icbund, "icbund"
            )

        self.prsity = self._build_prop_arrays(model, nlay, np.float32, prsity, "prsity")

        if self.iadsorb or self.iheat:
            self.bulkd = self._build_prop_arrays(
                model, nlay, np.float32, bulkd, "bulkd"
            )

        if not structured and self.idisp:
            njag = _connection_array_size(self.parent.get_package("DISU"))
            self.anglex = Util2d(model, (njag,), np.float32, anglex, name="anglex")

        if self.idisp == 1:
            self.dl = self._build_prop_arrays(model, nlay, np.float32, dl, "dl")
            self.dt = self._build_prop_arrays(model, nlay, np.float32, dt, "dt")

        if self.idisp == 2:
            self.dlx = self._build_prop_arrays(model, nlay, np.float32, dlx, "dlx")
            self.dly = self._build_prop_arrays(model, nlay, np.float32, dly, "dly")
            self.dlz = self._build_prop_arrays(model, nlay, np.float32, dlz, "dlz")
            self.dtxy = self._build_prop_arrays(model, nlay, np.float32, dtxy, "dtxy")
            self.dtyz = self._build_prop_arrays(model, nlay, np.float32, dtyz, "dtyz")
            self.dtxz = self._build_prop_arrays(model, nlay, np.float32, dtxz, "dtxz")

        if self.iadsorb:
            adsorb = kwargs["adsorb"]
            self.adsorb = self.mcomp_arrays(
                model, nlay, np.float32, adsorb, "adsorb", nspec
            )

        if self.iadsorb == 2 or self.iadsorb == 3:
            flich = kwargs["flich"]
            self.flich = self.mcomp_arrays(
                model, nlay, np.float32, flich, "flich", nspec
            )

        if self.solubility == 2:  # imcomp is 0 (guard above)
            for name in ("sollimvar", "solslopevar"):
                arrays = self.mcomp_arrays(
                    model, nlay, np.float32, kwargs[name], name, mcomp
                )
                setattr(self, name, arrays)

        zod = self._decay_arrays(self.izod, self.iadsorb, self.aw_adsorb)
        fod = self._decay_arrays(self.ifod, self.iadsorb, self.aw_adsorb)

        if "rw" in zod:
            zodrw = kwargs["zodrw"]
            self.zodrw = self.mcomp_arrays(
                model, nlay, np.float32, zodrw, "zodrw", nspec
            )

        if "rs" in zod:
            zodrs = kwargs["zodrs"]
            self.zodrs = self.mcomp_arrays(
                model, nlay, np.float32, zodrs, "zodrs", nspec
            )

        if "raw" in zod:
            zodraw = kwargs["zodraw"]
            self.zodraw = self.mcomp_arrays(
                model, nlay, np.float32, zodraw, "zodraw", nspec
            )

        if "rw" in fod:
            fodrw = kwargs["fodrw"]
            self.fodrw = self.mcomp_arrays(
                model, nlay, np.float32, fodrw, "fodrw", nspec
            )

        if "rs" in fod:
            fodrs = kwargs["fodrs"]
            self.fodrs = self.mcomp_arrays(
                model, nlay, np.float32, fodrs, "fodrs", nspec
            )

        if "raw" in fod:
            fodraw = kwargs["fodraw"]
            self.fodraw = self.mcomp_arrays(
                model, nlay, np.float32, fodraw, "fodraw", nspec
            )

        if self.aw_adsorb and self.iarea_fn == 1:
            self.awamax = self._build_prop_arrays(
                model, nlay, np.float32, kwargs["awamax"], "awamax"
            )

        if self.aw_adsorb and self.iarea_fn == 2:
            self.grain_dia = self._build_prop_arrays(
                model, nlay, np.float32, kwargs["grain_dia"], "grain_dia"
            )

        if self.aw_adsorb and self.iarea_fn == 4:
            for name in ("awarea_x2", "awarea_x1", "awarea_x0"):
                arrays = self._build_prop_arrays(
                    model, nlay, np.float32, kwargs[name], name
                )
                setattr(self, name, arrays)

        if self.aw_adsorb and (self.iarea_fn == 5 or self.ikawi_fn == 4):
            self.nazones = int(kwargs["nazones"])
            self.natabrows = int(kwargs["natabrows"])
            zmap = kwargs["iawizonmap"]
            if not isinstance(zmap, Util2d):
                shape = (self._nodes(model),)
                zmap = Util2d(model, shape, np.int32, zmap, name="iawizonmap")
            self.iawizonmap = zmap

        if self.aw_adsorb and self.ikawi_fn == 3:
            self.sigma_rt = float(kwargs["sigma_rt"])

        if self.aw_adsorb and self.iarea_fn == 5:
            self.awi_area_tab = np.asarray(kwargs["awi_area_tab"], dtype=float)

        if self.aw_adsorb and self.ikawi_fn == 4:
            self.awi_kawi_tab = self._kawi_tables(kwargs["awi_kawi_tab"], nspec)

        if self.aw_adsorb and self.ikawi_fn != 4:
            alangaw = kwargs["alangaw"]
            self.alangaw = self.mcomp_arrays(
                model, nlay, np.float32, alangaw, "alangaw", nspec
            )
            blangaw = kwargs["blangaw"]
            self.blangaw = self.mcomp_arrays(
                model, nlay, np.float32, blangaw, "blangaw", nspec
            )

        # CONC and IMCONC are read with U1DREL8/U2DREL8 when BAS has DPIN or
        # DPIO (glo2btnu1.f :1450, :2015); checked again by write_file
        conc_dtype = MfUsgDpf._hnewim_dtype(model)
        self.conc = self.mcomp_arrays(model, nlay, conc_dtype, conc, "conc", mcomp)

        if self.imcomp > 0:
            imconc = kwargs["imconc"]
            self.imconc = self.mcomp_arrays(
                model, nlay, conc_dtype, imconc, "imconc", imcomp
            )

        # counts the arrays above were built for; checked again by write_file
        self._built_counts = (mcomp, self.iheat, imcomp)

        # the model counts describe the BCT package registered in the model
        if add_package:
            model.itrnsp = itrnsp
            model.mcomp = mcomp
            model.iheat = self.iheat
            model.imcomp = imcomp
            model._counts_owner = self
            self.parent.add_package(self)

    @staticmethod
    def _decay_arrays(iorder, iadsorb, aw_adsorb):
        """Decay arrays USG-T 2.8.1 reads per species for IZOD or IFOD equal to
        iorder (glo2btnu1.f, SGWT2BCT1S and SGWT2BCT1G): "rw" in water, "rs"
        on soil, "raw" on the air-water interface (zodrw, fodrs, ...)."""
        if iorder == 1:
            return ("rw",)
        if iorder == 2 and iadsorb > 0:
            return ("rs",)
        if iorder == 3 and iadsorb > 0:
            return ("rw", "rs")
        if iorder == 4 and aw_adsorb:
            return ("rw", "rs", "raw")
        return ()

    @staticmethod
    def _species_order(mcomp, iheat, imcomp):
        """Positions of the per-species lists in the order of the USG-T 2.8.1
        species loop DO ICOMP=1,NTCOMP (glo2btnu1.f lines 1146 and 1732):
        the mobile species, None for the temperature (IHEAT=1), then the
        immobile components (positions mcomp to mcomp + imcomp - 1)."""
        heat = [None] if iheat == 1 else []
        return [*range(mcomp), *heat, *range(mcomp, mcomp + imcomp)]

    @staticmethod
    def _chain_array(model, npar, dtype, value, name):
        """JPARENT or STOTIO of one component: npar values (Util2d kept as
        loaded)."""
        if isinstance(value, Util2d):
            return value
        return Util2d(model, (npar,), dtype, value, name=name)

    @staticmethod
    def _sptlrct_arrays(model, nparent, sptlrct):
        """SPTLRCT of each component: one list of per-layer Util2d per parent
        (0 without parents)."""
        nlay = model.get_nrow_ncol_nlay_nper()[2]
        return [
            [
                MfUsgBct._build_prop_arrays(
                    model,
                    nlay,
                    np.float32,
                    value,
                    f"sptlrct comp {icomp + 1} parent {ipar + 1}",
                )
                for ipar, value in enumerate(sptlrct[icomp])
            ]
            if int(npar) > 0
            else 0
            for icomp, npar in enumerate(nparent)
        ]

    @staticmethod
    def _check_chaindecay(
        mcomp, nparent, jparent, stotio, sptlrct, spatialreact, imcomp=0, iheat=0
    ):
        """Reject CHAINDECAY data that do not match what USG-T 2.8.1 reads for
        each component (glo2btnu1.f, SGWT2BCT1S 1157-1196, SGWT2BCT1G
        1743-1781): NPARENT, then NPARENT values of JPARENT and of STOTIO or,
        with SPATIALREACT, NPARENT per-layer values of SPTLRCT (ValueError).

        With immobile components there is one entry per mobile species and
        per immobile component, and JPARENT holds component numbers 1 to
        NTCOMP (JPARENT and NPARENT are sized NTCOMP, lines 412-414)."""
        if nparent is None:
            raise ValueError("BCT chaindecay requires nparent")
        nparent = list(nparent)
        nspec = mcomp + imcomp
        counts = f"mcomp={mcomp}" if imcomp == 0 else f"mcomp + imcomp={nspec}"
        top = mcomp if imcomp == 0 else nspec + (1 if iheat == 1 else 0)
        limit = f"mcomp={mcomp}" if imcomp == 0 else f"ntcomp={top}"
        if len(nparent) != nspec:
            raise ValueError(f"BCT nparent has {len(nparent)} values for {counts}")
        data = [("jparent", jparent)]
        data.append(("sptlrct", sptlrct) if spatialreact else ("stotio", stotio))
        for icomp, npar in enumerate(nparent, start=1):
            if (
                isinstance(npar, (bool, np.bool_))
                or not isinstance(npar, (int, np.integer))
                or not 0 <= npar <= top
            ):
                raise ValueError(
                    f"BCT nparent of component {icomp} must be an integer from 0 "
                    f"to {limit}, got {npar!r}"
                )
            if npar == 0:
                continue
            for name, values in data:
                if values is None or len(values) != nspec:
                    raise ValueError(
                        f"BCT chaindecay requires {name} with one entry per "
                        f"component ({counts})"
                    )
                entry = values[icomp - 1]
                if name == "sptlrct":
                    if not isinstance(entry, (list, tuple)) or len(entry) != npar:
                        raise ValueError(
                            f"BCT sptlrct of component {icomp} needs a list of "
                            f"nparent={npar} per-layer values"
                        )
                    continue
                if isinstance(entry, Util2d):
                    entry = entry.array
                vals = np.ravel(np.asarray(entry, dtype=float))
                if vals.size != npar:
                    raise ValueError(
                        f"BCT {name} of component {icomp} has {vals.size} values "
                        f"for nparent={npar}"
                    )
                if name == "jparent" and not np.all(
                    (vals == np.round(vals)) & (vals >= 1) & (vals <= top)
                ):
                    raise ValueError(
                        f"BCT jparent of component {icomp} must hold component "
                        f"numbers from 1 to {limit}, got {vals.tolist()}"
                    )

    @staticmethod
    def _check_structured_heat(structured, iheat, iadsorb):
        """Reject IHEAT=1 with IADSORB=0 on a structured grid: SGWT2BCT1S reads
        BULKD only with IADSORB /= 0 but uses it for the heat capacity term."""
        if structured and iheat == 1 and not iadsorb:
            raise NotImplementedError(
                "BCT iheat=1 with iadsorb=0 on a structured grid is not supported: "
                "USG-T 2.8.1 reads BULKD on structured grids only with IADSORB "
                "but uses it for the heat capacity term"
            )

    @staticmethod
    def _isolubility(solubility, variable_solubility):
        """ISOLUBILITY (0, 1 or 2) from the keyword arguments: solubility=2
        or variable_solubility=True is VARIABLE_SOLUBILITY (ValueError with
        solubility=True as well)."""
        if variable_solubility:
            if solubility and solubility != 2:
                raise ValueError(
                    "BCT solubility=True and variable_solubility=True: USG-T "
                    "reads only the last of SOLUBILITY and VARIABLE_SOLUBILITY; "
                    "give one of them"
                )
            return 2
        if solubility == 2:
            return 2
        return 1 if solubility else 0

    @staticmethod
    def _check_variable_solubility(iheat, imcomp, cln=False, dpt=False):
        """Reject VARIABLE_SOLUBILITY with the combinations USG-T 2.8.1 does not
        read or run correctly (NotImplementedError; probes vs19, vs21-vs23,
        vs27c-vs28c and vs31 with USG-T 2.8.1 and 2.7.0)."""
        if imcomp > 0:
            raise NotImplementedError(
                f"BCT VARIABLE_SOLUBILITY with IMCOMP={imcomp} is not supported: "
                "USG-T 2.8.1 also reads SOLLIMVAR and SOLSLOPEVAR of the immobile "
                "components into arrays sized for the mobile species "
                "(glo2btnu1.f lines 405-409) and the results of the mobile "
                "species change"
            )
        if iheat == 1:
            raise NotImplementedError(
                "BCT VARIABLE_SOLUBILITY with IHEAT=1 is not supported: the mass "
                "budget of USG-T 2.8.1 also reads SOLLIMVAR for the temperature "
                "(glo2btnu1.f line 2649), outside the array (probe vs19)"
            )
        if cln:
            raise NotImplementedError(
                "BCT VARIABLE_SOLUBILITY with a CLN package is not supported: "
                "USG-T 2.8.1 fills SOLLIMVAR and SOLSLOPEVAR only for the "
                "groundwater nodes (glo2btnu1.f lines 1825 and 1835) but applies "
                "the solubility limit to the CLN nodes too (lines 2446-2453)"
            )
        if dpt:
            raise NotImplementedError(
                "BCT VARIABLE_SOLUBILITY with a DPT package is not supported: the "
                "immobile domain uses SOLLIM (gwt2dptu1.f lines 2711-2712), which "
                "is not allocated with VARIABLE_SOLUBILITY; USG-T 2.8.1 and 2.7.0 "
                "stop with a segmentation fault"
            )

    @staticmethod
    def _check_reactions(reactions, amwcomp, ntcomp):
        """Reject REACTION1 data that USG-T 2.8.1 stops on (gwt2rxnu1.f lines
        51-54, 79-100, 107-140 and 153-168; ValueError) and return the
        reactions as dicts with k and lists of (component, coefficient)."""
        if not reactions:
            raise ValueError(
                "BCT reaction1 requires reactions: a list of one or more "
                "reactions (NRXN >= 1)"
            )
        if amwcomp is None:
            raise ValueError(f"BCT reaction1 requires amwcomp (ntcomp={ntcomp} values)")
        if isinstance(amwcomp, Util2d):
            amwcomp = amwcomp.array
        amw = np.ravel(np.asarray(amwcomp, dtype=float))
        if amw.size != ntcomp:
            raise ValueError(f"BCT amwcomp has {amw.size} values for ntcomp={ntcomp}")
        out = []
        for irxn, rxn in enumerate(reactions, start=1):
            if not isinstance(rxn, dict) or not {"k", "reactants", "products"} <= set(
                rxn
            ):
                raise ValueError(
                    f"BCT reaction {irxn} must be a dict with k, reactants and products"
                )
            k = float(rxn["k"])
            if not k > 0:
                raise ValueError(f"BCT reaction {irxn}: k (AKRXN) must be > 0, got {k}")
            sides = {}
            for side in ("reactants", "products"):
                parts = [tuple(p) for p in rxn[side]]
                if not 1 <= len(parts) <= ntcomp:
                    raise ValueError(
                        f"BCT reaction {irxn}: {side} must have 1 to "
                        f"ntcomp={ntcomp} entries, got {len(parts)}"
                    )
                for part in parts:
                    if len(part) != 2:
                        raise ValueError(
                            f"BCT reaction {irxn}: {side} entries are "
                            f"(component, coefficient), got {part!r}"
                        )
                    comp, coef = part
                    if not (comp == int(comp) and 1 <= comp <= ntcomp):
                        raise ValueError(
                            f"BCT reaction {irxn}: component {comp!r} of {side} "
                            f"must be a component number from 1 to ntcomp={ntcomp}"
                        )
                    if not coef > 0:
                        raise ValueError(
                            f"BCT reaction {irxn}: coefficient of component "
                            f"{int(comp)} in {side} must be > 0, got {coef}"
                        )
                    if not amw[int(comp) - 1] > 0:
                        raise ValueError(
                            f"BCT amwcomp of component {int(comp)} must be > 0: "
                            f"it takes part in reaction {irxn}"
                        )
                sides[side] = [(int(c), float(s)) for c, s in parts]
            out.append({"k": k, **sides})
        if len(out) > 1 and any(
            len(rxn[side]) > 1 for rxn in out for side in ("reactants", "products")
        ):
            raise NotImplementedError(
                "BCT REACTION1 with NRXN >= 2 and two or more participants on a "
                "side is not supported: USG-T 2.8.1 reads each side with "
                "U1DINT(IPARTL(IR,1), ...) into IPARTL(NRXN, NRXPART), which is "
                "stored by columns, so the participants go to other reactions and "
                "the engine stops (gwt2rxnu1.f lines 90-140)"
            )
        return out

    @classmethod
    def _check_counts(cls, mcomp, imcomp, free_format, aw_adsorb):
        """Reject invalid component counts (ValueError) and the immobile
        component combinations that are not supported (NotImplementedError)."""
        for name, value in (("mcomp", mcomp), ("imcomp", imcomp)):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < 0
            ):
                raise ValueError(f"BCT {name} must be an integer >= 0, got {value!r}")
        if imcomp == 0:
            return
        if not free_format:
            raise NotImplementedError(
                f"BCT imcomp={imcomp} with fixed format is not supported: USG-T "
                "adds IMCOMP to the number of components only for free-format "
                "input (FREE in BAS6)"
            )
        if aw_adsorb:
            raise NotImplementedError(
                f"BCT imcomp={imcomp} with A-W_ADSORB is not supported: USG-T "
                "2.8.1 reads the A-W data of immobile components into arrays "
                "sized for the mobile species (gwt2aw_adsorb.f lines 19, 58, 70) "
                "and the results of the mobile species change"
            )

    @staticmethod
    def _nodes(model):
        """Number of nodes of the model grid (DIS or DISU)."""
        disu = model.get_package("DISU")
        if disu is not None:
            return int(disu.nodes)
        nrow, ncol, nlay, _ = model.get_nrow_ncol_nlay_nper()
        return nrow * ncol * nlay

    @staticmethod
    def _kawi_tables(value, nspec):
        """IKAWI_FN=4 tables of each species: one (nazones, natabrows, 2) table
        is used for every species, a sequence gives one table per species."""
        if np.ndim(value) == 3:
            return [np.asarray(value, dtype=float) for _ in range(nspec)]
        return [np.asarray(tab, dtype=float) for tab in list(value)[:nspec]]

    @staticmethod
    def _aw_names(iarea_fn, ikawi_fn):
        """Data USG-T 2.8.1 reads for A-W_ADSORB (gwt2aw_adsorb.f): AW_ADSORB1AL
        (zones 23-30, SIGMA_RT 61-67, area tables 75-86), AW_ADSORB1RP1
        (AWAMAX, GRAIN_DIA, X2 X1 X0; 117-238) and AW_ADSORB1RP2 (ALANG_AW
        and BLANG_AW unless IKAWI_FN=4, 263-310; K_AW tables 335-346)."""
        names = {1: ["awamax"], 2: ["grain_dia"]}.get(iarea_fn, [])
        if iarea_fn == 4:
            names = ["awarea_x2", "awarea_x1", "awarea_x0"]
        if ikawi_fn != 4:
            names += ["alangaw", "blangaw"]
        if ikawi_fn == 3:
            names.append("sigma_rt")
        if iarea_fn == 5 or ikawi_fn == 4:
            names += ["nazones", "natabrows", "iawizonmap"]
        if iarea_fn == 5:
            names.append("awi_area_tab")
        if ikawi_fn == 4:
            names.append("awi_kawi_tab")
        return names

    @staticmethod
    def _check_aw_flags(iarea_fn, ikawi_fn):
        """Reject A-W_ADSORB IAREA_FN and IKAWI_FN values that USG-T 2.8.1 does
        not read (ValueError). IAREA_FN=3 stops USG-T 2.8.1 and 2.7.0
        (glo2btnu1.f lines 119-122)."""
        for name, value, valid in (
            ("iarea_fn", iarea_fn, (1, 2, 4, 5)),
            ("ikawi_fn", ikawi_fn, (1, 2, 3, 4)),
        ):
            is_int = isinstance(value, (int, np.integer)) and not isinstance(
                value, (bool, np.bool_)
            )
            if is_int and name == "iarea_fn" and value == 3:
                raise ValueError(
                    "BCT A-W_ADSORB iarea_fn=3 is not available: USG-T stops "
                    "after reading it (glo2btnu1.f lines 119-122)"
                )
            if not is_int or value not in valid:
                raise ValueError(
                    f"BCT A-W_ADSORB {name} must be one of {valid}, got {value!r}"
                )

    @classmethod
    def _check_aw_data(cls, iarea_fn, ikawi_fn, get, nodes, nspec):
        """Reject missing or malformed A-W_ADSORB data (ValueError); get(name)
        returns the value of a keyword argument or attribute, or None."""
        missing = [n for n in cls._aw_names(iarea_fn, ikawi_fn) if get(n) is None]
        if missing:
            raise ValueError(
                f"BCT A-W_ADSORB {iarea_fn} {ikawi_fn} requires {', '.join(missing)}"
            )
        if not (iarea_fn == 5 or ikawi_fn == 4):
            return
        nz, nr = get("nazones"), get("natabrows")
        for name, value in (("nazones", nz), ("natabrows", nr)):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or value < 1
            ):
                raise ValueError(f"BCT {name} must be an integer >= 1, got {value!r}")
        zmap = get("iawizonmap")
        if isinstance(zmap, Util2d):
            zmap = zmap.array
        zmap = np.ravel(np.asarray(zmap, dtype=float))
        if zmap.size not in (1, nodes) or not np.all(
            (zmap == np.round(zmap)) & (zmap >= 1) & (zmap <= nz)
        ):
            raise ValueError(
                f"BCT iawizonmap must hold one or {nodes} zone numbers from 1 to "
                f"nazones={nz}"
            )
        tables = []
        if iarea_fn == 5:
            tables.append(("awi_area_tab", get("awi_area_tab")))
        if ikawi_fn == 4:
            kawi = cls._kawi_tables(get("awi_kawi_tab"), nspec)
            if len(kawi) < nspec:
                raise ValueError(
                    f"BCT awi_kawi_tab has {len(kawi)} tables for {nspec} components"
                )
            tables += [
                (f"awi_kawi_tab of component {i + 1}", tab)
                for i, tab in enumerate(kawi[:nspec])
            ]
        for name, tab in tables:
            if np.shape(tab) != (nz, nr, 2):
                raise ValueError(
                    f"BCT {name} must have shape (nazones, natabrows, 2)="
                    f"{(nz, nr, 2)}, got {np.shape(tab)}"
                )

    @staticmethod
    def _record1_words(line):
        """Words of item 1 that USG-T reads: URWORD ends a word at a blank, a
        comma or a tab and leaves LLOC after its delimiter, and the option
        loop goes on while LLOC < 200 (glo2btnu1.f lines 64-141; LINE is
        CHARACTER*300 and URWORD blanks its last character)."""
        words = []
        for m in re.finditer(r"[^ ,\t]+", line.rstrip("\r\n")[:299]):
            words.append(m.group())
            if m.end() + 2 >= 200:
                break
        return words

    def _item1_text(self):
        """Item 1a line: ITRNSP IPAKCB MCOMP ICBNDFLG ITVD IADSORB ICT CINACT
        CICLOSE IDISP IXDISP DIFFNC IZOD IFOD IFMBC IHEAT IMCOMP IDISPCLN
        NSEQITR, then the option words."""
        if self.parent.free_format_input:
            text = (
                f" {self.itrnsp:3d} {self.ipakcb:3d} {self.mcomp:3d}"
                f" {self.icbndflg:3d} "
                f"{self.itvd:3d} {self.iadsorb:3d} {self.ict:3d} {self.cinact:14.6e} "
                f"{self.ciclose:14.6e} {self.idisp:3d} {self.ixdisp:3d}"
                f" {self.diffnc:14.6e} "
                f"{self.izod:3d} {self.ifod:3d} {self.ifmbc:3d} {self.iheat:3d} "
                f"{self.imcomp:3d} {self.idispcln:3d} {self.nseqitr:3d} "
            )
        else:  # FORMAT 2, 7I10,2F10.3,2I10,F10.3,7I10 (glo2btnu1.f line 174)
            ints = (self.itrnsp, self.ipakcb, self.mcomp, self.icbndflg)
            ints += (self.itvd, self.iadsorb, self.ict)
            text = "".join(fixed_int_text(v) for v in ints)
            text += fixed_real_text(self.cinact, "cinact")
            # CICLOSE is DOUBLE PRECISION (gmodules.f line 283)
            text += fixed_real_text(self.ciclose, "ciclose", double=True)
            text += fixed_int_text(self.idisp) + fixed_int_text(self.ixdisp)
            text += fixed_real_text(self.diffnc, "diffnc")
            ints = (self.izod, self.ifod, self.ifmbc, self.iheat, self.imcomp)
            ints += (self.idispcln, self.nseqitr)
            text += "".join(fixed_int_text(v) for v in ints) + " "
        return text + self.options + "\n"

    def _check_write(self):
        """Check counts and per-component arrays before the file is opened."""
        self._check_counts(
            self.mcomp, self.imcomp, self.parent.free_format_input, self.aw_adsorb
        )
        self._check_structured_heat(self.parent.structured, self.iheat, self.iadsorb)
        # before the arrays are checked: the guard names the reason
        if self.solubility == 2:
            self._check_variable_solubility(
                self.iheat,
                self.imcomp,
                cln=self.parent.get_package("CLN") is not None,
                dpt=self.parent.get_package("DPT") is not None,
            )
        # the option words are set when the package is built
        for word, on in (
            ("REACTION1", bool(self.reaction1)),
            ("VARIABLE_SOLUBILITY", self.solubility == 2),
        ):
            if (word in self.options.split()) != on:
                raise ValueError(
                    f"BCT {word}: the option word is set when the package is "
                    "built; build a new MfUsgBct to change reaction1 or solubility"
                )
        if not self.parent.free_format_input:
            for name in ("cinact", "ciclose", "diffnc"):
                if not np.isfinite(getattr(self, name)):
                    raise ValueError(
                        f"BCT {name}={getattr(self, name)}: FloPy does not write "
                        "a value that is not finite in a fixed-format field"
                    )
            words = [w for w in self.options.split() if w in _OPTION_WORDS]
            if len(words) > 1:
                raise ValueError(
                    "BCT item 1: in fixed format the 19 fields take columns 1 "
                    "to 190 and USG-T reads only the first option word after "
                    "them (the option loop of glo2btnu1.f lines 64-141 ends at "
                    f"column 200), so {' '.join(words[1:])} would not be read"
                )
        # in fixed format the rule above keeps item 1 to one option word
        if self.parent.free_format_input and (self.reaction1 or self.solubility == 2):
            line = self._item1_text()
            words, read = line.split(), self._record1_words(line)
            if len(read) < len(words):
                raise ValueError(
                    "BCT item 1: USG-T reads the option words only while the "
                    "word before ends before column 198 (glo2btnu1.f line 141), "
                    f"so {' '.join(words[len(read) :])} would not be read; in "
                    "fixed format the 19 fields take columns 1 to 190 and one "
                    "option word fits"
                )
        if self.reaction1:
            self._check_reactions(
                self.reactions,
                getattr(self, "amwcomp", None),
                self.mcomp + self.iheat + self.imcomp,
            )
        if self.chaindecay:
            self._check_chaindecay(
                self.mcomp,
                getattr(self, "nparent", None),
                getattr(self, "jparent", None),
                getattr(self, "stotio", None),
                getattr(self, "sptlrct", None),
                self.spatialreact,
                imcomp=self.imcomp,
                iheat=self.iheat,
            )
            # checked on write: the CLN package is added after the BCT package
            if (
                self.spatialreact
                and self.parent.get_package("CLN") is not None
                and any(int(n) > self.mcomp for n in self.nparent)
            ):
                raise NotImplementedError(
                    "BCT CHAINDECAY and SPATIALREACT with nparent > mcomp and a "
                    "CLN package are not supported: USG-T 2.8.1 reads SPTLRCT of "
                    "the CLN nodes only for the first MCOMP parents (glo2btnu1.f "
                    "lines 2107-2118) but uses it for every parent (lines "
                    "3932-3939) and does not initialize it (lines 418-422), so "
                    "the CLN results depend on the order of the parents"
                )
        zod = self._decay_arrays(self.izod, self.iadsorb, self.aw_adsorb)
        fod = self._decay_arrays(self.ifod, self.iadsorb, self.aw_adsorb)
        decay = ["zod" + k for k in zod] + ["fod" + k for k in fod]
        sorption = ["adsorb"] if self.iadsorb else []
        if self.iadsorb in (2, 3):
            sorption.append("flich")
        needed = list(decay)
        if self.solubility == 2:
            needed += ["sollimvar", "solslopevar"]
        elif self.solubility:
            needed += ["sollim", "solslope"]
        if self.iadsorb:  # a changed iheat is a changed count (below)
            needed.append("bulkd")
        needed += sorption
        if self.aw_adsorb:
            iarea_fn = getattr(self, "iarea_fn", None)
            ikawi_fn = getattr(self, "ikawi_fn", None)
            if iarea_fn is None or ikawi_fn is None:
                needed += ["iarea_fn", "ikawi_fn"]
            else:
                self._check_aw_flags(iarea_fn, ikawi_fn)
                needed += self._aw_names(iarea_fn, ikawi_fn)
        missing = [name for name in needed if not hasattr(self, name)]
        if missing:
            raise ValueError(
                f"BCT {', '.join(missing)} not built for the current izod, ifod, "
                "iadsorb, aw_adsorb or solubility; rebuild or reload the BCT "
                "package instead of changing them afterwards"
            )
        if len(self.conc) != self.mcomp:
            raise ValueError(
                f"BCT conc has {len(self.conc)} components for mcomp={self.mcomp}"
            )
        nim = len(getattr(self, "imconc", None) or [])
        if self.imcomp > 0 and nim != self.imcomp:
            raise ValueError(
                f"BCT imconc has {nim} components for imcomp={self.imcomp}"
            )
        nspec = self.mcomp + self.imcomp
        langmuir = ["alangaw", "blangaw"] if "alangaw" in needed else []
        for name in decay + sorption + langmuir:
            n = len(getattr(self, name))
            if n != nspec:
                raise ValueError(
                    f"BCT {name} has {n} components for mcomp + imcomp={nspec}"
                )
        if self.solubility == 2:
            for name in ("sollimvar", "solslopevar"):
                n = len(getattr(self, name))
                if n != self.mcomp:
                    raise ValueError(
                        f"BCT {name} has {n} components for mcomp={self.mcomp}"
                    )
        if self.aw_adsorb:
            self._check_aw_data(
                self.iarea_fn,
                self.ikawi_fn,
                lambda name: getattr(self, name, None),
                self._nodes(self.parent),
                nspec,
            )
        msg = self._counts_mismatch()
        if msg is not None:
            raise ValueError(
                f"{msg}; rebuild or reload the BCT package instead of "
                "changing the counts afterwards"
            )
        # CONC and IMCONC: precision against BAS DPIN/DPIO, and the records
        # Util2d refuses for double precision (binary, CONSTANT not REAL)
        dtype = np.dtype(MfUsgDpf._hnewim_dtype(self.parent))
        for name in ("conc", "imconc"):
            u2ds = [u2d for comp in getattr(self, name, None) or [] for u2d in comp]
            if any(np.dtype(u2d.dtype) != dtype for u2d in u2ds):
                active = dtype == np.float64
                warnings.warn(
                    f"BCT {name} is stored in "
                    f"{'single' if active else 'double'} precision but BAS "
                    f"DPIN/DPIO is {'' if active else 'not '}active (USG-T "
                    f"reads it in {'double' if active else 'single'} "
                    "precision): written as stored",
                    UserWarning,
                    stacklevel=3,
                )
            for u2d in u2ds:
                u2d.check_real_fields()

    def _counts_mismatch(self):
        """Describe a difference between the counts the arrays were built
        with, the package counts and the model counts, or return None."""
        pkg = (self.mcomp, self.iheat, self.imcomp)
        if pkg != self._built_counts:
            return (
                f"BCT counts (mcomp, iheat, imcomp)={pkg} differ from the counts "
                f"{self._built_counts} its arrays were built with"
            )
        mdl = (self.parent.mcomp, self.parent.iheat, self.parent.imcomp)
        if pkg != mdl:
            return (
                f"BCT counts (mcomp, iheat, imcomp)={pkg} differ from the model "
                f"counts {mdl}"
            )
        return None

    @staticmethod
    def _build_prop_arrays(model, nlay, dtype, value, name):
        """Return a list of Util2d (one per layer) for structured or DISU grids.

        As for Util3d, value may also be a list of nlay per-layer values
        (scalar, layer array or Util2d), a (nlay, nrow, ncol) array or, on
        DISU grids, a flat array of all nodes."""
        nr, nc, _, _ = model.get_nrow_ncol_nlay_nper()
        if isinstance(value, np.ndarray) and value.ndim == 3:
            value = list(value)
        elif (
            isinstance(value, np.ndarray)
            and value.ndim == 1
            and nr is None
            and nlay > 1
            and value.size == np.sum(nc)
        ):
            value = np.split(value, np.cumsum(nc)[:-1])
        if isinstance(value, list):
            if len(value) != nlay:
                raise ValueError(f"{name}: {len(value)} layer values for {nlay} layers")
            return [
                item
                if isinstance(item, Util2d)  # e.g. from _load_prop_arrays
                else Util2d(
                    model, get_util2d_shape_for_layer(model, layer=k), dtype, item, name
                )
                for k, item in enumerate(value)
            ]
        out = []
        for layer in range(nlay):
            shape = get_util2d_shape_for_layer(model, layer=layer)
            out.append(Util2d(model, shape, dtype, value, f"{name}"))
        return out

    @staticmethod
    def mcomp_arrays(model, nlay, dtype, value, name, mcomp):
        """Return list[mcomp] of list[nlay]-of-Util2d for per-component node arrays."""
        if isinstance(value, (int, float)):
            value = [value] * mcomp
        elif isinstance(value, (list, tuple)) and len(value) < mcomp:
            raise ValueError(
                f"BCT {name} has {len(value)} values for {mcomp} components"
            )
        result = [0] * mcomp
        for icomp in range(mcomp):
            result[icomp] = MfUsgBct._build_prop_arrays(
                model, nlay, dtype, value[icomp], f"{name} comp {icomp + 1}"
            )
        return result

    @staticmethod
    def _write_table(f_obj, table):
        """A-W table (nazones, natabrows, 2): one row of two values per record."""
        for zone in table:
            for x, y in zone:
                f_obj.write(f" {x:14.6e} {y:14.6e}\n")

    @staticmethod
    def _read_values(f_obj, n):
        """Next n values of a list-directed READ(IN,*): a new record, continued
        on the next lines if needed; values left on the last line are skipped."""
        values = []
        while len(values) < n:
            line = f_obj.readline()
            if not line:
                raise ValueError(f"BCT: end of file while reading {n} values")
            values += line.replace(",", " ").split()
        return values[:n]

    @classmethod
    def _load_table(cls, f_obj, nazones, natabrows):
        """A-W table: nazones x natabrows list-directed reads of two values."""
        rows = [
            [float(v) for v in cls._read_values(f_obj, 2)]
            for _ in range(nazones * natabrows)
        ]
        return np.array(rows).reshape(nazones, natabrows, 2)

    def _write_reactions(self, f_obj):
        """REACTION1 block (gwt2rxnu1.f lines 42-144): IRXNCB NRXN (2I10 in
        fixed format), then per reaction AKRXN, NPARTL, IPARTL, ASTOL, NPARTR,
        IPARTR, ASTOR, then AMWCOMP."""
        nrxn = len(self.reactions)
        if self.parent.free_format_input:
            f_obj.write(f" {self.irxncb} {nrxn}\n")
        else:
            f_obj.write(f"{self.irxncb:10d}{nrxn:10d}\n")
        for irxn, rxn in enumerate(self.reactions, start=1):
            f_obj.write(f" {float(rxn['k'])!r}\n")
            for side, label in (("reactants", "l"), ("products", "r")):
                parts = rxn[side]
                f_obj.write(f" {len(parts)}\n")
                for dtype, col, name in (
                    (np.int32, 0, f"ipart{label} rxn {irxn}"),
                    (np.float32, 1, f"asto{label} rxn {irxn}"),
                ):
                    values = [p[col] for p in parts]
                    arr = Util2d(self.parent, (len(parts),), dtype, values, name=name)
                    f_obj.write(arr.get_file_entry())
        f_obj.write(self.amwcomp.get_file_entry())

    @classmethod
    def _load_reactions(cls, f_obj, model, ntcomp, ext_unit_dict, free):
        """Read the REACTION1 block: (irxncb, reactions, amwcomp). AKRXN,
        NPARTL and NPARTR are list-directed reads of one value (gwt2rxnu1.f
        lines 79, 85 and 93); data USG-T 2.8.1 stops on raise ValueError."""
        line = f_obj.readline()
        if free:  # URWORD: blank, comma or tab ends a word
            t = [w for w in re.split(r"[ ,\t\r\n]+", line) if w]
            irxncb = int(t[0]) if t else 0
            nrxn = int(t[1]) if len(t) > 1 else 0
        else:
            irxncb = int(line[:10].strip() or 0)
            nrxn = int(line[10:20].strip() or 0)
        if nrxn < 1:
            raise ValueError(f"BCT REACTION1: NRXN must be at least 1, got {nrxn}")

        def number(v):  # Fortran list-directed: D exponent, float32 arrays
            return float(str(v).upper().replace("D", "E"))

        def control_record(name):  # U1DINT and U1DREL read it with '(A)'
            pos = f_obj.tell()
            if not f_obj.readline().strip():
                raise ValueError(
                    f"BCT REACTION1: blank line or end of file where the array "
                    f"control record of {name} is expected (USG-T 2.8.1 stops)"
                )
            f_obj.seek(pos)

        reactions = []
        for irxn in range(1, nrxn + 1):
            k = number(cls._read_values(f_obj, 1)[0])
            sides = {}
            for side, label in (("reactants", "l"), ("products", "r")):
                npart = int(cls._read_values(f_obj, 1)[0])
                if not 1 <= npart <= ntcomp:
                    raise ValueError(
                        f"BCT REACTION1 reaction {irxn}: {side} must have 1 to "
                        f"ntcomp={ntcomp} entries, got {npart}"
                    )
                control_record(f"ipart{label}")
                comps = Util2d.load(
                    f_obj, model, (npart,), np.int32, f"ipart{label}", ext_unit_dict
                )
                control_record(f"asto{label}")
                coefs = Util2d.load(
                    f_obj, model, (npart,), np.float32, f"asto{label}", ext_unit_dict
                )
                sides[side] = [
                    (int(c), number(s))
                    for c, s in zip(comps.array.ravel(), coefs.array.ravel())
                ]
            reactions.append({"k": k, **sides})
        control_record("amwcomp")
        amwcomp = Util2d.load(
            f_obj, model, (ntcomp,), np.float32, "amwcomp", ext_unit_dict
        )
        reactions = cls._check_reactions(reactions, amwcomp, ntcomp)
        return irxncb, reactions, amwcomp

    @staticmethod
    def _heat_word(value):
        """Item 1c value (REAL, read list-directed): 3 digits when USG-T reads
        the same REAL from them, otherwise the shortest text that it does."""
        text = f"{value:9.2e}"
        if np.float32(text) == np.float32(value):
            return text
        return f"{_stofrac_word(value):>9s}"

    @staticmethod
    def _write_array(f_obj, arr):
        """Write a list-of-Util2d (per layer) or a single Util3d/Util2d."""
        if isinstance(arr, list):
            for u2d in arr:
                f_obj.write(u2d.get_file_entry())
        else:
            f_obj.write(arr.get_file_entry())

    def write_file(self, f=None):
        """
        Write the BCT package file.

        Parameters
        ----------
        f : open file object.
            Default is None, which will result in MfUsg.fn_path being
            opened for writing.

        """
        # checked before the file is opened (opening truncates it)
        self._check_write()
        if self.ict == 1:
            raise NotImplementedError(
                "BCT ict=1 (total concentration): USG-T 2.8.1 and 2.7.0 stop while "
                "reading BCT with 'OPTION CURRENTLY NOT AVAILABLE' (glo2btnu1.f "
                "lines 279-283) and run no transport"
            )
        if self.ict != 0:
            raise ValueError(
                f"BCT ict={self.ict} must be 0 or 1: with another value USG-T runs "
                "its unfinished total concentration branches, which ignore porosity, "
                "adsorption and decay (glo2btnu1.f lines 3666-3669 and 3893-3896; "
                "gwt2dptu1.f lines 1409-1412)"
            )
        if self.parent.structured and self.chaindecay and any(self.nparent):
            warnings.warn(
                "BCT CHAINDECAY with NPARENT > 0 on a structured grid: USG-T 2.8.1 "
                "reads JPARENT into ITEMP (glo2btnu1.f line 1165), which is only "
                "allocated while ICBUND is read (lines 912-923) and is not allocated "
                "at that point; compiled with gfortran, USG-T 2.8.1 and "
                "2.7.0 stop with a segmentation fault while reading this file; "
                "unstructured (DISU) grids are not affected",
                UserWarning,
                stacklevel=2,
            )
        if self.imcomp > 0 and (
            self.chaindecay
            or self.iadsorb
            or self._decay_arrays(self.izod, self.iadsorb, self.aw_adsorb)
            or self._decay_arrays(self.ifod, self.iadsorb, self.aw_adsorb)
        ):
            warnings.warn(
                "BCT per-species data of immobile components (ADSORB, FLICH, "
                "decay arrays or CHAINDECAY) are USG-T 2.8.1 input: USG-T 2.7.0 "
                "reads only the concentration of an immobile component, so it "
                "reads this file out of order and without an error",
                UserWarning,
                stacklevel=2,
            )
        if self.reaction1:
            warnings.warn(
                "BCT REACTION1 is USG-T 2.8.1 input: USG-T 2.7.0 does not read "
                "the option and stops while reading the reaction block",
                UserWarning,
                stacklevel=2,
            )

        # Item 1a: ITRNSP IPAKCB MCOMP ICBNDFLG ITVD IADSORB ICT CINACT CICLOSE
        # IDISP IXDISP DIFFNC IZOD IFOD IFMBC IHEAT IMCOMP IDISPCLN NSEQITR IRCHCONC,
        # built before the file is opened (opening truncates it)
        item1 = self._item1_text()

        # Open file for writing
        close_on_exit = f is None
        f_obj = open(self.fn_path, "w") if f is None else f

        f_obj.write(f"{self.heading}\n")

        f_obj.write(item1)

        # Item 1b: mbegwunf mbegwunt mbeclnunf mbeclnunt (unit_number indices 2-5)
        if self.ifmbc:
            f_obj.write(
                f" {self.unit_number[2]:9d} {self.unit_number[3]:9d}"
                f" {self.unit_number[4]:9d} {self.unit_number[5]:9d}\n"
            )

        # Item 1c: IHEAT == 1
        if self.iheat == 1:
            f_obj.write(
                "".join(
                    f" {self._heat_word(v)}"
                    for v in (self.htcondw, self.rhow, self.htcapw)
                )
                + "\n"
            )

        # Items 1d - 1h: A-W_ADSORB zones and map (iarea_fn = 5 or ikawi_fn = 4),
        # SIGMA_RT (ikawi_fn = 3) and area tables (iarea_fn = 5); iarea_fn = 3
        # (ROG_SIGMA) is rejected
        if self.aw_adsorb and (self.iarea_fn == 5 or self.ikawi_fn == 4):
            f_obj.write(f" {self.nazones:9d} {self.natabrows:9d}\n")
            f_obj.write(self.iawizonmap.get_file_entry())
        if self.aw_adsorb and self.ikawi_fn == 3:
            f_obj.write(f" {self.sigma_rt:14.6e}\n")
        if self.aw_adsorb and self.iarea_fn == 5:
            self._write_table(f_obj, self.awi_area_tab)

        # REACTION1 block (GWT2RXN1AR, glo2btnu1.f line 431)
        if self.reaction1:
            self._write_reactions(f_obj)

        # Item 2: ICBUND
        if self.icbndflg == 0:
            self._write_array(f_obj, self.icbund)

        # Item 3: PRSITY
        self._write_array(f_obj, self.prsity)

        # Item 4: BULKD
        if self.iadsorb or self.iheat:
            self._write_array(f_obj, self.bulkd)

        # Item 5: ANGLEX
        structured = self.parent.structured
        if (not structured) and self.idisp:
            f_obj.write(self.anglex.get_file_entry())

        # Item 6 & 7: DL & DT
        if self.idisp == 1:
            self._write_array(f_obj, self.dl)
            self._write_array(f_obj, self.dt)

        # Item 8 - 13: DLX, DLY, DLZ, DTXY, DTYZ, DTXZ
        if self.idisp == 2:
            self._write_array(f_obj, self.dlx)
            self._write_array(f_obj, self.dly)
            self._write_array(f_obj, self.dlz)
            self._write_array(f_obj, self.dtxy)
            self._write_array(f_obj, self.dtyz)
            self._write_array(f_obj, self.dtxz)

        if self.iheat == 1:
            self._write_array(f_obj, self.htcaps)
            self._write_array(f_obj, self.htconds)

        if self.aw_adsorb and self.iarea_fn == 1:
            self._write_array(f_obj, self.awamax)
        if self.aw_adsorb and self.iarea_fn == 2:
            self._write_array(f_obj, self.grain_dia)
        if self.aw_adsorb and self.iarea_fn == 4:
            self._write_array(f_obj, self.awarea_x2)
            self._write_array(f_obj, self.awarea_x1)
            self._write_array(f_obj, self.awarea_x0)

        # Item S1 - S2: SOLLIM, SOLSLOPE (once, before the species loop)
        if self.solubility == 1:
            f_obj.write(self.sollim.get_file_entry())
            f_obj.write(self.solslope.get_file_entry())

        zod = self._decay_arrays(self.izod, self.iadsorb, self.aw_adsorb)
        fod = self._decay_arrays(self.ifod, self.iadsorb, self.aw_adsorb)
        for icomp in self._species_order(self.mcomp, self.iheat, self.imcomp):
            if icomp is None:  # temperature (IHEAT=1): HEAT only
                self._write_array(f_obj, self.heat)
                continue
            if self.chaindecay:
                f_obj.write(f"{self.nparent[icomp]:9d}\n")
                if self.nparent[icomp] > 0:
                    f_obj.write(self.jparent[icomp].get_file_entry())
                    if self.spatialreact:
                        for arr in self.sptlrct[icomp]:
                            self._write_array(f_obj, arr)
                    else:
                        f_obj.write(self.stotio[icomp].get_file_entry())

            # Item A6-A7: ALANGAW, BLANGAW (K_AW tables with ikawi_fn = 4)
            if self.aw_adsorb and self.ikawi_fn != 4:
                self._write_array(f_obj, self.alangaw[icomp])
                self._write_array(f_obj, self.blangaw[icomp])
            if self.aw_adsorb and self.ikawi_fn == 4:
                self._write_table(f_obj, self.awi_kawi_tab[icomp])

            # Item 14 - 19: ADSORB, FLICH, ZODRW, ZODRS, ZODRAW, FODRW, FODRS, FODRAW
            if self.iadsorb:
                self._write_array(f_obj, self.adsorb[icomp])
            if self.iadsorb == 2 or self.iadsorb == 3:
                self._write_array(f_obj, self.flich[icomp])
            # VARIABLE_SOLUBILITY: SOLLIMVAR, then SOLSLOPEVAR
            if self.solubility == 2:
                self._write_array(f_obj, self.sollimvar[icomp])
                self._write_array(f_obj, self.solslopevar[icomp])
            if "rw" in zod:
                self._write_array(f_obj, self.zodrw[icomp])
            if "rs" in zod:
                self._write_array(f_obj, self.zodrs[icomp])
            if "raw" in zod:
                self._write_array(f_obj, self.zodraw[icomp])
            if "rw" in fod:
                self._write_array(f_obj, self.fodrw[icomp])
            if "rs" in fod:
                self._write_array(f_obj, self.fodrs[icomp])
            if "raw" in fod:
                self._write_array(f_obj, self.fodraw[icomp])

            # Item 20: CONC (IMCONC for an immobile component)
            if icomp < self.mcomp:
                self._write_array(f_obj, self.conc[icomp])
            else:
                self._write_array(f_obj, self.imconc[icomp - self.mcomp])

        # close the file
        if close_on_exit:
            f_obj.close()

    # Not implemented yet
    def check(
        self,
        f=None,
        verbose=True,
        level=1,
        checktype=None,
    ):
        """
        Check package data for common errors.

        Parameters
        ----------
        f : str or file handle
            String defining file name or file handle for summary file
            of check method output. If a string is passed a file handle
            is created. If f is None, check method does not write
            results to a summary file. (default is None)
        verbose : bool
            Boolean flag used to determine if check method results are
            written to the screen
        level : int
            Check method analysis level. If level=0, summary checks are
            performed. If level=1, full checks are performed.

        Returns
        -------
        None

        Notes
        -----
        Unstructured models not checked for extreme recharge transmissivity
        ratios.

        Examples
        --------

        >>> import flopy
        >>> m = flopy.modflow.Modflow.load('model.nam')
        >>> m.rch.check()

        """
        chk = self._get_check(f, verbose, level, checktype)
        if self.parent.bas6 is not None:
            active = self.parent.bas6.ibound.array.sum(axis=0) != 0
        else:
            active = np.ones(self.rech.array[0][0].shape, dtype=bool)

        chk.summarize()
        return chk

    @classmethod
    def load(cls, f, model, ext_unit_dict=None, check=False):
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
        bct : MfUsgBct object

        Examples
        --------

        Examples
        --------
        >>> import flopy
        >>> ml = flopy.mfusg.MfUsg()
        >>> dis = flopy.modflow.ModflowDis.load('Test1.dis', ml)
        >>> bct = flopy.mfusg.MfUsgBct.load('Test1.BTN', ml)

        """
        msg = (
            "Model object must be of type flopy.mfusg.MfUsg\n"
            f"but received type: {type(model)}."
        )
        assert isinstance(model, MfUsg), msg

        # determine problem dimensions
        nlay = model.nlay
        dis = model.get_package("DIS")
        if dis is None:
            dis = model.get_package("DISU")
            njag = _connection_array_size(dis)

        if model.verbose:
            print("loading bct package file...")

        f_obj = get_open_file_object(f, "r")

        # item 0
        line = f_obj.readline().upper()
        while line.startswith("#"):
            line = f_obj.readline().upper()

        # IFREFM: BCT is loaded before BAS6 by MfUsg.load
        free = MfUsgCln._is_free(model, ext_unit_dict)

        # URWORD ends a word at a blank, a comma or a tab (utl7u1.f)
        t = [w for w in re.split(r"[ ,\t\r\n]+", line) if w]
        kwargs = {}

        # item 1a
        if not free:
            # FORMAT 2, 7I10,2F10.3,2I10,F10.3,7I10 (glo2btnu1.f line 174)
            names = (
                "itrnsp ibctcb mcomp icbndflg itvd iadsorb ict cinact ciclose "
                "idisp ixdisp diffnc izod ifod ifmbc iheat imcomp idispcln nseqitr"
            ).split()
            cols = line.rstrip("\r\n").ljust(190)
            try:
                for k, name in enumerate(names):
                    text = cols[10 * k : 10 * k + 10]
                    if name in ("cinact", "ciclose", "diffnc"):
                        kwargs[name] = fixed_real_value(text, 3)
                    else:
                        kwargs[name] = fixed_int_value(text, f"BCT item 1a {name}")
            except ValueError:
                f_obj.close()
                raise
            # only the first option word after column 190 is read: the
            # option loop ends at column 200 (glo2btnu1.f lines 64-141)
            iopt = [i for i, w in enumerate(t) if w in _OPTION_WORDS]
            for word in [t[i] for i in iopt[1:]]:
                warnings.warn(
                    f"BCT item 1: {word} after column 197 is not read by USG-T "
                    "in fixed format, where only the first option word after "
                    "column 190 is read (glo2btnu1.f lines 64-141); the file "
                    "is loaded without it",
                    UserWarning,
                )
            if len(iopt) > 1:
                t = t[: iopt[1]]
        else:
            vars = {
                "itrnsp": int,
                "ibctcb": int,
                "mcomp": int,
                "icbndflg": int,
                "itvd": int,
                "iadsorb": int,
                "ict": int,
                "cinact": float,
                "ciclose": float,
                "idisp": int,
                "ixdisp": int,
                "diffnc": float,
            }

            for i, (v, c) in enumerate(vars.items()):
                kwargs[v] = c(t[i].strip())

            vars = {
                "izod": int,
                "ifod": int,
                "ifmbc": int,
                "iheat": int,
                "imcomp": int,
                "idispcln": int,
                "nseqitr": int,
            }

            for i, (v, c) in enumerate(vars.items()):
                kwargs[v] = type_from_iterable(t, index=12 + i, _type=c, default_val=0)

        ibctcb = kwargs.pop("ibctcb")  # extract raw, rename to match constructor
        kwargs["ipakcb"] = ibctcb

        # item 1a - options
        if "TIMEWEIGHT" in t:
            idx = t.index("TIMEWEIGHT")
            kwargs["timeweight"] = float(t[idx + 1])

        kwargs["chaindecay"] = "CHAINDECAY" in t
        kwargs["only_satadsorb"] = "ONLY_SATADSORB" in t
        kwargs["spatialreact"] = "SPATIALREACT" in t
        # VARIABLE_SOLUBILITY and REACTION1 count only where USG-T reads them
        # (word before ending before column 198, glo2btnu1.f line 141); the
        # other option words are taken from the whole line, as in the base
        nread = len(cls._record1_words(line))
        lost = [w for w in ("VARIABLE_SOLUBILITY", "REACTION1") if w in t[nread:]]
        if lost:
            warnings.warn(
                f"BCT item 1: {' and '.join(lost)} after column 197 is not read "
                "by USG-T (glo2btnu1.f line 141); the file is loaded without it",
                UserWarning,
            )
        # ISOLUBILITY: the last of the two words wins (glo2btnu1.f lines 90-98)
        # a SOLUBILITY that USG-T does not read never overrides a read
        # VARIABLE_SOLUBILITY
        isol = 0
        for i, word in enumerate(t):
            if word == "SOLUBILITY" and (i < nread or isol != 2):
                isol = 1
            elif word == "SOLUBILITY":
                warnings.warn(
                    "BCT item 1: SOLUBILITY after column 197 is not read by USG-T "
                    "(glo2btnu1.f line 141); VARIABLE_SOLUBILITY is kept",
                    UserWarning,
                )
            elif word == "VARIABLE_SOLUBILITY" and i < nread:
                isol = 2
        kwargs["solubility"] = isol if isol else False
        kwargs["reaction1"] = "REACTION1" in t[:nread]

        if "A-W_ADSORB" in t:
            idx = t.index("A-W_ADSORB")
            kwargs["aw_adsorb"] = 1
            kwargs["iarea_fn"] = int(t[idx + 1])
            kwargs["ikawi_fn"] = int(t[idx + 2])
        else:
            kwargs["aw_adsorb"] = None

        if "WRITE_GWMASS" in t:
            idx = t.index("WRITE_GWMASS")
            kwargs["imasswr"] = int(t[idx + 1])

        if "MULTIFILE" in t:
            idx = t.index("MULTIFILE")
            kwargs["crootname"] = str(t[idx + 1])

        # guards before any array is read: the arrays that follow would
        # otherwise be assigned to the wrong items
        try:
            if isol == 2:
                cls._check_variable_solubility(kwargs["iheat"], kwargs["imcomp"])
            cls._check_structured_heat(
                model.structured, kwargs["iheat"], kwargs["iadsorb"]
            )
            cls._check_counts(
                kwargs["mcomp"],
                kwargs["imcomp"],
                free,
                kwargs["aw_adsorb"],
            )
            if kwargs["aw_adsorb"]:
                cls._check_aw_flags(kwargs["iarea_fn"], kwargs["ikawi_fn"])
        except (ValueError, NotImplementedError):
            f_obj.close()
            raise

        # item 1b ifmbc != 0
        mbegwunf, mbegwunt, mbeclnunf, mbeclnunt = 0, 0, 0, 0
        if kwargs["ifmbc"] != 0:
            line = f_obj.readline().upper()
            if free:
                t = line.split()
                mbegwunf, mbegwunt, mbeclnunf, mbeclnunt = (
                    int(t[0]),
                    int(t[1]),
                    int(t[2]),
                    int(t[3]),
                )
            else:  # four I10 fields of FORMAT 2 (glo2btnu1.f lines 364-365)
                cols = line.rstrip("\r\n").ljust(40)
                try:
                    mbegwunf, mbegwunt, mbeclnunf, mbeclnunt = (
                        fixed_int_value(cols[10 * k : 10 * k + 10], "BCT item 1b")
                        for k in range(4)
                    )
                except ValueError:
                    f_obj.close()
                    raise

        # item 1c iheat == 1
        if kwargs["iheat"]:
            vars = {
                "htcondw": float,
                "rhow": float,
                "htcapw": float,
            }
            line = f_obj.readline().upper()
            t = line.split()
            for i, (v, c) in enumerate(vars.items()):
                kwargs[v] = c(t[i].strip())

        # items 1d - 1h A-W_ADSORB zones and map, SIGMA_RT and area tables
        # (AW_ADSORB1AL, gwt2aw_adsorb.f lines 23-30, 61-67 and 75-86)
        iarea_fn, ikawi_fn = kwargs.get("iarea_fn"), kwargs.get("ikawi_fn")
        zones = kwargs["aw_adsorb"] and (iarea_fn == 5 or ikawi_fn == 4)
        if zones:
            nazones, natabrows = (int(v) for v in cls._read_values(f_obj, 2))
            kwargs["nazones"], kwargs["natabrows"] = nazones, natabrows
            kwargs["iawizonmap"] = Util2d.load(
                f_obj,
                model,
                (cls._nodes(model),),
                np.int32,
                "iawizonmap",
                ext_unit_dict,
            )
        if kwargs["aw_adsorb"] and ikawi_fn == 3:
            line = f_obj.readline()
            while line.startswith("#"):  # URDCOM skips comment records
                line = f_obj.readline()
            kwargs["sigma_rt"] = float(line.split()[0])
        if kwargs["aw_adsorb"] and iarea_fn == 5:
            kwargs["awi_area_tab"] = cls._load_table(f_obj, nazones, natabrows)

        # REACTION1 block (GWT2RXN1AR, glo2btnu1.f line 431)
        irxncb = 0
        if kwargs["reaction1"]:
            ntcomp = kwargs["mcomp"] + kwargs["iheat"] + kwargs["imcomp"]
            try:
                irxncb, kwargs["reactions"], kwargs["amwcomp"] = cls._load_reactions(
                    f_obj, model, ntcomp, ext_unit_dict, free
                )
            except (ValueError, NotImplementedError):
                f_obj.close()
                raise
            kwargs["irxncb"] = irxncb

        # item 2 ICBUND
        if kwargs["icbndflg"] == 0:
            kwargs["icbund"] = cls._load_prop_arrays(
                f_obj, model, nlay, np.int32, "icbund", ext_unit_dict
            )

        # item 3 PRSITY
        kwargs["prsity"] = cls._load_prop_arrays(
            f_obj, model, nlay, np.float32, "prsity", ext_unit_dict
        )

        # item 4 BULKD
        if kwargs["iadsorb"] or kwargs["iheat"]:
            kwargs["bulkd"] = cls._load_prop_arrays(
                f_obj, model, nlay, np.float32, "bulkd", ext_unit_dict
            )

        mcomp = kwargs["mcomp"]
        # item 5 ANGLEX
        if (not model.structured) and kwargs["idisp"]:
            if model.verbose:
                print("   loading ANGLEX...")
            kwargs["anglex"] = Util2d.load(
                f_obj, model, (njag,), np.float32, "anglex", ext_unit_dict
            )

        # item 6 & 7 DL & DT
        if kwargs["idisp"] == 1:
            kwargs["dl"] = cls._load_prop_arrays(
                f_obj, model, nlay, np.float32, "dl", ext_unit_dict
            )
            kwargs["dt"] = cls._load_prop_arrays(
                f_obj, model, nlay, np.float32, "dt", ext_unit_dict
            )

        # item 8 - 13 DLX, DLY, DLZ, DTXY, DTYZ, DTXZ
        if kwargs["idisp"] == 2:
            kwargs["dlx"] = cls._load_prop_arrays(
                f_obj, model, nlay, np.float32, "dlx", ext_unit_dict
            )
            kwargs["dly"] = cls._load_prop_arrays(
                f_obj, model, nlay, np.float32, "dly", ext_unit_dict
            )
            kwargs["dlz"] = cls._load_prop_arrays(
                f_obj, model, nlay, np.float32, "dlz", ext_unit_dict
            )
            kwargs["dtxy"] = cls._load_prop_arrays(
                f_obj, model, nlay, np.float32, "dtxy", ext_unit_dict
            )
            kwargs["dtyz"] = cls._load_prop_arrays(
                f_obj, model, nlay, np.float32, "dtyz", ext_unit_dict
            )
            kwargs["dtxz"] = cls._load_prop_arrays(
                f_obj, model, nlay, np.float32, "dtxz", ext_unit_dict
            )

        # item H1 AND H2
        if kwargs["iheat"] == 1:
            kwargs["htcaps"] = cls._load_prop_arrays(
                f_obj, model, nlay, np.float32, "htcondw", ext_unit_dict
            )
            kwargs["htconds"] = cls._load_prop_arrays(
                f_obj, model, nlay, np.float32, "rhow", ext_unit_dict
            )

        # Read item A1  - A5 if AW_ADSORB option is on
        if kwargs["aw_adsorb"]:
            if kwargs["iarea_fn"] == 1:
                kwargs["awamax"] = cls._load_prop_arrays(
                    f_obj, model, nlay, np.float32, "awamax", ext_unit_dict
                )
            if kwargs["iarea_fn"] == 2:
                kwargs["grain_dia"] = cls._load_prop_arrays(
                    f_obj, model, nlay, np.float32, "grain_dia", ext_unit_dict
                )
            if kwargs["iarea_fn"] == 4:
                kwargs["awarea_x2"] = cls._load_prop_arrays(
                    f_obj, model, nlay, np.float32, "awarea_x2", ext_unit_dict
                )
                kwargs["awarea_x1"] = cls._load_prop_arrays(
                    f_obj, model, nlay, np.float32, "awarea_x1", ext_unit_dict
                )
                kwargs["awarea_x0"] = cls._load_prop_arrays(
                    f_obj, model, nlay, np.float32, "awarea_x0", ext_unit_dict
                )

        # item S1 - S2 SOLLIM, SOLSLOPE if SOLUBILITY option is on
        if kwargs["solubility"] == 1:
            if model.verbose:
                print("   loading SOLUBILITY ...")
            kwargs["sollim"] = Util2d.load(
                f_obj, model, (mcomp,), np.float32, "sollim", ext_unit_dict
            )
            kwargs["solslope"] = Util2d.load(
                f_obj, model, (mcomp,), np.float32, "solslope", ext_unit_dict
            )

        nspec = mcomp + kwargs["imcomp"]  # components with per-species data
        adsorb = [0] * nspec
        flich = [0] * nspec
        zodrw = [0] * nspec
        zodrs = [0] * nspec
        zodraw = [0] * nspec
        fodrw = [0] * nspec
        fodrs = [0] * nspec
        fodraw = [0] * nspec
        sollimvar = [0] * mcomp
        solslopevar = [0] * mcomp
        conc = [0] * mcomp
        imconc = [0] * kwargs["imcomp"]

        nparent = np.zeros(nspec, dtype=np.int32)
        jparent = [0] * nspec
        stotio = [0] * nspec
        sptlrct = [0] * nspec

        alangaw = [0] * nspec
        blangaw = [0] * nspec
        awi_kawi_tab = [0] * nspec

        zod = cls._decay_arrays(kwargs["izod"], kwargs["iadsorb"], kwargs["aw_adsorb"])
        fod = cls._decay_arrays(kwargs["ifod"], kwargs["iadsorb"], kwargs["aw_adsorb"])
        for icomp in cls._species_order(mcomp, kwargs["iheat"], kwargs["imcomp"]):
            if icomp is None:  # temperature (IHEAT=1): HEAT only
                kwargs["heat"] = cls._load_prop_arrays(
                    f_obj, model, nlay, np.float32, "heat", ext_unit_dict
                )
                continue
            # item C1  - C3 if CHAINDECAY option is on
            if kwargs["chaindecay"] == 1:
                if model.verbose:
                    print("   loading CHAINDECAY...")
                t = f_obj.readline().split()
                # print(t)
                nparent[icomp] = int(t[0].strip())
                npar = nparent[icomp]
                if npar > 0:
                    jparent[icomp] = Util2d.load(
                        f_obj, model, (npar,), np.int32, "jparent", ext_unit_dict
                    )
                    # item C4 if SPATIALREACT option is on: instead of STOTIO
                    if kwargs["spatialreact"] == 1:
                        if model.verbose:
                            print("   loading SPATIALREACT...")
                        sptlrct[icomp] = [
                            cls._load_prop_arrays(
                                f_obj, model, nlay, np.float32, "sptlrct", ext_unit_dict
                            )
                            for _ in range(npar)
                        ]
                    else:
                        stotio[icomp] = Util2d.load(
                            f_obj, model, (npar,), np.float32, "stotio", ext_unit_dict
                        )

            # item A6  - A8 if AW_ADSORB option is on (K_AW tables with ikawi_fn = 4)
            if kwargs["aw_adsorb"] == 1 and kwargs["ikawi_fn"] != 4:
                alangaw[icomp] = cls._load_prop_arrays(
                    f_obj, model, nlay, np.float32, "alangaw", ext_unit_dict
                )
                blangaw[icomp] = cls._load_prop_arrays(
                    f_obj, model, nlay, np.float32, "blangaw", ext_unit_dict
                )
            if kwargs["aw_adsorb"] == 1 and kwargs["ikawi_fn"] == 4:
                awi_kawi_tab[icomp] = cls._load_table(f_obj, nazones, natabrows)

            # item 14 - 20 ADSORB, FLICH, ZODRW, ZODRS, ZODRAW, FODRW, FODRS, FODRAW
            if kwargs["iadsorb"]:
                adsorb[icomp] = cls._load_prop_arrays(
                    f_obj, model, nlay, np.float32, "adsorb", ext_unit_dict
                )
            if kwargs["iadsorb"] == 2 or kwargs["iadsorb"] == 3:
                flich[icomp] = cls._load_prop_arrays(
                    f_obj, model, nlay, np.float32, "flich", ext_unit_dict
                )
            # VARIABLE_SOLUBILITY (imcomp is 0: guard above)
            if isol == 2:
                sollimvar[icomp] = cls._load_prop_arrays(
                    f_obj, model, nlay, np.float32, "sollimvar", ext_unit_dict
                )
                solslopevar[icomp] = cls._load_prop_arrays(
                    f_obj, model, nlay, np.float32, "solslopevar", ext_unit_dict
                )
            if "rw" in zod:
                zodrw[icomp] = cls._load_prop_arrays(
                    f_obj, model, nlay, np.float32, "zodrw", ext_unit_dict
                )
            if "rs" in zod:
                zodrs[icomp] = cls._load_prop_arrays(
                    f_obj, model, nlay, np.float32, "zodrs", ext_unit_dict
                )
            if "raw" in zod:
                zodraw[icomp] = cls._load_prop_arrays(
                    f_obj, model, nlay, np.float32, "zodraw", ext_unit_dict
                )
            if "rw" in fod:
                fodrw[icomp] = cls._load_prop_arrays(
                    f_obj, model, nlay, np.float32, "fodrw", ext_unit_dict
                )
            if "rs" in fod:
                fodrs[icomp] = cls._load_prop_arrays(
                    f_obj, model, nlay, np.float32, "fodrs", ext_unit_dict
                )
            if "raw" in fod:
                fodraw[icomp] = cls._load_prop_arrays(
                    f_obj, model, nlay, np.float32, "fodraw", ext_unit_dict
                )

            # item 20 CONC (IMCONC for an immobile component); with BAS DPIN or
            # DPIO read with U2DREL8 (structured) or U1DREL8 (DISU: binary
            # data only through a negative unit, without the multiplier)
            name = "conc" if icomp < mcomp else "imconc"
            dtype = MfUsgDpf._hnewim_dtype(model, ext_unit_dict)
            if dtype == np.float64 and not model.structured:
                values = MfUsgDpf._load_prop_arrays(
                    f_obj,
                    model,
                    nlay,
                    dtype,
                    name,
                    ext_unit_dict,
                    binary_multiplier=False,
                    binary_negative_unit_only=True,
                )
            else:
                values = cls._load_prop_arrays(
                    f_obj, model, nlay, dtype, name, ext_unit_dict
                )
            if icomp < mcomp:
                conc[icomp] = values
            else:
                imconc[icomp - mcomp] = values

        if kwargs["imcomp"] > 0:
            kwargs["imconc"] = imconc

        kwargs["nparent"] = nparent
        kwargs["jparent"] = jparent
        kwargs["stotio"] = stotio
        kwargs["sptlrct"] = sptlrct
        kwargs["alangaw"] = alangaw
        kwargs["blangaw"] = blangaw
        if kwargs["aw_adsorb"] and ikawi_fn == 4:
            kwargs["awi_kawi_tab"] = awi_kawi_tab

        kwargs["adsorb"] = adsorb
        kwargs["flich"] = flich
        kwargs["zodrw"] = zodrw
        kwargs["zodrs"] = zodrs
        kwargs["zodraw"] = zodraw
        kwargs["fodrw"] = fodrw
        kwargs["fodrs"] = fodrs
        kwargs["fodraw"] = fodraw
        if isol == 2:
            kwargs["sollimvar"] = sollimvar
            kwargs["solslopevar"] = solslopevar
        kwargs["conc"] = conc

        f_obj.close()

        # set package unit number
        # reset unit numbers

        unitnumber = [None] * 6
        filenames = [None] * 6
        if ext_unit_dict is not None:
            unitnumber[0], filenames[0] = model.get_ext_dict_attr(
                ext_unit_dict, filetype=cls._ftype()
            )
            file_unit_items = [ibctcb, mbegwunf, mbegwunt, mbeclnunf, mbeclnunt]
            for idx, item in enumerate(file_unit_items):
                unitnumber[idx + 1] = item
                _, filenames[idx + 1] = model.get_ext_dict_attr(
                    ext_unit_dict, unit=abs(item)
                )
                model.add_pop_key_list(abs(item))
            if irxncb > 0:
                # the name of the name file; the constructor adds the package
                _, fname = model.get_ext_dict_attr(ext_unit_dict, unit=irxncb)
                if fname is not None:
                    model.add_output_file(irxncb, fname=fname)
                model.add_pop_key_list(irxncb)

        bct = cls(model, unitnumber=unitnumber, filenames=filenames, **kwargs)

        if check:
            bct.check(
                f=f"{bct.name[0]}.chk",
                verbose=bct.parent.verbose,
                level=0,
            )

        return bct

    @staticmethod
    def _load_prop_arrays(f_obj, model, nlay, dtype, name, ext_unit_dict):
        if model.verbose:
            print(f"   loading {name} ...")
        prop_array = [0] * nlay
        for layer in range(nlay):
            util2d_shape = get_util2d_shape_for_layer(model, layer=layer)
            prop_array[layer] = Util2d.load(
                f_obj, model, util2d_shape, dtype, name, ext_unit_dict
            )
        return prop_array

    @staticmethod
    def _ftype():
        return "BCT"

    @staticmethod
    def _defaultunit():
        return [150, 0, 0, 0, 0, 0]
