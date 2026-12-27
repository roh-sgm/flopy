"""
Mfusgdpt module.

Contains the MfUsgDpt class. Note that the user can
access the MfUsgDpt class as `flopy.mfusg.MfUsgDpt`.
"""

import os
import warnings

import numpy as np

from ..pakbase import Package
from ..utils import Util2d, Util3d
from ..utils.utils_def import get_util2d_shape_for_layer
from .mfusg import MfUsg
from .mfusgdpf import MfUsgDpf


class MfUsgDpt(Package):
    """Dual Porosity Transport (dpt) Package Class for MODFLOW-USG Transport.

    Parameters
    ----------
    model : model object
        The model object (of type :class:`flopy.modflow.Modflow`) to which
        this package will be added.
    ipakcb : int, (default is 0)
        cell-by-cell mass flux terms: 0 not saved; > 0 the unit, registered
        as a binary output (``<model>.cbc`` by default, the name of the
        file already registered on that unit when it is shared, for example
        with the flow or BCT package); < 0 printed in the listing file.
    idptcon : int, (default is 0)
        immobile domain concentrations: 0 or negative not saved; > 0 the
        unit, registered as an output (``<model>.cim`` by default, binary;
        see Notes for text). With BCT MULTIFILE, USG-T writes
        ``<root><species>_DPT.CON`` instead and IDPTCON is only a flag: the
        constructor does not register it, it can be the unit of a package of
        the model, and a DATA entry for it in a loaded name file is kept with
        its name and file type. Without MULTIFILE, a value equal to the unit
        of a package or of the listing file is rejected by ``write_file``
        (see Notes).
    icbndimflg : int (0,1), (default is 1)
        a flag active domain for the immobile (matrix) domain the same as
        that for the mobile (fracture) domain
    iadsorbim : int (0,1,2,3), (default is 0)
        a flag for adsorption in the immobile domain(0: no adsorption,
        1: linear isotherm, 2: Freundlich isotherm, 3: Langmuir isotherm)
    idispim : int (0,1), (default is 0)
        a flag for dispersion in the immobile domain (0: no dispersion,
        1: dispersion)
    izodim : int (0,1,2,3,4), (default is 0)
        a flag for zero-order decay in the immobile domain (0: no zero-order
        decay, 1: in water, 2: on soil, read only with adsorption, 3: water
        and soil, 4: water, soil and air-water interface, only with
        aw_adsorbim). Not supported (NotImplementedError, see Notes): 3
        without adsorption, 4 without aw_adsorbim, and 2 or 3 with
        aw_adsorbim.
    ifodim : int (0,1,2,3,4), (default is 0)
        a flag for first-order decay in the immobile domain, with the same
        values and limits as izodim
    frahk : bool, (default is False)
        a flag for fractional hydraulic conductivity in the immobile domain.
        USG-T reads it only when the flow is not dual porosity (no DPF).
    mobilesat : bool, (default is False)
        immobile domain saturation equal to initial mobile domain saturation.
        Only without DPF; mobilesat and inputsat select one value of IMSAT and
        cannot both be True.
    inputsat : bool, (default is False)
        a flag of immobile domain saturation input (SIM array). Only without
        DPF.
    icbundim : int or array of ints (nlay, nrow, ncol)
        is  cell-by-cell flag for transport simulation in immobile domain
    phif : float or array of floats (nlay, nrow, ncol)
        fraction of the total space that is occupied by the mobile domain.
        Written and read only without DPF (with DPF, PHIF comes from DPF).
    prsityim : float or array of floats (nlay, nrow, ncol)
        effective transport porosity in the immobile domain
    bulkdim : float or array of floats (nlay, nrow, ncol)
        bulk density in the immobile domain
    dlim : float or array of floats (nlay, nrow, ncol)
        longitudinal dispersivity coefficient between mobile and immobile
        domains (read with DPF and idispim != 0)
    ddtr : float or array of floats (nlay, nrow, ncol)
        mass transfer coefficient between mobile and immobile domains
    sim : float or array of floats (nlay, nrow, ncol)
        saturation in the immobile domain
    htcapsim : float or array of floats (nlay, nrow, ncol)
        soil heat capacity in the immobile domain. Not used yet: heat
        transport (IHEAT=1) is not supported by this class.
    htcondsim : float or array of floats (nlay, nrow, ncol)
        deprecated and never written: USG-T reads a single heat array in DPT
        (SOIL HEAT CAPACITY). A value other than 0.0 emits a
        DeprecationWarning.
    adsorbim : float or array of floats (nlay, nrow, ncol)
        adsorption coefficient in the immobile domain
    flichim : float or array of floats (nlay, nrow, ncol)
        Freundlich coefficient in the immobile domain
    zodrwim : float or array of floats (nlay, nrow, ncol)
        zero-order decay rate in water in the immobile domain
    zodrsim : float or array of floats (nlay, nrow, ncol)
        zero-order decay rate on soil in the immobile domain
    fodrwim : float or array of floats (nlay, nrow, ncol)
        first-order decay rate in water in the immobile domain
    fodrsim : float or array of floats (nlay, nrow, ncol)
        first-order decay rate on soil in the immobile domain
    zodrawim : float or array of floats (nlay, nrow, ncol), (default is 0.0)
        zero-order decay rate at the air-water interface in the immobile
        domain, read with izodim=4 (after zodrwim and zodrsim)
    fodrawim : float or array of floats (nlay, nrow, ncol), (default is 0.0)
        first-order decay rate at the air-water interface in the immobile
        domain, read with ifodim=4 (after fodrwim and fodrsim)
    concim : float or sequence of mcomp + imcomp values
        initial concentration in the immobile domain of each component:
        the mcomp mobile components, then the imcomp immobile components
        (USG-T order). A scalar is used for every component.
        With BAS DPIN or DPIO, USG-T reads CONCIM in double precision
        (U1DREL8 by layer, also on structured grids) and it is stored as
        float64 (create the BAS package first): a scalar that is not exact
        in single precision is written as INTERNAL, CONSTANT and the
        multiplier being read as REAL; REAL*8 binary records on a negative
        unit are loaded (without the multiplier) and written back as text,
        ``(BINARY)`` on a positive unit or with OPEN/CLOSE raises
        ValueError on load, and binary output raises NotImplementedError
        before the file is opened. Writing warns when the stored precision
        no longer follows DPIN/DPIO.
    sd_mass_tr : bool, (default is False)
        SD_MASS_TR option (species-dependent mass transfer rate): ddtr
        (DDTTR) is then not written and ddtrsd (DDTTRSD) is written for each
        mobile species, after its decay arrays (gwt2dptu1.f 2.8.1:153-154,
        301-308, 590-600).
    ddtrsd : float or sequence of mcomp values, (default is 0.5)
        mass transfer coefficient of each mobile species with sd_mass_tr
        (not read for immobile components). A scalar is used for every
        species; each value is a float or array as for ddtr.
    sptlrctim : sequence of mcomp + imcomp entries, (default is None)
        with BCT CHAINDECAY and SPATIALREACT, the generation factor of each
        component from each of its parents in the immobile domain
        (gwt2dptu1.f 2.8.1:369-385): entry i holds nparent[i] values of the
        BCT package (a float or array each, as for prsityim); the entry of a
        component without parents is not used. Required when a component
        has parents; not used without SPATIALREACT.
    extension : string,  (default is 'dpt').
    unitnumber : int, default is 158.
        File unit number.
    filenames : str or list of str
        Filenames for the package, the ipakcb file and the idptcon file, in
        this order. A unit that is already registered as an output keeps its
        file name and file type; see Notes for registering it afterwards.
    add_package : bool, default is True
        Flag to add the initialised package object to the parent model object.

    Methods
    -------

    See Also
    --------

    Notes
    -----
    DPT needs the component counts set by a BCT package (``mcomp``,
    ``iheat``, ``imcomp``; or counts assigned by hand with ``itrnsp`` not 0).
    They are taken when the package is built, and ``write_file`` raises
    ``ValueError`` before anything is written if they changed or the BCT
    package was removed or replaced by one with other counts.

    Whether the flow is dual porosity is the presence of a registered DPF
    package when writing (it decides whether the name file lists DPF), and
    ``model.idpf`` (set from the name file) when loading. ``write_file``
    raises ``ValueError`` if ``model.idpf`` disagrees with the registered
    packages, for example after the DPF package was removed.

    Not supported yet (``NotImplementedError``, before any array is written
    or read): heat transport (IHEAT=1), A-W_ADSORBIM with immobile
    components (imcomp > 0), IZODIM/IFODIM 3 without adsorption, 4 without
    A-W_ADSORBIM, and 2 or 3 with A-W_ADSORBIM. Each message gives what the
    local gfortran builds of USG-T 2.8.1 and 2.7.0 on macOS did with that
    input; the Windows executable was not measured.

    IZODIM/IFODIM=4 (with A-W_ADSORBIM) reads, for each component, the
    water, soil and air-water decay arrays, whatever IADSORBIM is
    (gwt2dptu1.f 2.8.1:473-504, 554-585). USG-T 2.8.1 applies the water
    rate (ZODRWIM, FODRWIM) only with options 1 and 3 (gwt2dptu1.f
    2.8.1:1386, 1405) and the soil rate only with adsorption (1335, 1354):
    with option 4 the water rate, and the soil rate without adsorption, are
    read and not applied (a defect of USG-T 2.8.1, measured with the local
    2.8.1 build: the results do not change with them). ``write_file``
    raises ``NotImplementedError`` (before the file is opened) when one of
    those rates is not 0 in every cell; construction and load accept it, so
    a loaded file can be corrected (the rate set to 0) before it is
    written. The air-water rate, and the soil rate with adsorption, are
    applied and not checked. With BCT chain
    decay, USG-T generates the daughter from the air-water decay of the
    parent (dpt2aw_adsorb.f 2.8.1:829, 848); this was run with the local
    2.8.1 build, with STOTIO and with SPTLRCTIM.

    A-W_ADSORBIM in DPT, option 4 included, needs A-W_ADSORB in the BCT
    package: the immobile air-water decay uses IKAWI_FN and AREA_AWI of the
    mobile domain (dpt2aw_adsorb.f 2.8.1:739-741, 759-760), and USG-T
    allocates IKAWI_FN only with A-W_ADSORB (glo2btnu1.f 2.8.1:110-112).
    With a BCT package without A-W_ADSORB, the local builds of 2.8.1 and
    2.7.0 stopped with IZODIM 0, 1 and 4 alike. ``write_file`` raises
    ``NotImplementedError`` for that combination (before the file is
    opened); construction and load accept it, so a loaded model can be
    corrected (A-W_ADSORB in BCT) before it is written.

    The IDPTCON and IPAKCB units are registered as model outputs when the
    package is built or loaded (the name-file entry and its file type are
    kept on load, with BCT MULTIFILE too; built with MULTIFILE, IDPTCON is
    not registered), so the name file lists them and the outputs are written
    in the model folder. A model built in memory that relied on the engine
    default file (``fort.NN``, no name-file entry) now gets ``<model>.cim``
    and ``<model>.cbc``. A loaded IDPTCON unit without a name-file entry is
    not registered, so the model is written as it was read; a loaded IPAKCB
    unit without an entry is registered as ``<model>.cbc``. The registration
    follows the ``ipakcb`` and ``idptcon`` given to the constructor, and the
    BCT MULTIFILE option the model has then: changing them, or adding the
    BCT package, afterwards does not change the registered outputs. An
    IDPTCON equal to IPAKCB or to the unit of the mobile concentration file
    shares that output: USG-T writes both in one file.

    Without BCT MULTIFILE, ``write_file`` raises ``ValueError`` (before the
    file is opened) when IDPTCON is the unit of a package of the model or of
    the listing file: USG-T writes the immobile concentrations on that unit
    when the OC saves the concentration, and then the local builds of 2.8.1
    and 2.7.0 did not end normally. The check does not look at whether the
    OC saves the concentration: with an OC that never does, USG-T writes
    nothing on the unit and runs, but the value is still rejected.

    USG-T writes the IDPTCON file as REAL*8 binary with DPOUT or DPIO in
    BAS, as binary without CONC SAVE FORMAT in OC, and as text otherwise
    (gwt2dptu1.f 2.8.1:2422-2430, 2621-2629); the local builds of 2.8.1 and
    2.7.0 stop when the name-file entry has the other type. ``write_file``
    raises ``ValueError`` (before the file is opened) when the registered
    entry does not match. The constructor registers the unit as binary, or
    keeps the file type of an output already registered on it: a model built
    in memory with CONC SAVE FORMAT needs the unit registered as text, before
    the package is built or afterwards, with
    ``model.add_output_file(idptcon, fname=name, binflag=False,
    package="DPT")`` (afterwards, without ``fname`` the file is renamed). The
    check is skipped with BCT MULTIFILE. It does not look at whether the OC
    saves the concentration: with CONC SAVE FORMAT and an OC that never
    does, USG-T writes nothing on the unit and runs with either entry type,
    but a binary entry is still rejected.

    The per-species data (``adsorbim``, ``flichim``, ``zodrwim``,
    ``zodrsim``, ``zodrawim``, ``fodrwim``, ``fodrsim``, ``fodrawim``)
    hold one entry per component, as
    in BCT: the mcomp mobile species, then the imcomp immobile components
    (USG-T 2.8.1 reads them for immobile components too, gwt2dptu1.f
    364-634). A scalar is used for every component; a list of an array that
    is read needs mcomp + imcomp values. An entry is a Util3d where USG-T
    reads the array and 0 where it does not.

    The SPTLRCTIM arrays are written and read when the BCT package has
    CHAINDECAY and SPATIALREACT, for every component with parents (BCT
    ``nparent``), before its other species data. ``write_file`` checks them
    against the current BCT package (ValueError if it changed).

    ``write_file`` warns (UserWarning) when it writes the SD_MASS_TR option,
    which USG-T 2.7.0 does not read (it reads the file out of order without
    an error), per-species data of an immobile component (SPTLRCTIM,
    ADSORBIM, FLICHIM or decay arrays: USG-T 2.7.0 reads only CONCIM for
    immobile components), or the INPUTSAT option: USG-T
    reads SIM into an array that is not allocated yet (gwt2dptu1.f
    2.8.1:330 against 362) and the local builds of 2.8.1 and 2.7.0 stop
    while reading the file. It also warns when it writes IZODIM/IFODIM=4:
    the local gfortran build of USG-T 2.7.0 on macOS stops with IFODIM=4
    (IFODIM=1 runs) and with IZODIM=4, which is not conclusive because it
    also stops with IZODIM=1.

    ``write_file`` builds the whole file text before opening the file, so a
    rejected package leaves an existing file or a given handle untouched.
    ``write_file(f)`` and ``load(f)`` do not close a file object passed by
    the caller.

    Examples
    --------

    >>> import flopy
    >>> ml = flopy.mfusg.MfUsg()
    >>> disu = flopy.mfusg.MfUsgDisU(model=ml, nlay=1, nodes=1,
                 iac=[1], njag=1,ja=np.array([0]), fahl=[1.0], cl12=[1.0])
    >>> bct = flopy.mfusg.MfUsgBct(ml, mcomp=1)
    >>> dpt = flopy.mfusg.MfUsgDpt(ml)"""

    def __init__(
        self,
        model,
        ipakcb=0,
        idptcon=0,
        icbndimflg=1,
        iadsorbim=0,
        idispim=0,
        izodim=0,
        ifodim=0,
        frahk=False,
        mobilesat=False,
        inputsat=False,
        icbundim=1,
        phif=0.4,
        prsityim=0.4,
        bulkdim=1.6,
        dlim=0.5,
        ddtr=0.5,
        sim=0.5,
        htcapsim=0.0,
        htcondsim=0.0,
        adsorbim=0.0,
        flichim=0.0,
        zodrwim=0.0,
        zodrsim=0.0,
        fodrwim=0.0,
        fodrsim=0.0,
        concim=0.0,
        aw_adsorbim=False,
        iarea_fnim=1,
        ikawi_fnim=1,
        awamaxim=0.0,
        awarea_x2im=0.0,
        awarea_x1im=0.0,
        awarea_x0im=0.0,
        alangawim=0.0,
        blangawim=0.0,
        extension="dpt",
        unitnumber=None,
        filenames=None,
        add_package=True,
        sd_mass_tr=False,
        ddtrsd=0.5,
        sptlrctim=None,
        zodrawim=0.0,
        fodrawim=0.0,
    ):
        """Constructs the MfUsgdpt object."""
        msg = (
            "Model object must be of type flopy.mfusg.MfUsg\n"
            f"but received type: {type(model)}."
        )
        assert isinstance(model, MfUsg), msg

        # set default unit number of one is not specified
        if unitnumber is None:
            unitnumber = self._defaultunit()

        filenames = self._prepare_filenames(filenames, 3)
        super().__init__(
            model,
            extension,
            self._ftype(),
            unitnumber,
            filenames[0],
        )

        self._generate_heading()
        self.ipakcb = ipakcb
        self.idptcon = idptcon
        self.icbndimflg = icbndimflg
        self.iadsorbim = iadsorbim
        self.idispim = idispim
        self.izodim = izodim
        self.ifodim = ifodim
        # options
        self.frahk = frahk
        self.mobilesat = mobilesat
        self.inputsat = inputsat
        self.aw_adsorbim = bool(aw_adsorbim)
        self.sd_mass_tr = bool(sd_mass_tr)

        # component counts of the model (BCT), checked again by write_file
        mcomp, iheat, imcomp = self._built_counts = self._context_counts(model)
        self._check_supported(
            model,
            iheat,
            imcomp,
            self.iadsorbim,
            self.izodim,
            self.ifodim,
            self.aw_adsorbim,
        )
        self._check_imsat(self.mobilesat, self.inputsat)
        if not (np.isscalar(htcondsim) and float(htcondsim) == 0.0):
            warnings.warn(
                "MfUsgDpt: htcondsim is deprecated and is not written; USG-T "
                "reads a single heat array in DPT (SOIL HEAT CAPACITY).",
                DeprecationWarning,
                stacklevel=2,
            )
        concim = self._normalize_concim(concim, mcomp + imcomp)
        if self.sd_mass_tr:
            ddtrsd = self._normalize_list(ddtrsd, mcomp, "ddtrsd", "mobile species")
        nparent = self._sptlrctim_nparent(model)
        if nparent is not None:
            sptlrctim = self._normalize_sptlrctim(sptlrctim, nparent)

        nrow, ncol, nlay, nper = self.parent.nrow_ncol_nlay_nper

        if self.icbndimflg == 0:
            self.icbundim = Util3d(
                model, (nlay, nrow, ncol), np.int32, icbundim, name="icbundim"
            )

        self.phif = Util3d(model, (nlay, nrow, ncol), np.float32, phif, name="phif")

        self.prsityim = Util3d(
            model, (nlay, nrow, ncol), np.float32, prsityim, name="prsityim"
        )

        if self.iadsorbim:
            self.bulkdim = Util3d(
                model, (nlay, nrow, ncol), np.float32, bulkdim, name="bulkdim"
            )

        self.dlim = Util3d(model, (nlay, nrow, ncol), np.float32, dlim, name="dlim")

        self.ddtr = Util3d(model, (nlay, nrow, ncol), np.float32, ddtr, name="ddtr")

        # DDTTRSD of each mobile species (SD_MASS_TR)
        if self.sd_mass_tr:
            self.ddtrsd = [
                Util3d(model, (nlay, nrow, ncol), np.float32, value, name="ddtrsd")
                for value in ddtrsd
            ]

        # SPTLRCTIM of each component: one array per parent (BCT NPARENT)
        if nparent is not None:
            self.sptlrctim = [
                [
                    Util3d(model, (nlay, nrow, ncol), np.float32, v, name="sptlrctim")
                    for v in sptlrctim[icomp]
                ]
                if npar > 0
                else 0
                for icomp, npar in enumerate(nparent)
            ]

        if self.inputsat:
            self.sim = Util3d(model, (nlay, nrow, ncol), np.float32, sim, name="sim")

        # per-species data of every component, mobile then immobile
        # (GWT2DPTU1AR species loop ICOMP = 1..NTCOMP)
        nspec = mcomp + imcomp
        if isinstance(adsorbim, (int, float)):
            adsorbim = [adsorbim] * nspec
        if isinstance(flichim, (int, float)):
            flichim = [flichim] * nspec
        if isinstance(zodrwim, (int, float)):
            zodrwim = [zodrwim] * nspec
        if isinstance(zodrsim, (int, float)):
            zodrsim = [zodrsim] * nspec
        if isinstance(fodrwim, (int, float)):
            fodrwim = [fodrwim] * nspec
        if isinstance(fodrsim, (int, float)):
            fodrsim = [fodrsim] * nspec
        if isinstance(zodrawim, (int, float)):
            zodrawim = [zodrawim] * nspec
        if isinstance(fodrawim, (int, float)):
            fodrawim = [fodrawim] * nspec
        self._check_species_lengths(
            nspec,
            self.iadsorbim,
            self.izodim,
            self.ifodim,
            adsorbim=adsorbim,
            flichim=flichim,
            zodrwim=zodrwim,
            zodrsim=zodrsim,
            fodrwim=fodrwim,
            fodrsim=fodrsim,
            zodrawim=zodrawim,
            fodrawim=fodrawim,
        )

        self.adsorbim = [0] * nspec
        self.flichim = [0] * nspec
        self.zodrwim = [0] * nspec
        self.zodrsim = [0] * nspec
        self.fodrwim = [0] * nspec
        self.fodrsim = [0] * nspec
        self.zodrawim = [0] * nspec
        self.fodrawim = [0] * nspec
        decay = {
            "zodrwim": zodrwim,
            "zodrsim": zodrsim,
            "zodrawim": zodrawim,
            "fodrwim": fodrwim,
            "fodrsim": fodrsim,
            "fodrawim": fodrawim,
        }

        for icomp in range(nspec):
            if self.iadsorbim:
                self.adsorbim[icomp] = Util3d(
                    model,
                    (nlay, nrow, ncol),
                    np.float32,
                    adsorbim[icomp],
                    name="adsorbim",
                )

            if self.iadsorbim == 2 or self.iadsorbim == 3:
                self.flichim[icomp] = Util3d(
                    model,
                    (nlay, nrow, ncol),
                    np.float32,
                    flichim[icomp],
                    name="flichim",
                )

            # decay arrays: water, soil, air-water interface (gwt2dptu1.f
            # 427-504, 508-585); option 4 reads all three
            for name, flag in self._decay_names(self.izodim, self.ifodim):
                if self._decay_read(name, flag, self.iadsorbim):
                    getattr(self, name)[icomp] = Util3d(
                        model,
                        (nlay, nrow, ncol),
                        np.float32,
                        decay[name][icomp],
                        name=name,
                    )

        # mobile components, then immobile components (GWT2DPTU1AR loop
        # ICOMP = 1..NTCOMP); read with U1DREL8 when BAS has DPIN or DPIO
        concim_dtype = MfUsgDpf._hnewim_dtype(model)
        self.concim = [
            Util3d(model, (nlay, nrow, ncol), concim_dtype, value, name="concim")
            for value in concim
        ]

        # Immobile-domain air-water interface adsorption (A-W_ADSORBIM).
        self.iarea_fnim = iarea_fnim
        self.ikawi_fnim = ikawi_fnim
        if self.aw_adsorbim:
            # canonical integer function indices (so write_file emits "1", never
            # "1.0" or a string) and supported-branch check
            self.iarea_fnim = iarea_fnim = self._canon_int(iarea_fnim, "IAREA_FNIM")
            self.ikawi_fnim = ikawi_fnim = self._canon_int(ikawi_fnim, "IKAWI_FNIM")
            self._check_aw_adsorbim_supported(iarea_fnim, ikawi_fnim)
            if mcomp <= 0:
                raise ValueError(
                    "MfUsgDpt: A-W_ADSORBIM is a per-species (Langmuir) option "
                    "and requires active transport (mcomp>0)."
                )
            # RP1 area arrays: IAREA_FNIM==1 reads AMAX; ==4 reads X2/X1/X0.
            if iarea_fnim == 1:
                self.awamaxim = Util3d(
                    model, (nlay, nrow, ncol), np.float32, awamaxim, name="awamaxim"
                )
            elif iarea_fnim == 4:
                self.awarea_x2im = Util3d(
                    model,
                    (nlay, nrow, ncol),
                    np.float32,
                    awarea_x2im,
                    name="awarea_x2im",
                )
                self.awarea_x1im = Util3d(
                    model,
                    (nlay, nrow, ncol),
                    np.float32,
                    awarea_x1im,
                    name="awarea_x1im",
                )
                self.awarea_x0im = Util3d(
                    model,
                    (nlay, nrow, ncol),
                    np.float32,
                    awarea_x0im,
                    name="awarea_x0im",
                )
            # RP2 Langmuir A/B arrays, one pair per mobile species.
            alangawim = self._normalize_species_arrays(alangawim, mcomp, "alangawim")
            blangawim = self._normalize_species_arrays(blangawim, mcomp, "blangawim")
            self.alangawim = [0] * mcomp
            self.blangawim = [0] * mcomp
            for icomp in range(mcomp):
                self.alangawim[icomp] = Util3d(
                    model,
                    (nlay, nrow, ncol),
                    np.float32,
                    alangawim[icomp],
                    name="alangawim",
                )
                self.blangawim[icomp] = Util3d(
                    model,
                    (nlay, nrow, ncol),
                    np.float32,
                    blangawim[icomp],
                    name="blangawim",
                )

        # output units, after every check: a rejected package registers none
        # (with BCT MULTIFILE, IDPTCON is only a flag and is not registered)
        used = {u for p in model.packagelist for u in p.unit_number}
        bct = model.get_package("BCT")
        multifile = bct is not None and "MULTIFILE" in bct.options.split()
        if self.ipakcb is not None and self.ipakcb > 0 and self.ipakcb not in used:
            self.set_cbc_output_file(self.ipakcb, model, filenames[1])
        listing = set(model.lst.unit_number)
        if self.idptcon > 0 and not multifile and self.idptcon not in used | listing:
            # an output already registered on the unit keeps its file type
            binflag = True
            if self.idptcon in model.output_units:
                idx = model.output_units.index(self.idptcon)
                binflag = model.output_binflag[idx]
            model.add_output_file(
                self.idptcon,
                fname=filenames[2],
                extension="cim",
                binflag=binflag,
                package=self._ftype(),
            )

        if add_package:
            self.parent.add_package(self)

    @staticmethod
    def _context_counts(model, who="MfUsgDpt"):
        """(mcomp, iheat, imcomp) of the model, or ValueError.

        GWT2DPTU1AR takes MCOMP, MCOMPT, NTCOMP and IHEAT from the BCT module
        (gwt2dptu1.f 2.8.1:12-14), so DPT needs a BCT package that set the
        model counts, or counts assigned by hand (itrnsp not 0, no BCT)."""
        state, counts = model._transport_context()
        if state == "none":
            raise ValueError(
                f"{who}: DPT needs the component counts of a BCT package; add "
                "a BCT package first (or set itrnsp and the counts by hand)."
            )
        if state == "removed":
            raise ValueError(
                f"{who}: the BCT package was removed; its component counts are "
                "stale. Add a BCT package again."
            )
        if state == "unsynced":
            bct = model.get_package("BCT")
            reason = bct._counts_mismatch() or (
                "it was added without setting the model counts"
            )
            raise ValueError(
                f"{who}: the registered BCT package does not match the model "
                f"component counts ({reason}); build or load the BCT package "
                "with its constructor."
            )
        for name, value in zip(("mcomp", "iheat", "imcomp"), counts):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"{who}: model {name}={value!r} is not an integer")
            if value < 0:
                raise ValueError(f"{who}: model {name}={value} is negative")
        return tuple(int(v) for v in counts)

    @staticmethod
    def _check_supported(model, iheat, imcomp, iadsorbim, izodim, ifodim, aw):
        """Raise NotImplementedError for valid USG-T input that this class
        does not support yet (before any array is created, written or read).
        Line numbers are gwt2dptu1.f of USG-T 2.8.1; the probes are those of
        the O13-A lane, run with the local gfortran builds on macOS."""
        windows = "the Windows executable was not measured"
        if iheat == 1:
            raise NotImplementedError(
                "MfUsgDpt: heat transport (IHEAT=1) is not supported yet. USG-T "
                "reads BULKDIM, a SOIL HEAT CAPACITY array and a TEMPERATURE "
                "array for DPT (gwt2dptu1.f 282, 340-353, 604-606). Probe q1: "
                "the local gfortran builds of 2.8.1 and 2.7.0 on macOS stop "
                "with a segmentation fault after reading DD MASS TRANSFER "
                f"RATE; {windows}."
            )
        if imcomp > 0 and aw:
            raise NotImplementedError(
                "MfUsgDpt: A-W_ADSORBIM with immobile components (IMCOMP>0) is "
                "not supported: USG-T 2.8.1 reads ALANGAWIM and BLANGAWIM of the "
                "immobile components into arrays sized for the mobile species "
                "(dpt2aw_adsorb.f 60, 278). Probe q6, local gfortran builds on "
                "macOS: with 2.8.1 the results of the mobile species change "
                "with the immobile data; 2.7.0 reads the file out of order; "
                f"{windows}."
            )
        for flag, value, kind in (
            ("IZODIM", izodim, "ZODRAWIM"),
            ("IFODIM", ifodim, "FODRAWIM"),
        ):
            if aw and value in (2, 3):
                raise NotImplementedError(
                    f"MfUsgDpt: {flag}={value} with A-W_ADSORBIM is not "
                    "supported: USG-T 2.8.1 uses the air-water decay rates "
                    f"({kind}) of the immobile domain for options 2 and up "
                    "(dpt2aw_adsorb.f 739-741, 759-760), but allocates them "
                    "only for option 4 (gwt2dptu1.f 200-209, 226-235). Probes "
                    "q5 and q5b: the local gfortran builds of 2.8.1 and 2.7.0 "
                    "on macOS stop with a segmentation fault in the first "
                    f"transport step; {windows}."
                )
            if value == 3 and not iadsorbim:
                if flag == "IZODIM":
                    v270 = (
                        "not conclusive with 2.7.0, which also stops with "
                        "IZODIM=1 (control)"
                    )
                else:
                    v270 = "2.7.0 also stops (IFODIM=1 runs)"
                raise NotImplementedError(
                    f"MfUsgDpt: {flag}=3 without adsorption is not supported: "
                    "USG-T reads the decay arrays of option 3 only when "
                    "IADSORBIM>0 (gwt2dptu1.f 439-471, 520-552). Use 1 for "
                    "decay in water. Probe q2, local gfortran builds on macOS: "
                    f"2.8.1 stops with a segmentation fault; {v270}; "
                    f"{windows}."
                )
            if value == 4 and not aw:
                if flag == "IZODIM":
                    v270 = (
                        "not conclusive with 2.7.0, which also stops with "
                        "IZODIM=1 (control)"
                    )
                else:
                    v270 = "2.7.0 runs"
                raise NotImplementedError(
                    f"MfUsgDpt: {flag}=4 without A-W_ADSORBIM is not "
                    "supported: USG-T reads the decay arrays of option 4 (with "
                    f"{kind}) only with A-W_ADSORBIM (gwt2dptu1.f 473-504, "
                    "554-585). Probe q3, local gfortran builds on macOS: "
                    f"2.8.1 stops with a segmentation fault; {v270}; "
                    f"{windows}."
                )

    @staticmethod
    def _sptlrctim_nparent(model):
        """NPARENT of each component (mcomp + imcomp values) when the BCT
        package has CHAINDECAY and SPATIALREACT, so that USG-T reads SPTLRCTIM
        (gwt2dptu1.f 2.8.1:175-177, 369-385); None otherwise."""
        bct = model.get_package("BCT")
        if not (
            bct is not None
            and getattr(bct, "chaindecay", None)
            and getattr(bct, "spatialreact", None)
        ):
            return None
        nparent = getattr(bct, "nparent", None)
        if nparent is None:
            raise ValueError(
                "MfUsgDpt: the BCT package has CHAINDECAY and SPATIALREACT but "
                "no nparent; the sptlrctim arrays cannot be sized."
            )
        return [int(n) for n in nparent]

    @staticmethod
    def _normalize_list(value, n, name, what):
        """Values for n entries: a scalar is used for every entry; a sequence
        needs n entries."""
        if isinstance(value, (int, float, np.integer, np.floating)) and not (
            isinstance(value, bool)
        ):
            return [value] * n
        if isinstance(value, np.ndarray) and value.ndim == 0:
            return [value.item()] * n
        if isinstance(value, (list, tuple, np.ndarray)):
            seq = list(value)
            if len(seq) != n:
                raise ValueError(
                    f"MfUsgDpt: {name} has {len(seq)} entries but needs one per "
                    f"{what} ({n})."
                )
            return seq
        raise ValueError(
            f"MfUsgDpt: {name} must be a number or a sequence of {n} values; got "
            f"{type(value).__name__}."
        )

    @staticmethod
    def _decay_read(name, flag, iadsorbim):
        """Whether USG-T reads the decay array ``name`` (zodrwim, zodrsim,
        zodrawim or the fodr* ones) for the option ``flag`` (IZODIM or
        IFODIM). Option 4, which exists only with A-W_ADSORBIM, reads the
        water, soil and air-water arrays whatever IADSORBIM is (gwt2dptu1.f
        427-504, 508-585)."""
        kind = name[4:-2]
        if kind == "w":
            return flag in (1, 3, 4)
        if kind == "s":
            return (bool(iadsorbim) and flag in (2, 3)) or flag == 4
        return flag == 4

    @staticmethod
    def _decay_names(izodim, ifodim):
        """(decay array name, its option flag) in the USG-T read order."""
        return (
            ("zodrwim", izodim),
            ("zodrsim", izodim),
            ("zodrawim", izodim),
            ("fodrwim", ifodim),
            ("fodrsim", ifodim),
            ("fodrawim", ifodim),
        )

    @classmethod
    def _check_species_lengths(cls, nspec, iadsorbim, izodim, ifodim, **values):
        """A per-species list of an array that USG-T reads needs a value for
        each of the nspec = mcomp + imcomp components (mobile first); a longer
        list is accepted."""
        read = {
            "adsorbim": bool(iadsorbim),
            "flichim": iadsorbim in (2, 3),
        }
        for name in ("zodrwim", "zodrsim", "zodrawim"):
            read[name] = cls._decay_read(name, izodim, iadsorbim)
        for name in ("fodrwim", "fodrsim", "fodrawim"):
            read[name] = cls._decay_read(name, ifodim, iadsorbim)
        for name, value in values.items():
            if read[name] and len(value) < nspec:
                raise ValueError(
                    f"MfUsgDpt: {name} has {len(value)} values but needs one per "
                    f"component (mcomp + imcomp = {nspec}): mobile species first, "
                    "then immobile components."
                )

    @staticmethod
    def _normalize_sptlrctim(value, nparent):
        """SPTLRCTIM values: one entry per component, with nparent[i] values
        for a component with parents. With no parent at all nothing is read,
        so None is accepted."""
        if value is None and not any(nparent):
            return [0] * len(nparent)
        if not isinstance(value, (list, tuple)) or len(value) != len(nparent):
            raise ValueError(
                "MfUsgDpt: sptlrctim needs one entry per component "
                f"(mcomp + imcomp = {len(nparent)}) with BCT CHAINDECAY and "
                f"SPATIALREACT (nparent={nparent}); got {value!r}."
            )
        for icomp, npar in enumerate(nparent):
            entry = value[icomp]
            if npar > 0 and (
                not isinstance(entry, (list, tuple)) or len(entry) != npar
            ):
                raise ValueError(
                    f"MfUsgDpt: sptlrctim of component {icomp + 1} needs a list "
                    f"of nparent={npar} values (one per parent)."
                )
        return list(value)

    @staticmethod
    def _check_imsat(mobilesat, inputsat):
        """MOBILESAT and INPUTSAT both set IMSAT; only one may be built."""
        if mobilesat and inputsat:
            raise ValueError(
                "MfUsgDpt: mobilesat and inputsat both select the immobile "
                "domain saturation (IMSAT); set only one of MOBILESAT or "
                "INPUTSAT."
            )

    def _check_write_arrays(self, mcomp, imcomp, idpf):
        """Check the current A-W_ADSORBIM indices and that every array read
        for the current flags and counts is present; return the canonical
        (IAREA_FNIM, IKAWI_FNIM), or None without A-W_ADSORBIM, and the
        NPARENT read for SPTLRCTIM, or None."""
        aw = None
        if self.aw_adsorbim:
            aw = (
                self._canon_int(self.iarea_fnim, "IAREA_FNIM"),
                self._canon_int(self.ikawi_fnim, "IKAWI_FNIM"),
            )
            self._check_aw_adsorbim_supported(*aw)
            if mcomp <= 0:
                raise ValueError(
                    "MfUsgDpt: A-W_ADSORBIM is a per-species (Langmuir) option "
                    "and requires active transport (mcomp>0)."
                )
        need = []  # (attribute, None for one array or the list length)
        if self.icbndimflg == 0:
            need.append(("icbundim", None))
        if not idpf:
            need.append(("phif", None))
        need.append(("prsityim", None))
        if self.iadsorbim:
            need.append(("bulkdim", None))
        if idpf and self.idispim:
            need.append(("dlim", None))
        if self.sd_mass_tr:
            need.append(("ddtrsd", mcomp))
        else:
            need.append(("ddtr", None))
        if self.inputsat:
            need.append(("sim", None))
        if aw is not None:
            if aw[0] == 1:
                need.append(("awamaxim", None))
            else:
                need += [
                    (n, None) for n in ("awarea_x2im", "awarea_x1im", "awarea_x0im")
                ]
            need += [("alangawim", mcomp), ("blangawim", mcomp)]
        if self.iadsorbim:
            need.append(("adsorbim", mcomp + imcomp))
        if self.iadsorbim == 2 or self.iadsorbim == 3:
            need.append(("flichim", mcomp + imcomp))
        for name, flag in self._decay_names(self.izodim, self.ifodim):
            if self._decay_read(name, flag, self.iadsorbim):
                need.append((name, mcomp + imcomp))
        need.append(("concim", mcomp + imcomp))
        for name, n in need:
            value = getattr(self, name, None)
            if n is None:
                if isinstance(value, Util3d):
                    continue
                what = "a Util3d array"
            else:
                if (
                    isinstance(value, list)
                    and len(value) == n
                    and all(isinstance(v, Util3d) for v in value)
                ):
                    continue
                what = f"a list of {n} Util3d arrays (one per component)"
            got = type(value).__name__
            if isinstance(value, (list, tuple)):
                got += f" of length {len(value)}"
            raise ValueError(
                f"MfUsgDpt: {name} must be {what} for the current flags and "
                f"component counts, got {got}; build the DPT package with "
                "these flags (or assign the arrays) before writing."
            )
        # SPTLRCTIM, as the current BCT package makes USG-T read it
        nparent = self._sptlrctim_nparent(self.parent)
        if nparent is not None:
            value = getattr(self, "sptlrctim", None)
            ok = isinstance(value, list) and len(value) == len(nparent)
            for icomp, npar in enumerate(nparent if ok else []):
                entry = value[icomp]
                if npar > 0 and not (
                    isinstance(entry, list)
                    and len(entry) == npar
                    and all(isinstance(v, Util3d) for v in entry)
                ):
                    ok = False
            if not ok:
                raise ValueError(
                    "MfUsgDpt: sptlrctim must hold, for each of the "
                    f"{len(nparent)} components, a list of nparent Util3d arrays "
                    f"(BCT CHAINDECAY and SPATIALREACT, nparent={nparent}); build "
                    "the DPT package again with the current BCT package."
                )
        return aw, nparent

    @staticmethod
    def _normalize_concim(value, ncomp):
        """CONCIM values for the ncomp = mcomp + imcomp components: a scalar
        is used for every component; a sequence needs ncomp entries."""
        if isinstance(value, (int, float, np.integer, np.floating)) and not (
            isinstance(value, bool)
        ):
            return [value] * ncomp
        if isinstance(value, np.ndarray) and value.ndim == 0:
            return [value.item()] * ncomp
        if isinstance(value, (list, tuple, np.ndarray)):
            seq = list(value)
            if len(seq) != ncomp:
                raise ValueError(
                    f"MfUsgDpt: concim has {len(seq)} entries but needs one per "
                    f"component (mcomp + imcomp = {ncomp}): mobile components "
                    "first, then immobile components."
                )
            return seq
        raise ValueError(
            "MfUsgDpt: concim must be a number or a sequence of "
            f"{ncomp} values; got {type(value).__name__}."
        )

    @staticmethod
    def _canon_int(value, what):
        """Return ``value`` as a canonical ``int`` for an A-W_ADSORBIM function
        index, or raise ``ValueError``. Integer-valued floats (``1.0``) and
        integer strings (``"1"``) are normalized; ``bool``, ``None``,
        non-integral floats (``1.5``), and non-integer strings are rejected -- so
        ``write_file`` emits e.g. ``"1"``, never ``"1.0"`` or a string.
        """
        if isinstance(value, bool):
            raise ValueError(
                f"MfUsgDpt A-W_ADSORBIM {what} must be an integer, not a bool "
                f"({value!r})."
            )
        if isinstance(value, (int, np.integer)):
            return int(value)
        if isinstance(value, (float, np.floating)):
            if float(value).is_integer():
                return int(value)
            raise ValueError(
                f"MfUsgDpt A-W_ADSORBIM {what} must be a whole number; got {value!r}."
            )
        if isinstance(value, str):
            try:
                return int(value.strip())
            except ValueError:
                raise ValueError(
                    f"MfUsgDpt A-W_ADSORBIM {what} must be an integer; got {value!r}."
                )
        raise ValueError(
            f"MfUsgDpt A-W_ADSORBIM {what} must be an integer; got "
            f"{type(value).__name__} {value!r}."
        )

    @staticmethod
    def _normalize_species_arrays(value, mcomp, name):
        """Normalize a per-species A-W_ADSORBIM array input to a list of length
        ``mcomp``: a scalar (Python/NumPy) is broadcast to every species; a
        list/tuple/ndarray must already have length ``mcomp``; ``None`` or a
        wrong length raises a clear ``ValueError`` (never a raw
        ``IndexError``/``TypeError`` in the per-species loop).
        """
        if isinstance(value, bool):
            raise ValueError(
                f"MfUsgDpt A-W_ADSORBIM {name} must be a number or a sequence of "
                f"{mcomp} per-species values, not a bool."
            )
        if isinstance(value, (int, float, np.integer, np.floating)):
            return [value] * mcomp
        # a 0-d ndarray is a scalar; broadcast it (avoid len() on an unsized array)
        if isinstance(value, np.ndarray) and value.ndim == 0:
            return [value.item()] * mcomp
        if value is None:
            raise ValueError(
                f"MfUsgDpt A-W_ADSORBIM {name} is required (a scalar or a "
                f"sequence of {mcomp} per-species values); got None."
            )
        if isinstance(value, (list, tuple, np.ndarray)):
            seq = list(value)
            if len(seq) != mcomp:
                raise ValueError(
                    f"MfUsgDpt A-W_ADSORBIM {name} has {len(seq)} entries but "
                    f"needs one per species (mcomp={mcomp})."
                )
            return seq
        raise ValueError(
            f"MfUsgDpt A-W_ADSORBIM {name} must be a number or a sequence of "
            f"{mcomp} per-species values; got {type(value).__name__}."
        )

    @staticmethod
    def _check_aw_adsorbim_supported(iarea_fnim, ikawi_fnim):
        """Reject A-W_ADSORBIM branches that FloPy does not model, with an
        actionable ``NotImplementedError`` (before any array is written or read,
        so later items are never silently shifted).

        Implemented (array-only, no zone map / scalar constants / tables):
        ``IAREA_FNIM`` in {1 (AMAX), 4 (X2/X1/X0)} and ``IKAWI_FNIM`` in {1, 2}
        (Langmuir A/B arrays per species). The deferred branches read extra
        scalars (``ROG_SIGMA``/``SIGMA_RT``) or a zone map plus tabular functions
        (``IAREA_FNIM==5``, ``IKAWI_FNIM==4``); see ``dpt2aw_adsorb.f``.
        """
        if iarea_fnim not in (1, 4):
            raise NotImplementedError(
                f"MfUsgDpt A-W_ADSORBIM IAREA_FNIM={iarea_fnim} is not supported. "
                "Supported: 1 (AMAX array) and 4 (X2/X1/X0 arrays). IAREA_FNIM=2 "
                "(grain diameter), 3 (ROG_SIGMA*porosity), and 5 (tabular "
                "area-vs-saturation with a zone map) read extra scalars/tables "
                "and are not modeled."
            )
        if ikawi_fnim not in (1, 2):
            raise NotImplementedError(
                f"MfUsgDpt A-W_ADSORBIM IKAWI_FNIM={ikawi_fnim} is not supported. "
                "Supported: 1 and 2 (Langmuir A/B arrays per species). "
                "IKAWI_FNIM=3 (Brusseau, needs the SIGMA_RT scalar) and 4 "
                "(tabular K_AWI-vs-concentration with a zone map) are not "
                "modeled."
            )

    def _write_idpf(self):
        """IDPF of the written model: 1 when a DPF package is registered (the
        name file then lists DPF). ``model.idpf`` must agree with it."""
        model = self.parent
        has_dpf = model.get_package("DPF") is not None
        if bool(model.idpf) != has_dpf:
            if has_dpf:
                reason = "a DPF package is registered but model.idpf is 0"
            else:
                reason = (
                    f"model.idpf={model.idpf} but no DPF package is registered "
                    "(the DPF package was removed, not loaded, or idpf was set "
                    "by hand)"
                )
            raise ValueError(
                f"MfUsgDpt: {reason}. USG-T reads PHIF and the FRAHK, "
                "MOBILESAT and INPUTSAT options only without DPF (gwt2dptu1.f "
                "2.8.1:99, 263); add or remove the DPF package, or set "
                "model.idpf to match."
            )
        if has_dpf:
            used = [
                name
                for name, value in (
                    ("FRAHK", self.frahk),
                    ("MOBILESAT", self.mobilesat),
                    ("INPUTSAT", self.inputsat),
                )
                if value
            ]
            if used:
                raise ValueError(
                    f"MfUsgDpt: option(s) {', '.join(used)} apply only when the "
                    "flow is not dual porosity; USG-T does not read them with "
                    "DPF (gwt2dptu1.f 2.8.1:99)."
                )
        return int(has_dpf)

    def _file_text(self):
        """Validate and build the whole DPT file text (nothing is opened);
        return the text and the warnings to emit when it is written."""
        counts = self._context_counts(self.parent)
        if counts != self._built_counts:
            raise ValueError(
                "MfUsgDpt: the model component counts (mcomp, iheat, imcomp) "
                f"changed from {self._built_counts} to {counts} after this "
                "package was built (for example a BCT package with other counts "
                "replaced it); build the DPT package again."
            )
        mcomp, iheat, imcomp = counts
        # the construction checks again, on the current flags, options and BCT
        self._check_supported(
            self.parent,
            iheat,
            imcomp,
            self.iadsorbim,
            self.izodim,
            self.ifodim,
            self.aw_adsorbim,
        )
        self._check_imsat(self.mobilesat, self.inputsat)
        idpf = self._write_idpf()
        aw, nparent = self._check_write_arrays(mcomp, imcomp, idpf)
        notes = []

        # Item 1: IDPTCB IDPTCON IC_BNDIM_FLG IADSORBIM IDISPIM IZODIM IFODIM,
        # 10 columns each (fixed format reads options from column 71)
        line = (
            f" {self.ipakcb:9d} {self.idptcon:9d} {self.icbndimflg:9d}"
            f" {self.iadsorbim:9d} {self.idispim:9d} {self.izodim:9d}"
            f" {self.ifodim:9d}"
        )
        if not idpf:
            if self.frahk:
                line += " FRAHK"
            if self.mobilesat:
                line += " MOBILESAT"
            if self.inputsat:
                line += " INPUTSAT"
                notes.append(
                    "MfUsgDpt: INPUTSAT: USG-T reads SIM into an array that is not "
                    "allocated yet (gwt2dptu1.f 2.8.1:330 against 362); the local "
                    "builds of USG-T 2.8.1 and 2.7.0 stop with a segmentation fault "
                    "while reading this file"
                )
        # SD_MASS_TR: read in the second option loop (153-154)
        if self.sd_mass_tr:
            line += " SD_MASS_TR"
            notes.append(
                "MfUsgDpt: SD_MASS_TR is USG-T 2.8.1 input: USG-T 2.7.0 does not "
                "read the option and reads DDTTRSD as DDTTR and CONCIM, out of "
                "order and without an error"
            )
        if aw is not None:
            line += f" A-W_ADSORBIM {aw[0]} {aw[1]}"
        if 4 in (self.izodim, self.ifodim):
            stops = []
            if self.ifodim == 4:
                stops.append("with IFODIM=4 (probe q4; IFODIM=1 runs, probe q5_f1)")
            if self.izodim == 4:
                stops.append(
                    "with IZODIM=4 (probe q4), which is not conclusive: it "
                    "also stops with IZODIM=1 (control q5_z1)"
                )
            notes.append(
                "MfUsgDpt: IZODIM/IFODIM=4 (with A-W_ADSORBIM) is USG-T 2.8.1 "
                "input: the local gfortran build of USG-T 2.7.0 on macOS stops "
                f"with a segmentation fault {' and '.join(stops)}; the Windows "
                "executable was not measured"
            )
        entries = [line + "\n"]

        # ICBUNDIM
        if self.icbndimflg == 0:
            entries.append(self.icbundim.get_file_entry())
        # PHIF: IF(IDPF.EQ.0)
        if not idpf:
            entries.append(self.phif.get_file_entry())
        # PRSITYIM
        entries.append(self.prsityim.get_file_entry())
        # BULKDIM: IF(IADSORBIM.NE.0.OR.IHEAT.EQ.1) (heat is not supported)
        if self.iadsorbim:
            entries.append(self.bulkdim.get_file_entry())
        # DLIM: IF(IDPF.NE.0.AND.IDISPIM.NE.0)
        if idpf and self.idispim:
            entries.append(self.dlim.get_file_entry())
        # DDTTR: IF(ISD_MASS_TR.EQ.0) (301)
        if not self.sd_mass_tr:
            entries.append(self.ddtr.get_file_entry())
        # SIM: IDPF=0 and INPUTSAT
        if self.inputsat:
            entries.append(self.sim.get_file_entry())

        # A-W_ADSORBIM RP1: area arrays (read after heat, before the species
        # loop). IAREA_FNIM==1 -> AMAX; ==4 -> X2, X1, X0.
        if aw is not None:
            if aw[0] == 1:
                entries.append(self.awamaxim.get_file_entry())
            else:  # IAREA_FNIM 4 (checked)
                entries.append(self.awarea_x2im.get_file_entry())
                entries.append(self.awarea_x1im.get_file_entry())
                entries.append(self.awarea_x0im.get_file_entry())

        # species loop over every component, mobile then immobile (364-634):
        # SPTLRCTIM, ADSORBIM, FLICHIM, ZODRWIM, ZODRSIM, ZODRAWIM, FODRWIM,
        # FODRSIM, FODRAWIM, DDTTRSD (mobile only), CONCIM
        dtype = np.dtype(MfUsgDpf._hnewim_dtype(self.parent))
        if any(
            np.dtype(u2d.dtype) != dtype
            for u3d in self.concim[: mcomp + imcomp]
            for u2d in u3d.util_2ds
        ):
            active = dtype == np.float64
            notes.append(
                f"MfUsgDpt: concim is stored in {'single' if active else 'double'} "
                f"precision but BAS DPIN/DPIO is {'' if active else 'not '}active "
                f"(USG-T reads it in {'double' if active else 'single'} "
                "precision): written as stored"
            )
        immobile_data = False
        for icomp in range(mcomp + imcomp):
            n_entries = len(entries)
            # SPTLRCTIM: one array per parent (369-385)
            if nparent is not None and nparent[icomp] > 0:
                for arr in self.sptlrctim[icomp]:
                    entries.append(arr.get_file_entry())
            # A-W_ADSORBIM RP2: Langmuir A/B per species, before ADSORBIM
            # (only without immobile components, checked above).
            if aw is not None:
                entries.append(self.alangawim[icomp].get_file_entry())
                entries.append(self.blangawim[icomp].get_file_entry())
            if self.iadsorbim:
                entries.append(self.adsorbim[icomp].get_file_entry())
            if self.iadsorbim == 2 or self.iadsorbim == 3:
                entries.append(self.flichim[icomp].get_file_entry())
            # decay: water, soil, then air-water interface (427-585)
            for name, flag in self._decay_names(self.izodim, self.ifodim):
                if self._decay_read(name, flag, self.iadsorbim):
                    entries.append(getattr(self, name)[icomp].get_file_entry())
            # DDTTRSD: IF(ISD_MASS_TR.EQ.1.AND.ICOMP.LE.MCOMPT) (590-600)
            if self.sd_mass_tr and icomp < mcomp:
                entries.append(self.ddtrsd[icomp].get_file_entry())
            if icomp >= mcomp and len(entries) > n_entries:
                immobile_data = True
            entries.append(self.concim[icomp].get_file_entry())
        if immobile_data:
            notes.append(
                "MfUsgDpt: the per-species data (SPTLRCTIM, ADSORBIM, FLICHIM or "
                "decay arrays) of immobile components is USG-T 2.8.1 input: USG-T "
                "2.7.0 reads only CONCIM for an immobile component, so it reads "
                "this file out of order and without an error"
            )
        self._check_aw_bct()
        self._check_unapplied_decay()
        self._check_idptcon_format()
        return "".join(entries), notes

    def _check_unapplied_decay(self):
        """NotImplementedError for an IZODIM/IFODIM=4 rate that USG-T 2.8.1
        reads and does not apply (water; soil without adsorption) and that is
        not 0 in every cell (checked when writing, after the other checks)."""
        applied = {
            "w": "only with options 1 and 3 (gwt2dptu1.f 2.8.1:1386, 1405)",
            "s": "only with adsorption (gwt2dptu1.f 2.8.1:1335, 1354)",
        }
        for name, flag in self._decay_names(self.izodim, self.ifodim):
            kind = name[4:-2]
            if flag != 4 or kind not in applied or (kind == "s" and self.iadsorbim):
                continue
            for icomp, arr in enumerate(getattr(self, name)):
                if isinstance(arr, Util3d) and np.any(arr.array != 0):
                    option = "IZODIM" if name[0] == "z" else "IFODIM"
                    raise NotImplementedError(
                        f"MfUsgDpt: {name.upper()} of component {icomp + 1} is "
                        f"not 0 with {option}=4. USG-T 2.8.1 reads it "
                        "(gwt2dptu1.f 2.8.1:473-504, 554-585) and does not "
                        f"apply it: it applies this rate {applied[kind]}; with "
                        "the local 2.8.1 build the results did not change with "
                        f"it. Set {name} to 0."
                    )

    def _check_aw_bct(self):
        """NotImplementedError for A-W_ADSORBIM with a BCT package without
        A-W_ADSORB (checked when writing, after the other checks)."""
        bct = self.parent.get_package("BCT")
        if self.aw_adsorbim and bct is not None and not bct.aw_adsorb:
            raise NotImplementedError(
                "MfUsgDpt: A-W_ADSORBIM needs A-W_ADSORB in the BCT package. "
                "USG-T computes the air-water area of the mobile domain for "
                "every node and uses it, with IKAWI_FN, for the immobile "
                "air-water terms (dpt2aw_adsorb.f 2.8.1:355-415, 739-741, "
                "759-761; gwt2dptu1.f 2.8.1:862-863), and allocates those "
                "arrays only with A-W_ADSORB (glo2btnu1.f 2.8.1:111-112). The "
                "local builds of "
                "USG-T 2.8.1 and 2.7.0 stopped (SIGSEGV) with this input, with "
                "IZODIM 0, 1 and 4. Add A-W_ADSORB to the BCT package or remove "
                "A-W_ADSORBIM."
            )

    def _check_idptcon_format(self):
        """ValueError, without BCT MULTIFILE, when IDPTCON is the unit of a
        package of the model or of the listing file, or when the registered
        IDPTCON output has another file type than the one USG-T writes on it
        (binary with DPOUT or DPIO in BAS or without CONC SAVE FORMAT in OC,
        text otherwise)."""
        model = self.parent
        if self.idptcon <= 0:
            return
        bct = model.get_package("BCT")
        if bct is not None and "MULTIFILE" in bct.options.split():
            return
        owners = [
            p.name[0]
            for p in model.packagelist + [model.lst]
            if self.idptcon in p.unit_number
        ]
        if owners:
            raise ValueError(
                f"MfUsgDpt: the IDPTCON unit {self.idptcon} is the unit of the "
                f"{owners[0]} package. Without BCT MULTIFILE, USG-T writes the "
                "immobile domain concentrations on that unit (gwt2dptu1.f "
                "2.8.1:2392, 2590) when the OC saves the concentration, and "
                "then the local builds of USG-T 2.8.1 and 2.7.0 did not end "
                "normally. The check does not look at the OC. Build the DPT "
                "package again with a unit of its own, or with IDPTCON 0 or "
                "less."
            )
        if self.idptcon not in model.output_units:
            return
        bas = model.get_package("BAS6")
        oc = model.get_package("OC")
        # flopy.modflow.ModflowBas has no DPOUT or DPIO and ModflowOc no CONC
        # SAVE FORMAT; without OC there is no CONC SAVE FORMAT either
        binary = bool(
            getattr(bas, "double_out", False)
            or getattr(bas, "double_io", False)
            or getattr(oc, "cspcfm", None) is None
        )
        idx = model.output_units.index(self.idptcon)
        if bool(model.output_binflag[idx]) != binary:
            want = "binary" if binary else "text"
            have = "text" if binary else "binary"
            fname = model.output_fnames[idx]
            raise ValueError(
                f"MfUsgDpt: the IDPTCON unit {self.idptcon} is registered as a "
                f"{have} file, but USG-T writes it as {want} (binary with DPOUT "
                "or DPIO in BAS or without CONC SAVE FORMAT in OC, text "
                "otherwise; gwt2dptu1.f 2.8.1:2422-2430, 2621-2629) and stops on "
                "the other type. Register it with model.add_output_file("
                f"{self.idptcon}, fname={fname!r}, binflag={binary}, "
                "package='DPT')."
            )

    def write_file(self, f=None):
        """
        Write the dpt package file.

        Parameters
        ----------
        f : open file object.
            Default is None, which will result in MfUsg.fn_path being
            opened for writing. A file object is written from its current
            position and is not closed.

        The package is validated on its current flags, options, BCT package
        and arrays, and the whole text is built before the file is opened, so
        a ``ValueError`` or ``NotImplementedError`` leaves an existing file
        (or ``f``) untouched.
        """
        text, notes = self._file_text()
        for note in notes:
            warnings.warn(note, UserWarning, stacklevel=2)
        if f is None:
            with open(self.fn_path, "w") as f_obj:
                f_obj.write(text)
        else:
            f.write(text)

    @classmethod
    def load(cls, f, model, ext_unit_dict=None):
        """
        Load an existing package.

        Parameters
        ----------
        f : filename or file handle
            File to load. A file handle is not closed.
        model : model object
            The model object (of type :class:`flopy.modflow.mf.Modflow`) to
            which this package will be added. Its BCT component counts and
            ``model.idpf`` (set from the name file by ``MfUsg.load``) decide
            which arrays are read.
        ext_unit_dict : dictionary, optional
            If the arrays in the file are specified using EXTERNAL,
            or older style array control records, then `f` should be a file
            handle.  In this case ext_unit_dict is required, which can be
            constructed using the function
            :class:`flopy.utils.mfreadnam.parsenamefile`.

        Returns
        -------
        dpt : MfUsgdpt object

        Examples
        --------

        >>> import flopy
        >>> ml = flopy.mfusg.MfUsg()
        >>> dis = flopy.mfusg.MfUsgDisU.load('SeqDegEg.dis', ml)
        >>> dpt = flopy.mfusg.MfUsgdpt.load('SeqDegEg.dpt', ml)
        """
        msg = (
            "Model object must be of type flopy.mfusg.MfUsg\n"
            f"but received type: {type(model)}."
        )
        assert isinstance(model, MfUsg), msg

        if model.verbose:
            print("loading dpt package file...")

        openfile = not hasattr(f, "read")
        f_obj = open(f) if openfile else f
        try:
            kwargs = cls._load_kwargs(f_obj, model, ext_unit_dict)
        finally:
            if openfile:
                f_obj.close()

        # package unit number, and the name-file entries of the output units
        # (only DATA entries: with BCT MULTIFILE, IDPTCON is only a flag and
        # can be the unit of a package)
        unitnumber = None
        filenames = [None, None, None]
        data_units = []
        package_units = []
        no_entry = []
        if ext_unit_dict is not None:
            unitnumber, filenames[0] = model.get_ext_dict_attr(
                ext_unit_dict, filetype=cls._ftype()
            )
            for idx, unit in ((1, kwargs["ipakcb"]), (2, kwargs["idptcon"])):
                item = ext_unit_dict.get(unit) if unit > 0 else None
                if item is None:
                    if idx == 2 and unit > 0:
                        no_entry.append(unit)
                    continue
                ftype = item.filetype.upper()
                if not ftype.startswith("DATA"):
                    package_units.append(unit)
                    continue
                filenames[idx] = os.path.basename(item.filename)
                data_units.append((unit, filenames[idx], "BINARY" in ftype))
                model.add_pop_key_list(unit)

        known = set(model.output_units)
        dpt = cls(model, unitnumber=unitnumber, filenames=filenames, **kwargs)
        # an IDPTCON unit without a name-file entry stays as it was (USG-T
        # writes fort.NN); the default output is only for a model built in
        # memory
        for unit in no_entry:
            if unit not in known and unit in model.output_units:
                model.remove_output(unit=unit)
        # a package loaded after this one is not known to the constructor
        for unit in package_units:
            if unit in model.output_units:
                model.remove_output(unit=unit)
        # a name-file entry is kept with its name and file type, also with
        # BCT MULTIFILE, where the constructor registers no IDPTCON output
        for unit, fname, binflag in data_units:
            model.add_output_file(
                unit, fname=fname, binflag=binflag, package=cls._ftype()
            )
        return dpt

    @classmethod
    def _load_kwargs(cls, f_obj, model, ext_unit_dict):
        """Read the DPT records in the GWT2DPTU1AR order (gwt2dptu1.f)."""
        mcomp, iheat, imcomp = cls._context_counts(model, "MfUsgDpt.load")
        idpf = model.idpf
        nlay = model.nlay

        # item 1
        line = f_obj.readline()
        while line.startswith("#"):
            line = f_obj.readline()
        # URWORD reads the words in upper case
        t = line.upper().split()
        kwargs = {}

        # item 1a
        vars = {
            "ipakcb": int,
            "idptcon": int,
            "icbndimflg": int,
            "iadsorbim": int,
            "idispim": int,
            "izodim": int,
            "ifodim": int,
        }

        for i, (v, c) in enumerate(vars.items()):
            kwargs[v] = c(t[i].strip())

        # item 1a - FRAHK, MOBILESAT, INPUTSAT are read only without DPF; the
        # last of MOBILESAT and INPUTSAT sets IMSAT (gwt2dptu1.f 2.8.1:99-115)
        kwargs["frahk"] = 0
        kwargs["mobilesat"] = 0
        kwargs["inputsat"] = 0
        if not idpf:
            words = t[len(vars) :]
            kwargs["frahk"] = int("FRAHK" in words)
            imsat = [w for w in words if w in ("MOBILESAT", "INPUTSAT")]
            if imsat:
                kwargs["mobilesat"] = int(imsat[-1] == "MOBILESAT")
                kwargs["inputsat"] = int(imsat[-1] == "INPUTSAT")

        # SD_MASS_TR: second option loop, with or without DPF (153-154)
        kwargs["sd_mass_tr"] = "SD_MASS_TR" in t

        # Immobile-domain air-water interface adsorption (A-W_ADSORBIM): the
        # keyword is followed by IAREA_FNIM and IKAWI_FNIM on the option line
        # (gwt2dptu1.f). Supported array-only branches are read below; the others
        # fail explicitly (before any array) rather than silently shifting reads.
        kwargs["aw_adsorbim"] = False
        if "A-W_ADSORBIM" in t:
            idx = t.index("A-W_ADSORBIM")
            try:
                a_tok, k_tok = t[idx + 1], t[idx + 2]
            except IndexError:
                raise ValueError(
                    "MfUsgDpt: A-W_ADSORBIM must be followed by two integers "
                    "IAREA_FNIM IKAWI_FNIM on the option line."
                )
            iarea_fnim = cls._canon_int(a_tok, "IAREA_FNIM")
            ikawi_fnim = cls._canon_int(k_tok, "IKAWI_FNIM")
            cls._check_aw_adsorbim_supported(iarea_fnim, ikawi_fnim)
            # A-W_ADSORBIM is a per-species option: it needs active transport.
            # Fail here (option line), before any RP1/RP2 array read, so a
            # mcomp<=0 model never hits an EOF/IndexError mid-array.
            if model.mcomp <= 0:
                raise ValueError(
                    "MfUsgDpt: A-W_ADSORBIM requires active transport (mcomp>0) "
                    "to read the per-species Langmuir arrays; model.mcomp="
                    f"{model.mcomp}."
                )
            kwargs["aw_adsorbim"] = True
            kwargs["iarea_fnim"] = iarea_fnim
            kwargs["ikawi_fnim"] = ikawi_fnim

        # unsupported input is rejected before any array is read
        cls._check_supported(
            model,
            iheat,
            imcomp,
            kwargs["iadsorbim"],
            kwargs["izodim"],
            kwargs["ifodim"],
            kwargs["aw_adsorbim"],
        )
        nparent = cls._sptlrctim_nparent(model)

        def read(name, dtype=np.float32, **u1drel8):
            load = MfUsgDpf._load_prop_arrays if u1drel8 else cls._load_prop_arrays
            return load(f_obj, model, nlay, dtype, name, ext_unit_dict, **u1drel8)

        # CONCIM: U1DREL8 by layer in both grids with DPIN or DPIO (binary
        # data only through a negative unit, without the multiplier)
        concim_dtype = MfUsgDpf._hnewim_dtype(model, ext_unit_dict)
        concim_flags = {}
        if concim_dtype == np.float64:
            concim_flags = {
                "binary_multiplier": False,
                "binary_negative_unit_only": True,
            }

        # ICBUNDIM: IF(IC_BNDIM_FLG.EQ.0)
        if kwargs["icbndimflg"] == 0:
            kwargs["icbundim"] = read("icbundim", np.int32)
        # PHIF: IF(IDPF.EQ.0)
        if not idpf:
            kwargs["phif"] = read("phif")
        kwargs["prsityim"] = read("prsityim")
        # BULKDIM: IF(IADSORBIM.NE.0.OR.IHEAT.EQ.1) (heat rejected above)
        if kwargs["iadsorbim"]:
            kwargs["bulkdim"] = read("bulkdim")
        # DLIM: IF(IDPF.NE.0.AND.IDISPIM.NE.0)
        if idpf and kwargs["idispim"]:
            kwargs["dlim"] = read("dlim")
        # DDTTR: IF(ISD_MASS_TR.EQ.0) (301)
        if not kwargs["sd_mass_tr"]:
            kwargs["ddtr"] = read("ddtr")
        # SIM: IF(IDPF.EQ.0) and IMSAT=3
        if kwargs["inputsat"]:
            kwargs["sim"] = read("sim")

        # A-W_ADSORBIM RP1: area arrays (after heat, before the species loop).
        if kwargs["aw_adsorbim"]:
            if kwargs["iarea_fnim"] == 1:
                kwargs["awamaxim"] = read("awamaxim")
            elif kwargs["iarea_fnim"] == 4:
                kwargs["awarea_x2im"] = read("awarea_x2im")
                kwargs["awarea_x1im"] = read("awarea_x1im")
                kwargs["awarea_x0im"] = read("awarea_x0im")

        # species loop over every component, mobile then immobile (364-634)
        decay = cls._decay_names(kwargs["izodim"], kwargs["ifodim"])
        names = ("adsorbim", "flichim") + tuple(name for name, _ in decay)
        species = {name: [0] * (mcomp + imcomp) for name in names}
        alangawim = [0] * mcomp
        blangawim = [0] * mcomp
        ddtrsd = [0] * mcomp
        sptlrctim = [0] * (mcomp + imcomp)
        concim = []
        ads = kwargs["iadsorbim"]

        def read_sptlrctim(icomp):
            # SPTLRCTIM: one array per parent (369-385)
            if nparent is not None and nparent[icomp] > 0:
                sptlrctim[icomp] = [read("sptlrctim") for _ in range(nparent[icomp])]

        for icomp in range(mcomp + imcomp):
            read_sptlrctim(icomp)
            # A-W_ADSORBIM RP2: Langmuir A/B per species, before ADSORBIM
            # (only without immobile components, rejected above).
            if kwargs["aw_adsorbim"]:
                alangawim[icomp] = read("alangawim")
                blangawim[icomp] = read("blangawim")
            if ads:
                species["adsorbim"][icomp] = read("adsorbim")
            if ads == 2 or ads == 3:
                species["flichim"][icomp] = read("flichim")
            # decay: water, soil, then air-water interface (427-585)
            for name, flag in decay:
                if cls._decay_read(name, flag, ads):
                    species[name][icomp] = read(name)
            # DDTTRSD: IF(ISD_MASS_TR.EQ.1.AND.ICOMP.LE.MCOMPT) (590-600)
            if kwargs["sd_mass_tr"] and icomp < mcomp:
                ddtrsd[icomp] = read("ddtrsd")
            concim.append(read("concim", concim_dtype, **concim_flags))

        kwargs.update(species)
        kwargs["concim"] = concim
        if kwargs["sd_mass_tr"]:
            kwargs["ddtrsd"] = ddtrsd
        if nparent is not None:
            kwargs["sptlrctim"] = sptlrctim
        if kwargs["aw_adsorbim"]:
            kwargs["alangawim"] = alangawim
            kwargs["blangawim"] = blangawim
        return kwargs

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
        return "DPT"

    @staticmethod
    def _defaultunit():
        return 158
