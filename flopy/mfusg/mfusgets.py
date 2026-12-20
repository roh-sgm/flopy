"""
mfusgets module.  Contains the MfUsgEts class. Note that the user can access
the MfUsgEts class as `flopy.mfusg.MfUsgEts`.

Implements the Segmented Evapotranspiration (ETS) Package for MODFLOW-USG-T,
as described in the GWT v2.7.0 IO documentation (section: Segmented
Evapotranspiration (ETS) Package Input Instructions).

This is a distinct package from the simpler EVT package (MfUsgEvt).  Key
differences from EVT:

  * NAM file type token is "ETS" (not "EVT").
  * Header format (item 2a): NETSOP IETSCB NPETS NETSEG IESFACTOR
      NETSEG    - number of piecewise-linear segments (>1 adds PXDP/PETM arrays)
      NPETS     - number of named ETS parameters
      IESFACTOR - transport solute removal flag
  * Per-stress-period header (item 5a, when NETSOP==2 or NETSEG>1):
        INETSS INETSR INETSX [INIETS [INSGDF]]
  * Per stress period, (NETSEG-1) pairs of segment arrays are read:
        PXDP - proportional extinction depth at segment intersection
        PETM - ET rate multiplier at segment intersection

References
----------
GWT v2.7.0 IO Doc, pp. 187+, "Segmented Evapotranspiration (ETS) Package".
"""

import numpy as np

from ..modflow.mfparbc import ModflowParBc as mfparbc
from ..pakbase import Package
from ..utils import Transient2d, Util2d
from ..utils.utils_def import get_pak_vals_shape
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
from .mfusgevt import _ini_plan, _ini_values, _ini_warning


def _segment_entry(t2d, kper):
    """File entry of a PXDP or PETM array in a period that reads them
    (INSGDF >= 0, gwf2ets8u1.f :422-449): its data, or, without data of its
    own, the current array (the last given before kper)."""
    flag, entry = t2d.get_kper_entry(kper)
    if flag >= 0:
        return entry
    last = max(k for k in t2d.transient_2ds if k < kper)
    return t2d.transient_2ds[last].get_file_entry()


class MfUsgEts(Package):
    """
    MODFLOW-USG-T Segmented Evapotranspiration (ETS) Package Class.

    Parameters
    ----------
    model : MfUsg
        The model object to which this package will be added.
    netsop : int
        ET option code (NETSOP).
        1 = ET applied to top grid layer only (default).
        2 = ET applied to layer specified by IETS.
        3 = ET applied to highest active cell.
    ipakcb : int or None
        Unit number for cell-by-cell budget output (IETSCB).
        0 or None = no output.
    surf : float or array or dict keyed on kper
        ET surface elevation (ETSS). Default 0.0.
    evtr : float or array or dict keyed on kper
        Maximum ET flux (ETSR). Default 1e-3.
    exdp : float or array or dict keyed on kper
        ET extinction depth (ETSX). Default 1.0.
    ievt : int or array or dict keyed on kper
        Layer indicator (IETS). Used only when netsop==2. Default 1.
        A period without surf, evtr, exdp or ievt data writes INETSS,
        INETSR, INETSX or INIETS = -1 and USG-T reuses the array
        (gwf2ets8u1.f :253-256, :274-277, :325-328, :346-350); a period
        without pxdp or petm data writes INSGDF = -1 and reuses PXDP and
        PETM (:413-418). Load keeps that: a period with a flag < 0 has no data
        for those arrays, so the file is written again with the same reuse.
        With NETSOP=2 see iniets for the count.
    netseg : int
        Number of piecewise-linear segments for the ET rate vs head
        function (NETSEG). 1 = simple (no PXDP/PETM). Default 1.
    npets : int
        Number of named ETS parameters (NPETS). Default 0.
    iesfactor : int
        Transport solute removal flag (IESFACTOR). USG-T reads ESFACTOR when
        it is not 0 (0 = solutes left behind). Written only when a BCT
        package is registered (USG-T reads IESFACTOR only with BCT in the
        name file) or in the manual-count mode (see Notes). Default 0.
    esfactor : float, list or array of MCOMPT values, or None
        Solute removal fraction per component, ESFACTOR(MCOMPT): mobile
        components and temperature (IHEAT=1), not immobile components. A
        scalar is used for every component; a list or array needs exactly
        MCOMPT values. Required when iesfactor is not 0 and transport is
        active (None raises ValueError when the file is written).
    pxdp : list of (float or array or dict keyed on kper) or None
        Proportional extinction depth at each of the (netseg-1) segment
        intersections. Length must equal netseg-1. Default 0.5 for each.
        USG-T reads PXDP and PETM together: a period where any pxdp or petm
        array has data writes INSGDF = 0 and every PXDP and PETM array, the
        ones without data of their own with the current array (the last
        given before the period) (gwf2ets8u1.f :422-449).
    petm : list of (float or array or dict keyed on kper) or None
        ET rate multiplier at each of the (netseg-1) segment intersections.
        Length must equal netseg-1. Default 0.5 for each. See pxdp.
    extension : str
        Filename extension. Default 'ets'.
    unitnumber : int or None
        File unit number. Default uses _defaultunit().
    filenames : str or list of str or None
        Filenames for package and CBC output files.
    iniets : dict {kper: int} or one int per stress period, optional
        INIETS of each stress period, netsop=2 only: >= 0 reads ievt of the
        period, < 0 reuses it (gwf2ets8u1.f :346-350). Load keeps the values
        read: every period on a structured grid, the values < 0 (reuse) on
        an unstructured grid, where INIETS is the size of the ievt array, so
        there iniets only takes values < 0 (a value >= 0 raises ValueError).
        On a structured grid the flow uses NROW*NCOL cells whatever INIETS
        is (:371), but transport applies the ETS term only to the first
        INIETS cells and to none for INIETS <= 0 (gwt2bndsu1.f :3220-3224).
        A period with ievt data and without a value writes NROW*NCOL (the
        array size on an unstructured grid). A period without ievt data and
        without a value writes -1 (a reuse), or, with transport (the
        IESFACTOR field is written, see esfactor), the current ievt again
        with its full count. With transport a negative value, or a
        structured value below NROW*NCOL, gives a warning at write time. A
        negative value in a period with ievt data, a value >= 0 in a period
        without it, or, with transport, a value above NROW*NCOL raises
        ValueError at write time. On a structured grid with netsop=2 the
        IETS layer check of USG-T (gwf2ets8u1.f :357) uses an NLAY that the
        reader does not take from the grid (:192-193), so its value depends
        on the build: the gfortran builds of 2.8.1 and 2.7.0 that were
        measured stop there with a runtime error, another build may run.
        FloPy writes the file without a check (default is None).

    parameters : flopy.modflow.ModflowParBc or dict or None
        ETS array-parameter definitions. Set by :meth:`load` as a parsed
        :class:`~flopy.modflow.ModflowParBc` when ``npets > 0`` and parameters
        are preserved; may also be supplied to author parameters from scratch,
        either as a ``ModflowParBc`` or as an ergonomic mapping
        ``{name: {"parval": ..., "clusters": [(MLTARR, ZONARR[, zones]), ...]}}``
        (time-varying parameters use ``"instances": {instnam: clusters, ...}``).
        When present, the writer emits the parameter definition blocks and
        per-period active-parameter records instead of expanded ETSR arrays.
        See Notes.
    evtr_parm : dict or None
        Per-stress-period active-parameter records for ETSR, keyed by 0-based
        stress period: ``{kper: [(name, instance_or_None), ...]}``. Set by
        :meth:`load`. A period absent from the dict reuses the previous
        period's ETSR (``INETSR < 0``).

    Notes
    -----
    Only the ETSR (max ET rate) array can be parameterized in USG-T
    (``gwf2ets8u1.f``); ETSS/ETSX/IETS/PXDP/PETM are always plain arrays, so a
    parameterized ETS file naturally mixes a parameterized ETSR with
    non-parameterized arrays.

    USG-T reads ``NPETS`` from item 2a and calls ``UPARARRAL`` with ``IN=-1``
    (``parutl7.f``), so -- unlike MODFLOW-2005 ETS -- there is **no** separate
    ``PARAMETER N`` line. The writer puts ``NPETS`` in item 2a and follows it
    with the parameter definition blocks. The loader still tolerates a leading
    ``PARAMETER`` line for back-compatibility.

    Parameter *preservation* (load -> write -> reload with parameter syntax
    intact) and *authoring* from scratch are both supported for ETSR. To author
    from scratch, pass ``parameters`` (a ``ModflowParBc`` or the ergonomic dict
    above) and ``evtr_parm``; ``npets`` and each definition's ``nclu`` are
    auto-computed and the first stress period must activate at least one
    parameter (USG-T cannot reuse an uninitialized ETSR). Supplying ``npets > 0``
    (or an ``evtr_parm`` activation) with no definitions raises ``ValueError``.
    Loading with ``expand_parameters=True`` keeps the older "Expanded valid
    write" behavior (parameters expanded to arrays, ``NPETS=0`` on output).

    Transport items: IESFACTOR and ESFACTOR are written when a BCT package is
    registered in the model (USG-T reads them only with BCT in the name file,
    even with ITRNSP=0), with MCOMPT values. Without BCT the header has four
    integers. If no BCT was ever added and ``model.itrnsp`` is not 0, the
    model counts assigned by hand are used (manual-count mode, for writing
    the package file on its own; such a model is not runnable without BCT).
    The package can be built before BCT: a list of factors is checked when
    the counts are known, and always before the file is opened. Writing
    raises ValueError, before anything is written, if iesfactor is not 0 and
    the BCT package was removed or does not match the model counts, or if a
    value does not fit the 10 columns of the fixed format. On load, null
    values (empty fields between commas, ``r*``) and ``/`` in a free-format
    factor record are not supported and raise ValueError.

    Examples
    --------
    >>> import flopy
    >>> m = flopy.mfusg.MfUsg(structured=False)
    >>> ets = flopy.mfusg.MfUsgEts(m, netsop=1, evtr=1.2e-4, netseg=2,
    ...                             pxdp=[0.5], petm=[0.5])
    """

    def __init__(
        self,
        model,
        netsop=1,
        ipakcb=None,
        surf=0.0,
        evtr=1e-3,
        exdp=1.0,
        ievt=1,
        netseg=1,
        npets=0,
        iesfactor=0,
        esfactor=None,
        pxdp=None,
        petm=None,
        parameters=None,
        evtr_parm=None,
        extension="ets",
        unitnumber=None,
        filenames=None,
        iniets=None,
    ):
        # factors are checked now when the component counts are known; else
        # (no BCT yet, removed or unsynchronized BCT) when the file is written
        if iesfactor != 0 and model._transport_context()[0] in ("bct", "manual"):
            _transport_factors(
                "MfUsgEts esfactor", esfactor, model._transport_mcompt("MfUsgEts")
            )

        if unitnumber is None:
            unitnumber = MfUsgEts._defaultunit()

        filenames = self._prepare_filenames(filenames, 2)
        self.set_cbc_output_file(ipakcb, model, filenames[1])

        super().__init__(
            model,
            extension=extension,
            name=self._ftype(),
            unit_number=unitnumber,
            filenames=filenames[0],
        )

        self._generate_heading()
        self.url = "ets.html"

        self.netsop = netsop
        self.netseg = netseg
        _ini_values(
            model, netsop, iniets, model.nrow_ncol_nlay_nper[3], "iniets", "netsop"
        )
        self.iniets = iniets
        self.npets = npets
        self.iesfactor = iesfactor
        self.esfactor = esfactor

        self.surf = Transient2d(
            model, get_pak_vals_shape(model, surf), np.float32, surf, name="surf"
        )
        self.evtr = Transient2d(
            model, get_pak_vals_shape(model, evtr), np.float32, evtr, name="evtr"
        )
        self.exdp = Transient2d(
            model, get_pak_vals_shape(model, exdp), np.float32, exdp, name="exdp"
        )
        self.ievt = Transient2d(
            model, get_pak_vals_shape(model, ievt), np.int32, ievt, name="ievt"
        )

        # Segment intersection arrays: one Transient2d per intersection
        nseg_int = max(0, netseg - 1)
        if pxdp is None:
            pxdp = [0.5] * nseg_int
        if petm is None:
            petm = [0.5] * nseg_int
        if not isinstance(pxdp, list):
            pxdp = [pxdp] * nseg_int
        if not isinstance(petm, list):
            petm = [petm] * nseg_int

        self.pxdp = [
            Transient2d(
                model,
                get_pak_vals_shape(model, pxdp[i]),
                np.float32,
                pxdp[i],
                name=f"pxdp{i}",
            )
            for i in range(nseg_int)
        ]
        self.petm = [
            Transient2d(
                model,
                get_pak_vals_shape(model, petm[i]),
                np.float32,
                petm[i],
                name=f"petm{i}",
            )
            for i in range(nseg_int)
        ]

        # Preserved MODFLOW array-parameter definitions for ETSR (set by load).
        self.parameters = parameters
        self.evtr_parm = evtr_parm if evtr_parm is not None else {}

        self.np = 0
        self.parent.add_package(self)

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------

    def _ncells(self):
        nrow, ncol, nlay, nper = self.parent.nrow_ncol_nlay_nper
        return nrow * ncol

    # ------------------------------------------------------------------
    # write
    # ------------------------------------------------------------------

    def _resolve_parameters(self):
        """Resolve + validate ETS array parameters for a write.

        Accepts ``self.parameters`` as an ergonomic dict (built into a
        ``ModflowParBc``, Stage 4.6C-D) or an already-parsed ``ModflowParBc``
        (preserved from :meth:`load`). Returns ``(ModflowParBc or None, npets)``
        with ``npets`` auto-computed from the definitions when omitted/0. All
        validation runs before the file is opened, so no partial file is written.
        """
        if self.parameters is None:
            if any(self.evtr_parm.values()):
                raise ValueError(
                    "MfUsgEts.write_file: evtr_parm activates parameters but none "
                    "are defined. Pass parameters={name: {...}} to author ETS "
                    "(ETSR) array parameters from scratch."
                )
            if self.npets:
                raise ValueError(
                    f"MfUsgEts.write_file: npets={self.npets} but no parameters "
                    "are defined; pass parameters={name: {...}} or npets=0."
                )
            return None, 0

        if isinstance(self.parameters, dict):
            bc_parms = build_array_parameter_bc_parms(
                self.parameters, "ets", prefix="MfUsgEts.write_file"
            )
            params = mfparbc(bc_parms)
        else:
            params = self.parameters  # preserved ModflowParBc

        npets = self.npets if self.npets else len(params.bc_parms)
        if npets != len(params.bc_parms):
            raise ValueError(
                f"MfUsgEts.write_file: NPETS ({npets}) must equal the number of "
                f"parameter definitions ({len(params.bc_parms)})."
            )
        self._validate_active_params(params)
        return params, npets

    def _validate_active_params(self, params):
        """Validate ``evtr_parm`` activations against the (canonical) definitions.

        The first stress period must activate (USG-T cannot reuse a previous ETSR
        on period 0); active names must be defined (case-insensitively) with no
        duplicates per period; a time-varying parameter must name an existing
        instance and a static one must not name a non-static instance. Raises
        ``ValueError`` before any file is opened.
        """
        nper = self.parent.nrow_ncol_nlay_nper[3]
        if not self.evtr_parm.get(0):
            raise ValueError(
                "MfUsgEts.write_file: the first stress period must activate ETS "
                "parameters (evtr_parm[0]); USG-T cannot reuse a previous ETSR on "
                "period 0 (INETSR=-1 is invalid as the first parametric period)."
            )
        for kper, recs in self.evtr_parm.items():
            if not 0 <= kper < nper:
                raise ValueError(
                    f"MfUsgEts.write_file: evtr_parm stress period {kper} is out "
                    f"of range 0..{nper - 1}."
                )
            lowered = [name.lower() for name, _ in recs]
            if len(set(lowered)) != len(lowered):
                raise ValueError(
                    f"MfUsgEts.write_file: a parameter is activated more than once "
                    f"in stress period {kper}: {recs}."
                )
            for name, instance in recs:
                pdef = params.bc_parms.get(name.lower())
                if pdef is None:
                    raise ValueError(
                        f"MfUsgEts.write_file: active parameter '{name}' (stress "
                        f"period {kper}) is not defined in parameters."
                    )
                timevarying = pdef[0]["timevarying"]
                pinst = pdef[1]
                if timevarying:
                    if instance is None:
                        raise ValueError(
                            f"MfUsgEts.write_file: parameter '{name}' is "
                            "time-varying (INSTANCES); activation must name an "
                            f"instance (stress period {kper})."
                        )
                    if str(instance).lower() not in pinst:
                        raise ValueError(
                            f"MfUsgEts.write_file: parameter '{name}' has no "
                            f"instance '{instance}' (stress period {kper}); "
                            f"defined instances: {sorted(pinst)}."
                        )
                elif instance is not None and str(instance).lower() != "static":
                    raise ValueError(
                        f"MfUsgEts.write_file: parameter '{name}' is static but is "
                        f"activated with instance '{instance}' (stress period "
                        f"{kper}); use None."
                    )

    def write_file(self, f=None):
        """Write the ETS package file."""
        # Resolve + validate ETS array parameters before opening the file, so a
        # parameterized item 2a is never written without a complete, consistent
        # body and no partial file is produced. ``params`` is a ModflowParBc
        # (built from an ergonomic dict, or the preserved one from load); ``npets``
        # is auto-computed from the definitions when omitted.
        params, npets = self._resolve_parameters()
        preserve = params is not None
        # transport items, checked before the file is opened
        header = self.parent._transport_header()
        factors = None
        if self.iesfactor != 0:
            if header:
                factors = _factor_text(
                    _transport_factors(
                        "MfUsgEts esfactor",
                        self.esfactor,
                        self.parent._transport_mcompt("MfUsgEts"),
                    ),
                    self.parent.free_format_input,
                    "10.6f",
                    "MfUsgEts esfactor",
                )
            elif self.parent._transport_context()[0] == "removed":
                self.parent._transport_mcompt("MfUsgEts")  # raises ValueError
        nrow, ncol, nlay, nper = self.parent.nrow_ncol_nlay_nper
        # INIETS of every period, checked before the file is opened; with
        # transport (header: IESFACTOR is written) the periods without data
        # write IETS again
        if self.netsop == 2:
            values = _ini_values(
                self.parent, self.netsop, self.iniets, nper, "iniets", "netsop"
            )
            plan, low, reuse = _ini_plan(
                self.parent,
                self.ievt,
                values,
                nper,
                header,
                "INIETS",
                "IETS(MXNDETS), MXNDETS = NODLAY(1), gwf2ets8u1.f :98, :144; "
                "DO L=1,INIETS, gwt2bndsu1.f :3220-3225",
            )
            if low or reuse:
                _ini_warning(
                    "MfUsgEts",
                    "iniets",
                    "INIETS",
                    "IETS",
                    "gwt2bndsu1.f :3220-3224",
                    low,
                    reuse,
                    nrow * ncol if self.parent.structured else None,
                )
        close_on_exit = f is None
        if f is None:
            f = open(self.fn_path, "w")

        # Item 1 - heading
        f.write(f"{self.heading}\n")

        # Item 2a - NETSOP IETSCB NPETS NETSEG [IESFACTOR with BCT]
        f.write(f"{self.netsop:10d}{self.ipakcb:10d}{npets:10d}{self.netseg:10d}")
        if header:
            f.write(f"{self.iesfactor:10d}")
        f.write("\n")

        # Item 2b - MXNDETS (unstructured + NETSOP==2 only)
        if not self.parent.structured and self.netsop == 2:
            mxndets = max(u2d.array.size for _, u2d in self.ievt.transient_2ds.items())
            f.write(f"{mxndets:10d}\n")

        # Item 2c - ESFACTOR(MCOMPT) (BCT and IESFACTOR /= 0)
        if factors is not None:
            f.write(factors)

        # Items 3-4: ETS parameter definitions (preserved from load or authored)
        if preserve:
            write_array_parameter_defs(f, params)

        nseg_int = max(0, self.netseg - 1)
        use_5a = (self.netsop == 2) or (self.netseg > 1)

        # Prepare 1-based layer indices for IEVT output
        if self.netsop == 2:
            ievt_out = {
                kper: u2d.array + 1 for kper, u2d in self.ievt.transient_2ds.items()
            }
            ievt_t2d = Transient2d(
                self.parent,
                self.ievt.shape,
                self.ievt.dtype,
                ievt_out,
                self.ievt.name,
            )

        for n in range(nper):
            insurf, surf_str = self.surf.get_kper_entry(n)
            if preserve:
                # ETSR is defined by active parameters: INETSR = count (>=1),
                # or -1 to reuse the previous period.
                recs = self.evtr_parm.get(n)
                inevtr = len(recs) if recs else -1
                evtr_str = None
            else:
                inevtr, evtr_str = self.evtr.get_kper_entry(n)
            inexdp, exdp_str = self.exdp.get_kper_entry(n)

            inievt = -1
            insgdf = -1
            ievt_str = None

            if self.netsop == 2:
                # the count of the plan, and IETS written again with transport
                inievt, src = plan[n]
                if src is not None:
                    ievt_str = ievt_t2d.get_kper_entry(src)[1]

            if nseg_int > 0:
                # insgdf >= 0 if any PXDP or PETM has data this period
                flags = [t.get_kper_entry(n)[0] for t in self.pxdp + self.petm]
                insgdf = 0 if any(v >= 0 for v in flags) else -1

            comment = f"ETS dataset 5 for stress period {n + 1}"
            if use_5a:
                # Item 5a: INETSS INETSR INETSX INIETS INSGDF
                f.write(
                    f"{insurf:10d}{inevtr:10d}{inexdp:10d}"
                    f"{inievt:10d}{insgdf:10d} #{comment}\n"
                )
            else:
                # Item 5b: INETSS INETSR INETSX
                f.write(f"{insurf:10d}{inevtr:10d}{inexdp:10d} #{comment}\n")

            if insurf >= 0:
                f.write(surf_str)
            if inevtr >= 0:
                if preserve:
                    # active-parameter records replace the ETSR array
                    write_active_array_parameters(f, self.evtr_parm[n])
                else:
                    f.write(evtr_str)
            if inexdp >= 0:
                f.write(exdp_str)
            if self.netsop == 2 and inievt >= 0:
                f.write(ievt_str)

            # (NETSEG-1) repetitions of PXDP + PETM
            if nseg_int > 0 and insgdf >= 0:
                for i in range(nseg_int):
                    f.write(_segment_entry(self.pxdp[i], n))
                    f.write(_segment_entry(self.petm[i], n))

        if close_on_exit:
            f.close()

    # ------------------------------------------------------------------
    # load
    # ------------------------------------------------------------------

    @classmethod
    def load(cls, f, model, nper=None, ext_unit_dict=None, expand_parameters=False):
        """
        Load an existing ETS package file.

        Parameters
        ----------
        f : str or file handle
            ETS file to load.
        model : MfUsg
            Model to which the package will be added.
        nper : int or None
            Number of stress periods (obtained from model if None).
        ext_unit_dict : dict or None
            External unit dictionary from parsenamefile.
        expand_parameters : bool
            When ``False`` (default) and the file is parameterized
            (``NPETS > 0``), the ETSR array parameters are *preserved*: the
            returned package keeps ``npets`` and writes the parameter syntax
            back. When ``True``, parameters are expanded to concrete ETSR
            arrays and the package writes ``NPETS=0`` (the older "Expanded
            valid write" behavior).

        Returns
        -------
        MfUsgEts
        """
        if model.verbose:
            print("loading ets package file...")

        openfile = not hasattr(f, "read")
        if openfile:
            filename = f
            f = open(filename, "r")

        # --- Skip comment lines (item 0) ---
        while True:
            line = f.readline()
            if line[0] != "#":
                break

        # --- Item 1: optional PARAMETER NPETS line ---
        npets = 0
        if "parameter" in line.lower():
            raw = line.strip().split()
            npets = int(raw[1])
            if npets > 0 and model.verbose:
                print(f"  Parameters detected. NPETS = {npets}")
            line = f.readline()

        # --- Item 2a: NETSOP IETSCB NPETS NETSEG [IESFACTOR with BCT] ---
        header = model._transport_header()
        if model.free_format_input:
            t = line.strip().split()
        else:  # FORMAT(5I10) with BCT, (4I10) without
            t = [str(v) for v in _fixed_ints(line, 5 if header else 4, "MfUsgEts")]
        netsop = int(t[0])
        ipakcb = int(t[1])
        if npets == 0 and len(t) >= 3:
            npets = int(t[2])
        netseg = int(t[3]) if len(t) >= 4 else 1
        iesfactor = int(t[4]) if header and len(t) >= 5 else 0

        # --- Item 2b: MXNDETS (unstructured + NETSOP==2 only) ---
        if not model.structured and netsop == 2:
            f.readline()  # read and discard; value not needed after load

        # --- Item 2c: ESFACTOR(MCOMPT) (BCT and IESFACTOR /= 0) ---
        esfactor = None
        if header and iesfactor != 0:
            try:
                mcompt = model._transport_mcompt("MfUsgEts.load")
                read = (
                    _read_free_values if model.free_format_input else _read_fixed_values
                )
                esfactor = read(f, mcompt, "MfUsgEts.load ESFACTOR")
            except ValueError:
                if openfile:
                    f.close()
                raise

        # --- Items 3 & 4: parameter definitions ---
        pak_parms = None
        if npets > 0:
            pak_parms = mfparbc.loadarray(f, npets, model.verbose)

        # --- Stress period setup ---
        if nper is None:
            nrow, ncol, nlay, nper = model.get_nrow_ncol_nlay_nper()
        else:
            nrow, ncol, nlay, _ = model.get_nrow_ncol_nlay_nper()

        nseg_int = max(0, netseg - 1)
        use_5a = (netsop == 2) or (netseg > 1)

        # Base array shape (updated per stress period for unstructured grids)
        if not model.structured:
            u2d_shape = (1, ncol[0])
        else:
            u2d_shape = (nrow, ncol)

        surf_d, evtr_d, exdp_d, ievt_d = {}, {}, {}, {}
        evtr_parm_d = {}
        pxdp_d = [{} for _ in range(nseg_int)]
        petm_d = [{} for _ in range(nseg_int)]

        cur_surf = cur_evtr = cur_exdp = cur_ievt = []
        # NETSOP=2: the INIETS read in every period
        iniets_read = {}
        cur_pxdp = [[] for _ in range(nseg_int)]
        cur_petm = [[] for _ in range(nseg_int)]

        for iper in range(nper):
            line = f.readline()
            # strip inline comments before parsing
            t = line.split("#")[0].strip().split()

            insurf = int(t[0])
            inevtr = int(t[1])
            inexdp = int(t[2])
            inievt = -1
            insgdf = -1

            if use_5a:
                if len(t) >= 4:
                    inievt = int(t[3])
                if len(t) >= 5:
                    insgdf = int(t[4])

            if netsop == 2:
                iniets_read[iper] = inievt
            # Adjust shape for unstructured grids: NIETS changes only when
            # INIETS >= 0 (gwf2ets8u1.f :250)
            if not model.structured:
                if netsop == 2 and inievt >= 0:
                    u2d_shape = (1, inievt)
                elif netsop != 2:
                    u2d_shape = (1, ncol[0])

            # Item 6 / 13 - ETSS
            if insurf >= 0:
                if model.verbose:
                    print(f"   loading surf stress period {iper + 1:3d}...")
                cur_surf = Util2d.load(
                    f, model, u2d_shape, np.float32, "surf", ext_unit_dict
                )
                # a period that reuses an array (flag < 0) has no data
                surf_d[iper] = cur_surf

            # Item 7 / 14 - ETSR
            if inevtr >= 0:
                if pak_parms is None or npets == 0:
                    if model.verbose:
                        print(f"   loading evtr stress period {iper + 1:3d}...")
                    cur_evtr = Util2d.load(
                        f, model, u2d_shape, np.float32, "evtr", ext_unit_dict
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
                    cur_evtr = mfparbc.parameter_bcfill(
                        model, u2d_shape, parm_dict, pak_parms
                    )
                evtr_d[iper] = cur_evtr

            # Item 9 / 16 - ETSX
            if inexdp >= 0:
                if model.verbose:
                    print(f"   loading exdp stress period {iper + 1:3d}...")
                cur_exdp = Util2d.load(
                    f, model, u2d_shape, np.float32, "exdp", ext_unit_dict
                )
                exdp_d[iper] = cur_exdp

            # Item 10 / 17 - IETS (NETSOP==2 only)
            if netsop == 2 and inievt >= 0:
                if model.verbose:
                    print(f"   loading ievt stress period {iper + 1:3d}...")
                t_ievt = Util2d.load(
                    f, model, u2d_shape, np.int32, "ievt", ext_unit_dict
                )
                cur_ievt = Util2d(model, u2d_shape, np.int32, t_ievt.array - 1, "ievt")
                ievt_d[iper] = cur_ievt

            # Items 11-12 / 18-19 - PXDP + PETM for each segment intersection
            if nseg_int > 0 and insgdf >= 0:
                for i in range(nseg_int):
                    if model.verbose:
                        print(f"   loading pxdp seg {i} stress period {iper + 1:3d}...")
                    cur_pxdp[i] = Util2d.load(
                        f, model, u2d_shape, np.float32, f"pxdp{i}", ext_unit_dict
                    )
                    if model.verbose:
                        print(f"   loading petm seg {i} stress period {iper + 1:3d}...")
                    cur_petm[i] = Util2d.load(
                        f, model, u2d_shape, np.float32, f"petm{i}", ext_unit_dict
                    )
                    pxdp_d[i][iper] = cur_pxdp[i]
                    petm_d[i][iper] = cur_petm[i]

        if openfile:
            f.close()

        # Resolve unit number from ext_unit_dict
        unitnumber = None
        filenames = [None, None]
        if ext_unit_dict is not None:
            unitnumber, filenames[0] = model.get_ext_dict_attr(
                ext_unit_dict, filetype=cls._ftype()
            )
            _, filenames[1] = model.get_ext_dict_attr(ext_unit_dict, unit=ipakcb)

        # If the file is parameterized, either preserve the parameter syntax
        # (default) or expand it to concrete ETSR arrays (expand_parameters).
        if pak_parms is not None and not expand_parameters:
            npets_out = npets
            parameters = pak_parms
            evtr_parm = evtr_parm_d
        else:
            npets_out = 0 if pak_parms is not None else npets
            parameters = None
            evtr_parm = None

        # iniets: every period on a structured grid; on DISU only the reuse
        # (INIETS < 0), the other counts come from the ievt arrays
        iniets = None
        if netsop == 2 and model.structured:
            iniets = iniets_read
        elif netsop == 2:
            iniets = {k: n for k, n in iniets_read.items() if n < 0} or None

        return cls(
            model,
            netsop=netsop,
            ipakcb=ipakcb,
            surf=surf_d,
            evtr=evtr_d,
            exdp=exdp_d,
            ievt=ievt_d if netsop == 2 else 1,
            netseg=netseg,
            npets=npets_out,
            iesfactor=iesfactor,
            esfactor=esfactor,
            pxdp=pxdp_d if nseg_int > 0 else None,
            petm=petm_d if nseg_int > 0 else None,
            parameters=parameters,
            evtr_parm=evtr_parm,
            unitnumber=unitnumber,
            filenames=filenames,
            iniets=iniets,
        )

    # ------------------------------------------------------------------
    # class metadata
    # ------------------------------------------------------------------

    @staticmethod
    def _ftype():
        return "ETS"

    @staticmethod
    def _defaultunit():
        return 20
