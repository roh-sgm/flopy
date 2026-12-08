"""
mfusgevt module.  Contains the MfUsgEvt class. Note that the user can access
the MfUsgEvt class as `flopy.mfusg.MfUsgEvt`.

"""

import warnings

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
from .mfusgrch import _period_flags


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
    iznevt : float of array (mcomp) (default is 1.0)
        array of zonal indices for applying a PET time series to zones.
        This PET input is independent of the stress period input, which
        is ignored when the zonal time series are provided.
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

        self.mxetzones = int(mxetzones) if mxetzones else 0
        if self.mxetzones > 0:
            raise NotImplementedError(
                "EVT ETS zonal time-series ('ETS MXZNEVT') is not supported by "
                "MfUsgEvt. It is a dynamic, ATS-coupled execution mode, not "
                "static array I/O (gwf2evt8u1.f): (1) it requires adaptive "
                "time-stepping -- the Fortran STOPs when IATS==0; (2) the ET "
                "rates come from a separate external ETS time-series file "
                "(unit IUETS) read progressively during the run, one "
                "'Tstart Tend Factor Ets(1..MXZNEVT)' record at a time as the "
                "simulation time reaches Tend; (3) IETSOPT=1 means the "
                "time-series SUPERSEDES the array EVTR -- EVTR is recomputed each "
                "step as etsevt(IZNEVT(n))*AREA*Factor, so it is not a "
                "preservable array; and (4) per stress period an 'INEVTZONES' "
                "flag (re)reads the IZNEVT zone-index array. FloPy models static "
                "EVT I/O only; remove the ETS option (deferred -- Stage 4.6F-B)."
            )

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

        # self.inznevt = [inznevt]*nper
        # self.iznevt = iznevt
        # iznevt_u2d_shape = get_pak_vals_shape(model, iznevt)
        # self.iznevt = Transient2d(model, iznevt_u2d_shape,
        # np.int32, iznevt, name="iznevt")

        # NPEVT array parameters (preserved from load, or authored from scratch).
        # Like ETS, EVT parameterizes only the EVTR (max ET-rate) array via the
        # MODFLOW array-parameter machinery (UPARARRAL/UPARARRRP/UPARARRSUB2,
        # PARTYP='EVT'); evtr_parm holds the per-SP active-parameter records.
        self.npevt = npevt
        self.parameters = parameters
        self.evtr_parm = evtr_parm if evtr_parm is not None else {}
        self.np = 0
        self.parent.add_package(self)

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
        # INIEVT of every period, checked before the file is opened; with
        # transport (header: IETFACTOR is written) the periods without data
        # write IEVT again
        if self.nevtop == 2:
            values = _ini_values(
                self.parent, self.nevtop, self.inievt, nper, "inievt", "nevtop"
            )
            plan, low, reuse = _ini_plan(
                self.parent,
                self.ievt,
                values,
                nper,
                header,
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
            # if self.inznevt[n] > 0:
            #     f_evt.write(f"INEVTZONES {self.inznevt[n]:10d}\n")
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

            # if self.inznevt[n] > 0:
            #     iznevt = self.iznevt.get_kper_entry(n)
            #     f_evt.write(iznevt)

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

        # Options. ETS zonal time-series is a dynamic ATS-coupled execution mode
        # (external IUETS time-series superseding the EVTR array), not static I/O;
        # fail here, before reading any stress-period data, so nothing is parsed
        # partially (see __init__ and Stage 4.6F-B for the full spec).
        mxetzones = 0
        if any(tok.upper() == "ETS" for tok in t):
            if openfile:
                f.close()
            raise NotImplementedError(
                "MfUsgEvt.load: EVT ETS zonal time-series ('ETS MXZNEVT') is not "
                "supported -- it is an ATS-coupled dynamic mode reading an "
                "external time-series file (IUETS) that supersedes the EVTR "
                "array; FloPy models static EVT I/O only (deferred, Stage "
                "4.6F-B)."
            )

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
        # iznevt = {}
        current_surf = []
        current_evtr = []
        current_exdp = []
        current_ievt = []
        current_iznevt = []
        # NEVTOP=2: the INIEVT read in every period
        inievt_read = {}
        # inznevt = [0] * nper
        for iper in range(nper):
            line = f.readline()
            t = line.strip().split()
            # The per-SP INEVTZONES flag belongs to the ETS zonal time-series
            # mode (it (re)reads the IZNEVT zone-index array and drives the
            # external ETS file). That mode is not modeled; fail explicitly here
            # rather than mis-parsing the header (deferred, Stage 4.6F-B).
            if any(tok.upper() == "INEVTZONES" for tok in t):
                if openfile:
                    f.close()
                raise NotImplementedError(
                    "MfUsgEvt.load: the per-stress-period 'INEVTZONES' flag is "
                    "part of the EVT ETS zonal time-series mode (IZNEVT zone "
                    "array + external ETS file), which is not supported -- FloPy "
                    "models static EVT I/O only (deferred, Stage 4.6F-B)."
                )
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
                    parm_dict = {
                        name.lower(): (inst if inst else "static")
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
            # if inznevt[iper] > 0:
            #     if model.verbose:
            #         print(f"   loading iznevt stress period {iper + 1:3d}...")
            #     current_iznevt = Util2d.load(f, model,
            #     (inznevt[iper],), np.int32, "iznevt", ext_unit_dict)
            # iznevt[iper] = current_iznevt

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
        # args["inznevt"] = inznevt
        # args["iznevt"] = iznevt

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
