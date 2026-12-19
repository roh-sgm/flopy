"""
mfbas module.  Contains the ModflowBas class. Note that the user can access
the ModflowBas class as `flopy.modflow.ModflowBas`.

Additional information for this MODFLOW package can be found at the `Online
MODFLOW Guide
<https://water.usgs.gov/ogw/modflow/MODFLOW-2005-Guide/bas6.html>`_.

"""

import re
from warnings import warn

import numpy as np

from ..pakbase import Package
from ..utils import Util2d, Util3d
from ..utils.binaryfile import BinaryHeader


class MfUsgBas(Package):
    """
    MODFLOW Basic Package Class.

    Parameters
    ----------
    model : model object
        The model object (of type :class:`flopy.modflow.mf.Modflow`) to which
        this package will be added.
    ibound : array of ints, optional
        The ibound array (the default is 1).
    strt : array of floats, optional
        An array of starting heads (the default is 1.0). Stored as float32,
        or as float64 when double_prec (DPIN) or double_io (DPIO) is set:
        USG-T then reads STRT in double precision (U2DREL8/U1DREL8,
        gwf2basu1.f :236, :331). See Notes.
    ifrefm : bool, optional
        Indication if data should be read using free format (the default is
        True).
    ixsec : bool, optional
        Indication of whether model is cross sectional or not (the default is
        False).
    ichflg : bool, optional
        Flag indicating that flows between constant head cells should be
        calculated (the default is False).
    richards: bool, optional
        Flag indicating that Richards equation is being solved (the default
        is False). This is equivalent to using laytyp=5 in the LPF package.
    stoper : float
        percent discrepancy that is compared to the budget percent discrepancy
        continue when the solver convergence criteria are not met.  Execution
        will unless the budget percent discrepancy is greater than stoper
        (default is None). MODFLOW-2005 only
    hnoflo : float
        Head value assigned to inactive cells (default is -999.99).
    extension : str, optional
        File extension (default is 'bas').
    unitnumber : int, optional
        FORTRAN unit number for this package (default is None).
    filenames : str or list of str
        Filenames to use for the package. If filenames=None the package name
        will be created using the model name and package extension. If a single
        string is passed the package name will be set to the string.
        Default is None.

    Attributes
    ----------
    heading : str
        Text string written to top of package input file.
    options : list of str
        Can be either or a combination of XSECTION, CHTOCH or FREE.
    ifrefm : bool
        Indicates whether or not packages will be written as free format.

    Methods
    -------

    See Also
    --------

    Notes
    -----
    With DPIN or DPIO, starting heads are written with 17 significant
    digits. CONSTANT values and array multipliers are read as REAL (single
    precision): a value that is not exact in single precision is written
    as an array, and ``how="constant"`` with such a value raises
    ValueError before the file is opened.

    With DPIN or DPIO, a layer with ``format.binary = True`` is written as
    a REAL*8 record (52-byte header) to the file named as the layer's
    Util2d external file (``strt_layer_<k>.ref`` by default, in model_ws
    or external_path; an existing file of that name is overwritten), read
    through a negative unit registered as DATA(BINARY), with the
    multiplier applied to the values (U1DREL8 does not apply it to binary
    records). With DPIN or DPIO, an unstructured binary STRT is loaded only
    from a negative unit and without the multiplier, as U1DREL8 reads it.

    On an unstructured grid without DPIN and DPIO, a layer with
    ``format.binary = True`` is written as a REAL*4 record with the 44-byte
    header Util2d writes, to the same file, through a negative unit
    registered as DATA(BINARY) and with the multiplier applied to the
    values (U1DREL does not apply it; the record has multiplier 1). In
    fixed format the control record is the one Util2d writes. In both
    precisions, ``how`` set to ``"external"`` or ``"openclose"`` on such a
    layer is not used and a UserWarning says so (not when the model has
    an ``external_path``): USG-T reads binary data there only through a
    negative unit.

    Changes in loading an unstructured STRT without DPIN and DPIO, to read
    it as U1DREL does: (1) binary data on a negative unit is loaded without
    the multiplier, with a UserWarning that names it when it is not 1;
    (2) binary data on a positive unit and ``OPEN/CLOSE ... (BINARY)`` raise
    ValueError. This includes the free-format files that earlier FloPy
    versions wrote for a binary layer loaded from a DISU model. The message
    says how to make the file loadable: write the control record of the
    layer as ``EXTERNAL -u 1.0 (BINARY) -1`` (fixed format: LOCAT -u in
    columns 1-10, I10, and multiplier 1 in columns 11-20, F10.0) and have
    ``DATA(BINARY) u <file>`` in the name file, u being a unit not used
    there or the unit of an entry the name file already has for the file,
    made DATA(BINARY); and that
    ``flopy.utils.Util2d.load_bin((1, n), <file>, np.float32,
    bintype="head")[1]`` returns the values in the file.

    With DPIN or DPIO, and on an unstructured grid also without them, the
    DATA(BINARY) entries are kept from one write to the next (same units);
    on a structured grid in fixed format without DPIN and DPIO, Util2d
    gives a binary layer a new unit on every write, as without this
    package. The package removes the entries it registered when a layer
    is no longer written that way (DPIN and DPIO off, or the layer as
    text).
    If the model already has an entry with the file name of a layer (for
    example added with ``model.add_external``), its unit is used, as
    DATA(BINARY) while the layer is written as binary by the package, and
    the entry is given back to its type when the layer is no longer
    written that way; the package never removes it. In fixed format, a binary
    layer of a structured grid written in single precision (DPIN and DPIO
    off) gets its own entry from Util2d, which replaces any entry with the
    same file name, also one added by the user; the package then takes
    that entry as its own.
    Limits: an entry Util2d made for a layer, in free or fixed format and
    with or without DPIN (a layer written before as external text, or the
    first fixed-format binary write without DPIN and DPIO), is not taken
    as the package's own: a binary layer written later by the package (on
    an unstructured grid, and on a structured grid with DPIN or DPIO) uses
    its unit as DATA(BINARY), and when the layer is then written another
    way the entry is given back as it was (type and unit) and stays in
    the name file, unused, as without this package. An entry the user
    adds again with the same file name and unit as one the package made
    is taken as the package's own and removed with it.
    The entries belong to the
    package object: replacing BAS6 with a new MfUsgBas after a write with
    a binary layer leaves the old entries in the name file; remove them
    with ``model.remove_external(fname=...)`` or ``unit=...``.

    Limits: with XSECTION (structured grid) and NLAY > 1, USG-T reads
    IBOUND and STRT as one NLAY x NCOL array (gwf2basu1.f :177-183, :217),
    while the package writes one record per layer, which USG-T does not
    read (a CONSTANT record of STRT is taken as the value of every layer),
    and does not load the one-array form. Without DPIN and DPIO, a binary
    STRT record with the 52-byte REAL*8 header and REAL*4 values is read
    wrong without an error, by USG-T and by this package.

    When the stored precision does not match the options (for example
    DPIN set after the package was built, or float64 values without DPIN
    and DPIO), write_file writes a copy in the precision USG-T reads and
    warns (UserWarning); the stored array is not changed. This differs
    from HNEWIM of MfUsgDpf, which is rejected in that case: STRT belongs to
    the package that holds the option, and the copy is exact (single to
    double precision) or is what USG-T reads anyway (double to single).

    Examples
    --------

    >>> import flopy
    >>> m = flopy.modflow.Modflow()
    >>> bas = flopy.modflow.ModflowBas(m)

    """

    @staticmethod
    def _ftype():
        return "BAS6"

    @staticmethod
    def _defaultunit():
        return 13

    def __init__(
        self,
        model,
        ibound=1,
        strt=1.0,
        ifrefm=True,
        ixsec=False,
        ichflg=False,
        stoper=None,
        iprintfv=False,
        iprinttime=False,
        structured=True,
        converge=False,
        richards=False,
        richards_hp=False,
        double_prec=False,
        double_out=False,
        double_io=False,
        ihm=False,
        iuihm=0,
        sy_all=False,
        ishowp=False,
        hnoflo=-999.99,
        extension="bas",
        unitnumber=None,
        filenames=None,
    ):
        if unitnumber is None:
            unitnumber = MfUsgBas._defaultunit()

        # call base package constructor
        super().__init__(
            model,
            extension=extension,
            name=self._ftype(),
            unit_number=unitnumber,
            filenames=self._prepare_filenames(filenames),
        )

        self.url = "bas6.html"

        self.structured = False
        if structured:
            self.structured = True

        nrow, ncol, nlay, nper = self.parent.nrow_ncol_nlay_nper
        self.ibound = Util3d(
            model,
            (nlay, nrow, ncol),
            np.int32,
            ibound,
            name="ibound",
            locat=self.unit_number[0],
        )
        self.strt = Util3d(
            model,
            (nlay, nrow, ncol),
            np.float64 if (double_prec or double_io) else np.float32,
            strt,
            name="strt",
            locat=self.unit_number[0],
        )
        self._generate_heading()
        self.options = ""
        self.ixsec = ixsec
        self.ichflg = ichflg
        self.iprintfv = iprintfv
        self.iprinttime = iprinttime
        self.converge = converge
        # RICHARDS_HP is a Richards variant with pressure-head initial values;
        # it implies Richards mode for dependent packages (BCF/LPF LAYTYP=5).
        self.richards_hp = richards_hp
        self.richards = richards or richards_hp
        self.double_prec = double_prec
        self.double_out = double_out
        self.double_io = double_io
        # file name -> unit of the name-file entries made for STRT layers
        self._strt_externals = {}
        # file name -> (unit, binflag, output) of an entry made elsewhere
        # (Util2d, the user) that a binary layer uses as DATA(BINARY)
        self._strt_adopted = {}
        self.ihm = ihm
        self.iuihm = iuihm
        self.sy_all = sy_all
        self.ishowp = ishowp
        self.stoper = stoper
        model.free_format_input = ifrefm
        self.hnoflo = hnoflo
        self.parent.add_package(self)
        return

    @property
    def ifrefm(self):
        return self.parent.free_format_input

    def __setattr__(self, key, value):
        if key == "ifrefm":
            self.parent.free_format_input = value
        else:
            super().__setattr__(key, value)

    def check(self, f=None, verbose=True, level=1, checktype=None):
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

        Examples
        --------

        >>> import flopy
        >>> m = flopy.modflow.Modflow.load('model.nam')
        >>> m.bas6.check()

        """
        chk = self._get_check(f, verbose, level, checktype)

        neighbors = chk.get_neighbors(self.ibound.array)
        if isinstance(neighbors, np.ndarray):
            neighbors[np.isnan(neighbors)] = 0  # set neighbors at edges to 0 (inactive)
            chk.values(
                self.ibound.array,
                (self.ibound.array > 0) & np.all(neighbors < 1, axis=0),
                "isolated cells in ibound array",
                "Warning",
            )
        chk.values(
            self.ibound.array,
            np.isnan(self.ibound.array),
            error_name="Not a number",
            error_type="Error",
        )
        chk.summarize()
        return chk

    def write_file(self, check=True):
        """
        Write the package file.

        Parameters
        ----------
        check : boolean
            Check package data for common errors. (default True)

        Returns
        -------
        None

        """
        # allows turning off package checks when writing files at model level
        if check:
            self.check(f=f"{self.name[0]}.chk", verbose=self.parent.verbose, level=1)
        # starting heads in the precision USG-T reads; checked (and binary
        # records written) before the package file is opened
        strt_entry = self._strt_file_entry()
        # Open file for writing
        f_bas = open(self.fn_path, "w")
        # First line: heading
        f_bas.write(f"{self.heading}\n")
        # Second line: format specifier
        opts = []
        if self.iprintfv:
            opts.append("PRINTFV")
        if self.converge:
            opts.append("CONVERGE")
        if not getattr(self.parent, "structured", True):
            opts.append("UNSTRUCTURED")
        if self.ixsec:
            opts.append("XSECTION")
        if self.ichflg:
            opts.append("CHTOCH")
        if self.ifrefm:
            opts.append("FREE")
        if self.iprinttime:
            opts.append("PRINTTIME")
        if self.ishowp:
            opts.append("SHOWPROGRESS")
        if self.richards_hp:
            opts.append("RICHARDS_HP")
        elif self.richards:
            opts.append("RICHARDS")
        if self.double_prec:
            opts.append("DPIN")
        if self.double_out:
            opts.append("DPOUT")
        if self.double_io:
            opts.append("DPIO")
        if self.sy_all:
            opts.append("SY-ALL")
        if self.ihm:
            opts.append(f"IHM {self.iuihm}")
        if self.stoper is not None:
            opts.append(f"STOPERROR {self.stoper}")
        self.options = " ".join(opts)
        f_bas.write(self.options + "\n")
        # IBOUND array
        f_bas.write(self.ibound.get_file_entry())
        # Head in inactive cells
        str_hnoflo = str(self.hnoflo).rjust(10)
        if not self.ifrefm and len(str_hnoflo) > 10:
            # write fixed-width no more than 10 characters
            str_hnoflo = f"{self.hnoflo:10.4G}"
            assert len(str_hnoflo) <= 10, str_hnoflo
        f_bas.write(str_hnoflo + "\n")
        # Starting heads array
        if strt_entry is None:
            strt_entry = self.strt.get_file_entry()
        f_bas.write(strt_entry)
        # Close file
        f_bas.close()

    def _strt_dtype(self):
        """np.float64 when DPIN or DPIO is set (IDPIN=1), else np.float32."""
        return np.float64 if (self.double_prec or self.double_io) else np.float32

    def _strt_copy(self, u2d, dtype):
        """Copy of a STRT layer in another precision (default format)."""
        value = u2d.get_value()
        if isinstance(value, str):
            value = u2d._array
        return Util2d(
            self.parent,
            u2d.shape,
            dtype,
            value,
            name=u2d.name,
            cnstnt=u2d.cnstnt,
            iprn=u2d.iprn,
            ext_filename=u2d.ext_filename,
            locat=u2d.locat,
            bin=u2d.format.binary,
            how=u2d.how,
            array_free_format=u2d.format.array_free_format,
        )

    def _strt_file_entry(self):
        """STRT records when the stored precision or a REAL*8 binary layer
        needs them; None when the stored float32 arrays are written as they
        are (unchanged path)."""
        dtype = self._strt_dtype()
        layers = list(self.strt.util_2ds)
        stored = [np.dtype(u2d.dtype) for u2d in layers]
        unstructured = not getattr(self.parent, "structured", True)
        # a binary layer of an unstructured grid is read by U1DREL/U1DREL8
        # only through a negative unit (utl7u1.f :715-733)
        own_bin = [unstructured and u2d.format.binary for u2d in layers]
        for k, u2d in enumerate(layers):
            if (
                own_bin[k]
                and u2d.how in ("external", "openclose")
                and u2d.vtype is not str
                and self.parent.external_path is None
            ):
                warn(
                    f"strt layer {k + 1}: how={u2d.how!r} is not used for a "
                    "binary layer of an unstructured grid; USG-T reads it "
                    "only through a negative unit, so it is written on a "
                    "negative unit registered as DATA(BINARY)"
                )
        if dtype == np.float32:
            if (
                all(dt == np.float32 for dt in stored)
                and not self._strt_externals
                and not any(own_bin)
            ):
                self._strt_drop_externals()
                return None
            lossy = False
            for k, u2d in enumerate(layers):
                if stored[k] != np.float32:
                    a = np.asarray(u2d._array, dtype=np.float64)
                    lossy |= bool(np.any(a.astype(np.float32) != a))
                    layers[k] = self._strt_copy(u2d, np.float32)
            if lossy:
                warn(
                    "strt holds values that are not exact in single precision "
                    "but BAS DPIN/DPIO is not active: written in single "
                    "precision with the usual single-precision format"
                )
            model = self.parent
            # the entries Util2d makes are found as new (file, unit) pairs:
            # this relies on Util2d.get_external_cr asking for a new unit
            # (next_ext_unit) on every write
            before = set(zip(model.external_fnames, model.external_units))
            entry = "".join(
                self._strt_binary_record(u2d, k, double=False)
                if own_bin[k]
                else u2d.get_file_entry()
                for k, u2d in enumerate(layers)
            )
            # only once every layer is written; the entries Util2d made in
            # this write (fixed-format binary records) are kept as own
            made = {
                fname: unit
                for fname, unit in zip(model.external_fnames, model.external_units)
                if (fname, unit) not in before
            }
            self._strt_drop_externals(
                {u2d.model_file_path for k, u2d in enumerate(layers) if own_bin[k]}
            )
            self._strt_externals.update(made)
            return entry
        if any(dt != np.float64 for dt in stored):
            warn(
                "strt is stored in single precision but BAS DPIN/DPIO is "
                "active: written in double precision as stored"
            )
        for k, u2d in enumerate(layers):
            if stored[k] != np.float64 or (u2d.format.binary and u2d.vtype == str):
                layers[k] = self._strt_copy(u2d, np.float64)
        for u2d in layers:
            if not u2d.format.binary:
                u2d.check_real_fields()
        entry = "".join(
            self._strt_binary_record(u2d, k)
            if u2d.format.binary
            else u2d.get_file_entry()
            for k, u2d in enumerate(layers)
        )
        self._strt_drop_externals(
            {u2d.model_file_path for u2d in layers if u2d.format.binary}
        )
        return entry

    def _strt_drop_externals(self, keep=()):
        """Remove the name-file entries made for STRT layers whose file is
        not in keep, so that the name file does not open a file the .bas
        reads another way or no longer reads. An entry is removed only if
        the model still has it with the same unit: one that another writer
        replaced for the same file (Util2d, fixed format) is left."""
        model = self.parent
        for fname, unit in list(self._strt_externals.items()):
            if fname in keep:
                continue
            del self._strt_externals[fname]
            if (fname, unit) in zip(model.external_fnames, model.external_units):
                model.remove_external(unit=unit)
        # an entry made elsewhere is not removed: it is given back as it was
        # before a binary layer used it, if the model still has it
        for fname, (unit, binflag, output) in list(self._strt_adopted.items()):
            if fname in keep:
                continue
            del self._strt_adopted[fname]
            if (fname, unit) in zip(model.external_fnames, model.external_units):
                i = model.external_fnames.index(fname)
                model.external_binflag[i] = binflag
                model.external_output[i] = output

    def _strt_binary_record(self, u2d, k, double=True):
        """Write a STRT layer as a REAL*8 record (U2DREL8/U1DREL8 binary
        layout) or, with double=False, as a REAL*4 record (U1DREL binary
        layout), multiplier applied, and return its control record, on a
        negative unit registered as DATA(BINARY)."""
        model = self.parent
        values = np.asarray(u2d.array, dtype=np.float64 if double else np.float32)
        # NCOL and NROW of the layer, as in a head file (1-D: NROW = 1)
        nrow, ncol = values.shape if values.ndim == 2 else (1, values.size)
        values = values.ravel()
        if double:
            header = BinaryHeader.create(
                bintype="head",
                precision="double",
                kstp=1,
                kper=1,
                pertim=0.0,
                totim=0.0,
                text="INITIAL HEAD",
                ncol=ncol,
                nrow=nrow,
                ilay=k + 1,
            )
        else:
            # the 44-byte header Util2d.write_bin writes (U1DREL reads it
            # and does not use it)
            header = BinaryHeader.create(bintype="head", nrow=nrow, ncol=ncol)
        with open(u2d.python_file_path, "wb") as fbin:
            header.tofile(fbin)
            values.tofile(fbin)
        # keep the unit of a file already registered, so that writing the
        # model again gives the same name file and .bas
        # (an entry of that name made elsewhere is used, not removed, and
        # given back as it was by _strt_drop_externals)
        fname = u2d.model_file_path
        if fname in model.external_fnames:
            i = model.external_fnames.index(fname)
            unit = model.external_units[i]
            self._strt_adopted.setdefault(
                fname, (unit, model.external_binflag[i], model.external_output[i])
            )
        else:
            unit = model.next_ext_unit()
            self._strt_externals[fname] = unit
        model.add_external(fname, unit, binflag=True)
        if u2d.format.array_free_format:
            return f"EXTERNAL {-unit:>10d} {'1.0':>15s} (BINARY) -1 #{u2d.name}\n"
        if not double:
            # the fixed-format record Util2d writes for a binary REAL array
            return f"{-unit:>10d}{1.0:>10.5G}{'(BINARY)':>19s}{-1:>10d} #{u2d.name}\n"
        return f"{-unit:10d}{'1.0':>10s}{'':>20s}{-1:10d} #{u2d.name}\n"

    @staticmethod
    def _strt_recovery(err, k, ncol, dtype):
        """Message for a binary STRT layer of an unstructured grid that
        USG-T does not read: how to recover the array."""
        precision = ', header_precision="double"' if dtype == np.float64 else ""
        return (
            f"{err}. USG-T reads binary STRT of an unstructured grid only "
            f"through a negative unit. To load this file, write the control "
            f"record of layer {k + 1} (strt_Layer_{k} above) as "
            "'EXTERNAL -u 1.0 (BINARY) -1' (fixed format: LOCAT -u in "
            "columns 1-10 (I10) and multiplier 1 in columns 11-20 (F10.0)) "
            "and have 'DATA(BINARY) u <file>' in the name file, u being a "
            "unit not used there or the unit of an entry the name file "
            "already has for <file>, made DATA(BINARY). "
            f"flopy.utils.Util2d.load_bin((1, {ncol}), <file>, "
            f'np.{np.dtype(dtype).name}, bintype="head"{precision})[1] '
            "returns the values in the file"
        )

    @classmethod
    def load(cls, f, model, ext_unit_dict=None, check=True, **kwargs):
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
        check : boolean
            Check package data for common errors. (default True)
        kwargs : dictionary
            Keyword arguments that are passed to load.
            Possible keyword arguments are nlay, nrow, and ncol.
            If not provided, then the model must contain a discretization
            package with correct values for these parameters.

        Returns
        -------
        bas : ModflowBas object
            ModflowBas object (of type :class:`flopy.modflow.ModflowBas`)

        Examples
        --------

        >>> import flopy
        >>> m = flopy.modflow.Modflow()
        >>> bas = flopy.modflow.ModflowBas.load('test.bas', m, nlay=1, nrow=10,
        >>>                                     ncol=10)

        """

        if model.verbose:
            print("loading bas6 package file...")

        # parse keywords
        if "nlay" in kwargs:
            nlay = kwargs.pop("nlay")
        else:
            nlay = None
        if "nrow" in kwargs:
            nrow = kwargs.pop("nrow")
        else:
            nrow = None
        if "ncol" in kwargs:
            ncol = kwargs.pop("ncol")
        else:
            ncol = None

        # open the file if not already open
        openfile = not hasattr(f, "read")
        if openfile:
            filename = f
            f = open(filename, "r")
        try:
            # dataset 0 -- header
            while True:
                line = f.readline()
                if line[0] != "#":
                    break
            # dataset 1 -- options
            # only accept alphanumeric characters, as well as '+', '-', '.' and
            # '_' (the latter so 'RICHARDS_HP' stays one token, not 'RICHARDS HP')
            line = re.sub(r"[^A-Z0-9\.\-\+_]", " ", line.upper())
            opts = line.strip().split()
            ixsec = "XSECTION" in opts
            ichflg = "CHTOCH" in opts
            ifrefm = "FREE" in opts
            iprinttime = "PRINTTIME" in opts
            ishowp = "SHOWPROGRESS" in opts  # todo: not in the documentation

            ####
            iprintfv = "PRINTFV" in opts
            structured = "UNSTRUCTURED" not in opts
            converge = "CONVERGE" in opts
            richards = "RICHARDS" in opts  # list membership: RICHARDS_HP excluded
            richards_hp = "RICHARDS_HP" in opts
            double_prec = "DPIN" in opts
            double_out = "DPOUT" in opts
            double_io = "DPIO" in opts
            # IHM [IUIHM]: integrated-hydrologic-model coupling flag + optional
            # debug unit. The IUIHM integer is optional; a bare IHM (or IHM followed
            # by another option keyword) means iuihm=0 (matches glo2basu1.f).
            ihm = "IHM" in opts
            iuihm = 0
            if ihm:
                _i = opts.index("IHM")
                if _i + 1 < len(opts):
                    try:
                        iuihm = int(opts[_i + 1])
                    except ValueError:
                        iuihm = 0  # next token is another option, not IUIHM
            sy_all = "SY-ALL" in opts
            ####

            if "STOPERROR" in opts:  # todo: Ayman: this is not in documentation
                i = opts.index("STOPERROR")
                stoper = np.float32(opts[i + 1])
            else:
                stoper = None
            # get nlay,nrow,ncol if not passed
            if nlay is None and nrow is None and ncol is None:
                nrow, ncol, nlay, nper = model.get_nrow_ncol_nlay_nper()

            # dataset 2 -- ibound
            ibound = Util3d.load(
                f, model, (nlay, nrow, ncol), np.int32, "ibound", ext_unit_dict
            )

            # dataset 3 -- hnoflo
            line = f.readline()
            hnoflo = np.float32(line.strip().split()[0])

            # dataset 4 -- strt
            dtype = np.float64 if (double_prec or double_io) else np.float32
            if nrow is not None:
                # U2DREL or U2DREL8 (gwf2basu1.f :214, :236)
                strt = Util3d.load(
                    f, model, (nlay, nrow, ncol), dtype, "strt", ext_unit_dict
                )
            else:
                # U1DREL or U1DREL8 by layer (gwf2basu1.f :318, :331): binary
                # only on a negative unit, without the multiplier
                u2ds = []
                for k in range(nlay):
                    try:
                        u2d = Util2d.load(
                            f,
                            model,
                            (1, ncol[k]),
                            dtype,
                            f"strt_Layer_{k}",
                            ext_unit_dict,
                            array_format=None if dtype == np.float32 else "modflow",
                            binary_multiplier=False,
                            binary_negative_unit_only=True,
                        )
                    except ValueError as e:
                        # only the forms U1DREL/U1DREL8 do not read as binary
                        if "1-D array readers" not in str(e):
                            raise
                        raise ValueError(
                            cls._strt_recovery(e, k, ncol[k], dtype)
                        ) from e
                    u2ds.append(u2d)
                if dtype == np.float32:
                    strt = Util3d(model, (nlay, nrow, ncol), dtype, u2ds, "strt")
                else:
                    strt = u2ds
        finally:
            if openfile:
                f.close()

        # set package unit number
        unitnumber = None
        filenames = [None]
        if ext_unit_dict is not None:
            unitnumber, filenames[0] = model.get_ext_dict_attr(
                ext_unit_dict, filetype=MfUsgBas._ftype()
            )

        # create bas object and return
        bas = cls(
            model,
            ibound=ibound,
            strt=strt,
            ixsec=ixsec,
            structured=structured,
            ifrefm=ifrefm,
            ichflg=ichflg,
            stoper=stoper,
            hnoflo=hnoflo,
            iprintfv=iprintfv,
            iprinttime=iprinttime,
            ishowp=ishowp,
            converge=converge,
            richards=richards,
            richards_hp=richards_hp,
            ihm=ihm,
            iuihm=iuihm,
            double_prec=double_prec,
            double_out=double_out,
            double_io=double_io,
            sy_all=sy_all,
            unitnumber=unitnumber,
            filenames=filenames,
        )
        if check:
            bas.check(f=f"{bas.name[0]}.chk", verbose=bas.parent.verbose, level=0)
        return bas
