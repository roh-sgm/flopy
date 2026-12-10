"""
Mfusgwel module.

Contains the MfUsgWel class. Note that the user can access
the MfUsgWel class as `flopy.mfusg.MfUsgWel`.
"""

import warnings

import numpy as np

from ..modflow.mfwel import ModflowWel
from ..utils import MfList
from .mfusg import MfUsg


class MfUsgWel(ModflowWel):
    """MODFLOW-USG Well Package Class.

    Parameters
    ----------
    model : model object
        The model object (of type :class:`flopy.modflow.mf.Modflow`) to which
        this package will be added.
    ipakcb : int, optional
        Toggles whether cell-by-cell budget data should be saved. If None or zero,
        budget data will not be saved (default is None).
    stress_period_data : list of boundaries, or recarray of boundaries, or
        dictionary of boundaries
        For structured grid, each well is defined through definition of
        layer (int), row (int), column (int), flux (float).
        The simplest form is a dictionary with a lists of boundaries for each
        stress period, where each list of boundaries itself is a list of
        boundaries. Indices of the dictionary are the numbers of the stress
        period. This gives the form of:

            stress_period_data =
            {0: [
                [lay, row, col, flux],
                [lay, row, col, flux],
                [lay, row, col, flux]
                ],
            1:  [
                [lay, row, col, flux],
                [lay, row, col, flux],
                [lay, row, col, flux]
                ], ...
            kper:
                [
                [lay, row, col, flux],
                [lay, row, col, flux],
                [lay, row, col, flux]
                ]
            }

        For unstructured grid,
            stress_period_data =
            {0: [
                [node, flux],
                [node, flux],
                [node, flux]
                ],
            1:  [
                [node, flux],
                [node, flux],
                [node, flux]
                ], ...
            kper:
                [
                [node, flux],
                [node, flux],
                [node, flux]
                ]
            }

        Note that if the number of lists is smaller than the number of stress
        periods, then the last list of wells will apply until the end of the
        simulation. A stress period without a list reuses the wells of the
        previous period (ITMP = -1); before the first list there are no wells
        (ITMP = 0). This is a change from earlier versions of FloPy, which
        wrote 0 (no wells) for a period without a list, here and in
        cln_stress_period_data. Full details of all options to specify
        stress_period_data can be found in the flopy3 boundaries Notebook in
        the basic subdirectory of the examples directory
    cln_stress_period_data : list of boundaries, or recarray of boundaries, or
        dictionary of boundaries
        Stress period data of wells simulated as Connected Linear Network (CLN)
        The simplest form is a dictionary with a lists of boundaries for each
        stress period, where each list of boundaries itself is a list of
        boundaries. Indices of the dictionary are the numbers of the stress
        period. This gives the form of:

            cln_stress_period_data =
            {0: [
                [iclnnode, flux],
                [iclnnode, flux],
                [iclnnode, flux]
                ],
            1:  [
                [iclnnode, flux],
                [iclnnode, flux],
                [iclnnode, flux]
                ], ...
            kper:
                [
                [iclnnode, flux],
                [iclnnode, flux],
                [iclnnode, flux]
                ]
            }

        A stress period without a list reuses the CLN wells of the previous
        period (ITMPCLN = -1); before the first list there are no CLN wells.
        USG-Transport keeps the reused CLN wells after the groundwater wells
        of the previous period, so it does not reuse them when the number of
        groundwater wells changes in that period: FloPy then writes the
        previous CLN list again, and an ITMPCLN of -1 given in
        cln_stress_period_data is written the same way with a UserWarning.
        Limitation: with external (external_path) or binary lists, the
        groundwater and CLN lists of the same stress period get the same
        file name and are not written correctly; FloPy writes them with a
        UserWarning. Use internal lists when there are CLN wells.
    dtype : custom datatype of stress_period_data.
        If None the default well datatype will be applied (default is None).
    cln_dtype : custom datatype of cln_stress_period_data.
        If None the default well datatype will be applied (default is None).
    extension : string
        Filename extension (default is 'wel')
    options : list of strings
        Package options (default is None).
    unitnumber : int
        File unit number (default is None).
    filenames : str or list of str
        Filenames to use for the package and the output files. If
        filenames=None the package name will be created using the model name
        and package extension and the cbc output name will be created using
        the model name and .cbc extension (for example, modflowtest.cbc),
        if ipakcb is a number greater than zero. If a single string is passed
        the package will be set to the string and cbc output names will be
        created using the model name and .cbc extension, if ipakcb is a
        number greater than zero. To define the names for all package files
        (input and output) the length of the list of strings should be 2.
        Default is None.
    add_package : bool
        Flag to add the initialised package object to the parent model object.
        Default is True.

    Attributes
    ----------
    mxactw : int
        Maximum number of wells for a stress period.  This is calculated
        automatically by FloPy based on the information in
        stress_period_data.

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
    >>> lrcq = {0:[[2, 3, 4, -100.]], 1:[[2, 3, 4, -100.]]}
    >>> wel = flopy.mfusg.MfUsgWel(m, stress_period_data=lrcq)

    """

    def __init__(
        self,
        model,
        ipakcb=None,
        stress_period_data=None,
        cln_stress_period_data=None,
        dtype=None,
        cln_dtype=None,
        extension="wel",
        options=None,
        binary=False,
        unitnumber=None,
        filenames=None,
        add_package=True,
    ):
        """Package constructor."""
        msg = (
            "Model object must be of type flopy.mfusg.MfUsg\n"
            f"but received type: {type(model)}."
        )
        assert isinstance(model, MfUsg), msg
        if options is None:
            options = []

        # set filenames
        filenames = self._prepare_filenames(filenames)

        super().__init__(
            model,
            ipakcb=ipakcb,
            stress_period_data=stress_period_data,
            dtype=dtype,
            extension=extension,
            options=options,
            binary=binary,
            unitnumber=unitnumber,
            filenames=filenames,
            add_package=False,
        )

        self.autoflowreduce = False
        self.iunitafr = 0

        for opt in self.options:
            if "autoflowreduce" in opt.lower():
                self.autoflowreduce = True
            if "iunitafr" in opt.lower():
                line_text = opt.strip().split()
                self.iunitafr = int(line_text[1])

        if self.iunitafr > 0:
            model.add_output_file(
                self.iunitafr,
                fname=filenames[1],
                extension="afr",
                binflag=False,
                package=self._ftype(),
            )

        # initialize CLN MfList
        # CLN WELs are always read as CLNNODE Q, so dtype must be of unstructured form
        if cln_dtype is None:
            cln_dtype = MfUsgWel.get_default_dtype(structured=False)
        self.dtype = cln_dtype

        # determine if any aux variables in cln_dtype
        options = self._check_for_aux(options, cln=True)
        self.cln_stress_period_data = MfList(
            self, cln_stress_period_data, binary=binary
        )

        # reset self.dtype for cases where the model is structured but CLN WELs are used
        if dtype is not None:
            self.dtype = dtype
        else:
            self.dtype = self.get_default_dtype(structured=self.parent.structured)

        # determine if any aux variables in dtype
        options = self._check_for_aux(options)

        self.options = options

        # initialize MfList
        self.stress_period_data = MfList(self, stress_period_data, binary=binary)

        if add_package:
            self.parent.add_package(self)

    @staticmethod
    def get_empty(ncells=0, aux_names=None, structured=True, wellbot=False):
        """Get empty recarray for MFUSG wells.

        Parameters
        ----------
        ncells : int
            Number of cells
        aux_names : list
            Auxiliary variable names
        structured : bool
            Whether grid is structured
        wellbot : bool
            Whether WELLBOT option is used

        Returns
        -------
        recarray
            Empty recarray for well data
        """
        import numpy as np

        from ..modflow.mfwel import ModflowWel
        from ..pakbase import Package
        from ..utils import create_empty_recarray

        # Get base dtype
        dtype = ModflowWel.get_default_dtype(structured=structured)

        # Add wellbot field if specified
        if wellbot:
            dtype = Package.add_to_dtype(dtype, ["wellbot"], np.float32)

        # Add auxiliary fields
        if aux_names is not None:
            dtype = Package.add_to_dtype(dtype, aux_names, np.float32)

        return create_empty_recarray(ncells, dtype, default_value=-1.0e10)

    def _check_for_aux(self, options, cln=False):
        """Check dtype for auxiliary variables, and add to options.

        Parameters
        ----------
        options: list
            package options

        Returns
        -------
            options: list
                Package options strings

        """
        if cln:
            dt = self.get_default_dtype(structured=False)
        else:
            dt = self.get_default_dtype(structured=self.parent.structured)
        if len(self.dtype.names) > len(dt.names):
            for name in self.dtype.names[len(dt.names) :]:
                ladd = True
                for option in options:
                    if name.lower() in option.lower():
                        ladd = False
                        break
                if ladd:
                    options.append(f"aux {name} ")

        return options

    def write_file(self, f=None):
        """Write the package file.

        Parameters
        ----------
        f : str, optional
            file name

        Returns
        -------
        None
        """
        if f is None:
            f_wel = open(self.fn_path, "w")
        elif isinstance(f, str):
            f_wel = open(f, "w")
        else:
            f_wel = f

        f_wel.write(f"{self.heading}\n")

        mxact = self.stress_period_data.mxact + self.cln_stress_period_data.mxact

        line = f" {mxact:9d} {self.ipakcb:9d} "
        if self.options is None:
            self.options = []
        for opt in self.options:
            line += " " + str(opt)
        line += "\n"
        f_wel.write(line)

        # gwf wels (and possibly cln wells)
        self._warn_shared_list_files()
        self._write_stress_periods(f_wel)

        f_wel.close()

    def _warn_shared_list_files(self):
        """Warn when the groundwater and CLN lists of a stress period are
        both written to a file: MfList names the file after the package and
        the stress period, so the CLN list overwrites the groundwater one."""
        gwf, cln = self.stress_period_data, self.cln_stress_period_data
        model = self.parent
        external = model.array_free_format and model.external_path is not None
        if not (external or gwf.binary or cln.binary):
            return
        shared = [
            kper + 1
            for kper in sorted(gwf.data)
            if kper in cln.data
            and gwf.vtype[kper] == np.recarray
            and cln.vtype[kper] == np.recarray
        ]
        if shared:
            warnings.warn(
                "MfUsgWel: with external or binary lists, the groundwater "
                "and CLN lists of stress periods "
                f"{', '.join(map(str, shared))} share the same file name; the "
                "CLN list overwrites the groundwater list, which is lost. "
                "Use internal lists when there are CLN wells.",
                UserWarning,
            )

    def _write_stress_periods(self, f):
        """Write ITMP NP ITMPCLN and the lists of every stress period.

        A period without data writes 0 before the first period with data
        and -1 after it; a model with only CLN wells writes ITMP = 0 in
        every period. A 0 or -1 given for a period (by the user or read
        from a file) is written as is. USG-Transport (GWF2WEL7U1RP) stores
        the CLN wells after the NNPWEL groundwater wells, so a reused CLN
        list (ITMPCLN < 0) is written again when the period changes NNPWEL.
        """
        gwf, cln = self.stress_period_data, self.cln_stress_period_data
        gwf_kpers = sorted(gwf.data.keys())
        cln_kpers = sorted(cln.data.keys())
        nper = self.parent.get_nrow_ncol_nlay_nper()[3]
        nper = max([nper] + [kper + 1 for kper in gwf_kpers + cln_kpers])
        nnpwel = 0  # groundwater wells kept by the engine (NNPWEL)
        cln_last, cln_count = None, 0  # CLN list in effect and its length
        for kper in range(nper):
            itmp = self._get_itmp(gwf, kper, gwf_kpers)
            changed = 0 <= itmp != nnpwel
            if itmp >= 0:
                nnpwel = itmp
            itmpcln = self._get_itmp(cln, kper, cln_kpers)
            repeat = itmpcln < 0 and changed and cln_count > 0
            if repeat:
                if kper in cln.data:
                    warnings.warn(
                        f"MfUsgWel: ITMPCLN < 0 in stress period {kper + 1}, "
                        "where the number of groundwater wells changes; "
                        f"the CLN wells of stress period {cln_last + 1} are "
                        "written again (USG-Transport would not reuse them)",
                        UserWarning,
                    )
                itmpcln = cln_count
            elif itmpcln >= 0:
                cln_last, cln_count = kper, itmpcln
            f.write(f" {itmp:9d} {0:9d} {itmpcln:9d} # stress period {kper + 1}\n")
            if kper in gwf.data:
                gwf.write_transient(f, single_per=kper, write_header=False)
            if repeat:
                cln.write_transient(f, single_per=cln_last, write_header=False)
            elif kper in cln.data:
                cln.write_transient(f, single_per=kper, write_header=False)

    @staticmethod
    def _get_itmp(mflist, kper, kpers):
        """ITMP of a stress period: the count of a list, the 0 or -1 given
        for the period, or for a period without data 0 before the first
        period with data and -1 after it."""
        if kper in mflist.data:
            if mflist.vtype[kper] is None:
                # 0 or -1 given for the period; get_itmp would return -1
                return mflist.data[kper]
            return mflist.get_itmp(kper)
        return -1 if kpers and kper > kpers[0] else 0
