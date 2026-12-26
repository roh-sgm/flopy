"""
mfusgpcb module.  Contains the MfUsgPcb class. Note that the user can access
the MfUsgPcb class as `flopy.mfusg.MfUsgPcb`.

"""

import numpy as np

from ..pakbase import Package
from ..utils import MfList
from ..utils.flopy_io import ulstrd
from ..utils.recarray_utils import create_empty_recarray
from ._usgt_list import fixed_int_text, fixed_real_text, load_is_free
from .mfusg import MfUsg, _fixed_ints


class MfUsgPcb(Package):
    """
    MODFLOW USG Transport - Prescribed Concentration Boundary (PCB) Package Class.

    Parameters
    ----------
    model : model object
        The model object (of type :class:`flopy.modflow.mf.Modflow`) to which
        this package will be added.
    ipakcb : int, optional
        Toggles whether cell-by-cell budget data should be saved. If None or zero,
        budget data will not be saved (default is None).
    stress_period_data : list, recarray, dataframe or dictionary of boundaries.
        Each pcb cell is defined through definition of
        layer(int), row(int), column(int), stage(float), conductance(float)
        The simplest form is a dictionary with a lists of boundaries for each
        stress period, where each list of boundaries itself is a list of
        boundaries. Indices of the dictionary are the numbers of the stress
        period. This gives the form of::

            stress_period_data =
            {0: [
                [lay, row, col, iSpec, conc],
                [lay, row, col, iSpec, conc],
                [lay, row, col, iSpec, conc],
                ],
            1:  [
                [lay, row, col, iSpec, conc],
                [lay, row, col, iSpec, conc],
                [lay, row, col, iSpec, conc],
                ], ...
            kper:
                [
                [lay, row, col, iSpec, conc],
                [lay, row, col, iSpec, conc],
                [lay, row, col, iSpec, conc],
                ]
            }

        Note that if no values are specified for a certain stress period, then
        the list of boundaries for the previous stress period for which values
        were defined is used. Full details of all options to specify
        stress_period_data can be found in the flopy3boundaries Notebook in
        the basic subdirectory of the examples directory
    dtype : dtype definition
        if data type is different from default
    options : list of strings
        Package options. (default is None).
    extension : string
        Filename extension (default is 'pcb')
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
    >>> ml = flopy.mfusg.MfUsg()
    >>> lrcsc = {0:[2, 3, 4, 1, 100.]}  #this pcb will be applied to all
    >>>                                   #stress periods
    >>> pcb = flopy.mfusg.MfUsgPcb(ml, stress_period_data=lrcsc)

    """

    def __init__(
        self,
        model,
        ipakcb=None,
        stress_period_data=None,
        dtype=None,
        no_print=False,
        options=None,
        extension="pcb",
        unitnumber=None,
        filenames=None,
    ):
        # set default unit number of one is not specified
        if unitnumber is None:
            unitnumber = MfUsgPcb._defaultunit()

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

        self._generate_heading()

        self.no_print = no_print
        self.np = 0
        if options is None:
            options = []
        if self.no_print:
            options.append("NOPRINT")
        self.options = options
        self.parent.add_package(self)
        if dtype is not None:
            self.dtype = dtype
        else:
            self.dtype = self.get_default_dtype(structured=self.parent.structured)
        self.stress_period_data = MfList(self, stress_period_data)

    def _ncells(self):
        """Maximum number of cells that have general head boundaries
        (developed for MT3DMS SSM package).

        Returns
        -------
        ncells: int
            maximum number of pcb cells

        """
        return self.stress_period_data.mxact

    def write_file(self, check=False):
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
        if check:  # allows turning off package checks when writing files at model level
            self.check(
                f=f"{self.name[0]}.chk",
                verbose=self.parent.verbose,
                level=1,
            )
        fixed = not self.parent.free_format_input
        if fixed:
            periods = self._fixed_periods()
        f_pcb = open(self.fn_path, "w")
        f_pcb.write(f"{self.heading}\n")
        f_pcb.write(f"{self.stress_period_data.mxact:10d}{self.ipakcb:10d}")
        for option in self.options:
            f_pcb.write(f"  {option}")
        f_pcb.write("\n")
        if fixed:
            f_pcb.write("".join(periods))
        else:
            self.stress_period_data.write_transient(f_pcb)
        f_pcb.close()

    def _fixed_periods(self):
        """Stress-period text of a fixed-format PCB file, built before the
        file is opened so that a value that cannot be written fails first.

        ITMP as written by MfList (columns 1-10, gwt2bndsu1.f:1394-1395); each
        row has its integers in I10 fields and its reals in 10-column fields
        read F10.0 (ULSTRDU '(I10,9F10.0)', utl7u1.f:567-569; ULSTRD for
        layer, row and column).
        """
        spd = self.stress_period_data
        kpers = sorted(spd.data.keys())
        out = []
        for kper in range(max(self.parent.nper, kpers[-1] + 1)):
            rows = None
            if kper < kpers[0]:
                itmp = 0
            elif kper in spd.data:
                if spd.vtype[kper] in (int, None):
                    itmp = spd.data[kper]
                else:
                    rows = spd[kper]
                    itmp = rows.shape[0]
            else:
                itmp = -1
            out.append(f" {itmp:9d} {0:9d} # stress period {kper + 1}\n")
            if rows is None:
                continue
            for rec in rows:
                fields = []
                for name in rows.dtype.names:
                    if name in ("k", "i", "j", "node"):
                        fields.append(fixed_int_text(rec[name] + 1))
                    elif np.issubdtype(rows.dtype[name], np.integer):
                        fields.append(fixed_int_text(rec[name]))
                    else:
                        fields.append(fixed_real_text(rec[name], name.lower()))
                out.append("".join(fields) + "\n")
        return out

    def add_record(self, kper, index, values):
        try:
            self.stress_period_data.add_record(kper, index, values)
        except Exception as e:
            raise Exception(f"MfUsgPcb error adding record to list: {e!s}")

    @staticmethod
    def get_empty(ncells=0, aux_names=None, structured=True):
        # get an empty recarray that corresponds to dtype
        dtype = MfUsgPcb.get_default_dtype(structured=structured)
        if aux_names is not None:
            dtype = Package.add_to_dtype(dtype, aux_names, np.float32)
        return create_empty_recarray(ncells, dtype, default_value=-1.0e10)

    @staticmethod
    def get_default_dtype(structured=True):
        if structured:
            dtype = np.dtype(
                [
                    ("k", int),
                    ("i", int),
                    ("j", int),
                    ("iSpec", int),
                    ("conc", np.float32),
                ]
            )
        else:
            dtype = np.dtype([("node", int), ("iSpec", int), ("conc", np.float32)])
        return dtype

    @staticmethod
    def _get_sfac_columns():
        return ["conc"]

    @classmethod
    def load(cls, f, model, nper=None, ext_unit_dict=None, check=False):
        """
        Load an existing package.

        Parameters
        ----------
        f : filename or file handle
            File to load.
        model : model object
            The model object (of type :class:`flopy.modflow.mf.Modflow`) to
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
        check : boolean
            Check package data for common errors. (default True)

        Returns
        -------
        pcb : MfUsgPcb object

        Examples
        --------

        >>> import flopy
        >>> ml = flopy.mfusg.MfUsg(e)
        >>> dis = flopy.modflow.ModflowDis.load('Test1.dis', ml)
        >>> pcb = flopy.mfusg.MfUsgPcb.load('Test1.pcb', ml)

        """

        msg = (
            "Model object must be of type flopy.mfusg.MfUsg\n"
            f"but received type: {type(model)}."
        )
        assert isinstance(model, MfUsg), msg

        if model.verbose:
            print("loading pcb package file...")

        if model.version != "mfusg":
            print(
                "Warning: model version was reset from '{}' to 'mfusg' "
                "in order to load a DDF file".format(model.version)
            )
            model.version = "mfusg"

        if not load_is_free(model, ext_unit_dict):
            pcb = cls._load_fixed(f, model, nper, ext_unit_dict)
            if pcb is not None:
                return pcb

        return Package.load(
            f,
            model,
            cls,
            nper=nper,
            check=check,
            ext_unit_dict=ext_unit_dict,
        )

    @classmethod
    def _load_fixed(cls, f, model, nper, ext_unit_dict):
        """Load a fixed-format PCB file by columns, or return None (file
        rewound) when it declares parameters.

        MXPCB and IPCBCB are '(2I10)' with the options from column 21
        (gwt2bndsu1.f:1232-1234) and ITMP is '(I10)' (:1394-1395). The rows
        are read with all fields as reals, as the F10.0 fields of ULSTRDU
        (utl7u1.f:567-569), so that ISPEC written as '1.' loads as 1.

        Limit: the reals are read with Python ``float``, so a CONC with a D
        exponent, an exponent without a letter or a blank inside the number,
        which USG-T reads, raises ValueError.
        """
        openfile = not hasattr(f, "read")
        if openfile:
            f = open(f, "r")
        start = f.tell()
        line = f.readline()
        while line.startswith("#"):
            line = f.readline()
        if "parameter" in line.lower():
            if openfile:
                f.close()
            else:
                f.seek(start)
            return None

        try:
            line = line.rstrip("\r\n")
            ipakcb = _fixed_ints(line, 2, "PCB item 1")[1]
            options = [t.lower() for t in line[20:].split() if t.lower() == "noprint"]
            if nper is None:
                nper = model.nper
            dtype = cls.get_default_dtype(structured=model.structured)
            real = np.dtype([(name, np.float64) for name in dtype.names])
            index = ["k", "i", "j"] if model.structured else ["node"]

            stress_period_data = {}
            current = None
            for iper in range(nper):
                line = f.readline()
                if line == "":
                    break
                itmp = _fixed_ints(line, 1, "PCB ITMP")[0]
                if itmp > 0:
                    rows = create_empty_recarray(itmp, real)
                    rows = ulstrd(
                        f, itmp, rows, model, cls._get_sfac_columns(), ext_unit_dict
                    )
                    current = np.array(rows, dtype=dtype).view(np.recarray)
                    for name in index:
                        current[name] -= 1
                elif itmp == 0:
                    current = None
                stress_period_data[iper] = itmp if current is None else current.copy()
        finally:
            if openfile:
                f.close()

        unitnumber = None
        filenames = [None, None]
        if ext_unit_dict is not None:
            unitnumber, filenames[0] = model.get_ext_dict_attr(
                ext_unit_dict, filetype=cls._ftype()
            )
            if ipakcb > 0:
                _, filenames[1] = model.get_ext_dict_attr(ext_unit_dict, unit=ipakcb)
                model.add_pop_key_list(ipakcb)

        return cls(
            model,
            ipakcb=ipakcb,
            stress_period_data=stress_period_data,
            dtype=dtype,
            options=options,
            unitnumber=unitnumber,
            filenames=filenames,
        )

    @staticmethod
    def _ftype():
        return "PCB"

    @staticmethod
    def _defaultunit():
        return 154
