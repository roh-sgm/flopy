"""
mfusgghb module. Contains the MfUsgGhb class.
"""

import numpy as np

from ..modflow.mfghb import ModflowGhb
from ..pakbase import Package
from ..utils import MfList
from ..utils.recarray_utils import create_empty_recarray
from ..utils.utils_def import get_unitnumber_from_ext_unit_dict
from ._usgt_list import (
    fixed_disu_list_lines,
    fixed_header_words,
    fixed_int_text,
    load_is_free,
    read_disu_stress_lists,
    read_list_parameters,
    read_parameter_header,
)


class MfUsgGhb(ModflowGhb):
    """MODFLOW-USG General-Head Boundary Package (GHB) with transport support.

    Supports unstructured grids (node-based) and AUX concentration variables.

    Parameters
    ----------
    model : MfUsg
        The model object to which this package will be added.
    stress_period_data : dict, optional
        Dictionary keyed by zero-based stress period index. Each value is a
        recarray with fields matching ``dtype``. For unstructured grids the
        required base fields are ``node``, ``bhead``, and ``cond``.
    dtype : np.dtype, optional
        Custom dtype. If None, defaults to the unstructured base dtype plus
        any AUX fields declared in ``options``.
    ipakcb : int
        Unit number for cell-by-cell budget output (default 0 = not written).
    options : list of str, optional
        Package options (e.g. ``["AUX C01"]``).
    extension : str
        Filename extension (default ``"ghb"``).
    unitnumber : int, optional
        File unit number.
    filenames : str or list of str, optional
        Package filename(s).
    add_package : bool
        Add package to model on construction (default True).

    Examples
    --------
    >>> import flopy
    >>> m = flopy.mfusg.MfUsg()
    >>> ghb = flopy.mfusg.MfUsgGhb.load("MDV.ghb", m, nper=12)
    """

    def __init__(
        self,
        model,
        ipakcb=None,
        stress_period_data=None,
        dtype=None,
        options=None,
        extension="ghb",
        unitnumber=None,
        filenames=None,
        add_package=True,
    ):
        if unitnumber is None:
            unitnumber = ModflowGhb._defaultunit()
        if options is None:
            options = []

        # Prepare two filename slots (package input + CBC output) and register
        # the CBC output file — mirrors ModflowGhb.__init__ exactly.
        filenames = self._prepare_filenames(filenames, 2)
        self.set_cbc_output_file(ipakcb, model, filenames[1])

        Package.__init__(
            self,
            model,
            extension=extension,
            name=self._ftype(),
            unit_number=unitnumber,
            filenames=filenames[0],
        )
        self._generate_heading()
        self.url = "ghb.html"
        self.np = 0
        self.options = options

        if dtype is not None:
            self.dtype = dtype
        else:
            self.dtype = self.get_default_dtype(structured=self.parent.structured)

        self._update_aux_options()
        self.stress_period_data = MfList(self, stress_period_data)

        if add_package:
            self.parent.add_package(self)

    # ------------------------------------------------------------------
    # Static helpers
    # ------------------------------------------------------------------

    @staticmethod
    def get_default_dtype(structured=True):
        if structured:
            return ModflowGhb.get_default_dtype(structured=True)
        return np.dtype(
            [
                ("node", int),
                ("bhead", np.float32),
                ("cond", np.float32),
            ]
        )

    @staticmethod
    def get_empty(ncells=0, aux_names=None, structured=True):
        dtype = MfUsgGhb.get_default_dtype(structured=structured)
        if aux_names is not None:
            dtype = Package.add_to_dtype(dtype, aux_names, np.float32)
        return create_empty_recarray(ncells, dtype, default_value=-1.0e10)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _update_aux_options(self):
        """Append AUX entries to options for dtype fields beyond the base fields."""
        n_base = len(self.get_default_dtype(structured=self.parent.structured).names)
        for name in self.dtype.names[n_base:]:
            token = f"AUX {name.upper()}"
            if not any(name.lower() in o.lower() for o in self.options):
                self.options.append(token)

    # ------------------------------------------------------------------
    # write_file
    # ------------------------------------------------------------------

    def write_file(self):
        """Write the package file in MODFLOW-USG-T GHB format."""
        if self.parent.structured:
            ModflowGhb.write_file(self)
            return
        nper = self.parent.nper
        n_base = len(self.get_default_dtype(structured=self.parent.structured).names)

        if not self.parent.free_format_input:
            # MXACTB IGHBCB '(2I10)', options from column 21
            # (gwf2ghb7u1.f:44-45); records built before the file is opened
            line = fixed_int_text(self.stress_period_data.mxact)
            line += fixed_int_text(self.ipakcb)
            for opt in self.options:
                line += f" {opt}"
            lines = fixed_disu_list_lines(
                self.stress_period_data,
                nper,
                ("bhead", "cond"),
                self.dtype.names[n_base:],
                True,
            )
            with open(self.fn_path, "w") as f:
                f.write(f"{self.heading}\n{line}\n")
                f.write("".join(f"{ln}\n" for ln in lines))
            return

        with open(self.fn_path, "w") as f:
            f.write(f"{self.heading}\n")

            # Header: MXACTB IGHBCB [AUX ...]
            line = f" {self.stress_period_data.mxact:9d} {self.ipakcb}"
            for opt in self.options:
                line += f" {opt}"
            f.write(line + "\n")

            for kper in range(nper):
                if kper in self.stress_period_data.data:
                    kdata = self.stress_period_data[kper]
                    f.write(f" {len(kdata)} 0    Stress Period {kper + 1}\n")
                    for rec in kdata:
                        row = (
                            f" {int(rec['node']) + 1}"
                            f"  {float(rec['bhead']):.6f}"
                            f"  {float(rec['cond']):.6e}"
                        )
                        for name in self.dtype.names[n_base:]:
                            row += f" {float(rec[name]):.6e}"
                        f.write(row + "\n")
                else:
                    f.write(f" -1 0    Stress Period {kper + 1}\n")

    # ------------------------------------------------------------------
    # load
    # ------------------------------------------------------------------

    @classmethod
    def load(cls, f, model, nper=None, ext_unit_dict=None, check=True):
        """Load a MODFLOW-USG-T GHB package from file.

        Parameters
        ----------
        f : str or file-like
            Path to the .ghb file, or an open file handle.
        model : MfUsg
            Model to attach the package to.
        nper : int, optional
            Number of stress periods. Defaults to ``model.nper``.

        Returns
        -------
        MfUsgGhb
        """
        if model.structured:
            return ModflowGhb.load(
                f, model, nper=nper, ext_unit_dict=ext_unit_dict, check=check
            )

        if not hasattr(f, "read"):
            # read through a handle that is also closed when the load fails
            with open(f) as fh:
                return cls.load(
                    fh, model, nper=nper, ext_unit_dict=ext_unit_dict, check=check
                )

        if model.verbose:
            print("loading mfusg ghb package file...")
        if nper is None:
            nper = model.nper

        # Skip comment lines, find the header line
        line = f.readline()
        while line.startswith("#"):
            line = f.readline()
        line, npar = read_parameter_header(f, line)

        # Parse header: MXACTB IGHBCB [AUX varname ...]
        free = load_is_free(model, ext_unit_dict)
        if free:
            tokens = line.split()
        else:
            tokens = fixed_header_words(line, 2, "GHB")
        ipakcb = int(tokens[1]) if len(tokens) > 1 else 0
        options = []
        aux_names = []
        i = 2
        while i < len(tokens):
            if tokens[i].upper() in ("AUX", "AUXILIARY") and i + 1 < len(tokens):
                aux_names.append(tokens[i + 1])
                options.append(f"{tokens[i]} {tokens[i + 1]}")
                i += 2
            else:
                options.append(tokens[i])
                i += 1

        dtype = cls.get_default_dtype(structured=model.structured)
        if aux_names:
            dtype = Package.add_to_dtype(dtype, aux_names, np.float32)

        sfac_columns = cls._get_sfac_columns()
        # rows by columns in fixed format (None: free format)
        nfixed = None if free else len(cls.get_default_dtype(structured=False).names)
        params = read_list_parameters(
            f, npar, dtype, model, sfac_columns, ext_unit_dict, nfixed
        )
        spd, _ = read_disu_stress_lists(
            f,
            model,
            nper,
            dtype,
            sfac_columns,
            sfac_columns,
            params,
            ext_unit_dict,
            nfixed,
        )

        unitnumber, filenames = get_unitnumber_from_ext_unit_dict(
            model, cls, ext_unit_dict, ipakcb
        )

        return cls(
            model,
            stress_period_data=spd,
            dtype=dtype,
            ipakcb=ipakcb,
            options=options,
            extension="ghb",
            unitnumber=unitnumber,
            filenames=filenames,
        )
