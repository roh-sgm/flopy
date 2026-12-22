"""
Shared helpers for the full horizontal anisotropy options of the LPF and BCF
packages of USG-Transport: the option words XANISO, XANISOIMP and ANGLEK, and
the ANGLEK array of each layer.
"""

import copy
import warnings

import numpy as np

from ..utils import Util3d

_BOTH_WORDS = (
    "XANISO and XANISOIMP select two different ways to apply the same term, "
    "and what USG-Transport does with both is not defined. FloPy does not "
    "accept them together: keep only one of them."
)
_NO_PLACE = (
    "ANGLEK cannot be used with IKCFLAG != 0: USG-Transport does not read "
    "arrays by node in that case, so the file has no place for ANGLEK."
)


def check_xaniso(xaniso, xanisoimp):
    """XANISO and XANISOIMP exclude each other."""
    if xaniso and xanisoimp:
        raise ValueError(_BOTH_WORDS)


def make_anglek(model, anglek, locat):
    """ANGLEK as a Util3d, or None. Warns when the values look like degrees."""
    if anglek is None:
        return None
    nrow, ncol, nlay, _ = model.nrow_ncol_nlay_nper
    anglek = Util3d(
        model, (nlay, nrow, ncol), np.float32, anglek, name="anglek", locat=locat
    )
    if any(np.any(np.abs(u2d.array) > 2.0 * np.pi) for u2d in anglek.util_2ds):
        warnings.warn(
            "ANGLEK has absolute values above 2*pi. It is read in radians; "
            "check that it is not given in degrees.",
            UserWarning,
        )
    return anglek


def angle_entry(u2d):
    """File entry of an ANGLEK or ANGLEX array. The default format has 7
    significant digits; 9 are written instead, which keep a REAL value. Any
    other format and an array given as a file name are left as they are. The
    format attribute of the array is the same after the call."""
    fmt = u2d.format
    default = ("E", fmt.default_float_width, fmt.default_float_decimal)
    if (
        u2d.vtype == str
        or fmt.binary
        or (fmt.format, fmt.width, fmt.decimal) != default
    ):
        return u2d.get_file_entry()
    u2d.format = copy.copy(fmt)
    u2d.format.fortran = f"({fmt.npl}E16.8)"
    try:
        return u2d.get_file_entry()
    finally:
        u2d.format = fmt


def xaniso_words(package, ikcflag):
    """Option words to write for a package. ANGLEK goes before XANISOIMP, so
    that it cannot replace the implicit option if the words act in order."""
    if package.anglek is not None and ikcflag != 0:
        raise ValueError(_NO_PLACE)
    check_xaniso(package.xaniso, package.xanisoimp)
    words = []
    if package.xaniso:
        words.append("XANISO")
    if package.anglek is not None:
        words.append("ANGLEK")
    if package.xanisoimp:
        words.append("XANISOIMP")
    return words


def read_xaniso_words(f_obj, text_list, ikcflag):
    """
    Flags (xaniso, xanisoimp, anglek) from the words of item 1, in any order
    and case. Closes the file before raising an error.
    """
    words = {text.upper() for text in text_list}
    xaniso, xanisoimp, anglek = (
        word in words for word in ("XANISO", "XANISOIMP", "ANGLEK")
    )
    message = None
    if xaniso and xanisoimp:
        message = f"Item 1 of the file has both XANISO and XANISOIMP. {_BOTH_WORDS}"
    elif anglek and ikcflag != 0:
        message = f"Item 1 of the file has ANGLEK and IKCFLAG={ikcflag}. {_NO_PLACE}"
    if message is not None:
        f_obj.close()
        raise ValueError(message)
    return xaniso, xanisoimp, anglek
