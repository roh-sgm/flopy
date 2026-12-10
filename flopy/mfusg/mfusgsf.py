"""mfusgsf module. Contains the MfUsgGsf class.

Grid Specification File (GSF) — USG-Transport / MODFLOW-USG.

Format (unstructured)::

    UNSTRUCTURED [GWF]                 <- header (1 or 2 tokens; GWF assumed)
    NNODES  NLAY  IZ  IC               <- node count, layer count, iz, ic
    NVERTS                             <- number of vertices
    X(1)  Y(1)  Z(1)                   <- one line per vertex (NVERTS lines)
    ...
    NODENO XC YC ZC LAY NVERT V1 .. VN <- one line per node (NNODES lines)

Primary format spec: gwutil_a section 2.17. ``NODENO`` and the per-cell vertex
ids ``V1..VN`` are 1-based in the file. Per the spec, ``IZ`` is 1 when vertex/
node elevations are supplied and ``IC`` is 1 when per-node cell specifications
are supplied; both must be 1 (the only supported case), so ``extra_header``
defaults to ``(1, 1)``. The GSF is produced by gridgen-style tools and consumed
by post-processors (FloPy's ``UnstructuredGrid.from_gridspec``); it is **not**
read by the MODFLOW-USG / USG-T solver, so there is no Fortran reader to audit.
``from_gridspec`` reads only ``NNODES`` from line 2 and derives the layer count
from the per-node ``LAY`` column, so ``IZ``/``IC`` are preserved verbatim on
load.

This class supports two mutually-exclusive modes:

* **Semantic** — build from Python with ``vertices`` + ``node_data`` (the
  primary authoring workflow; no existing ``.gsf`` required) or recover it from
  a file with ``MfUsgGsf.load(..., parse=True)``. Node and vertex references are
  0-based in the Python API and 1-based in the written file; layers are likewise
  0-based internally and 1-based in the file.
* **Raw round-trip** — ``MfUsgGsf.load`` defaults to ``parse=False`` and keeps
  the file ``lines`` verbatim for byte-faithful rewrite (what ``MfUsg.load``
  uses, and the fallback when ``parse=True`` meets an unrecognised file).

``to_grid()`` returns a fully-parsed ``UnstructuredGrid`` via
``UnstructuredGrid.from_gridspec`` in either mode.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..pakbase import Package
from .mfusg import MfUsg


def _fmt(v):
    """Format a float so it reloads exactly (repr round-trips Python floats)."""
    return repr(float(v))


class MfUsgGsf(Package):
    """MODFLOW-USG Grid Specification File (GSF) Package.

    Parameters
    ----------
    model : flopy.mfusg.MfUsg
        Parent model.
    lines : list of str, optional
        Raw lines of the GSF file (raw round-trip mode). Stored verbatim and
        written unchanged.
    vertices : array-like, optional
        Semantic mode: ``(nverts, 3)`` array of vertex ``(x, y, z)`` coordinates,
        indexed by 0-based vertex id.
    node_data : list of dict, optional
        Semantic mode: one dict per node with keys ``"xc"``, ``"yc"``,
        ``"layer"`` (0-based), ``"vertices"`` (0-based vertex ids), and optional
        ``"node"`` (0-based, defaults to list position) and ``"zc"`` (defaults
        to 0.0). ``vertices`` and ``node_data`` must be supplied together.
    header : str, optional
        Header line for semantic mode (default ``"UNSTRUCTURED"``; may be
        ``"UNSTRUCTURED GWF"``).
    nlay : int, optional
        Number of layers for semantic mode. Defaults to ``max(layer) + 1``.
    extra_header : sequence of int, optional
        The ``IZ IC`` integers on line 2 after ``NNODES NLAY`` (spec 2.17:
        elevations-supplied / cell-specs-supplied; both must be 1). Preserved
        verbatim on load; defaults to ``(1, 1)`` when authoring.
    extension : str, optional
        File extension (default "gsf").
    unitnumber : int, optional
        File unit number (default 110).
    filenames : str or list of str, optional
        Package filename override.

    Notes
    -----
    Provide either raw ``lines`` or the semantic ``vertices`` + ``node_data``,
    never both — supplying both raises ``ValueError`` (the modes are mutually
    exclusive, and ``write_file`` selects the semantic branch on
    ``node_data is not None``, so it never silently prefers one). With none of
    them the package writes an empty file.
    """

    def __init__(
        self,
        model,
        lines=None,
        vertices=None,
        node_data=None,
        header="UNSTRUCTURED",
        nlay=None,
        extra_header=None,
        extension="gsf",
        unitnumber=None,
        filenames=None,
    ):
        msg = (
            "Model object must be of type flopy.mfusg.MfUsg\n"
            f"but received type: {type(model)}."
        )
        assert isinstance(model, MfUsg), msg

        # Mutually exclusive modes, judged by explicit presence (is not None) so
        # validation matches the test write_file uses to pick a branch.
        raw_provided = lines is not None
        semantic_provided = vertices is not None or node_data is not None
        if raw_provided and semantic_provided:
            raise ValueError(
                "MfUsgGsf accepts either raw 'lines' or semantic "
                "'vertices'+'node_data', not both."
            )
        if semantic_provided and (vertices is None or node_data is None):
            raise ValueError("Semantic GSF requires both 'vertices' and 'node_data'.")

        if unitnumber is None:
            unitnumber = MfUsgGsf._defaultunit()

        filenames = self._prepare_filenames(filenames, num=1)

        super().__init__(
            model,
            extension=extension,
            name=self._ftype(),
            unit_number=unitnumber,
            filenames=filenames,
        )
        self._generate_heading()

        if semantic_provided:
            verts, nodes, nnodes, nlay = self._normalize_semantic(
                vertices, node_data, nlay
            )
            self.vertices = verts
            self.node_data = nodes
            self.nnodes = nnodes
            self.nlay = nlay
            self.header = self._normalize_header(header)
            self.extra_header = self._normalize_extra_header(extra_header)
            self.lines = None
        else:
            self.lines = list(lines) if lines else []
            self.vertices = None
            self.node_data = None
            self.nnodes = 0
            self.nlay = None
            self.header = None
            self.extra_header = None

        self.parent.add_package(self)

    # ------------------------------------------------------------------
    # Authoring / validation
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_semantic(vertices, node_data, nlay):
        """Validate semantic GSF inputs; return (verts, nodes, nnodes, nlay)."""
        verts = np.asarray(vertices, dtype=float)
        if verts.ndim != 2 or verts.shape[1] != 3:
            raise ValueError(
                "GSF 'vertices' must be an (nverts, 3) array of (x, y, z); "
                f"got shape {verts.shape}."
            )
        nverts = verts.shape[0]

        nodes = []
        for i, rec in enumerate(node_data):
            node = int(rec.get("node", i))
            if node < 0:
                raise ValueError(f"GSF node id must be 0-based (>= 0); got {node}.")
            if "xc" not in rec or "yc" not in rec:
                raise ValueError("GSF node_data requires 'xc' and 'yc'.")
            if "vertices" not in rec:
                raise ValueError("GSF node_data requires 'vertices'.")
            layer = int(rec.get("layer", 0))
            if layer < 0:
                raise ValueError(f"GSF layer must be 0-based (>= 0); got {layer}.")
            vids = [int(v) for v in rec["vertices"]]
            for v in vids:
                if v < 0 or v >= nverts:
                    raise ValueError(
                        f"GSF node {node} references vertex {v}, out of range "
                        f"[0, {nverts - 1}] (vertices are 0-based)."
                    )
            nodes.append(
                {
                    "node": node,
                    "xc": float(rec["xc"]),
                    "yc": float(rec["yc"]),
                    "zc": float(rec.get("zc", 0.0)),
                    "layer": layer,
                    "vertices": vids,
                }
            )

        ids = [r["node"] for r in nodes]
        if ids != list(range(len(ids))):
            raise ValueError(
                "GSF node ids must be contiguous and ordered 0..nnodes-1 "
                f"(no duplicates, gaps, or reordering); got {ids}."
            )

        nnodes = len(nodes)
        max_layer = max((r["layer"] for r in nodes), default=-1)
        if nlay is None:
            nlay = max_layer + 1
        elif int(nlay) < max_layer + 1:
            raise ValueError(
                f"GSF nlay={int(nlay)} is incompatible with the data: "
                f"max layer {max_layer} requires nlay >= {max_layer + 1}."
            )
        return verts, nodes, nnodes, int(nlay)

    @staticmethod
    def _normalize_header(header):
        """Validate the GSF header (only UNSTRUCTURED / UNSTRUCTURED GWF)."""
        norm = " ".join(str(header).upper().split())
        if norm not in ("UNSTRUCTURED", "UNSTRUCTURED GWF"):
            raise ValueError(
                "GSF header must be 'UNSTRUCTURED' or 'UNSTRUCTURED GWF'; "
                f"got {header!r}."
            )
        return norm

    @staticmethod
    def _normalize_extra_header(extra_header):
        """Validate the line-2 ``IZ IC`` flags (spec 2.17: both must be 1).

        ``None`` means the flags are omitted on the line, which the spec treats
        as ``1 1`` (assumed). Any explicit value must be exactly ``(1, 1)``.
        """
        if extra_header is None:
            return (1, 1)
        flags = tuple(int(x) for x in extra_header)
        if flags != (1, 1):
            raise ValueError(
                "GSF line-2 'IZ IC' flags must be (1, 1) (spec 2.17: elevations "
                f"and cell specifications both supplied); got {flags}."
            )
        return flags

    @staticmethod
    def _strip_closing(vids):
        """Drop a trailing closing vertex that duplicates the first (if any)."""
        if len(vids) > 1 and vids[0] == vids[-1]:
            return list(vids[:-1])
        return list(vids)

    @staticmethod
    def _canon_vertex_mode(mode):
        """Map vertex-mode aliases to 'shared' or 'cell'."""
        m = str(mode).lower()
        if m in ("shared", "parsimonious"):
            return "shared"
        if m in ("cell", "nonparsimonious", "non-parsimonious"):
            return "cell"
        raise ValueError(
            "vertex_mode must be 'shared'/'parsimonious' or "
            f"'cell'/'nonparsimonious'; got {mode!r}."
        )

    @classmethod
    def _build_topbottom(cls, shared_xy, cell_ivlists, top_z, bot_z, vertex_mode):
        """Build doubled top/bottom vertices + per-node vertex lists.

        Emulates the two GRIDGEN2GSF layouts (``gridgen2gsf.f90``); the primary
        format spec is gwutil_a section 2.17. Each node lists its top vertices
        (first half) then the matching bottom vertices (second half), so
        ``from_gridspec(..., split_vertices=True)`` recovers top/botm.

        * ``"shared"`` (parsimonious): one shared vertex array of ``2*nverts``
          (all tops, then all bottoms); neighbouring cells reuse vertex ids.
        * ``"cell"`` (non-parsimonious): each cell owns ``2*k`` unique vertices
          (``k`` tops then ``k`` bottoms); ids are never shared. For a quad this
          is 8 vertices/cell. This is a **non-shared generalization** of the
          GRIDGEN2GSF non-parsimonious layout: it keeps the caller's polygon
          order within each half rather than reproducing the gridgen quadtree
          corner winding (``1,4,3,2`` top, ``5,8,7,6`` bottom), so it is **not
          byte-equivalent** to GRIDGEN2GSF for any cell shape. Only the
          top-half/bottom-half split (what ``split_vertices=True`` needs) is
          guaranteed.
        """
        mode = cls._canon_vertex_mode(vertex_mode)
        if mode == "shared":
            n = len(shared_xy)
            vertices = [(shared_xy[i][0], shared_xy[i][1], top_z[i]) for i in range(n)]
            vertices += [(shared_xy[i][0], shared_xy[i][1], bot_z[i]) for i in range(n)]
            node_vlists = [
                [int(v) for v in iv] + [int(v) + n for v in iv] for iv in cell_ivlists
            ]
            return vertices, node_vlists

        # cell (non-parsimonious): unique vertices per cell, never shared
        vertices = []
        node_vlists = []
        start = 0
        for iv in cell_ivlists:
            k = len(iv)
            for v in iv:
                vertices.append((shared_xy[v][0], shared_xy[v][1], top_z[v]))
            for v in iv:
                vertices.append((shared_xy[v][0], shared_xy[v][1], bot_z[v]))
            node_vlists.append(
                list(range(start, start + k)) + list(range(start + k, start + 2 * k))
            )
            start += 2 * k
        return vertices, node_vlists

    @classmethod
    def from_grid(
        cls,
        model,
        grid,
        zverts=None,
        top_zverts=None,
        bot_zverts=None,
        vertex_mode="shared",
        header="UNSTRUCTURED",
        extra_header=None,
    ):
        """Build a semantic GSF from an ``UnstructuredGrid``.

        ``UnstructuredGrid`` does not retain per-vertex Z (``from_gridspec``
        collapses it into per-cell top/botm), so elevations must be supplied:

        * **3D top/bottom (recommended)** — pass ``top_zverts`` and ``bot_zverts``
          (each length ``nverts``). Each node lists its top vertex ids (first
          half) then the matching bottom ids (second half), the USG-T convention
          that ``from_gridspec(..., split_vertices=True)`` reconstructs into
          correct top/botm.
        * **single surface (legacy)** — pass ``zverts`` (length ``nverts``) for a
          flat single-surface GSF (shared vertices only; no layer thickness).

        ``vertex_mode`` selects the two GRIDGEN2GSF layouts (top/bottom only):
        ``"shared"``/``"parsimonious"`` (default) reuses vertex ids between
        neighbouring cells; ``"cell"``/``"nonparsimonious"`` gives every cell its
        own unique vertices (8 per quad), never shared. A per-cell closing vertex
        that duplicates the first is dropped automatically. The cell layer is
        derived from ``grid.ncpl``.
        """
        verts_xy = np.asarray(grid.verts, dtype=float)
        nverts = verts_xy.shape[0]
        iverts = [cls._strip_closing(list(iv)) for iv in grid.iverts]
        xc = np.asarray(grid.xcellcenters, dtype=float).ravel()
        yc = np.asarray(grid.ycellcenters, dtype=float).ravel()
        ncpl = np.asarray(grid.ncpl).ravel()
        layers = np.repeat(np.arange(len(ncpl)), ncpl)  # 0-based layer per cell

        have_topbot = top_zverts is not None and bot_zverts is not None
        if have_topbot and zverts is not None:
            raise ValueError(
                "Pass either 'zverts' (single surface) or "
                "'top_zverts'+'bot_zverts' (3D), not both."
            )
        if (top_zverts is None) != (bot_zverts is None):
            raise ValueError("'top_zverts' and 'bot_zverts' must be supplied together.")

        if have_topbot:
            tz = np.asarray(top_zverts, dtype=float).ravel()
            bz = np.asarray(bot_zverts, dtype=float).ravel()
            if len(tz) != nverts or len(bz) != nverts:
                raise ValueError(
                    f"'top_zverts'/'bot_zverts' must each have length {nverts} "
                    "(one per grid vertex)."
                )
            vertices, node_vlists = cls._build_topbottom(
                verts_xy, iverts, tz, bz, vertex_mode
            )
            node_data = [
                {
                    "node": c,
                    "xc": float(xc[c]),
                    "yc": float(yc[c]),
                    "zc": float((np.mean(tz[iv]) + np.mean(bz[iv])) / 2.0),
                    "layer": int(layers[c]),
                    "vertices": node_vlists[c],
                }
                for c, iv in enumerate(iverts)
            ]
        elif zverts is not None:
            if cls._canon_vertex_mode(vertex_mode) == "cell":
                raise ValueError(
                    "vertex_mode='cell' requires 3D elevations "
                    "('top_zverts'+'bot_zverts'); single-surface 'zverts' uses "
                    "shared vertices."
                )
            zv = np.asarray(zverts, dtype=float).ravel()
            if len(zv) != nverts:
                raise ValueError(
                    f"'zverts' has length {len(zv)}; expected {nverts} (one per "
                    "grid vertex)."
                )
            vertices = [(verts_xy[i, 0], verts_xy[i, 1], zv[i]) for i in range(nverts)]
            node_data = [
                {
                    "node": c,
                    "xc": float(xc[c]),
                    "yc": float(yc[c]),
                    "zc": float(np.mean(zv[iv])),
                    "layer": int(layers[c]),
                    "vertices": [int(v) for v in iv],
                }
                for c, iv in enumerate(iverts)
            ]
        else:
            raise ValueError(
                "from_grid requires elevations: pass 'top_zverts'+'bot_zverts' "
                f"(3D) or 'zverts' (single surface), each length {nverts}. "
                "UnstructuredGrid does not retain per-vertex z."
            )

        return cls(
            model,
            vertices=vertices,
            node_data=node_data,
            header=header,
            nlay=len(ncpl),
            extra_header=extra_header,
        )

    @classmethod
    def from_disv_gridprops(
        cls,
        model,
        disv_gridprops,
        top=1.0,
        botm=0.0,
        skip_degenerate=False,
        vertex_mode="shared",
        header="UNSTRUCTURED",
        extra_header=None,
    ):
        """Build a single-layer GSF from MODFLOW 6 ``disv_gridprops``.

        Mirrors the teaching-notebook workflow: the DISV 2D cell template
        (``ncpl`` cells) becomes one GSF layer with doubled top/bottom vertices,
        so ``from_gridspec(..., split_vertices=True)`` recovers ``top``/``botm``.

        Parameters
        ----------
        disv_gridprops : dict
            Must contain ``"vertices"`` (``(iv, x, y)`` records) and ``"cell2d"``
            (``[node, xc, yc, ncvert, v0, v1, ...]`` records; vertex ids 0-based).
        top, botm : float or array-like
            Top/bottom elevation, a scalar applied to every vertex or an
            array-like of length ``nvert``.
        skip_degenerate : bool, optional
            If True, cells with fewer than 3 unique vertices are dropped and the
            remaining nodes renumbered consecutively. If False (default) such a
            cell raises ``ValueError``.
        vertex_mode : str, optional
            ``"shared"``/``"parsimonious"`` (default) reuses vertex ids between
            neighbouring cells; ``"cell"``/``"nonparsimonious"`` gives every cell
            its own unique top/bottom vertices (never shared).

        Notes
        -----
        A per-cell closing vertex that duplicates the first is removed
        automatically. The result is a single layer (``nlay = 1``).
        """
        verts2d = disv_gridprops["vertices"]
        cell2d = disv_gridprops["cell2d"]
        nvert = len(verts2d)

        vx = np.array([float(v[1]) for v in verts2d])
        vy = np.array([float(v[2]) for v in verts2d])
        shared_xy = np.column_stack([vx, vy])
        top_z = np.broadcast_to(np.asarray(top, dtype=float), (nvert,))
        bot_z = np.broadcast_to(np.asarray(botm, dtype=float), (nvert,))

        kept = []  # (xc, yc, ivlist) for non-degenerate cells, in order
        for rec in cell2d:
            ncvert = int(rec[3])
            ids = cls._strip_closing([int(v) for v in rec[4 : 4 + ncvert]])
            if len(set(ids)) < 3:
                if skip_degenerate:
                    continue
                raise ValueError(
                    f"DISV cell {int(rec[0])} has {len(set(ids))} unique "
                    "vertices (< 3); pass skip_degenerate=True to drop it."
                )
            kept.append((float(rec[1]), float(rec[2]), ids))

        ivlists = [k[2] for k in kept]
        vertices, node_vlists = cls._build_topbottom(
            shared_xy, ivlists, top_z, bot_z, vertex_mode
        )
        node_data = [
            {
                "node": node,
                "xc": xc,
                "yc": yc,
                "zc": float((np.mean(top_z[ids]) + np.mean(bot_z[ids])) / 2.0),
                "layer": 0,
                "vertices": node_vlists[node],
            }
            for node, (xc, yc, ids) in enumerate(kept)
        ]

        return cls(
            model,
            vertices=vertices,
            node_data=node_data,
            header=header,
            nlay=1,
            extra_header=extra_header,
        )

    @classmethod
    def from_disu(
        cls,
        model,
        disu,
        verts,
        iverts,
        xcyc,
        header="UNSTRUCTURED",
        extra_header=None,
    ):
        """Build a GSF from a DISU package and the polygons of its cells.

        Every node gets its own vertices: the polygon at the node TOP, then
        the same polygon at the node BOT (the non-parsimonious layout), so
        the elevations of each node are kept even when they change from cell
        to cell and from layer to layer, and
        ``from_gridspec(..., split_vertices=True)`` reads back TOP and BOT.
        TOP and BOT are taken from the DISU package, which stores them as
        float32, so they can differ from the values given to it by the
        float32 rounding. The node z is the middle of TOP and BOT and the
        node layer comes from NODELAY.

        Parameters
        ----------
        model : flopy.mfusg.MfUsg
            Parent model the GSF package is attached to.
        disu : flopy.mfusg.MfUsgDisU
            DISU package with NODES, NLAY, NODELAY, TOP and BOT.
        verts : array-like, shape (nvert, 2)
            x, y of the polygon vertices.
        iverts : list of lists of int
            0-based vertex numbers of each polygon, one list per node, or one
            list per cell of a layer when every layer has the same number of
            cells (``NODELAY``), in which case they apply to every layer. A
            closing vertex equal to the first one is dropped. Any other
            repeated vertex (for example ``[0, 1, 1, 5]``) is not checked
            and is written as given.
        xcyc : array-like, shape (len(iverts), 2)
            x, y of the node centers (for a voronoi grid, its generator
            points, which are not the centroids of the cells).
        header : str, optional
            ``"UNSTRUCTURED"`` (default) or ``"UNSTRUCTURED GWF"``.
        extra_header : sequence of int, optional
            The line-2 ``IZ IC`` flags (default ``(1, 1)``).

        Returns
        -------
        MfUsgGsf
            A semantic GSF package attached to ``model``. Call
            ``write_file()`` to write it.

        Notes
        -----
        Wrong input raises ``ValueError`` before the package is created.
        This is the layout PLPROC reads with ``read_mf_usg_grid_specs()``;
        MODFLOW-USG and USG-Transport do not read a GSF.
        """
        nodes, nlay = int(disu.nodes), int(disu.nlay)
        nodelay = np.asarray(disu.nodelay.array, dtype=int).ravel()
        try:
            verts = np.asarray(verts, dtype=float)
            xcyc = np.asarray(xcyc, dtype=float)
        except (TypeError, ValueError):
            raise ValueError("verts and xcyc must be arrays of numbers")
        if verts.ndim != 2 or verts.shape[1] != 2:
            raise ValueError(f"verts must have shape (nvert, 2), got {verts.shape}")
        ncell = len(iverts)
        if ncell == nodes:
            per_layer = False
        elif nlay > 1 and ncell == nodelay[0]:
            if np.any(nodelay != ncell):
                raise ValueError(
                    "iverts has one polygon per cell of a layer, but the layers "
                    f"have different numbers of cells (nodelay {list(nodelay)})"
                )
            per_layer = True
        else:
            raise ValueError(
                f"iverts must have {nodes} polygons (one per node) or "
                f"{nodelay[0]} (one per cell of a layer), got {ncell}"
            )
        if xcyc.shape != (ncell, 2):
            raise ValueError(f"xcyc must have shape ({ncell}, 2), got {xcyc.shape}")
        rings = []
        for c, iv in enumerate(iverts):
            ids = []
            for v in iv:
                if isinstance(v, (bool, np.bool_)) or not isinstance(
                    v, (int, np.integer)
                ):
                    raise ValueError(f"polygon {c}: vertex {v!r} is not an integer")
                if not 0 <= v < len(verts):
                    raise ValueError(f"polygon {c}: vertex {v} out of range")
                ids.append(int(v))
            ids = cls._strip_closing(ids)
            if len(set(ids)) < 3:
                raise ValueError(f"polygon {c}: fewer than 3 distinct vertices")
            rings.append(ids)

        top = np.concatenate([np.ravel(disu.top[k].array) for k in range(nlay)])
        bot = np.concatenate([np.ravel(disu.bot[k].array) for k in range(nlay)])
        layer = np.repeat(np.arange(nlay), nodelay)
        vertices, node_data = [], []
        for n in range(nodes):
            c = n % ncell if per_layer else n
            k = len(rings[c])
            xy = verts[rings[c]]
            start = len(vertices)
            vertices += [(x, y, float(top[n])) for x, y in xy]
            vertices += [(x, y, float(bot[n])) for x, y in xy]
            node_data.append(
                {
                    "node": n,
                    "xc": float(xcyc[c, 0]),
                    "yc": float(xcyc[c, 1]),
                    "zc": float((float(top[n]) + float(bot[n])) / 2.0),
                    "layer": int(layer[n]),
                    "vertices": list(range(start, start + 2 * k)),
                }
            )
        return cls(
            model,
            vertices=vertices,
            node_data=node_data,
            header=header,
            nlay=nlay,
            extra_header=extra_header,
        )

    # ------------------------------------------------------------------
    # write_file
    # ------------------------------------------------------------------
    def write_file(self, check=False):
        """Write the GSF file (semantic if authored, else raw lines)."""
        with open(self.fn_path, "w") as f:
            if self.node_data is not None:
                self._write_semantic(f)
            else:
                for line in self.lines:
                    f.write(line if line.endswith("\n") else line + "\n")

    def _write_semantic(self, f):
        """Write semantic vertex/node data as a valid GSF (1-based file ids)."""
        f.write(f"{self.header}\n")
        extra = " ".join(str(int(x)) for x in self.extra_header)
        line2 = f"{self.nnodes} {self.nlay}"
        if extra:
            line2 += " " + extra
        f.write(line2 + "\n")
        f.write(f"{len(self.vertices)}\n")
        for x, y, z in self.vertices:
            f.write(f"{_fmt(x)} {_fmt(y)} {_fmt(z)}\n")
        for rec in self.node_data:
            verts1 = " ".join(str(v + 1) for v in rec["vertices"])
            f.write(
                f"{rec['node'] + 1} {_fmt(rec['xc'])} {_fmt(rec['yc'])} "
                f"{_fmt(rec['zc'])} {rec['layer'] + 1} "
                f"{len(rec['vertices'])} {verts1}\n"
            )

    # ------------------------------------------------------------------
    # to_grid
    # ------------------------------------------------------------------
    def to_grid(self):
        """Return an ``UnstructuredGrid`` parsed from this GSF.

        Requires the GSF file to exist on disk; if it was created
        programmatically it is written first.

        Returns
        -------
        flopy.discretization.UnstructuredGrid
        """
        from ..discretization.unstructuredgrid import UnstructuredGrid

        path = self.fn_path
        if not Path(path).exists():
            self.write_file()
        return UnstructuredGrid.from_gridspec(path, split_vertices=True)

    # ------------------------------------------------------------------
    # load
    # ------------------------------------------------------------------
    @classmethod
    def load(cls, f, model, nper=None, ext_unit_dict=None, check=False, parse=False):
        """Load an existing GSF file.

        By default (``parse=False``) the file ``lines`` are kept verbatim for a
        byte-faithful round-trip. With ``parse=True`` the file is parsed into
        semantic ``vertices`` + ``node_data``; if it cannot be parsed (or is
        inconsistent) the loader falls back to the raw round-trip instead of
        writing partial data.
        """
        msg = (
            "Model object must be of type flopy.mfusg.MfUsg\n"
            f"but received type: {type(model)}."
        )
        assert isinstance(model, MfUsg), msg

        if model.verbose:
            print("loading gsf package file...")

        if hasattr(f, "read"):
            fh = f
        else:
            fh = open(f, "r")

        try:
            lines = fh.readlines()
        finally:
            if not hasattr(f, "read"):
                fh.close()

        unitnumber = None
        filenames = [None]
        if ext_unit_dict is not None:
            unitnumber_ext, fname_ext = model.get_ext_dict_attr(
                ext_unit_dict, filetype=cls._ftype()
            )
            if unitnumber_ext is not None:
                unitnumber = unitnumber_ext
            if fname_ext is not None:
                filenames = [fname_ext]

        if parse:
            try:
                kw = cls._parse_semantic(lines)
                return cls(model, **kw, unitnumber=unitnumber, filenames=filenames)
            except (ValueError, IndexError) as e:
                if model.verbose:
                    print(f"  GSF semantic parse failed ({e}); keeping raw round-trip.")

        return cls(
            model,
            lines=lines,
            unitnumber=unitnumber,
            filenames=filenames,
        )

    @classmethod
    def _parse_semantic(cls, lines):
        """Parse raw GSF lines into semantic 0-based constructor kwargs.

        Raises ``ValueError``/``IndexError`` on any structural problem so
        ``load`` can fall back to the raw round-trip.
        """
        filtered = [
            ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")
        ]

        # Header must be exactly UNSTRUCTURED / UNSTRUCTURED GWF (e.g.
        # 'UNSTRUCTURED EXTRA GWF' is rejected -> raw fallback).
        header = cls._normalize_header(filtered[0])

        # Line 2: 'NNODES NLAY' (IZ/IC omitted, assumed 1 1) or
        # 'NNODES NLAY IZ IC' with IZ==IC==1. Anything else is a parse failure
        # rather than a silent reinterpretation.
        line2 = filtered[1].split()
        if len(line2) == 2:
            extra_header = None
        elif len(line2) == 4:
            extra_header = [int(line2[2]), int(line2[3])]
            if extra_header != [1, 1]:
                raise ValueError(
                    f"GSF line-2 'IZ IC' flags must be 1 1; got {extra_header}."
                )
        else:
            raise ValueError(
                "GSF line 2 must be 'NNODES NLAY' or 'NNODES NLAY IZ IC'; got "
                f"{filtered[1].strip()!r}."
            )
        nnodes = int(line2[0])
        nlay = int(line2[1])

        nverts = int(filtered[2].split()[0])

        idx = 3
        vertices = []
        for _ in range(nverts):
            p = filtered[idx].split()
            idx += 1
            vertices.append((float(p[0]), float(p[1]), float(p[2])))

        node_data = []
        for n in range(nnodes):
            p = filtered[idx].split()
            idx += 1
            inode = int(p[0])
            if inode != n + 1:
                raise ValueError(
                    "GSF node numbers must be supplied as 1..nnode in order; "
                    f"expected {n + 1}, got {inode}."
                )
            nv = int(p[5])
            vids = [int(p[6 + k]) - 1 for k in range(nv)]
            node_data.append(
                {
                    "node": n,
                    "xc": float(p[1]),
                    "yc": float(p[2]),
                    "zc": float(p[3]),
                    "layer": int(float(p[4])) - 1,
                    "vertices": vids,
                }
            )

        if idx < len(filtered):
            raise ValueError(
                f"GSF has {len(filtered) - idx} unexpected non-comment line(s) "
                f"after the {nnodes} node record(s)."
            )

        return {
            "vertices": vertices,
            "node_data": node_data,
            "header": header,
            "nlay": nlay,
            "extra_header": extra_header,
        }

    @staticmethod
    def _ftype():
        return "GSF"

    @staticmethod
    def _defaultunit():
        return 110
