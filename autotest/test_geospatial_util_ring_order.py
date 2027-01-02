from itertools import pairwise

import pytest
from modflow_devtools.markers import requires_pkg

from flopy.utils import import_optional_dependency
from flopy.utils.geospatial_utils import GeoSpatialUtil

shapefile = import_optional_dependency("shapefile", errors="silent")


def square(x0, y0, size, hole=False):
    # counter-clockwise exterior, clockwise hole (GeoJSON convention)
    ring = [
        (x0, y0),
        (x0 + size, y0),
        (x0 + size, y0 + size),
        (x0, y0 + size),
        (x0, y0),
    ]
    return ring[::-1] if hole else ring


# two exteriors, the smaller one first
TWO_EXTERIORS = {
    "type": "MultiPolygon",
    "coordinates": [[square(0, 0, 1)], [square(10, 0, 4)]],
}

# one exterior with two holes, the smaller hole first
TWO_HOLES = {
    "type": "Polygon",
    "coordinates": [square(0, 0, 10), square(1, 1, 1, True), square(4, 4, 4, True)],
}

# two exteriors with one hole each, the smaller polygon first
TWO_POLYGONS_WITH_HOLES = {
    "type": "MultiPolygon",
    "coordinates": [
        [square(0, 0, 3), square(1, 1, 1, True)],
        [square(10, 0, 10), square(12, 2, 6, True)],
    ],
}

CASES = {
    "two_exteriors": TWO_EXTERIORS,
    "two_holes": TWO_HOLES,
    "two_polygons_with_holes": TWO_POLYGONS_WITH_HOLES,
}


def ring_order(geo_interface):
    """Polygons and their rings as vertex sets, ignoring ring orientation."""
    polygons = geo_interface["coordinates"]
    if geo_interface["type"] == "Polygon":
        polygons = [polygons]
    return [[frozenset(map(tuple, ring)) for ring in poly] for poly in polygons]


def area(ring):
    return abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in pairwise(ring)))


def sorted_by_area(geo_interface):
    """
    Sort the polygons by the area of their exterior and the holes of each
    polygon by their area, largest first, as pyshp >= 3.2.1 does.
    """
    polygons = geo_interface["coordinates"]
    if geo_interface["type"] == "Polygon":
        polygons = [polygons]
    polygons = sorted(
        ([poly[0], *sorted(poly[1:], key=area, reverse=True)] for poly in polygons),
        key=lambda poly: area(poly[0]),
        reverse=True,
    )
    if geo_interface["type"] == "Polygon":
        return {"type": "Polygon", "coordinates": polygons[0]}
    return {"type": "MultiPolygon", "coordinates": polygons}


@requires_pkg("pyshp", name_map={"pyshp": "shapefile"})
@pytest.mark.parametrize("case", CASES)
def test_shape_keeps_ring_order(case):
    geojson = CASES[case]
    shape = shapefile.Shape._from_geojson(geojson)
    gu = GeoSpatialUtil(shape)
    assert ring_order(gu.__geo_interface__) == ring_order(geojson)
    assert ring_order(gu.flopy_geometry.__geo_interface__) == ring_order(geojson)


def stored_geo_interface(geojson, shape):
    """
    The geo interface of the case with the shape's rings, in the order of
    the shape's parts, whatever order the installed pyshp returns.
    """
    ends = [*shape.parts[1:], len(shape.points)]
    rings = iter(
        [list(shape.points[start:end]) for start, end in zip(shape.parts, ends)]
    )
    polygons = geojson["coordinates"]
    if geojson["type"] == "Polygon":
        return {"type": "Polygon", "coordinates": [next(rings) for _ in polygons]}
    return {
        "type": "MultiPolygon",
        "coordinates": [[next(rings) for _ in poly] for poly in polygons],
    }


@requires_pkg("pyshp", name_map={"pyshp": "shapefile"})
@pytest.mark.parametrize("case", CASES)
def test_shape_ring_order_restored(case, monkeypatch):
    # emulate a pyshp that returns the rings sorted by area, with a fixed
    # geo interface that does not depend on the installed pyshp
    geojson = CASES[case]
    shape = shapefile.Shape._from_geojson(geojson)
    geo_interface = sorted_by_area(stored_geo_interface(geojson, shape))
    monkeypatch.setattr(
        shapefile.Shape, "__geo_interface__", property(lambda self: geo_interface)
    )
    assert ring_order(shape.__geo_interface__) != ring_order(geojson)

    gu = GeoSpatialUtil(shape)
    assert ring_order(gu.__geo_interface__) == ring_order(geojson)
    assert ring_order(gu.flopy_geometry.__geo_interface__) == ring_order(geojson)


@requires_pkg("pyshp", name_map={"pyshp": "shapefile"})
@pytest.mark.parametrize(
    "geojson",
    [
        {"type": "Polygon", "coordinates": [square(0, 0, 1)]},
        {"type": "Point", "coordinates": [1.0, 2.0]},
        {"type": "LineString", "coordinates": [(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)]},
    ],
    ids=["polygon", "point", "linestring"],
)
def test_shape_geo_interface_unchanged(geojson, monkeypatch):
    shape = shapefile.Shape._from_geojson(geojson)
    geo_interface = shape.__geo_interface__
    monkeypatch.setattr(
        shapefile.Shape, "__geo_interface__", property(lambda self: geo_interface)
    )
    assert GeoSpatialUtil(shape).__geo_interface__ is geo_interface


@requires_pkg("pyshp", name_map={"pyshp": "shapefile"})
def test_shape_rings_not_matching_parts(monkeypatch):
    # rings that cannot be matched to the shape's parts are left as they are
    shape = shapefile.Shape._from_geojson(TWO_EXTERIORS)
    geo_interface = {
        "type": "MultiPolygon",
        "coordinates": [[square(10, 0, 4)], [square(0, 0, 2)]],
    }
    monkeypatch.setattr(
        shapefile.Shape, "__geo_interface__", property(lambda self: geo_interface)
    )
    assert GeoSpatialUtil(shape).__geo_interface__ is geo_interface
