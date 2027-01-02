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


def reordered_by_area(geo_interface):
    """Reverse the polygons and the holes of each polygon."""
    polygons = geo_interface["coordinates"]
    if geo_interface["type"] == "Polygon":
        return {
            "type": "Polygon",
            "coordinates": [polygons[0], *polygons[:0:-1]],
        }
    return {
        "type": "MultiPolygon",
        "coordinates": [[poly[0], *poly[:0:-1]] for poly in polygons[::-1]],
    }


@requires_pkg("pyshp", name_map={"pyshp": "shapefile"})
@pytest.mark.parametrize("case", CASES)
def test_shape_keeps_ring_order(case):
    geojson = CASES[case]
    shape = shapefile.Shape._from_geojson(geojson)
    gu = GeoSpatialUtil(shape)
    assert ring_order(gu.__geo_interface__) == ring_order(geojson)
    assert ring_order(gu.flopy_geometry.__geo_interface__) == ring_order(geojson)


@requires_pkg("pyshp", name_map={"pyshp": "shapefile"})
@pytest.mark.parametrize("case", CASES)
def test_shape_ring_order_restored(case, monkeypatch):
    # emulate a pyshp that returns the rings sorted by area
    geojson = CASES[case]
    geo_interface = shapefile.Shape.__geo_interface__

    def sorted_by_area(self):
        return reordered_by_area(geo_interface.fget(self))

    monkeypatch.setattr(shapefile.Shape, "__geo_interface__", property(sorted_by_area))
    shape = shapefile.Shape._from_geojson(geojson)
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
