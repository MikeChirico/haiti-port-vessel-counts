"""Shared export helpers for both the point-based and raster-based bound pipelines."""
import json
import subprocess
from pathlib import Path

from shapely.geometry import mapping


def write_geojson(geom, properties: dict, path: Path):
    fc = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
        "features": [{"type": "Feature", "properties": properties, "geometry": mapping(geom)}],
    }
    path.write_text(json.dumps(fc))


def geojson_to_shapefile(geojson_path: Path, shp_path: Path):
    subprocess.run(
        ["ogr2ogr", "-f", "ESRI Shapefile", str(shp_path), str(geojson_path), "-a_srs", "EPSG:4326"],
        check=True,
    )


def geojson_to_gpkg(geojson_path: Path, gpkg_path: Path, layer_name: str | None = None):
    """
    GeoPackage instead of Shapefile: single file (no .shp/.shx/.dbf/.prj sidecar
    quartet to keep track of), no 10-char DBF field name truncation (shapefile
    output silently renamed n_vessel_stops -> n_vessel_s and n_distinct_vessels
    -> n_distinct earlier in this project), and multiple layers can share one
    file if you want to consolidate later.
    """
    cmd = ["ogr2ogr", "-f", "GPKG", str(gpkg_path), str(geojson_path), "-a_srs", "EPSG:4326"]
    if layer_name:
        cmd += ["-nln", layer_name]
    subprocess.run(cmd, check=True)
