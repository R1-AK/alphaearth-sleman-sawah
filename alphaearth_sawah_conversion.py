"""Experimental: sawah-to-housing conversion pressure in Sleman, Yogyakarta.

Uses Google DeepMind AlphaEarth Foundations satellite embeddings
(GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL, 64-dim, 10 m, annual) to score
where baseline cropland shows strong surface change close to the
built-up edge, an indication of paddy conversion to housing.

Method:
  1. Mean embedding over baseline years and recent years, re-normalized
     to unit length (embeddings are unit vectors; the mean is not).
  2. change = 1 - dot(baseline, recent)   [0 = identical, 2 = opposite]
  3. Mask to ESA WorldCover 2020 cropland (class 40), optionally slope < 2 deg.
  4. pressure = exp(-distance_to_builtup / decay)
  5. score = stretched change * pressure; hotspots = score >= 90th percentile.

Outputs: ranked hotspot table (stdout), outputs/hotspots.geojson,
optional GeoTIFF export of the score to Google Drive (--export).
"""

import argparse
import json
import os
import sys

import ee

# Depok / Condongcatur / Ngaglik corridor, north Yogyakarta fringe
AOI_BBOX = [110.37, -7.815, 110.48, -7.725]
EMBEDDINGS = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
WORLDCOVER = "ESA/WorldCover/v100/2020"
GLO30 = "COPERNICUS/DEM/GLO30"
CROPLAND, BUILTUP = 40, 50
MAX_DIST_M = 1500  # beyond this, development pressure ~ 0


def mean_unit_embedding(years, aoi):
    """Mean annual embedding over `years`, re-normalized to unit length."""
    imgs = []
    for y in years:
        img = (
            ee.ImageCollection(EMBEDDINGS)
            .filterDate(f"{y}-01-01", f"{y + 1}-01-01")
            .filterBounds(aoi)
            .mosaic()
        )
        imgs.append(img)
    mean = ee.ImageCollection(imgs).mean()
    norm = mean.pow(2).reduce(ee.Reducer.sum()).sqrt()
    return mean.divide(norm)


def build_score(base_years, recent_years, decay_m, flat_only):
    aoi = ee.Geometry.Rectangle(AOI_BBOX)

    base = mean_unit_embedding(base_years, aoi)
    recent = mean_unit_embedding(recent_years, aoi)
    change = (
        ee.Image(1)
        .subtract(base.multiply(recent).reduce(ee.Reducer.sum()))
        .rename("change")
        .clip(aoi)
    )

    wc = ee.Image(WORLDCOVER).select("Map")
    sawah = wc.eq(CROPLAND)
    if flat_only:
        dem = (
            ee.ImageCollection(GLO30)
            .select("DEM")
            .mosaic()
            .setDefaultProjection("EPSG:4326", None, 30)
        )
        sawah = sawah.And(ee.Terrain.slope(dem).lt(2))

    dist = (
        wc.eq(BUILTUP)
        .distance(ee.Kernel.euclidean(MAX_DIST_M, "meters"))
        .unmask(MAX_DIST_M)
        .clip(aoi)
    )
    pressure = dist.multiply(-1.0 / decay_m).exp().rename("pressure")

    # Percentile-stretch the change signal over sawah so the score is
    # relative to this landscape, not an absolute embedding distance.
    stats = change.updateMask(sawah).reduceRegion(
        reducer=ee.Reducer.percentile([5, 95]),
        geometry=aoi,
        scale=10,
        maxPixels=1e9,
        bestEffort=True,
        tileScale=4,
    )
    p5 = ee.Number(stats.get("change_p5"))
    p95 = ee.Number(stats.get("change_p95"))
    change_n = change.subtract(p5).divide(p95.subtract(p5)).clamp(0, 1)

    score = change_n.multiply(pressure).rename("score").updateMask(sawah)
    return aoi, score


def hotspots(aoi, score, percentile):
    thr = ee.Number(
        score.reduceRegion(
            reducer=ee.Reducer.percentile([percentile]),
            geometry=aoi,
            scale=10,
            maxPixels=1e9,
            bestEffort=True,
            tileScale=4,
        ).get("score")  # single-percentile reducers keep the plain band name
    )
    mask = score.gte(thr).selfMask()
    # Vectorize at 20 m: 10 m over the full AOI exceeds the interactive
    # memory limit, and hotspot outlines do not need single-pixel edges.
    polys = mask.reduceToVectors(
        geometry=aoi,
        scale=20,
        geometryType="polygon",
        eightConnected=True,
        maxPixels=1e9,
        tileScale=4,
    )
    ranked = score.reduceRegions(polys, ee.Reducer.mean(), scale=20, tileScale=4).map(
        lambda f: f.set(
            "area_ha", f.geometry().area(1).divide(1e4),
            "lon", f.geometry().centroid(1).coordinates().get(0),
            "lat", f.geometry().centroid(1).coordinates().get(1),
        )
    )
    # Ignore fragments smaller than ~5 pixels; they are mostly noise.
    return ranked.filter(ee.Filter.gte("area_ha", 0.05)).sort("mean", False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", default=os.environ.get("EE_PROJECT"),
                    help="Earth Engine cloud project id")
    ap.add_argument("--base-years", nargs="+", type=int, default=[2017, 2018, 2019])
    ap.add_argument("--recent-years", nargs="+", type=int, default=[2023, 2024])
    ap.add_argument("--decay", type=float, default=500.0,
                    help="pressure decay distance in meters")
    ap.add_argument("--percentile", type=int, default=90)
    ap.add_argument("--flat-only", action="store_true",
                    help="restrict to slope < 2 deg (paddy terrain)")
    ap.add_argument("--export", action="store_true",
                    help="export score GeoTIFF to Google Drive")
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()

    if not args.project:
        sys.exit("Set --project or EE_PROJECT (see https://goo.gle/ee-auth)")
    ee.Initialize(project=args.project)

    aoi, score = build_score(args.base_years, args.recent_years,
                             args.decay, args.flat_only)
    ranked = hotspots(aoi, score, args.percentile)

    top = ranked.limit(args.top).getInfo()["features"]
    print(f"\nTop {len(top)} sawah conversion-pressure hotspots "
          f"({args.base_years} -> {args.recent_years}):\n")
    print(f"{'rank':>4}  {'lat':>10}  {'lon':>10}  {'area_ha':>8}  {'score':>6}")
    for i, f in enumerate(top, 1):
        p = f["properties"]
        print(f"{i:>4}  {p['lat']:>10.5f}  {p['lon']:>10.5f}  "
              f"{p['area_ha']:>8.2f}  {p['mean']:>6.3f}")
    print("\nValidate before believing: check each site in Esri Wayback "
          "(https://livingatlas.arcgis.com/wayback/).")

    os.makedirs("outputs", exist_ok=True)
    geojson = ranked.limit(500).getInfo()
    with open("outputs/hotspots.geojson", "w", encoding="utf-8") as fh:
        json.dump(geojson, fh)
    print(f"Wrote outputs/hotspots.geojson ({len(geojson['features'])} polygons)")

    if args.export:
        task = ee.batch.Export.image.toDrive(
            image=score.unmask(0).clip(aoi),
            description="alphaearth_sleman_sawah_score",
            folder="alphaearth_sleman",
            region=aoi,
            scale=10,
            crs="EPSG:4326",
            maxPixels=1e9,
        )
        task.start()
        print("Drive export started: alphaearth_sleman/alphaearth_sleman_sawah_score")


if __name__ == "__main__":
    main()
