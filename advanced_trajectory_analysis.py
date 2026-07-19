"""Label-free trajectory analytics on AlphaEarth embeddings (experimental).

Three retrospective, label-free products over the Sleman AOI, all derived
from the 8-year annual embedding trajectory (2017-2024) of each cropland
pixel:

  1. Break year: the year of maximum consecutive-year embedding change
     (argmax over the 7 year-pair cosine distances), i.e. WHEN each pixel
     changed most, not just whether it changed.
  2. Search-by-example: mean cosine similarity between each pixel's annual
     embeddings and those of a single confirmed conversion exemplar
     (the rank-1 validated hotspot). One example, no training data.
  3. Trajectory clustering: unsupervised k-means over the 7-delta profile,
     to surface change typologies (stable, early conversion, recent
     conversion, gradual/noisy change) without labels.

Everything runs at 20 m with tileScale to stay inside interactive limits.
"""

import argparse
import os

import ee

AOI_BBOX = [110.37, -7.815, 110.48, -7.725]
EMBEDDINGS = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
WORLDCOVER = "ESA/WorldCover/v100/2020"
YEARS = list(range(2017, 2025))
# Rank-1 validated hotspot from the first run (housing estate on sawah)
EXEMPLAR = (110.38329, -7.74018)


def init(project, key_file=None):
    if key_file:
        creds = ee.ServiceAccountCredentials(None, key_file=key_file)
        ee.Initialize(creds, project=project)
    else:
        ee.Initialize(project=project)


def annual_embeddings(aoi):
    ic = ee.ImageCollection(EMBEDDINGS)
    return {
        y: ic.filterDate(f"{y}-01-01", f"{y + 1}-01-01").filterBounds(aoi).mosaic()
        for y in YEARS
    }


def delta_stack(emb):
    """7-band image: 1 - cosine similarity between consecutive years."""
    bands = []
    for y0, y1 in zip(YEARS[:-1], YEARS[1:]):
        d = (
            ee.Image(1)
            .subtract(emb[y0].multiply(emb[y1]).reduce(ee.Reducer.sum()))
            .rename(f"d{y1}")
        )
        bands.append(d)
    return ee.Image.cat(bands)


def break_year(deltas, sawah):
    """Year of maximum consecutive change, masked to meaningful change."""
    arr = deltas.toArray()
    idx = arr.arrayArgmax().arrayGet([0]).rename("break_idx")
    year = idx.add(YEARS[1]).rename("break_year")
    maxd = arr.arrayReduce(ee.Reducer.max(), [0]).arrayGet([0]).rename("max_delta")
    # Only show a break year where change is non-trivial.
    return year.updateMask(sawah.And(maxd.gt(0.15))), maxd


def exemplar_similarity(emb, aoi, sawah):
    """Mean cosine similarity of each pixel's trajectory to the exemplar's."""
    pt = ee.Geometry.Point(EXEMPLAR).buffer(40)
    sims = []
    for y in YEARS:
        vec = emb[y].reduceRegion(
            reducer=ee.Reducer.mean(), geometry=pt, scale=10,
            maxPixels=1e8, tileScale=4,
        )
        const = ee.Image.constant(vec.values(emb[y].bandNames()))
        norm = const.pow(2).reduce(ee.Reducer.sum()).sqrt()
        unit = const.divide(norm)
        sims.append(emb[y].multiply(unit).reduce(ee.Reducer.sum()))
    sim = ee.ImageCollection(sims).mean().rename("exemplar_sim")
    return sim.updateMask(sawah).clip(aoi)


def clusters(deltas, aoi, sawah, k=5, n_samples=4000):
    """Unsupervised k-means over the 7-delta trajectory profile."""
    masked = deltas.updateMask(sawah)
    sample = masked.sample(
        region=aoi, scale=20, numPixels=n_samples, seed=42,
        tileScale=4, geometries=False,
    )
    clusterer = ee.Clusterer.wekaKMeans(k).train(sample)
    cluster_img = masked.cluster(clusterer).rename("cluster")
    # Cluster mean profiles, computed from a fresh classified sample.
    labeled = masked.addBands(cluster_img).sample(
        region=aoi, scale=20, numPixels=2000, seed=7,
        tileScale=4, geometries=False,
    )
    return cluster_img.clip(aoi), labeled


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", default=os.environ.get("EE_PROJECT"))
    ap.add_argument("--key-file", default=None,
                    help="optional service account key JSON")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    init(args.project, args.key_file)

    aoi = ee.Geometry.Rectangle(AOI_BBOX)
    sawah = ee.Image(WORLDCOVER).select("Map").eq(40)
    emb = annual_embeddings(aoi)
    deltas = delta_stack(emb)

    year, _ = break_year(deltas, sawah)
    sim = exemplar_similarity(emb, aoi, sawah)
    cluster_img, labeled = clusters(deltas, aoi, sawah, k=args.k)

    # Cluster mean delta profiles (small table, printed for interpretation)
    rows = labeled.getInfo()["features"]
    import collections
    acc = collections.defaultdict(lambda: [0.0] * (len(YEARS) - 1))
    cnt = collections.Counter()
    for f in rows:
        p = f["properties"]
        c = int(p["cluster"])
        cnt[c] += 1
        for i, y in enumerate(YEARS[1:]):
            acc[c][i] += p[f"d{y}"]
    print("\nCluster mean delta profiles (consecutive-year embedding change):")
    header = "cluster    n  " + "  ".join(f"d{y}" for y in YEARS[1:])
    print(header)
    for c in sorted(cnt):
        prof = "  ".join(f"{v / cnt[c]:.3f}" for v in acc[c])
        print(f"{c:>7} {cnt[c]:>4}  {prof}")
    print("\nInterpretation guide: flat-low = stable sawah; one early spike ="
          "\nearly conversion; one late spike = recent conversion; elevated"
          "\nthroughout = gradual change or crop-cycle noise.")
    return year, sim, cluster_img


if __name__ == "__main__":
    main()
