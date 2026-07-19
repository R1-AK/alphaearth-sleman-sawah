# AlphaEarth Sawah Conversion, Sleman (Experimental)

**Where is sawah (rice paddy) most likely converting to housing in Sleman, Yogyakarta?**

This repository is an experimental analysis using Google DeepMind's **AlphaEarth Foundations** satellite embeddings ([Satellite Embedding V1](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL) in Google Earth Engine) to map **sawah-to-housing conversion pressure** in the peri-urban corridor of Sleman Regency, Yogyakarta, Indonesia.

> **Status: experimental and unvalidated.** Outputs are a screening indication, not a survey, not an official land-use map, and not investment or legal advice. Read the Limitations section before using any result.

![Sawah-to-housing conversion, Maguwoharjo 2014 vs 2026](assets/conversion_example_2014_2026.jpg)

*The phenomenon this experiment targets: the paddy mosaic on the Depok/Maguwoharjo fringe of Sleman filling in with housing between 2014 and 2026 (Esri World Imagery Wayback editions; colors differ between editions). AlphaEarth embeddings let us score this change automatically, per pixel, per year.*

## The question

Sleman's sawah is disappearing into housing at the urban fringe of Yogyakarta. Buyers, planners, and researchers all ask the same question from different sides: *which paddies are under the most conversion pressure right now?* This experiment answers it with three signals, all from open data:

1. **Change**: how much a pixel's annual AlphaEarth embedding moved between a multi-year baseline (2017-2019) and recent years (2023-2024). Embedding distance captures land-surface change without any training data.
2. **Where it matters**: the change signal is kept only on pixels that were cropland at baseline (ESA WorldCover class 40), optionally restricted to flat terrain (slope below 2 degrees, where sawah sits).
3. **Development pressure**: proximity to existing built-up area, as an exponential decay. Conversion happens at the edge of the city, not in the middle of a rice plain.

`conversion score = normalized embedding change x exp(-distance to built-up / 500 m)`

Pixels above the 90th percentile of the score (within baseline cropland) are flagged as **conversion hotspots**, vectorized, and ranked.

## Area of interest

Pilot bounding box `110.37 E, -7.815 S, 110.48 E, -7.725 S`: the Depok / Condongcatur / Ngaglik corridor north of Yogyakarta city, one of the fastest-converting sawah landscapes in Indonesia. Edit one line to move or grow the AOI.

![AOI overview](assets/aoi_overview.jpg)

*Pilot AOI (yellow) on the northern Yogyakarta fringe; pink circle marks the example site shown above.*

## Interactive embedding explorer

**Live: [r1-ak.github.io/alphaearth-sleman-sawah](https://r1-ak.github.io/alphaearth-sleman-sawah/)**

[![Embedding explorer: similarity search on a sawah cell](assets/explorer_screenshot.jpg)](https://r1-ak.github.io/alphaearth-sleman-sawah/)

*A similarity search in the live explorer: one sawah cell selected (circle), its 40 nearest neighbors in embedding space highlighted in pink on the map and tightly grouped in the UMAP scatter (right), with the ranked list below. Click the image to open the explorer.*

A zero-backend explorer in the spirit of [urban-embeddings-explorer](https://github.com/jankomag/urban-embeddings-explorer), but with no model inference and no vector database: AlphaEarth already provides the embeddings, and at district scale the search runs in your browser. 8,904 cells (200 m mean of the 2024 annual embedding over greater Sleman), a UMAP projection linked to the map, unsupervised k-means groups, and click-any-cell cosine similarity search over the full 64 dimensions, top 40 results ranked. Source in [`docs/`](docs/); data pipeline is the sampling + UMAP steps described above.

## What the model sees: embeddings before change detection

![Annual embeddings 2017 and 2024, and their change](assets/embeddings_to_change.jpg)

*Left and center: the AlphaEarth annual embedding for the AOI in 2017 and 2024, with three of the 64 dimensions (A01/A16/A09) mapped to RGB; similar colors mean similar land surfaces. Green tones follow the paddy/vegetation mosaic, magenta the built-up fabric. Right: 1 minus cosine similarity between the two years; bright pixels are surface change. Note the new toll road corridor appearing in the 2024 embedding (upper right) and lighting up in the change layer, along with scattered parcel-scale conversions. This change layer, masked to cropland and weighted by development pressure, becomes the conversion score below.*

## Results (first run, 19 July 2026)

The pipeline ran end to end on Earth Engine with defaults (baseline 2017-2019, recent 2023-2024, decay 500 m, p90 threshold, hotspots vectorized at 20 m). It produced **327 hotspot polygons** on baseline cropland in the AOI.

![Conversion score map](assets/results_score_map.jpg)

*Conversion score on sawah pixels. Clusters are parcel-shaped rather than salt-and-pepper, concentrated on the eastern (Maguwoharjo/Kalasan) fringe and along the urban edge, which is where conversion pressure should be.*

**Manual validation of the top 5 hotspots** against Esri Wayback imagery (2017 vs 2026 editions):

| Rank | Lat, Lon | Score | Verdict |
|---|---|---|---|
| 1 | -7.7402, 110.3833 | 0.96 | **Confirmed**: paddy blocks replaced by a completed housing estate |
| 2 | -7.7522, 110.4532 | 0.96 | **Confirmed**: field strip infilled with rows of new buildings |
| 3 | -7.7972, 110.4036 | 0.96 | **Confirmed**: paddy cleared to bare land, construction preparation |
| 4 | -7.7437, 110.4047 | 0.96 | Partial: new structures on former paddy, field partly remains |
| 5 | -7.7413, 110.4573 | 0.95 | Partial: new buildings at the farmland edge |

![Validation, ranks 1 and 3](assets/results_validation.jpg)

*Five of five top hotspots show real construction-related change; three are full sawah-to-housing conversions. This is a 5-site spot check, not a formal accuracy assessment; a labeled validation sample across all 327 polygons is the next step.*

## Quickstart

### Option A: Earth Engine Code Editor (no install)

1. Open [code.earthengine.google.com](https://code.earthengine.google.com) (requires a free noncommercial Earth Engine registration).
2. Paste the contents of [`code_editor.js`](code_editor.js) and click Run.
3. Layers: embedding change, conversion score, hotspots. The console prints the top 20 ranked hotspots with coordinates and area.

### Option B: Python

```bash
pip install -r requirements.txt
earthengine authenticate   # once
python alphaearth_sawah_conversion.py --project YOUR_EE_PROJECT_ID
```

Useful flags:

```
--base-years 2017 2018 2019   # baseline embedding years
--recent-years 2023 2024      # recent embedding years
--flat-only                   # restrict to slope < 2 deg (Copernicus GLO-30)
--export                      # export score GeoTIFF to Google Drive
```

The script prints the ranked hotspot table and writes `outputs/hotspots.geojson`.

## Interpreting the output

- **High score on former sawah near the built-up edge**: strong indication of recent or ongoing conversion, or land preparation. This is the "most likely to be bought and built on" signal.
- **Validate before believing**: open the hotspot coordinates in [Esri Wayback](https://livingatlas.arcgis.com/wayback/) and compare imagery years. Annual embeddings summarize a whole year; visual confirmation takes one minute per site.

## Data sources

| Layer | Source | Notes |
|---|---|---|
| Embeddings | `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL` | 64-dim, 10 m, annual, 2017-present |
| Land cover mask | `ESA/WorldCover/v100` (2020) | class 40 = cropland |
| Built-up (pressure) | `ESA/WorldCover/v100` (2020) | class 50 = built-up |
| Terrain (optional) | `COPERNICUS/DEM/GLO30` | slope filter for paddy terrain |

## Limitations, stated plainly

- **Annual composites hide short events.** A flood, a single harvest, or a fast build-and-finish can be smeared out. This tool sees persistent surface change, not events.
- **Crop cycles cause false positives.** Multi-year mean embeddings for baseline and recent periods damp paddy phenology noise, but do not eliminate it. Fallowing, crop switching, and drying ponds can flag as change.
- **WorldCover "cropland" is not only sawah.** Class 40 includes dryland crops. The `--flat-only` slope filter helps but is not a paddy classifier. A proper sawah mask (e.g. from phenology) would be the first real upgrade.
- **Mask year mismatch.** The cropland mask is 2020; the baseline embeddings are 2017-2019. Parcels converted in 2017-2019 may be partially missed or mislabeled.
- **Pressure model is deliberately naive.** Distance to built-up ignores roads, zoning, land prices, and irrigation status.
- **Not legal or planning advice.** Much Sleman sawah is protected agricultural land (LP2B) or zoned agricultural in the RTRW/RDTR; a high conversion score says nothing about whether conversion is lawful. Always check spatial plans and LP2B status. This tool is built for monitoring farmland loss, not for circumventing its protection.

## Credits

- AlphaEarth Foundations / Satellite Embedding dataset by Google DeepMind and Google Earth Engine.
- Open data: ESA WorldCover, Copernicus DEM.

## License

[MIT](LICENSE)
