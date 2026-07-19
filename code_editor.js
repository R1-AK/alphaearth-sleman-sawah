// Experimental: sawah-to-housing conversion pressure, Sleman, Yogyakarta.
// AlphaEarth (Satellite Embedding V1) change x development pressure on
// baseline cropland. Paste into code.earthengine.google.com and Run.
// See README.md for method and limitations. Not legal or planning advice.

var AOI = ee.Geometry.Rectangle([110.37, -7.815, 110.48, -7.725]);
var BASE_YEARS = [2017, 2018, 2019];
var RECENT_YEARS = [2023, 2024];
var DECAY_M = 500;
var PCTL = 90;
var MAX_DIST_M = 1500;

var emb = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL');

function meanUnitEmbedding(years) {
  var imgs = years.map(function (y) {
    return emb.filterDate(y + '-01-01', (y + 1) + '-01-01')
              .filterBounds(AOI).mosaic();
  });
  var mean = ee.ImageCollection(imgs).mean();
  var norm = mean.pow(2).reduce(ee.Reducer.sum()).sqrt();
  return mean.divide(norm);
}

var base = meanUnitEmbedding(BASE_YEARS);
var recent = meanUnitEmbedding(RECENT_YEARS);
var change = ee.Image(1)
  .subtract(base.multiply(recent).reduce(ee.Reducer.sum()))
  .rename('change').clip(AOI);

var wc = ee.Image('ESA/WorldCover/v100/2020').select('Map');
var sawah = wc.eq(40);

var dist = wc.eq(50)
  .distance(ee.Kernel.euclidean(MAX_DIST_M, 'meters'))
  .unmask(MAX_DIST_M).clip(AOI);
var pressure = dist.multiply(-1 / DECAY_M).exp();

var stats = change.updateMask(sawah).reduceRegion({
  reducer: ee.Reducer.percentile([5, 95]),
  geometry: AOI, scale: 10, maxPixels: 1e9, bestEffort: true
});
var p5 = ee.Number(stats.get('change_p5'));
var p95 = ee.Number(stats.get('change_p95'));
var changeN = change.subtract(p5).divide(p95.subtract(p5)).clamp(0, 1);

var score = changeN.multiply(pressure).rename('score').updateMask(sawah);

var thr = ee.Number(score.reduceRegion({
  reducer: ee.Reducer.percentile([PCTL]),
  geometry: AOI, scale: 10, maxPixels: 1e9, bestEffort: true
}).get('score_p' + PCTL));

var hot = score.gte(thr).selfMask();
var polys = hot.reduceToVectors({
  geometry: AOI, scale: 10, geometryType: 'polygon',
  eightConnected: true, maxPixels: 1e9
});
var ranked = score.reduceRegions(polys, ee.Reducer.mean(), 10)
  .map(function (f) {
    var c = f.geometry().centroid(1).coordinates();
    return f.set('area_ha', f.geometry().area(1).divide(1e4),
                 'lon', c.get(0), 'lat', c.get(1));
  })
  .filter(ee.Filter.gte('area_ha', 0.05))
  .sort('mean', false);

Map.centerObject(AOI, 13);
Map.setOptions('SATELLITE');
Map.addLayer(change, {min: 0, max: 0.6, palette: ['0b1d14', '14557b', 'e8a87c', 'c4491d']},
  'embedding change (all pixels)', false);
Map.addLayer(score, {min: 0, max: 0.7, palette: ['f2f3ee', 'e8a87c', 'c4491d', '7a1f00']},
  'conversion score (sawah only)');
Map.addLayer(ranked.style({color: 'ffd400', fillColor: '00000000', width: 2}),
  {}, 'hotspots (top ' + (100 - PCTL) + '%)');

print('Top 20 conversion-pressure hotspots', ranked.limit(20));
print('Validate in Esri Wayback before believing:',
  'https://livingatlas.arcgis.com/wayback/');
