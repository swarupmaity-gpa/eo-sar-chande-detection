# Sentinel-1 + Sentinel-2 Vegetation Change Detection Pipeline

This repository contains a fully automated multi-sensor change detection workflow that performs vegetation change analysis using fused **Sentinel-1 SAR** and **Sentinel-2 optical** satellite imagery.

---

##  Features

* STAC-based automated image discovery
* AOI-based selection with full-coverage filtering
* CRS unification and raster grid alignment
* NDVI computation from Sentinel-2
* Sigma0 (dB) backscatter derivation from Sentinel-1
* ΔNDVI and ΔSAR change index computation
* Four-class fused change classification:

  * **0 – Stable**
  * **1 – Vegetation Loss**
  * **2 – Vegetation Gain**
  * **3 – Mixed / Uncertain**
* Intermediate and final plotting for diagnostics
* Outputs in GeoTIFF and PNG formats

---

##  Workflow Overview

1. Load AOI (GeoJSON or shapefile)
2. Query Sentinel-1 and Sentinel-2 scenes from STAC
3. Select images fully covering AOI
4. Reproject all rasters to AOI CRS
5. Align rasters pixel-to-pixel
6. Compute NDVI (S2) and backscatter (S1)
7. Compute temporal differences:

   * ΔNDVI
   * ΔSAR
8. Classify each pixel into change category
9. Save and visualize results

---

##  Classification Logic

| Class Value | Meaning                         |
| ----------- | ------------------------------- |
| **0**       | No change                       |
| **1**       | Vegetation loss                 |
| **2**       | Vegetation gain                 |
| **3**       | Conflicting NDVI & SAR response |

---

## 🛠 Requirements

Python 3.10+

Core libraries:

```
xarray
numpy
pandas
geopandas
rasterio
pystac-client
odc-stac
matplotlib
shapely
```

Install from:

```
pip install -r requirements.txt
```

---

##  Running the Pipeline

```
python change_detection.py
```

You will be interactively prompted for:

* STAC server URL
* AOI file path
* Output directory
* Year A
* Year B

---

##  Outputs

### Produced files include:

* Aligned NDVI and SAR rasters
* ΔNDVI and ΔSAR change maps
* Final classification raster
* Visual plots of each stage

---

##  Output Example

```
output/
 ├── delta_sar_db.png
 ├── delta_sar_db.tif
 ├── delta_ndvi.png
 ├── delta_ndvi.tif
 ├── classification.tif
 ├── classification.png

```

---

##  Interpretation

* Large blue regions = stable areas
* Red clusters = vegetation loss
* Cyan areas = vegetation gain
* Pink areas = uncertain or conflicting signals

---

##  Suggested Improvements

* Apply smoothing (majority filter)
* Use seasonal composites
* Validate results against RGB imagery or S1 backscatter

---

##  License

MIT License.

---

##  Contributions

PRs and enhancements are welcome!
