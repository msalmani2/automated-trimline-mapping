# Random Forest Classification for Greenland Trimzone Mapping

Hi! This repository contains a complete workflow for mapping Little Ice Age (LIA) trimzones in Greenland using Random Forest classification. I developed this as part of my research to automate the identification of deglaciated zones between the current ice margin and the LIA trimline.

## What This Does

The workflow uses satellite imagery (Sentinel-2), elevation data (ArcticDEM), and distance-to-ice measurements to classify five land cover types:
- **Trimzone** (our target - the deglaciated LIA zone)
- **Ice** (glaciers and ice sheet)
- **Water** (ocean, fjords, lakes)
- **Rock** (exposed bedrock)
- **Vegetation** (tundra, grassland)

Everything runs in a single Jupyter notebook - no need to switch between multiple files!

## Quick Start

### 1. Set Up Environment

First, create the conda environment with all required packages:

```bash
conda env create -f environment.yml
conda activate greenland-classification
```

### 2. Get the Ice Mask Data

You'll need to download the PROMICE-2022 Ice Mask. This is a high-quality ice margin dataset for Greenland.

**Download from:**
> Luetzenburg, G., Korsgaard, N. J., Deichmann, A. K., Socher, T., Gleie, K., Scharffenberger, T., et al. (2025). PROMICE-2022 Ice Mask [Data set]. GEUS Dataverse. https://doi.org/10.22008/FK2/O8CLRE

**After downloading:**
1. Extract the file `02-PROMICE-2022-IceMask-polygon.gpkg`
2. Place it in: `data/ice_mask/02-PROMICE-2022-IceMask-polygon.gpkg`

### 3. Authenticate with Google Earth Engine

You need a Google account to download satellite imagery. In the notebook, run:

```python
import ee
ee.Authenticate(auth_mode='notebook')
ee.Initialize()
```

This only needs to be done once!

### 4. Run the Workflow

Open and run `notebooks/Complete_RF_Workflow.ipynb`. The notebook guides you through:
1. **Training** a Random Forest model (or use a pre-trained one)
2. **Downloading** Sentinel-2 imagery and elevation data for your area
3. **Classifying** the imagery to map trimzones

## What You Need

### Required Data
- **Ice mask**: PROMICE-2022 Ice Mask (see download instructions above)
- **Training data**: The notebook includes a pre-trained model, but you can also train your own if you have labeled samples

### Software Requirements
- Python 3.9+
- Jupyter Notebook
- Google Earth Engine account (free)
- All Python packages are in `environment.yml`

## Directory Structure

```
GrIS_Classification_RF/
├── notebooks/
│   └── Complete_RF_Workflow.ipynb    # Main workflow (start here!)
├── scripts/
│   ├── myGEE_Functions.py            # Helper functions for Earth Engine
│   └── classify_raster.py            # Classification utilities
├── data/
│   ├── ice_mask/                     # Put PROMICE ice mask here
│   └── processed/                    # Downloaded imagery goes here
├── models/                            # Trained models saved here
├── environment.yml                    # Conda environment file
└── README.md                          # This file
```

## How It Works

1. **Training**: The model learns from labeled examples of each land cover class using spectral bands, elevation, and distance to ice
2. **Download**: You draw a box on an interactive map, and the notebook downloads Sentinel-2 and ArcticDEM data
3. **Classification**: The trained model predicts land cover classes for every pixel in your area

The whole process is optimized for speed with geometry simplification and spatial indexing.

## Tips & Troubleshooting

### If downloads are slow:
- Use a smaller area of interest
- Increase the resolution (e.g., 30m instead of 10m)

### If classification takes too long:
- The notebook uses optimized settings (200m simplification, 20km buffer)
- You can reduce the area size or resolution

### If you get authentication errors:
- Make sure you ran `ee.Authenticate(auth_mode='notebook')` first
- Check that you have a Google account

### If results look wrong:
- Check the Sentinel-2 visualization on the map - is it cloud-free?
- Try adjusting the probability threshold (default is 0.95)
- Consider adding more training data for your specific region

## Output

The classification produces a GeoTIFF raster where each pixel has a class value:
- **1** = Trimzone
- **2** = Ice
- **3** = Water
- **4** = Rock
- **5** = Vegetation
- **-1** = Unknown/Uncertain (low confidence)

You can open this in QGIS, ArcGIS, or any GIS software for visualization and analysis.


## Need Help?

Feel free to open an issue or email me at msalmani@buffalo.edu if you run into problems! I'm happy to help troubleshoot.

## License

This code is provided for research purposes. Please cite appropriately if you use it in your work.

---

**Note**: This workflow was developed for Greenland trimzone mapping but can be adapted for other glaciated regions with appropriate ice mask dataset.

Good luck with your research! 🏔️❄️

