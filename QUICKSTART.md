# Quick Start Guide

Get up and running in 5 minutes!

## Step 1: Clone the Repository

```bash
git clone <your-repo-url>
cd GrIS_Classification_RF
```

## Step 2: Set Up Environment

```bash
conda env create -f environment.yml
conda activate greenland-classification
```

This installs all required packages including:
- Earth Engine Python API
- geemap (for interactive maps)
- scikit-learn (for Random Forest)
- rasterio (for raster processing)
- geopandas (for vector data)

## Step 3: Download Ice Mask

1. Visit: https://doi.org/10.22008/FK2/O8CLRE
2. Download: `02-PROMICE-2022-IceMask-polygon.gpkg`
3. Place in: `data/ice_mask/02-PROMICE-2022-IceMask-polygon.gpkg`

## Step 4: Authenticate Earth Engine

Start Jupyter:
```bash
jupyter notebook
```

Open `notebooks/Complete_RF_Workflow.ipynb` and run the authentication cells:

```python
import ee
ee.Authenticate(auth_mode='notebook')
ee.Initialize()
```

A browser window will open - sign in with your Google account.

## Step 5: Run the Workflow!

Follow the notebook cells in order:
1. **Part 1**: Setup (already done!)
2. **Part 2**: Train model (or skip if using pre-trained)
3. **Part 3**: Draw your area on the map and download data
4. **Part 4**: Classify and get results!

## Expected Time

- Environment setup: 5-10 minutes
- Authentication: 1 minute (one-time)
- Model training: 2-5 minutes (optional)
- Data download: 5-15 minutes (depends on area size)
- Classification: 5-20 minutes (depends on area size)

**Total: ~30-60 minutes for your first run**

## Troubleshooting

### "No module named 'ee'"
- Make sure you activated the conda environment: `conda activate greenland-classification`

### "No project found" error
- Use `ee.Authenticate(auth_mode='notebook')` not just `ee.Authenticate()`

### Downloads are slow
- Use a smaller area or lower resolution (30m instead of 10m)

### Need help?
- Check the main README.md
- Open an issue on GitHub

## What You'll Get

After running the workflow, you'll have:
- A classified raster showing trimzones, ice, water, rock, and vegetation
- All intermediate files (Sentinel-2 imagery, DEM, proximity raster)
- A trained model you can reuse for other areas

Happy mapping! 🗺️

