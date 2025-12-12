"""
Apply trained Random Forest model to classify Sentinel-2 rasters.

This script can work in two modes:
1. Direct mode: Load existing rasters and classify
2. Interactive mode: Use geemap to draw ROI, download Sentinel-2/DEM, 
   compute distance-to-ice, then classify

This script loads Sentinel-2, DEM, and proximity rasters, computes
spectral indices, and applies the trained RF model to create a
classified output raster.
"""

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
import joblib
from pathlib import Path
import argparse
from tqdm import tqdm
import sys
import os

# Add scripts directory to path so we can import myGEE_Functions
sys.path.insert(0, str(Path(__file__).parent))
try:
    import myGEE_Functions as my
    import ee
    import geemap
    import geopandas as gpd
    from shapely.strtree import STRtree
    GEE_AVAILABLE = True
except ImportError:
    GEE_AVAILABLE = False

# Small constant to avoid division by zero in index calculations
EPS = 1e-6
# L constant for SAVI index
L = 0.5

# Band order in Sentinel-2 raster (assuming standard order)
# Adjust if your raster has different band order!
BAND_INDEX = {
    "B2": 0,
    "B3": 1,
    "B4": 2,
    "B5": 3,
    "B6": 4,
    "B7": 5,
    "B8": 6,
    "B8A": 7,
    "B9": 8,
    "B11": 9,
    "B12": 10
}

# Feature order must match training!
FEATURE_COLS = [
    "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12",
    "elevation",
    "Distance_to_Ice",
    'NDVI', 'NDWI', 'NDBI', 'NDSI', 'SAVI', 'GNDVI', 'MNDWI'
]


def compute_index(index_name, s2_stack):
    """
    Compute a spectral index from Sentinel-2 bands.
    
    s2_stack should be shape (num_bands, rows, cols)
    Returns a 2D array (rows, cols) with invalid values replaced by 0
    """
    b2 = s2_stack[BAND_INDEX["B2"], :, :]
    b3 = s2_stack[BAND_INDEX["B3"], :, :]
    b4 = s2_stack[BAND_INDEX["B4"], :, :]
    b8 = s2_stack[BAND_INDEX["B8"], :, :]
    b11 = s2_stack[BAND_INDEX["B11"], :, :]
    
    # Replace any NaN or inf in input bands with 0
    b2 = np.nan_to_num(b2, nan=0.0, posinf=0.0, neginf=0.0)
    b3 = np.nan_to_num(b3, nan=0.0, posinf=0.0, neginf=0.0)
    b4 = np.nan_to_num(b4, nan=0.0, posinf=0.0, neginf=0.0)
    b8 = np.nan_to_num(b8, nan=0.0, posinf=0.0, neginf=0.0)
    b11 = np.nan_to_num(b11, nan=0.0, posinf=0.0, neginf=0.0)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        if index_name == "NDVI":
            result = (b8 - b4) / (b8 + b4 + EPS)
        elif index_name == "NDWI":
            result = (b3 - b8) / (b3 + b8 + EPS)
        elif index_name == "NDBI":
            result = (b11 - b8) / (b11 + b8 + EPS)
        elif index_name == "NDSI":
            result = (b3 - b11) / (b3 + b11 + EPS)
        elif index_name == "SAVI":
            result = (1 + L) * ((b8 - b4) / (b8 + b4 + L + EPS))
        elif index_name == "GNDVI":
            result = (b8 - b3) / (b8 + b3 + EPS)
        elif index_name == "MNDWI":
            result = (b3 - b11) / (b3 + b11 + EPS)
        else:
            raise ValueError(f"Unknown index: {index_name}")
        
        # Replace any NaN or inf in result with 0
        result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
        return result


def compute_all_indices(s2_stack, index_names):
    """Compute all required spectral indices."""
    indices = {}
    for idx_name in index_names:
        indices[idx_name] = compute_index(idx_name, s2_stack)
    return indices


def clean_feature_array(feature_array):
    """
    Clean feature array by replacing NaN and inf values.
    
    Args:
        feature_array: Array of any shape (handles 1D, 2D, 3D)
    
    Returns:
        Cleaned array with NaN/inf replaced by reasonable defaults
    """
    # Make a copy to avoid modifying original
    cleaned = feature_array.copy()
    
    # Replace inf with NaN first
    cleaned = np.where(np.isinf(cleaned), np.nan, cleaned)
    
    # Replace NaN with 0 (for bands/indices) or reasonable defaults
    # For elevation: use 0 (sea level)
    # For distance: use large value (999999) if NaN
    # For bands/indices: use 0
    cleaned = np.nan_to_num(cleaned, nan=0.0, posinf=1e6, neginf=-1e6)
    
    # Clip extreme values to reasonable range for float32
    # This prevents overflow issues
    cleaned = np.clip(cleaned, -1e6, 1e6)
    
    return cleaned


def build_feature_stack(s2_stack, dem, proximity, indices):
    """
    Stack all features in the correct order for the model.
    
    Returns array of shape (num_features, rows, cols)
    """
    feature_arrays = []
    
    for feat_name in FEATURE_COLS:
        if feat_name in BAND_INDEX:
            # It's a Sentinel-2 band
            band_idx = BAND_INDEX[feat_name]
            feature_arrays.append(s2_stack[band_idx, :, :])
        elif feat_name in indices:
            # It's a computed index
            feature_arrays.append(indices[feat_name])
        elif feat_name == "elevation":
            feature_arrays.append(dem)
        elif feat_name == "Distance_to_Ice":
            feature_arrays.append(proximity)
        else:
            raise ValueError(f"Unknown feature: {feat_name}")
    
    # Stack into (num_features, rows, cols)
    feature_stack = np.stack(feature_arrays, axis=0)
    
    # Clean invalid values
    feature_stack = clean_feature_array(feature_stack)
    
    return feature_stack


def load_and_reproject_rasters(sentinel_path, dem_path, proximity_path):
    """
    Load all rasters and reproject DEM and proximity to match Sentinel-2.
    
    Returns: sentinel_data, dem_reprojected, proximity_reprojected, sentinel_profile
    """
    print("Loading Sentinel-2 raster...")
    with rasterio.open(sentinel_path) as src:
        sentinel_data = src.read()  # (bands, rows, cols)
        sentinel_profile = src.profile.copy()
        sentinel_transform = src.transform
        sentinel_crs = src.crs
        _, rows, cols = sentinel_data.shape
    
    print("Loading and reprojecting DEM...")
    dem_reprojected = np.zeros((rows, cols), dtype=np.float32)
    with rasterio.open(dem_path) as src_dem:
        dem_raw = src_dem.read(1)
        reproject(
            source=dem_raw,
            destination=dem_reprojected,
            src_transform=src_dem.transform,
            src_crs=src_dem.crs,
            dst_transform=sentinel_transform,
            dst_crs=sentinel_crs,
            resampling=Resampling.nearest
        )
    
    print("Loading and reprojecting proximity raster...")
    proximity_reprojected = np.zeros((rows, cols), dtype=np.float32)
    with rasterio.open(proximity_path) as src_prox:
        prox_raw = src_prox.read(1)
        reproject(
            source=prox_raw,
            destination=proximity_reprojected,
            src_transform=src_prox.transform,
            src_crs=src_prox.crs,
            dst_transform=sentinel_transform,
            dst_crs=sentinel_crs,
            resampling=Resampling.nearest
        )
    
    # Clean invalid values in DEM and proximity
    print("Cleaning DEM and proximity arrays...")
    dem_reprojected = clean_feature_array(dem_reprojected)
    proximity_reprojected = clean_feature_array(proximity_reprojected)
    
    # Also clean Sentinel-2 data
    sentinel_data = clean_feature_array(sentinel_data)
    
    print("All rasters loaded and aligned!")
    return sentinel_data, dem_reprojected, proximity_reprojected, sentinel_profile


def classify_raster(model, sentinel_data, dem, proximity, sentinel_profile, output_path, threshold=0.95, chunk_size=10000):
    """
    Apply the trained model to classify the entire raster.
    
    We process in chunks to avoid memory issues with large rasters.
    
    Args:
        model: Trained sklearn model
        sentinel_data: Sentinel-2 data array (bands, rows, cols)
        dem: DEM array (rows, cols)
        proximity: Proximity/distance-to-ice array (rows, cols)
        sentinel_profile: Rasterio profile from Sentinel-2 raster (for output metadata)
        output_path: Path to save classified raster
        threshold: Probability threshold for "unknown" class
        chunk_size: Number of pixels per prediction chunk
    """
    print("\nComputing spectral indices...")
    # Figure out which indices we need
    known_features = set(BAND_INDEX.keys()) | {"elevation", "Distance_to_Ice"}
    needed_indices = [f for f in FEATURE_COLS if f not in known_features]
    
    indices = compute_all_indices(sentinel_data, needed_indices)
    
    print("Stacking features...")
    feature_stack = build_feature_stack(sentinel_data, dem, proximity, indices)
    n_features, rows, cols = feature_stack.shape
    
    # Reshape for prediction: (rows*cols, n_features)
    data_2d = np.transpose(feature_stack, (1, 2, 0))  # (rows, cols, features)
    data_flat = data_2d.reshape(-1, n_features)
    total_pixels = data_flat.shape[0]
    
    print(f"Classifying {total_pixels:,} pixels...")
    
    # Final check: ensure no invalid values before prediction
    print("Cleaning feature array (removing NaN/inf values)...")
    data_flat = clean_feature_array(data_flat)
    
    # Check for any remaining invalid values
    invalid_mask = ~np.isfinite(data_flat).all(axis=1)
    n_invalid = invalid_mask.sum()
    if n_invalid > 0:
        print(f"Warning: {n_invalid:,} pixels have invalid values. Replacing with zeros.")
        data_flat[invalid_mask] = 0
    
    # Predict probabilities in chunks
    probs_list = []
    for start_idx in tqdm(range(0, total_pixels, chunk_size), desc="Predicting"):
        end_idx = min(start_idx + chunk_size, total_pixels)
        chunk = data_flat[start_idx:end_idx]
        
        # Final safety check for this chunk
        chunk = clean_feature_array(chunk)
        
        chunk_probs = model.predict_proba(chunk)
        probs_list.append(chunk_probs)
    
    # Combine all probabilities
    all_probs = np.vstack(probs_list)
    
    # Get predicted class and max probability
    pred_classes = all_probs.argmax(axis=1)
    max_probs = all_probs.max(axis=1)
    
    # Apply threshold - if max probability is too low, mark as "unknown" (-1)
    print(f"Applying probability threshold {threshold}...")
    final_classes = []
    for i in tqdm(range(len(pred_classes)), desc="Applying threshold"):
        if max_probs[i] < threshold:
            final_classes.append(-1)  # Unknown/uncertain class
        else:
            final_classes.append(model.classes_[pred_classes[i]])
    
    # Reshape back to 2D
    classified_2d = np.array(final_classes).reshape(rows, cols).astype(np.int16)
    
    # Write output
    print(f"\nWriting output to {output_path}...")
    out_profile = sentinel_profile.copy()
    out_profile.update({
        'count': 1,
        'dtype': 'int16',
        'nodata': -9999
    })
    
    with rasterio.open(output_path, 'w', **out_profile) as dst:
        dst.write(classified_2d, 1)
    
    print("Classification complete!")


def create_proximity_raster(sentinel_path, ice_mask_path, output_path):
    """
    Create a proximity raster from ice mask matching the Sentinel-2 raster.
    
    This computes distance-to-ice for each pixel, matching the Sentinel-2
    raster's extent, resolution, and CRS. The ice mask is clipped to the
    Sentinel-2 bounds (with buffer) for efficiency.
    """
    if not GEE_AVAILABLE:
        raise ImportError("geopandas required for proximity raster creation")
    
    print("Creating proximity raster from ice mask...")
    
    # Load Sentinel-2 to get its properties
    with rasterio.open(sentinel_path) as src:
        sentinel_profile = src.profile
        sentinel_transform = src.transform
        sentinel_crs = src.crs
        rows, cols = src.height, src.width
        bounds = src.bounds
    
    print(f"Sentinel-2 bounds: {bounds}")
    
    # Create a bounding box from Sentinel-2 bounds with buffer (10km buffer for edge cases)
    from shapely.geometry import box
    buffer_meters = 10000  # 10km buffer to ensure we capture nearby ice
    
    # Convert bounds to a shapely box
    bbox = box(bounds.left, bounds.bottom, bounds.right, bounds.top)
    bbox_gdf = gpd.GeoDataFrame([1], geometry=[bbox], crs=sentinel_crs)
    
    # Load ice mask
    print("Loading ice mask...")
    ice_gdf = gpd.read_file(ice_mask_path)
    ice_gdf = ice_gdf[ice_gdf.geometry.notnull()].copy()
    
    if ice_gdf.empty:
        raise ValueError("Ice mask has no valid geometries")
    
    # Project to UTM for accurate buffering and clipping
    utm_crs = ice_gdf.estimate_utm_crs()
    bbox_proj = bbox_gdf.to_crs(utm_crs)
    
    # Buffer the bbox in UTM (meters)
    bbox_buffered = bbox_proj.geometry.iloc[0].buffer(buffer_meters)
    bbox_buffered_gdf = gpd.GeoDataFrame([1], geometry=[bbox_buffered], crs=utm_crs)
    
    # Clip ice mask to buffered bbox
    print(f"Clipping ice mask to ROI bounds (with {buffer_meters/1000:.1f}km buffer)...")
    ice_proj = ice_gdf.to_crs(utm_crs)
    ice_clipped = gpd.clip(ice_proj, bbox_buffered_gdf)
    
    if ice_clipped.empty:
        print("Warning: No ice mask features found in ROI area. Using full ice mask.")
        ice_clipped = ice_proj
    
    # Simplify the clipped ice mask for faster processing
    print("Simplifying ice mask geometry...")
    ice_clipped = ice_clipped.simplify(50)
    
    # Create point grid matching Sentinel-2 raster
    x_coords = np.linspace(bounds.left, bounds.right, cols)
    y_coords = np.linspace(bounds.bottom, bounds.top, rows)
    xx, yy = np.meshgrid(x_coords, y_coords)
    
    # Transform to UTM for distance calculations
    from pyproj import Transformer
    transformer = Transformer.from_crs(sentinel_crs, utm_crs, always_xy=True)
    xx_utm, yy_utm = transformer.transform(xx, yy)
    
    # Create points and compute distances
    from shapely.geometry import Point
    points_list = [Point(x, y) for x, y in zip(xx_utm.ravel(), yy_utm.ravel())]
    points_gdf = gpd.GeoDataFrame(geometry=points_list, crs=utm_crs)
    
    # Build spatial index for fast distance queries using clipped ice mask
    ice_geoms = list(ice_clipped.geometry)
    if not ice_geoms:
        # Fallback: if clipping removed everything, use a dummy geometry far away
        print("Warning: No ice geometries after clipping. Setting all distances to a large value.")
        distance_grid = np.full((rows, cols), 999999.0, dtype=np.float32)
    else:
        tree = STRtree(ice_geoms)
        
        def nearest_dist(geom):
            candidate = tree.nearest(geom)
            if isinstance(candidate, (int, np.integer)):
                candidate_geom = ice_geoms[int(candidate)]
            else:
                candidate_geom = candidate
            return geom.distance(candidate_geom)
        
        print(f"Computing distances for {len(points_list)} points (this may take a few minutes)...")
        distances = points_gdf.geometry.apply(nearest_dist).values
        distance_grid = distances.reshape(rows, cols)
    
    # Save proximity raster with same properties as Sentinel-2
    with rasterio.open(
        output_path, 'w',
        driver='GTiff',
        height=rows,
        width=cols,
        count=1,
        dtype=rasterio.float32,
        crs=sentinel_crs,
        transform=sentinel_transform
    ) as dst:
        dst.write(distance_grid.astype(rasterio.float32), 1)
    
    print(f"Proximity raster saved to {output_path}")
    return output_path


def interactive_download_and_classify(model_path, ice_mask_path, output_dir, year=2023, 
                                      cloudcover=7, scale=10, threshold=0.95):
    """
    Interactive workflow: show map, let user draw ROI, download data, classify.
    """
    if not GEE_AVAILABLE:
        raise ImportError("geemap, ee, and geopandas required for interactive mode. Install with: conda install -c conda-forge geemap geopandas")
    
    print("Initializing Earth Engine...")
    try:
        ee.Initialize()
    except Exception:
        print("Earth Engine not authenticated. Please run: earthengine authenticate")
        return
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create interactive map
    print("\n" + "="*60)
    print("INTERACTIVE MAP")
    print("="*60)
    print("Opening interactive map in browser...")
    print("1. Draw a rectangle (box) around your area of interest")
    print("2. After drawing, the map will show your ROI")
    print("3. Come back here and press Enter to continue")
    print("="*60 + "\n")
    
    Map = geemap.Map(center=(65, -40), zoom=4)
    Map.add_basemap("Esri.WorldImagery")
    
    # Show the map - this works in Jupyter notebooks
    # In regular Python scripts, it will try to open in browser
    try:
        # Check if we're in Jupyter
        from IPython.display import display
        display(Map)
        print("Map displayed above. Draw your ROI, then press Enter...")
        input()
        
        # Get drawn features
        if hasattr(Map, 'draw_features') and Map.draw_features:
            roi = ee.FeatureCollection(Map.draw_features)
            roi_geom = roi.geometry()
        elif hasattr(Map, 'user_roi') and Map.user_roi:
            roi_geom = Map.user_roi
        else:
            print("No ROI found. Using map viewport bounds...")
            bounds = Map.bounds
            roi_geom = ee.Geometry.Rectangle([bounds[1], bounds[0], bounds[3], bounds[2]])
    except:
        # Not in Jupyter - save as HTML and ask for input
        map_html = output_dir / "interactive_map.html"
        Map.to_html(str(map_html))
        print(f"Map saved to: {map_html}")
        
        import webbrowser
        webbrowser.open(f"file://{map_html.absolute()}")
        
        print("\nMap opened in browser. After drawing your ROI:")
        print("Option 1: Save the drawn geometry as a shapefile")
        print("Option 2: Provide coordinates as: minx,miny,maxx,maxy")
        
        roi_input = input("\nEnter ROI shapefile path or coordinates: ").strip()
        
        if roi_input and Path(roi_input).exists():
            roi_gdf = gpd.read_file(roi_input)
            roi = geemap.geopandas_to_ee(roi_gdf)
            roi_geom = roi.geometry()
        elif roi_input:
            try:
                coords = [float(x.strip()) for x in roi_input.split(',')]
                if len(coords) == 4:
                    roi_geom = ee.Geometry.Rectangle(coords)
                else:
                    raise ValueError("Need 4 coordinates")
            except:
                print("Invalid input. Using default Greenland area.")
                roi_geom = ee.Geometry.Rectangle([-50, 60, -30, 75])
        else:
            print("No input. Using default Greenland area.")
            roi_geom = ee.Geometry.Rectangle([-50, 60, -30, 75])
    
    print(f"ROI bounds: {roi_geom.bounds().getInfo()}")
    
    # Create a FeatureCollection for the download functions
    if isinstance(roi_geom, ee.Geometry):
        roi_fc = ee.FeatureCollection([ee.Feature(roi_geom)])
    else:
        roi_fc = roi_geom
    
    # Download Sentinel-2
    print("\nDownloading Sentinel-2 mosaic...")
    bands = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]
    sentinel2 = my.Sentinel2_mosaic(roi_fc, year=year, one_year=1, cloudcover=cloudcover).select(bands)
    
    sentinel_path = output_dir / "sentinel2_downloaded.tif"
    print(f"Downloading to {sentinel_path}...")
    my.download_raster(sentinel2, roi_fc, scale_image=scale, name=str(sentinel_path))
    
    # Download DEM
    print("\nDownloading ArcticDEM...")
    arctic_dem = (
        ee.ImageCollection('UMN/PGC/ArcticDEM/V3/2m')
        .select('elevation')
        .mosaic()
        .clip(roi_geom)
        .unmask(-9999)
    )
    
    dem_path = output_dir / "arcticdem_downloaded.tif"
    print(f"Downloading to {dem_path}...")
    my.download_raster(arctic_dem, roi_fc, scale_image=scale, name=str(dem_path))
    
    # Create proximity raster from ice mask
    # We'll create it to match the Sentinel-2 raster exactly
    print("\nCreating proximity raster from ice mask...")
    print("(This will be done after downloading Sentinel-2 to match its extent)")
    
    # We'll create the proximity raster after loading Sentinel-2
    # For now, just note the path
    proximity_path = output_dir / "proximity_downloaded.tif"
    
    # Create proximity raster matching Sentinel-2 raster
    print("\nCreating proximity raster matching Sentinel-2 extent...")
    
    # Load Sentinel-2 to get its extent and transform
    with rasterio.open(sentinel_path) as src:
        sentinel_profile = src.profile
        sentinel_transform = src.transform
        sentinel_crs = src.crs
        rows, cols = src.height, src.width
        bounds = src.bounds
    
    # Load ice mask
    ice_gdf = gpd.read_file(ice_mask_path)
    ice_gdf = ice_gdf[ice_gdf.geometry.notnull()].copy()
    
    if ice_gdf.empty:
        raise ValueError("Ice mask has no valid geometries")
    
    # Project ice mask to match Sentinel-2 CRS
    utm_crs = ice_gdf.estimate_utm_crs()
    ice_proj = ice_gdf.to_crs(utm_crs).simplify(50)
    
    # Project Sentinel bounds to UTM for distance calculations
    from pyproj import Transformer
    transformer = Transformer.from_crs(sentinel_crs, utm_crs, always_xy=True)
    
    # Create point grid in Sentinel-2 CRS, then transform to UTM for distance calc
    x_coords = np.linspace(bounds.left, bounds.right, cols)
    y_coords = np.linspace(bounds.bottom, bounds.top, rows)
    xx, yy = np.meshgrid(x_coords, y_coords)
    
    # Transform to UTM
    xx_utm, yy_utm = transformer.transform(xx, yy)
    
    # Create points and compute distances
    from shapely.geometry import Point
    points_list = [Point(x, y) for x, y in zip(xx_utm.ravel(), yy_utm.ravel())]
    points_gdf = gpd.GeoDataFrame(geometry=points_list, crs=utm_crs)
    
    # Build spatial index
    ice_geoms = list(ice_proj.geometry)
    tree = STRtree(ice_geoms)
    
    def nearest_dist(geom):
        candidate = tree.nearest(geom)
        if isinstance(candidate, (int, np.integer)):
            candidate_geom = ice_geoms[int(candidate)]
        else:
            candidate_geom = candidate
        return geom.distance(candidate_geom)
    
    print("Computing distances (this may take a few minutes)...")
    distances = points_gdf.geometry.apply(nearest_dist).values
    distance_grid = distances.reshape(rows, cols)
    
    # Save proximity raster with same properties as Sentinel-2
    with rasterio.open(
        proximity_path, 'w',
        driver='GTiff',
        height=rows,
        width=cols,
        count=1,
        dtype=rasterio.float32,
        crs=sentinel_crs,
        transform=sentinel_transform
    ) as dst:
        dst.write(distance_grid.astype(rasterio.float32), 1)
    
    print(f"Proximity raster saved to {proximity_path}")
    
    # Now proceed with classification
    print("\n" + "="*60)
    print("Starting classification...")
    print("="*60)
    
    output_path = output_dir / "classified_output.tif"
    
    # Load model
    model = joblib.load(model_path)
    
    # Load and align rasters
    sentinel_data, dem, proximity, profile = load_and_reproject_rasters(
        str(sentinel_path), str(dem_path), str(proximity_path)
    )
    
    # Classify
    classify_raster(
        model, sentinel_data, dem, proximity, profile, str(output_path),
        threshold=threshold, chunk_size=10000
    )
    
    print(f"\nClassification complete! Output saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Classify raster using trained RF model')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to trained model (.joblib file)')
    
    # Mode selection
    parser.add_argument('--interactive', action='store_true',
                        help='Interactive mode: use geemap to draw ROI and download data')
    
    # For interactive mode
    parser.add_argument('--output-dir', type=str,
                        help='Output directory for downloaded rasters and classification (interactive mode)')
    parser.add_argument('--year', type=int, default=2023,
                        help='Year for Sentinel-2 mosaic (default: 2023)')
    parser.add_argument('--cloudcover', type=int, default=7,
                        help='Max cloud cover percentage (default: 7)')
    parser.add_argument('--scale', type=int, default=10,
                        help='Pixel scale in meters (default: 10)')
    
    # For direct mode
    parser.add_argument('--sentinel', type=str,
                        help='Path to Sentinel-2 raster (all bands) - required for direct mode')
    parser.add_argument('--dem', type=str,
                        help='Path to DEM raster - required for direct mode')
    parser.add_argument('--proximity', type=str,
                        help='Path to proximity/distance-to-ice raster (or use --ice-mask to create it)')
    
    # Common: ice mask (used in both interactive and direct modes)
    parser.add_argument('--ice-mask', type=str,
                        help='Path to ice mask shapefile/gpkg (required for interactive mode, or use to create proximity raster in direct mode)')
    parser.add_argument('--output', type=str,
                        help='Path for output classified raster - required for direct mode')
    
    # Common options
    parser.add_argument('--threshold', type=float, default=0.95,
                        help='Probability threshold for "unknown" class (default: 0.95)')
    parser.add_argument('--chunk-size', type=int, default=10000,
                        help='Number of pixels per prediction chunk (default: 10000)')
    
    args = parser.parse_args()
    
    if args.interactive:
        # Interactive mode
        if not args.ice_mask:
            parser.error("--ice-mask required for interactive mode")
        if not args.output_dir:
            parser.error("--output-dir required for interactive mode")
        
        interactive_download_and_classify(
            args.model, args.ice_mask, args.output_dir,
            year=args.year, cloudcover=args.cloudcover,
            scale=args.scale, threshold=args.threshold
        )
    else:
        # Direct mode
        if not args.sentinel or not args.dem or not args.output:
            parser.error("--sentinel, --dem, and --output required for direct mode")
        
        # Handle proximity raster
        proximity_path = args.proximity
        if not proximity_path:
            if not args.ice_mask:
                parser.error("Either --proximity or --ice-mask must be provided")
            
            # Create proximity raster from ice mask
            print("Creating proximity raster from ice mask...")
            proximity_path = Path(args.sentinel).parent / "proximity_from_ice_mask.tif"
            create_proximity_raster(args.sentinel, args.ice_mask, str(proximity_path))
        
        # Load model
        print(f"Loading model from {args.model}...")
        model = joblib.load(args.model)
        print(f"Model loaded. Classes: {model.classes_}")
        
        # Load and align rasters
        sentinel_data, dem, proximity, profile = load_and_reproject_rasters(
            args.sentinel, args.dem, proximity_path
        )
        
        # Classify
        classify_raster(
            model, sentinel_data, dem, proximity, profile, args.output,
            threshold=args.threshold, chunk_size=args.chunk_size
        )


if __name__ == '__main__':
    main()

