# %pylab inline
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
from geemap import cartoee
import numpy
import ee
import geemap
import geopandas as gpd
from shapely.geometry import Polygon, box, mapping
from pyproj import CRS
import rasterio
import numpy as np
from rasterio.features import rasterize

###### Creates a map with north arrow and scale bar
def create_map(image, vis_parameters, roi, title=''):
    
    
    bounds = roi.geometry().bounds()
    bound_coords = bounds.getInfo()['coordinates'][0]
    # Transpose it to see the columns
    lat = list(zip(*bound_coords))[1]
    lon = list(zip(*bound_coords))[0]

    north = max(lat)
    south = min(lat)
    west = min(lon)
    east = max(lon)

    list_region = [east, south, west, north]

    fig = plt.figure(figsize=(10, 15))

    # here is the bounding box of the map extent we want to use
    # formatted a [E,S,W,N]
    zoom_region = list_region

    # plot the map over the region of interest
    ax = cartoee.get_map(image, vis_params=vis_parameters, region=zoom_region)

    # add the gridlines and specify that the xtick labels be rotated 45 degrees
    cartoee.add_gridlines(ax, interval=0.2, xtick_rotation=45, linestyle=":")

    # add north arrow
    cartoee.add_north_arrow(
        ax, text="N", xy=(0.05, 0.25), text_color="white", arrow_color="white", fontsize=20
    )

    # add scale bar
    cartoee.add_scale_bar_lite(
        ax, length=10, xy=(0.1, 0.05), fontsize=20, color="white", unit="km"
    )

    ax.set_title(label=title, fontsize=15)

    plt.show()
    
# create_map(sentinel2, sentinel_vis, roi, "Sentinel-2 Median RGB")





###### Clips CCI Ice mask and applies buffering and rasterizing
def cci_buffer(Map, roi, buffer_size=0.045, icemask="cci"):
    """
    Map: the geemap.Map property
    roi: The drawn polygon in the geemap.Map property
    """
    # Your bounding box coordinates from GEE
    drawn_coords = roi.geometry().getInfo()['coordinates'][0]
    
    
    # Read your polygon shapefile 
    if icemask == "cci":
        shapefile_path = r"C:\Users\msalmani\Desktop\Classification Greenland\Basic Data\CCI_Kjeldsen2020\glaciers_cci_gi_greenland_gis-cl2_2000.shp"
    elif icemask == "promice":
        shapefile_path = r"C:\Users\msalmani\Desktop\Classification Greenland\Basic Data\IceSheetBoundary\PROMICE_1985_Kjeldsen2020\PROMICE_icemask_dissolved.shp"
    
    gdf = gpd.read_file(shapefile_path)
    
    # Reproject the Shapefile
    gdf = gdf.to_crs("EPSG:4326")
    
    # Create a Shapely Polygon from your coordinates
    bbox_polygon = Polygon(drawn_coords)
    
    # 1. Clip the GeoDataFrame
    clipped_gdf = gpd.clip(gdf, bbox_polygon)
    # 2. Add a 5km Buffer (in meters)
    clipped_gdf['geometry'] = clipped_gdf.buffer(buffer_size)  # ~5 km = 5000 meters
    
    # Convert the shapefile into ee.Feature_Collection
    buffered_fc = geemap.geopandas_to_ee(clipped_gdf)
    
    # Visualize the clipped image
    Map.addLayer(buffered_fc, {}, f'Shapefile Buffered and Clipped - {buffer_size}', False)
    
    # Define a function to add a new property to each feature
    def add_property(feature):
        # Add a new property with a constant value or a unique ID
        return feature.set('new_property', 1)
    
    # Map the function over the FeatureCollection to add the new property
    buffered_fc_with_property = buffered_fc.map(add_property)
    
    # Convert the buffered FeatureCollection to an Image
    buffered_image = buffered_fc_with_property.reduceToImage(
        properties=["new_property"],
        reducer=ee.Reducer.anyNonZero()  
    ).unmask(0)  # Unmask areas outside the polygon with 0
    
    # Clip the buffered image to the drawn polygon
    clipped_image = buffered_image.clip(ee.Geometry.Polygon(drawn_coords))
    
    # Define the visualization parameters
    vis_params = {
        'min': 0,
        'max': 1,
        'palette': ['white', 'blue']
    }
    
    # Visualize the clipped image
    Map.addLayer(clipped_image, vis_params, f'Buffered Mask Rasterized - {icemask}')
    return clipped_image




####### Applies a buffer to any shapefile that you give a path file
def apply_buffer(Map, shapefile_path, roi, buffer_size=0.045):
    drawn_coords = roi.geometry().getInfo()['coordinates'][0]
    gdf = gpd.read_file(shapefile_path)
    
    # Reproject the Shapefile
    gdf = gdf.to_crs("EPSG:4326")
    
    # Create a Shapely Polygon from your coordinates
    bbox_polygon = Polygon(drawn_coords)
    
    # 1. Clip the GeoDataFrame
    clipped_gdf = gpd.clip(gdf, bbox_polygon)
    # 2. Add a 5km Buffer (in meters)
    clipped_gdf['geometry'] = clipped_gdf.buffer(buffer_size)  # ~5 km = 5000 meters
    return clipped_gdf



###### Conditionally Aggregated Sentinel-2 Mosaic
def Sentinel2_mosaic(roi, year, one_year, cloudcover):
    sentinel2_filtered = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .select(['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B9', 'B11', 'B12'])
        .filterDate(f"{year-one_year}-07-01", f"{year+one_year}-08-31")
        .filter(ee.Filter.calendarRange(7, 8, "month"))
        .filterBounds(roi)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloudcover))
        .sort("CLOUDY_PIXEL_PERCENTAGE", ascending=True)
    )
    
    
    # Function to calculate median or min based on B2 values and NDWI
    def conditional_aggregation(image_collection):
        median_image = image_collection.reduce(ee.Reducer.median())
        min_image = image_collection.reduce(ee.Reducer.min())
        
        def mask_and_combine(image):
            b2 = min_image.select('B2_min')
            ndwi = image.normalizedDifference(['B3', 'B8']).rename('NDWI')
            
            mask = b2.lt(500).And(ndwi.lt(0.1))
            return min_image.where(mask, median_image)
        
        return mask_and_combine(image_collection.mosaic()).rename(
            ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B9', 'B11', 'B12'])
    
    # Apply the function to the image collection and clip to ROI
    aggregated_image = conditional_aggregation(sentinel2_filtered).clip(roi)
    return aggregated_image



####### Convert raster to vector

def to_vector(mask_image, roi, scale, crs='EPSG:4326'):
    
    vector = mask_image.reduceToVectors(**{
    'reducer': ee.Reducer.countEvery(),  # Choose a suitable reducer
    'geometry': roi.geometry(),  # Use the image's bounds
    'scale': scale,                        # Adjust scale as needed
    'geometryType': 'polygon',          # Or 'centroid', 'bbox' if needed
    'crs': crs,
    'bestEffort': True
    })
    return vector


####### Morphological Filters
def open_filter(image, kernel_size, iterations):
  """
  Applies an opening filter (erosion followed by dilation).

  Args:
      image: The input Earth Engine image.
      kernel_size: The radius of the circular kernel.
      iterations: The number of iterations for both erosion and dilation.

  Returns:
      The filtered Earth Engine image.
  """

  kernel = ee.Kernel.square(kernel_size)
    
  # Perform erosion followed by dilation
  opened = image.focal_min(kernel=kernel, iterations=iterations, units='pixels').focal_max(kernel=kernel, iterations=iterations, units='pixels')

  return opened


def close_filter(image, kernel_size, iterations):
  """
  Applies a closing filter (erosion followed by dilation).

  Args:
      image: The input Earth Engine image.
      kernel_size: The radius of the circular kernel.
      iterations: The number of iterations for both erosion and dilation.

  Returns:
      The filtered Earth Engine image.
  """

  kernel = ee.Kernel.square(kernel_size)

  # Perform erosion followed by dilation
  closed = image.focal_max(kernel=kernel, iterations=iterations, units='pixels').focal_min(kernel=kernel, iterations=iterations, units='pixels')

  return closed


def majority_filter(image, kernel_size, iterations):
  """
  Applies a majority filter.

  Args:
      image: The input Earth Engine image.
      kernel_size: The radius of the circular kernel.
      iterations: The number of iterations for the majority filter.

  Returns:
      The filtered Earth Engine image.
  """

  kernel = ee.Kernel.square(kernel_size)

  # Apply majority filter
  filtered = image.focal_mode(kernel=kernel, iterations=iterations, units='pixels')

  return filtered



######### Download Raster Data with GEEDim
def download_raster(image, roi, scale_image=30, name="test.tif", crs_image="EPSG:32624", max_tile_size_image=8, max_tile_dim_image=10000):
    geemap.download_ee_image(
    image,
    name,
    region=roi.geometry(),
    scale=scale_image,
    crs=crs_image,
    max_tile_size=max_tile_size_image,
    max_tile_dim=max_tile_dim_image,
    overwrite=False
    )


######## Loads a shapefile from the local device and displays it as a Layer
def shp_loader(Map, path, name="Loaded Shapefile", color = "ff0000"):
    shapefile = geemap.shp_to_ee(path)
    Map.addLayer(shapefile, {"color": color, "width": 2}, name)
    return shapefile



######## Clips a shapefile using an roi
def clip_shp(shapefile, roi):
    drawn_coords = roi.geometry().getInfo()['coordinates'][0]
    # Reproject the Shapefile
    
    shapefile = shapefile.to_crs("EPSG:4326")
    
    # Create a Shapely Polygon from your coordinates
    bbox_polygon = Polygon(drawn_coords)
    
    # 1. Clip the GeoDataFrame
    clipped_shp = gpd.clip(shapefile, bbox_polygon)
    return clipped_shp


######## Extracts the exterior of a shapefile and converts it to a raster
def polygon_to_raster(polygon_gdf, resolution, common_bounds, rasterize_boundary=False, utm_epsg=32622):
    # Reproject to UTM
    utm_crs = CRS.from_epsg(utm_epsg)
    polygon_gdf_utm = polygon_gdf.to_crs(utm_crs)
    
    # Extract geometry or boundary
    if rasterize_boundary:
        polygon_gdf_utm['geometry'] = polygon_gdf_utm.geometry.boundary
    
    # Use common bounds
    minx, miny, maxx, maxy = common_bounds
    
    # Determine the width and height for the raster
    width = int((maxx - minx) / resolution)
    height = int((maxy - miny) / resolution)
    transform = rasterio.transform.from_bounds(minx, miny, maxx, maxy, width, height)
    
    # Create an empty raster
    raster_data = np.zeros((height, width), dtype=np.uint8)
    
    # Rasterize the geometry
    shapes = [(mapping(geom), 1) for geom in polygon_gdf_utm.geometry]
    rasterized_polygon = rasterize(shapes, out_shape=raster_data.shape, transform=transform, fill=0, default_value=1)
    
    # Display the raster using matplotlib
    plt.figure(figsize=(10, 10))
    plt.imshow(rasterized_polygon, cmap='gray', extent=(minx, maxx, miny, maxy))
    plt.title("Rasterized Polygon" if not rasterize_boundary else "Rasterized Boundary")
    plt.xlabel("UTM Easting (meters)")
    plt.ylabel("UTM Northing (meters)")
    plt.grid(True)
    plt.show()
    
    return rasterized_polygon, transform
