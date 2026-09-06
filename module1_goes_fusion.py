import os
import json
import numpy as np
import xarray as xr
from pyproj import CRS, Transformer
from scipy.interpolate import griddata

# ============================================================
# MODULE 1 - REAL GOES + ERA5 GEOGRAPHIC FUSION
# ============================================================

print("=" * 70)
print("MODULE 1 - REAL GOES + ERA5 GEOGRAPHIC FUSION")
print("=" * 70)

# ------------------------------------------------------------
# FILES
# ------------------------------------------------------------

ERA5_FILE = os.path.join(
    "data",
    "module1",
    "era5_goes_region",
    "era5_goes_region_processed.npz"
)

GOES_FILE = os.path.join(
    "data",
    "module1",
    "goes",
    "raw",
    "OR_ABI-L2-CMIPF-M6C13_G16_s20200010000216_e20200010009536_c20200010010028.nc"
)

OUTPUT_DIR = os.path.join(
    "data",
    "module1",
    "fusion"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "era5_goes_fused_dataset.npz"
)

REPORT_FILE = os.path.join(
    OUTPUT_DIR,
    "goes_fusion_report.json"
)

# ------------------------------------------------------------
# 1. CHECK FILES
# ------------------------------------------------------------

print()
print("Checking input files...")

if not os.path.exists(ERA5_FILE):
    raise FileNotFoundError(ERA5_FILE)

if not os.path.exists(GOES_FILE):
    raise FileNotFoundError(GOES_FILE)

print("ERA5: PASS")
print("GOES: PASS")

# ------------------------------------------------------------
# 2. LOAD ERA5
# ------------------------------------------------------------

print()
print("Loading ERA5...")

era5_npz = np.load(ERA5_FILE)

era5 = era5_npz["data"].astype(np.float32)

latitude = era5_npz["latitude"].astype(np.float64)
longitude = era5_npz["longitude"].astype(np.float64)

print("ERA5 shape:", era5.shape)

print(
    "Latitude:",
    latitude.min(),
    "to",
    latitude.max()
)

print(
    "Longitude:",
    longitude.min(),
    "to",
    longitude.max()
)

T, C, H, W = era5.shape

# ------------------------------------------------------------
# 3. LOAD GOES
# ------------------------------------------------------------

print()
print("Loading GOES-16 C13...")

ds = xr.open_dataset(GOES_FILE)

cmi = ds["CMI"].values.astype(np.float32)

print(
    "GOES image shape:",
    cmi.shape
)

# ------------------------------------------------------------
# 4. READ GOES PROJECTION
# ------------------------------------------------------------

print()
print("Reading GOES projection metadata...")

proj = ds["goes_imager_projection"]

sat_lon = float(
    proj.attrs["longitude_of_projection_origin"]
)

sat_height = float(
    proj.attrs["perspective_point_height"]
)

semi_major = float(
    proj.attrs["semi_major_axis"]
)

semi_minor = float(
    proj.attrs["semi_minor_axis"]
)

sweep = proj.attrs.get(
    "sweep_angle_axis",
    "x"
)

print("Satellite longitude:", sat_lon)
print("Satellite height:", sat_height)
print("Sweep axis:", sweep)

# ------------------------------------------------------------
# 5. GET X/Y SCAN ANGLES
# ------------------------------------------------------------

x = ds["x"].values.astype(np.float64)
y = ds["y"].values.astype(np.float64)

print()
print("X range:", x.min(), "to", x.max())
print("Y range:", y.min(), "to", y.max())

# GOES ABI x/y are scan angles in radians.
#
# Convert scan angles into projection-plane metres.

x_m = x * sat_height
y_m = y * sat_height

xx, yy = np.meshgrid(
    x_m,
    y_m
)

# ------------------------------------------------------------
# 6. BUILD GEOSTATIONARY CRS
# ------------------------------------------------------------

print()
print("Converting GOES scan angles to latitude/longitude...")

goes_crs = CRS.from_proj4(
    "+proj=geos "
    f"+lon_0={sat_lon} "
    f"+h={sat_height} "
    f"+a={semi_major} "
    f"+b={semi_minor} "
    f"+sweep={sweep} "
    "+units=m "
    "+no_defs"
)

wgs84 = CRS.from_epsg(4326)

transformer = Transformer.from_crs(
    goes_crs,
    wgs84,
    always_xy=True
)

goes_lon, goes_lat = transformer.transform(
    xx,
    yy
)

goes_lon = np.asarray(goes_lon)
goes_lat = np.asarray(goes_lat)

print("Geographic conversion complete.")

# ------------------------------------------------------------
# 7. CHECK GOES GEOGRAPHIC EXTENT
# ------------------------------------------------------------

valid_geo = (
    np.isfinite(goes_lat)
    & np.isfinite(goes_lon)
)

print()
print("GOES geographic extent:")

print(
    "Latitude:",
    np.nanmin(
        np.where(valid_geo, goes_lat, np.nan)
    ),
    "to",
    np.nanmax(
        np.where(valid_geo, goes_lat, np.nan)
    )
)

print(
    "Longitude:",
    np.nanmin(
        np.where(valid_geo, goes_lon, np.nan)
    ),
    "to",
    np.nanmax(
        np.where(valid_geo, goes_lon, np.nan)
    )
)

# ------------------------------------------------------------
# 8. ERA5 TARGET REGION
# ------------------------------------------------------------

lat_min = float(latitude.min())
lat_max = float(latitude.max())

lon_min = float(longitude.min())
lon_max = float(longitude.max())

print()
print("ERA5 target:")
print(
    "Latitude:",
    lat_min,
    "to",
    lat_max
)

print(
    "Longitude:",
    lon_min,
    "to",
    lon_max
)

# ------------------------------------------------------------
# 9. CROP GOES TO TARGET REGION
# ------------------------------------------------------------

print()
print("Finding GOES pixels overlapping ERA5...")

# Small geographic margin.

margin = 0.5

mask = (
    valid_geo
    & (goes_lat >= lat_min - margin)
    & (goes_lat <= lat_max + margin)
    & (goes_lon >= lon_min - margin)
    & (goes_lon <= lon_max + margin)
)

rows, cols = np.where(mask)

if len(rows) == 0:

    raise RuntimeError(
        "No GOES pixels overlap the ERA5 region. "
        "Check the GOES projection or target region."
    )

r0 = max(int(rows.min()) - 10, 0)
r1 = min(int(rows.max()) + 10, len(y) - 1)

c0 = max(int(cols.min()) - 10, 0)
c1 = min(int(cols.max()) + 10, len(x) - 1)

print(
    "GOES crop:",
    f"rows {r0}:{r1}",
    f"columns {c0}:{c1}"
)

cmi_crop = cmi[
    r0:r1 + 1,
    c0:c1 + 1
]

lat_crop = goes_lat[
    r0:r1 + 1,
    c0:c1 + 1
]

lon_crop = goes_lon[
    r0:r1 + 1,
    c0:c1 + 1
]

print(
    "Cropped GOES:",
    cmi_crop.shape
)

# ------------------------------------------------------------
# 10. VALID DATA
# ------------------------------------------------------------

valid = (
    np.isfinite(cmi_crop)
    & np.isfinite(lat_crop)
    & np.isfinite(lon_crop)
)

values = cmi_crop[valid]
lats = lat_crop[valid]
lons = lon_crop[valid]

inside = (
    (lats >= lat_min)
    & (lats <= lat_max)
    & (lons >= lon_min)
    & (lons <= lon_max)
)

values = values[inside]
lats = lats[inside]
lons = lons[inside]

print()
print(
    "GOES pixels inside ERA5 region:",
    len(values)
)

if len(values) < 100:

    raise RuntimeError(
        "Too few valid GOES pixels overlap the ERA5 region."
    )

# ------------------------------------------------------------
# 11. INTERPOLATE TO ERA5 GRID
# ------------------------------------------------------------

print()
print("Interpolating GOES C13 → ERA5 grid...")

target_lon, target_lat = np.meshgrid(
    longitude,
    latitude
)

points = np.column_stack(
    (
        lons,
        lats
    )
)

targets = np.column_stack(
    (
        target_lon.ravel(),
        target_lat.ravel()
    )
)

goes_grid = griddata(
    points,
    values,
    targets,
    method="nearest"
)

goes_grid = goes_grid.reshape(
    H,
    W
).astype(np.float32)

print(
    "Aligned GOES shape:",
    goes_grid.shape
)

# ------------------------------------------------------------
# 12. CLEAN
# ------------------------------------------------------------

if not np.isfinite(goes_grid).all():

    fill_value = float(
        np.nanmean(goes_grid)
    )

    goes_grid = np.nan_to_num(
        goes_grid,
        nan=fill_value,
        posinf=fill_value,
        neginf=fill_value
    )

# ------------------------------------------------------------
# 13. NORMALIZE GOES
# ------------------------------------------------------------

goes_mean = float(
    goes_grid.mean()
)

goes_std = float(
    goes_grid.std()
)

if goes_std < 1e-8:
    goes_std = 1.0

goes_norm = (
    (goes_grid - goes_mean)
    / goes_std
).astype(np.float32)

# ------------------------------------------------------------
# 14. TEMPORAL ALIGNMENT
# ------------------------------------------------------------

print()
print("Temporal alignment...")

# One GOES observation was downloaded.
#
# ERA5 contains four timestamps.
#
# For this prototype we repeat the observation so the
# tensors have matching dimensions.

goes_tensor = np.repeat(
    goes_norm[
        np.newaxis,
        np.newaxis,
        :,
        :
    ],
    T,
    axis=0
)

print(
    "GOES tensor:",
    goes_tensor.shape
)

# ------------------------------------------------------------
# 15. FUSION
# ------------------------------------------------------------

print()
print("Creating fused tensor...")

fused = np.concatenate(
    [
        era5,
        goes_tensor
    ],
    axis=1
)

print()
print("ERA5:", era5.shape)
print("GOES:", goes_tensor.shape)
print("FUSED:", fused.shape)

# Expected:
#
# (4, 6, 41, 41)

if fused.shape != (
    T,
    6,
    H,
    W
):

    raise RuntimeError(
        f"Unexpected fused shape: {fused.shape}"
    )

# ------------------------------------------------------------
# 16. SAVE
# ------------------------------------------------------------

np.savez_compressed(
    OUTPUT_FILE,

    data=fused,

    era5=era5,

    goes=goes_tensor,

    goes_single=goes_norm,

    latitude=latitude.astype(np.float32),

    longitude=longitude.astype(np.float32),

    goes_mean=np.array(
        goes_mean,
        dtype=np.float32
    ),

    goes_std=np.array(
        goes_std,
        dtype=np.float32
    ),

    channels=np.array(
        [
            "temperature",
            "u_wind",
            "v_wind",
            "specific_humidity",
            "geopotential",
            "GOES_C13"
        ]
    ),

    satellite=np.array(
        "GOES-16"
    ),

    product=np.array(
        "ABI-L2-CMIPF"
    )
)

# ------------------------------------------------------------
# 17. REPORT
# ------------------------------------------------------------

report = {
    "status": "success",
    "satellite": "GOES-16",
    "channel": "C13",
    "product": "ABI-L2-CMIPF",
    "era5_shape": list(era5.shape),
    "goes_shape": list(goes_tensor.shape),
    "fused_shape": list(fused.shape),
    "latitude_range": [
        lat_min,
        lat_max
    ],
    "longitude_range": [
        lon_min,
        lon_max
    ],
    "overlapping_goes_pixels": int(len(values)),
    "goes_mean": goes_mean,
    "goes_std": goes_std,
    "channels": [
        "temperature",
        "u_wind",
        "v_wind",
        "specific_humidity",
        "geopotential",
        "GOES_C13"
    ]
}

with open(
    REPORT_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        report,
        f,
        indent=2
    )

# ------------------------------------------------------------
# FINAL
# ------------------------------------------------------------

print()
print("=" * 70)
print("REAL ERA5 + GOES FUSION: SUCCESS")
print("=" * 70)

print()
print("ERA5 tensor :", era5.shape)
print("GOES tensor :", goes_tensor.shape)
print("FUSED tensor:", fused.shape)

print()
print("Channels:")
print("0 = Temperature")
print("1 = U wind")
print("2 = V wind")
print("3 = Specific humidity")
print("4 = Geopotential")
print("5 = GOES C13")

print()
print("Fused dataset:")
print(OUTPUT_FILE)

print()
print("Fusion report:")
print(REPORT_FILE)

print()
print("MODULE 1 GOES FUSION: COMPLETE")