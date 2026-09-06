import os
import cdsapi
import xarray as xr
import numpy as np

print("=" * 65)
print("MODULE 1 - ERA5 REGION FOR GOES FUSION")
print("=" * 65)

OUTPUT_DIR = os.path.join(
    "data", "module1", "era5_goes_region"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

RAW_FILE = os.path.join(
    OUTPUT_DIR,
    "era5_goes_region_2020-01-01.nc"
)

PROCESSED_FILE = os.path.join(
    OUTPUT_DIR,
    "era5_goes_region_processed.npz"
)

# North America region
AREA = [
    40.0,    # North
    -100.0,  # West
    30.0,    # South
    -90.0    # East
]

YEAR = "2020"
MONTH = "01"
DAY = "01"

TIMES = [
    "00:00",
    "06:00",
    "12:00",
    "18:00"
]

PRESSURE_LEVEL = "500"

# CDS variable names
CDS_VARIABLES = [
    "temperature",
    "u_component_of_wind",
    "v_component_of_wind",
    "specific_humidity",
    "geopotential"
]

# Actual variable names inside the resulting NetCDF
NETCDF_VARIABLES = [
    "t",
    "u",
    "v",
    "q",
    "z"
]

print()
print("ERA5 region:")
print("North:", AREA[0])
print("West :", AREA[1])
print("South:", AREA[2])
print("East :", AREA[3])

print()
print("Date:", f"{YEAR}-{MONTH}-{DAY}")
print("Times:", TIMES)
print("Pressure:", PRESSURE_LEVEL, "hPa")

# ============================================================
# 1. DOWNLOAD
# ============================================================

if os.path.exists(RAW_FILE):

    print()
    print("ERA5 file already exists:")
    print(RAW_FILE)

else:

    print()
    print("Downloading ERA5...")

    client = cdsapi.Client()

    client.retrieve(
        "reanalysis-era5-pressure-levels",
        {
            "product_type": ["reanalysis"],
            "variable": CDS_VARIABLES,
            "year": [YEAR],
            "month": [MONTH],
            "day": [DAY],
            "time": TIMES,
            "pressure_level": [PRESSURE_LEVEL],
            "area": AREA,
            "grid": [0.25, 0.25],
            "data_format": "netcdf",
            "download_format": "unarchived"
        },
        RAW_FILE
    )

    print()
    print("ERA5 download complete.")

# ============================================================
# 2. OPEN DATA
# ============================================================

print()
print("Opening ERA5 NetCDF...")

ds = xr.open_dataset(RAW_FILE)

print(ds)

# ============================================================
# 3. CHECK VARIABLES
# ============================================================

print()
print("Available variables:")
print(list(ds.data_vars))

for variable in NETCDF_VARIABLES:

    if variable not in ds:

        raise RuntimeError(
            f"Expected ERA5 variable '{variable}' "
            f"was not found."
        )

print()
print("All five ERA5 variables found.")

# ============================================================
# 4. EXTRACT VARIABLES
# ============================================================

arrays = []

for variable in NETCDF_VARIABLES:

    data = ds[variable]

    if "pressure_level" in data.dims:

        data = data.squeeze(
            "pressure_level",
            drop=True
        )

    arrays.append(
        data.values.astype(np.float32)
    )

# ============================================================
# 5. STACK
# ============================================================

era5 = np.stack(
    arrays,
    axis=1
)

print()
print("ERA5 tensor shape:", era5.shape)

# Expected:
# (4, 5, 41, 41)

if era5.ndim != 4:

    raise RuntimeError(
        f"Unexpected ERA5 tensor shape: {era5.shape}"
    )

# ============================================================
# 6. CLEAN VALUES
# ============================================================

nan_count = int(np.isnan(era5).sum())
inf_count = int(np.isinf(era5).sum())

print()
print("NaN:", nan_count)
print("Inf:", inf_count)

era5 = np.nan_to_num(
    era5,
    nan=0.0,
    posinf=0.0,
    neginf=0.0
)

# ============================================================
# 7. COORDINATES
# ============================================================

latitude = ds["latitude"].values.astype(
    np.float32
)

longitude = ds["longitude"].values.astype(
    np.float32
)

print()
print(
    "Latitude:",
    float(latitude.min()),
    "to",
    float(latitude.max())
)

print(
    "Longitude:",
    float(longitude.min()),
    "to",
    float(longitude.max())
)

# ============================================================
# 8. NORMALIZATION
# ============================================================

mean = era5.mean(
    axis=(0, 2, 3)
)

std = era5.std(
    axis=(0, 2, 3)
)

std = np.where(
    std < 1e-8,
    1.0,
    std
)

era5_normalized = (
    era5
    - mean[None, :, None, None]
) / std[None, :, None, None]

era5_normalized = era5_normalized.astype(
    np.float32
)

# ============================================================
# 9. SAVE
# ============================================================

np.savez_compressed(
    PROCESSED_FILE,

    data=era5_normalized,

    raw_data=era5,

    latitude=latitude,

    longitude=longitude,

    mean=mean.astype(np.float32),

    std=std.astype(np.float32),

    variables=np.array(
        ["t", "u", "v", "q", "z"]
    ),

    times=np.array(TIMES),

    pressure_level=np.array(
        500,
        dtype=np.int32
    ),

    year=np.array(
        2020,
        dtype=np.int32
    ),

    month=np.array(
        1,
        dtype=np.int32
    ),

    day=np.array(
        1,
        dtype=np.int32
    )
)

# ============================================================
# 10. REPORT
# ============================================================

print()
print("=" * 65)
print("ERA5 GOES-REGION DOWNLOAD: SUCCESS")
print("=" * 65)

print()
print("Tensor:", era5_normalized.shape)

print()
print("Channels:")

names = [
    "Temperature",
    "U wind",
    "V wind",
    "Specific humidity",
    "Geopotential"
]

for i, name in enumerate(names):

    print(
        f"{i}: {name:<20} "
        f"mean={mean[i]:.6f} "
        f"std={std[i]:.6f}"
    )

print()
print("Latitude points:", len(latitude))
print("Longitude points:", len(longitude))

print()
print("Saved:")
print(PROCESSED_FILE)

print()
print("NEXT STEP:")
print("python module1_goes_fusion.py")