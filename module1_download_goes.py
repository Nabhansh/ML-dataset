import os
import re
import requests
import numpy as np
import xarray as xr

# ============================================================
# MODULE 1 - DOWNLOAD REAL GOES DATA
# ============================================================

print("=" * 65)
print("MODULE 1 - REAL GOES DATA DOWNLOAD")
print("=" * 65)

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

GOES_DIR = os.path.join("data", "module1", "goes")
RAW_DIR = os.path.join(GOES_DIR, "raw")

os.makedirs(GOES_DIR, exist_ok=True)
os.makedirs(RAW_DIR, exist_ok=True)

# GOES-16 ABI Level-2 Cloud and Moisture Imagery
# January 1, 2020, first hour
SATELLITE = "noaa-goes16"

YEAR = 2020
DAY_OF_YEAR = 1
HOUR = 0

PREFIX = (
    f"ABI-L2-CMIPF/"
    f"{YEAR}/"
    f"{DAY_OF_YEAR:03d}/"
    f"{HOUR:02d}/"
)

S3_LIST_URL = (
    f"https://{SATELLITE}.s3.amazonaws.com/"
    f"?list-type=2"
    f"&prefix={PREFIX}"
    f"&max-keys=100"
)

print()
print("Satellite:", SATELLITE)
print("Product: ABI-L2-CMIPF")
print("Date: 2020-01-01")
print("Hour: 00 UTC")
print("S3 prefix:", PREFIX)

# ------------------------------------------------------------
# 1. Find a real GOES file
# ------------------------------------------------------------

print()
print("Searching NOAA AWS for a real GOES file...")

response = requests.get(S3_LIST_URL, timeout=30)
response.raise_for_status()

xml = response.text

keys = re.findall(r"<Key>(.*?)</Key>", xml)

# Prefer C13 infrared channel.
c13_files = [
    key for key in keys
    if "M6C13" in key and key.endswith(".nc")
]

if not c13_files:
    print("No C13 file found.")
    print("Files discovered:", len(keys))

    for key in keys[:10]:
        print(key)

    raise RuntimeError(
        "Could not find a GOES-16 ABI C13 file."
    )

goes_key = c13_files[0]

filename = os.path.basename(goes_key)

print()
print("GOES file found:")
print(filename)

# ------------------------------------------------------------
# 2. Download NetCDF file
# ------------------------------------------------------------

raw_path = os.path.join(RAW_DIR, filename)

if os.path.exists(raw_path):
    print()
    print("Raw GOES file already exists.")
else:
    download_url = (
        f"https://{SATELLITE}.s3.amazonaws.com/"
        f"{goes_key}"
    )

    print()
    print("Downloading:")
    print(download_url)

    with requests.get(
        download_url,
        stream=True,
        timeout=120
    ) as r:

        r.raise_for_status()

        with open(raw_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

    print("Download complete.")

# ------------------------------------------------------------
# 3. Read GOES NetCDF
# ------------------------------------------------------------

print()
print("Reading GOES NetCDF...")

ds = xr.open_dataset(raw_path)

print("Variables:")
print(list(ds.data_vars))

# ABI L2 CMIP normally stores the selected channel
# in the variable named CMI.

if "CMI" not in ds:
    raise RuntimeError(
        "CMI variable was not found in the GOES NetCDF file."
    )

goes = ds["CMI"].values.astype(np.float32)

print()
print("Original GOES shape:", goes.shape)

# ------------------------------------------------------------
# 4. Clean invalid values
# ------------------------------------------------------------

goes = np.nan_to_num(
    goes,
    nan=0.0,
    posinf=0.0,
    neginf=0.0
)

# ------------------------------------------------------------
# 5. Convert to T,C,H,W
# ------------------------------------------------------------

# A single GOES image:
# H,W
#
# Required project format:
# T,C,H,W

goes = goes[np.newaxis, np.newaxis, :, :]

print("GOES tensor shape:", goes.shape)

# ------------------------------------------------------------
# 6. Downsample to a manageable prototype grid
# ------------------------------------------------------------

TARGET_H = 9
TARGET_W = 9

print()
print(
    f"Resampling GOES prototype grid to "
    f"({TARGET_H}, {TARGET_W})..."
)

# Convert to xarray DataArray so interpolation can be
# performed cleanly.

image = xr.DataArray(
    goes[0, 0],
    dims=("y", "x")
)

image_small = image.interp(
    y=np.linspace(
        float(image.y.min()),
        float(image.y.max()),
        TARGET_H
    ),
    x=np.linspace(
        float(image.x.min()),
        float(image.x.max()),
        TARGET_W
    )
)

goes_small = image_small.values.astype(np.float32)

goes_small = goes_small[np.newaxis, np.newaxis, :, :]

print("Final GOES tensor:", goes_small.shape)

# ------------------------------------------------------------
# 7. Normalize GOES channel
# ------------------------------------------------------------

mean = float(goes_small.mean())
std = float(goes_small.std())

if std < 1e-8:
    std = 1.0

goes_normalized = (
    (goes_small - mean) / std
).astype(np.float32)

print()
print("GOES statistics:")
print("Mean:", mean)
print("Std :", std)
print("Min :", float(goes_small.min()))
print("Max :", float(goes_small.max()))

# ------------------------------------------------------------
# 8. Save project-ready GOES dataset
# ------------------------------------------------------------

output_path = os.path.join(
    GOES_DIR,
    "goes_real_sample.npz"
)

np.savez_compressed(
    output_path,
    data=goes_normalized,
    raw_data=goes_small,
    mean=np.array(mean, dtype=np.float32),
    std=np.array(std, dtype=np.float32),
    satellite=np.array("GOES-16"),
    channel=np.array("C13"),
    source_file=np.array(filename)
)

print()
print("Saved:")
print(output_path)

# ------------------------------------------------------------
# 9. Final status
# ------------------------------------------------------------

print()
print("=" * 65)
print("REAL GOES DOWNLOAD: SUCCESS")
print("=" * 65)

print()
print("GOES tensor:")
print(goes_normalized.shape)

print()
print("Next step:")
print("python module1_goes_fusion.py")

print()
print(
    "IMPORTANT: the current ERA5 sample is over India while "
    "GOES-16 observes North America."
)

print(
    "Therefore the next fusion step must use an ERA5 region "
    "that overlaps the GOES domain before claiming scientific "
    "ERA5 + GOES fusion."
)