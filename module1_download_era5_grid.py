"""
Module 1 - ERA5 spatial grid downloader (TEST)

Downloads a small real ERA5 pressure-level dataset on a common 0.25-degree
spatial grid. This replaces the old single-point, all-13-pressure-level
time-series download.

Output:
    data/module1/era5_grid/era5_500hpa_2020-01-01_2020-01-07.nc

Channels:
    T, u, v, q, z

Grid:
    29.25N to 31.25N, 77.00E to 79.00E
    0.25-degree spacing -> approximately 9 x 9 grid

Time:
    00, 06, 12, 18 UTC
"""
from pathlib import Path
from datetime import date, timedelta
import cdsapi

DATASET = "reanalysis-era5-pressure-levels"

# Small Dehradun-region test grid.
AREA = [31.25, 77.00, 29.25, 79.00]  # North, West, South, East
GRID = [0.25, 0.25]
PRESSURE_LEVEL = "500"

VARIABLES = [
    "temperature",
    "u_component_of_wind",
    "v_component_of_wind",
    "specific_humidity",
    "geopotential",
]

START = date(2020, 1, 1)
END = date(2020, 1, 7)

TIMES = ["00:00", "06:00", "12:00", "18:00"]

OUT_DIR = Path("data") / "module1" / "era5_grid"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = OUT_DIR / f"era5_500hpa_{START}_{END}.nc"


def main():
    if OUTPUT.exists():
        print(f"Already exists: {OUTPUT}")
        return

    client = cdsapi.Client()

    days = []
    current = START
    while current <= END:
        days.append(current.strftime("%d"))
        current += timedelta(days=1)

    request = {
        "product_type": ["reanalysis"],
        "variable": VARIABLES,
        "pressure_level": [PRESSURE_LEVEL],
        "year": [str(START.year)],
        "month": [f"{START.month:02d}"],
        "day": days,
        "time": TIMES,
        "area": AREA,
        "grid": GRID,
        "data_format": "netcdf",
        "download_format": "unarchived",
    }

    print("==========================================")
    print("MODULE 1 - ERA5 SPATIAL GRID TEST")
    print("==========================================")
    print(f"Dataset       : {DATASET}")
    print(f"Variables     : {', '.join(VARIABLES)}")
    print(f"Pressure      : {PRESSURE_LEVEL} hPa")
    print(f"Area          : {AREA}")
    print(f"Grid          : {GRID[0]} x {GRID[1]} degrees")
    print(f"Time          : {START} -> {END}")
    print(f"Output        : {OUTPUT}")
    print("------------------------------------------")
    print("Starting CDS download...")

    client.retrieve(DATASET, request, str(OUTPUT))

    print("------------------------------------------")
    print(f"SUCCESS: {OUTPUT}")
    print("Next step: inspect dimensions/variables and")
    print("convert this into (time, channel, H, W).")


if __name__ == "__main__":
    main()