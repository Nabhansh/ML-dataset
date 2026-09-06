import cdsapi
from pathlib import Path
from datetime import date, timedelta
import time

client = cdsapi.Client()

DATASET = "reanalysis-era5-pressure-levels-timeseries"

VARIABLES = {
    "temperature": "temperature",
    "specific_humidity": "specific_humidity",
    "u_wind": "u_component_of_wind",
    "v_wind": "v_component_of_wind",
    "geopotential": "geopotential",
}

START = date(2020, 1, 1)
END = date(2024, 12, 31)

OUTPUT_DIR = Path("era5_raw")
OUTPUT_DIR.mkdir(exist_ok=True)


def download_chunk(variable_name, variable, start, end):
    filename = (
        OUTPUT_DIR
        / f"{variable_name}_{start}_{end}.csv"
    )

    if filename.exists():
        print(f"Already exists: {filename}")
        return

    request = {
        "variable": [variable],
        "location": {
            "longitude": 78.03,
            "latitude": 30.32
        },
        "date": [
            f"{start}/{end}"
        ],
        "data_format": "csv"
    }

    print(
        f"\nDownloading {variable_name}: "
        f"{start} -> {end}"
    )

    client.retrieve(
        DATASET,
        request,
        str(filename)
    )

    print(f"Completed: {filename}")


current = START

while current <= END:

    chunk_end = min(
        current + timedelta(days=6),
        END
    )

    for variable_name, variable in VARIABLES.items():

        download_chunk(
            variable_name,
            variable,
            current,
            chunk_end
        )

        # Small pause between requests
        time.sleep(2)

    current = chunk_end + timedelta(days=1)


print("\n====================================")
print("ALL ERA5 DOWNLOADS COMPLETED!")
print("====================================")