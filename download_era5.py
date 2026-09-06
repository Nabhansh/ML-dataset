import cdsapi
from pathlib import Path

client = cdsapi.Client()

dataset = "reanalysis-era5-pressure-levels-timeseries"

variables = {
    "temperature": "temperature",
    "specific_humidity": "specific_humidity",
    "u_wind": "u_component_of_wind",
    "v_wind": "v_component_of_wind",
    "geopotential": "geopotential",
}

for name, variable in variables.items():

    output = f"test_{name}.csv"

    if Path(output).exists():
        print(f"Already exists: {output}")
        continue

    request = {
        "variable": [variable],
        "location": {
            "longitude": 78.03,
            "latitude": 30.32
        },
        "date": ["2020-01-01/2020-01-07"],
        "data_format": "csv"
    }

    print(f"\nDownloading {name}...")

    client.retrieve(
        dataset,
        request,
        output
    )

    print(f"SUCCESS: {output}")

print("\nAll 5 tests completed!")