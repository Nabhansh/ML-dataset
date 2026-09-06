"""
Module 1 - Dataset Source Registry

Tracks and validates all data sources required by the project PDF.
This layer provides:
    - source metadata
    - official access locations
    - local dataset discovery
    - readiness checks
"""

from pathlib import Path
import json


ROOT = Path("data/module1")


SOURCES = {
    "ERA5": {
        "type": "reanalysis",
        "provider": "Copernicus CDS",
        "status": "implemented",
        "local_path": ROOT / "era5_grid",
        "description": "ERA5 atmospheric reanalysis",
    },

    "GOES": {
        "type": "satellite",
        "provider": "NOAA",
        "status": "adapter_required",
        "local_path": ROOT / "satellite" / "goes",
        "description": "GOES-16/17/18 ABI imagery",
        "note": "GOES coverage is primarily North America.",
    },

    "Sentinel-3-SLSTR": {
        "type": "satellite",
        "provider": "Copernicus",
        "status": "adapter_required",
        "local_path": ROOT / "satellite" / "sentinel3",
        "description": "Sentinel-3 SLSTR surface observations",
    },

    "MERRA-2": {
        "type": "reanalysis",
        "provider": "NASA GES DISC",
        "status": "adapter_required",
        "local_path": ROOT / "reanalysis" / "merra2",
        "description": "MERRA-2 atmospheric and aerosol data",
    },

    "WeatherBench2": {
        "type": "benchmark",
        "provider": "WeatherBench 2",
        "status": "loader_required",
        "local_path": ROOT / "benchmarks" / "weatherbench2",
        "description": "Global medium-range forecasting benchmark",
    },

    "SEVIR": {
        "type": "benchmark",
        "provider": "MIT / AWS Open Data",
        "status": "loader_required",
        "local_path": ROOT / "benchmarks" / "sevir",
        "description": "Satellite/radar storm nowcasting benchmark",
    },

    "ClimateLearn": {
        "type": "library",
        "provider": "Climate Change AI",
        "status": "adapter_required",
        "local_path": ROOT / "benchmarks" / "climatelearn",
        "description": "ML weather and climate forecasting resources",
    },

    "EarthNet2021": {
        "type": "benchmark",
        "provider": "EarthNet",
        "status": "loader_required",
        "local_path": ROOT / "benchmarks" / "earthnet2021",
        "description": "High-resolution Earth surface forecasting benchmark",
    },
}


def initialize_directories():

    for source in SOURCES.values():
        source["local_path"].mkdir(
            parents=True,
            exist_ok=True
        )


def check_source(source):

    info = SOURCES[source]

    path = info["local_path"]

    files = list(path.rglob("*")) if path.exists() else []

    data_files = [
        f for f in files
        if f.is_file()
    ]

    return {
        "source": source,
        "type": info["type"],
        "provider": info["provider"],
        "status": info["status"],
        "path": str(path),
        "local_data_present": len(data_files) > 0,
        "file_count": len(data_files),
    }


def generate_report():

    initialize_directories()

    report = []

    for source in SOURCES:
        report.append(check_source(source))

    output = ROOT / "module1_source_registry.json"

    with open(output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=" * 70)
    print("MODULE 1 - DATA SOURCE REGISTRY")
    print("=" * 70)

    for item in report:

        print(
            f"{item['source']:20} | "
            f"{item['status']:18} | "
            f"local files: {item['file_count']}"
        )

    print("\nRegistry saved to:")
    print(output)


if __name__ == "__main__":
    generate_report()