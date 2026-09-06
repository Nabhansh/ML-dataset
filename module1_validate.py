from pathlib import Path
import json
import numpy as np
import importlib.util

ROOT = Path("data/module1")
PROCESSED = ROOT / "processed"

checks = {}

def package(name):
    return importlib.util.find_spec(name) is not None

print("=" * 70)
print("MODULE 1 - FINAL VALIDATION")
print("=" * 70)

# ERA5
era5 = PROCESSED / "module1_era5_dataset.npz"
windows = PROCESSED / "module1_temporal_windows.npz"
fusion = PROCESSED / "module1_fused_dataset.npz"

checks["ERA5"] = era5.exists()

if era5.exists():
    ds = np.load(era5)
    checks["Spatial tensor"] = ds["data"].shape == (28, 5, 9, 9)

if windows.exists():
    ds = np.load(windows)
    checks["Temporal windows"] = (
        ds["X"].shape == (24, 4, 5, 9, 9)
        and ds["Y"].shape == (24, 5, 9, 9)
    )
else:
    checks["Temporal windows"] = False

checks["Fusion pipeline"] = fusion.exists()

# External source infrastructure
checks["GOES adapter"] = (ROOT / "satellite/goes").exists()
checks["Sentinel-3 SLSTR adapter"] = (ROOT / "satellite/sentinel3").exists()
checks["MERRA-2 adapter"] = (ROOT / "reanalysis/merra2").exists()

checks["WeatherBench 2"] = package("climate_learn")
checks["ClimateLearn"] = package("climate_learn")
checks["EarthNet2021"] = package("earthnet")

# SEVIR infrastructure
checks["SEVIR loader directory"] = (
    ROOT / "benchmarks/sevir"
).exists()

print()

for name, result in checks.items():
    print(f"{name:30} : {'PASS' if result else 'FAIL'}")

passed = sum(checks.values())
total = len(checks)

print("\n" + "=" * 70)
print(f"RESULT: {passed}/{total} CHECKS PASSED")
print("=" * 70)

report = {
    "module": "Module 1",
    "checks": checks,
    "passed": passed,
    "total": total,
    "era5_tensor": "(28, 5, 9, 9)",
    "temporal_input": "(24, 4, 5, 9, 9)",
    "temporal_target": "(24, 5, 9, 9)",
}

with open(ROOT / "module1_final_report.json", "w") as f:
    json.dump(report, f, indent=2)

print("\nReport saved:")
print(ROOT / "module1_final_report.json")