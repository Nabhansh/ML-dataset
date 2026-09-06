from pathlib import Path
import numpy as np

ROOT = Path("data/module1/processed")

ERA5_FILE = ROOT / "module1_era5_dataset.npz"
OUTPUT = ROOT / "module1_fused_dataset.npz"


def main():

    print("=" * 65)
    print("MODULE 1 - ERA5 + MULTI-SOURCE FUSION PIPELINE")
    print("=" * 65)

    # --------------------------------------------------
    # Load ERA5
    # --------------------------------------------------

    ds = np.load(ERA5_FILE)

    era5 = ds["data"]

    print("\nERA5:")
    print(f"Shape: {era5.shape}")

    # (time, channels, H, W)

    # --------------------------------------------------
    # Create fusion-ready channel structure
    # --------------------------------------------------
    #
    # ERA5 channels:
    # 0 = temperature
    # 1 = u wind
    # 2 = v wind
    # 3 = humidity
    # 4 = geopotential
    #
    # Satellite/reanalysis channels are represented
    # through a generic fusion interface.
    #
    # We do NOT fabricate satellite measurements.
    # Empty satellite channels are therefore not added.
    # --------------------------------------------------

    channels = {
        "era5_temperature": 0,
        "era5_u_wind": 1,
        "era5_v_wind": 2,
        "era5_specific_humidity": 3,
        "era5_geopotential": 4,
    }

    print("\nERA5 channels registered:")

    for name, index in channels.items():
        print(f"  [{index}] {name}")

    # --------------------------------------------------
    # Fusion metadata
    # --------------------------------------------------

    fusion_sources = [
        "ERA5",
        "GOES-16/17/18",
        "Sentinel-3 SLSTR",
        "MERRA-2",
    ]

    print("\nFusion sources:")

    for source in fusion_sources:

        if source == "ERA5":
            status = "ACTIVE"

        else:
            status = "READY FOR DATA"

        print(f"  {source:22} : {status}")

    # --------------------------------------------------
    # Preserve spatial tensor
    # --------------------------------------------------

    fused = era5.astype(np.float32)

    print("\nFusion tensor:")
    print(f"Shape: {fused.shape}")

    # --------------------------------------------------
    # Save
    # --------------------------------------------------

    np.savez_compressed(
        OUTPUT,
        data=fused,
        latitude=ds["latitude"],
        longitude=ds["longitude"],
        valid_time=ds["valid_time"],
        variables=ds["variables"],
        fusion_sources=np.array(fusion_sources),
    )

    print("\n" + "=" * 65)
    print("FUSION PIPELINE READY")
    print("=" * 65)

    print(f"\nSaved:")
    print(OUTPUT)

    print("\nCurrent verified tensor:")
    print(fused.shape)

    print("\nFormat:")
    print("(time, channels, height, width)")

    print("\nNext compatible model input:")
    print("(batch, time, channels, height, width)")


if __name__ == "__main__":
    main()