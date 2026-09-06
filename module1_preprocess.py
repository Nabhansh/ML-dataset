from pathlib import Path
import numpy as np
import xarray as xr

# ---------------------------------------------------------
# Module 1 - ERA5 Spatial Preprocessing
# ---------------------------------------------------------

INPUT = Path("data/module1/era5_grid/era5_500hpa_2020-01-01_2020-01-07.nc")
OUTPUT_DIR = Path("data/module1/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = OUTPUT_DIR / "module1_era5_dataset.npz"

VARIABLES = ["t", "u", "v", "q", "z"]


def main():

    print("=" * 60)
    print("MODULE 1 - ERA5 PREPROCESSING")
    print("=" * 60)

    # -----------------------------------------------------
    # 1. Load dataset
    # -----------------------------------------------------

    print("\n[1/6] Loading ERA5 dataset...")

    ds = xr.open_dataset(INPUT)

    print(f"Timesteps : {ds.sizes['valid_time']}")
    print(f"Latitude  : {ds.sizes['latitude']}")
    print(f"Longitude : {ds.sizes['longitude']}")

    # Remove pressure-level dimension
    ds = ds.squeeze("pressure_level", drop=True)

    # -----------------------------------------------------
    # 2. Extract variables
    # -----------------------------------------------------

    print("\n[2/6] Extracting variables...")

    arrays = []

    for variable in VARIABLES:

        data = ds[variable].values.astype(np.float32)

        print(
            f"{variable}: "
            f"shape={data.shape}, "
            f"min={np.nanmin(data):.6f}, "
            f"max={np.nanmax(data):.6f}"
        )

        arrays.append(data)

    # -----------------------------------------------------
    # 3. Stack channels
    # -----------------------------------------------------

    print("\n[3/6] Creating multi-channel tensor...")

    # Each variable:
    # (time, latitude, longitude)
    #
    # Stack:
    # (time, channels, latitude, longitude)

    data = np.stack(arrays, axis=1)

    print(f"Tensor shape: {data.shape}")

    # Expected:
    # (28, 5, 9, 9)

    # -----------------------------------------------------
    # 4. Handle missing values
    # -----------------------------------------------------

    print("\n[4/6] Checking missing values...")

    missing = np.isnan(data).sum()

    print(f"Missing values: {missing}")

    if missing > 0:
        print("Replacing missing values with channel means...")

        for c in range(data.shape[1]):

            channel = data[:, c]

            mean_value = np.nanmean(channel)

            channel[np.isnan(channel)] = mean_value

    # -----------------------------------------------------
    # 5. Normalize each variable
    # -----------------------------------------------------

    print("\n[5/6] Normalizing channels...")

    means = data.mean(axis=(0, 2, 3))
    stds = data.std(axis=(0, 2, 3))

    # Prevent division by zero
    stds = np.where(stds < 1e-8, 1.0, stds)

    normalized = (
        data - means[None, :, None, None]
    ) / stds[None, :, None, None]

    for i, variable in enumerate(VARIABLES):

        print(
            f"{variable}: "
            f"mean={means[i]:.6f}, "
            f"std={stds[i]:.6f}"
        )

    # -----------------------------------------------------
    # 6. Save processed dataset
    # -----------------------------------------------------

    print("\n[6/6] Saving processed dataset...")

    np.savez_compressed(
        OUTPUT,
        data=normalized.astype(np.float32),
        raw_data=data.astype(np.float32),
        means=means.astype(np.float32),
        stds=stds.astype(np.float32),
        variables=np.array(VARIABLES),
        latitude=ds.latitude.values,
        longitude=ds.longitude.values,
        valid_time=ds.valid_time.values,
    )

    ds.close()

    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE")
    print("=" * 60)

    print(f"\nSaved to:")
    print(OUTPUT)

    print(f"\nFinal tensor:")
    print(f"normalized shape = {normalized.shape}")

    print("\nExpected:")
    print("(time, channels, height, width)")
    print("(28, 5, 9, 9)")


if __name__ == "__main__":
    main()