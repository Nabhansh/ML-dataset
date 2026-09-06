from pathlib import Path
import numpy as np

# ---------------------------------------------------------
# Module 1 - Temporal Window Builder
# ---------------------------------------------------------

INPUT = Path("data/module1/processed/module1_era5_dataset.npz")
OUTPUT = Path("data/module1/processed/module1_temporal_windows.npz")

# Number of previous timesteps used as input
WINDOW = 4


def main():

    print("=" * 60)
    print("MODULE 1 - TEMPORAL WINDOW BUILDER")
    print("=" * 60)

    # -----------------------------------------------------
    # 1. Load processed ERA5 dataset
    # -----------------------------------------------------

    print("\n[1/4] Loading processed dataset...")

    dataset = np.load(INPUT)

    data = dataset["data"]

    print(f"Input shape: {data.shape}")

    # Expected:
    # (28, 5, 9, 9)

    # -----------------------------------------------------
    # 2. Create temporal windows
    # -----------------------------------------------------

    print("\n[2/4] Creating temporal windows...")

    X = []
    Y = []

    for i in range(len(data) - WINDOW):

        # Previous WINDOW timesteps
        x = data[i:i + WINDOW]

        # Next timestep
        y = data[i + WINDOW]

        X.append(x)
        Y.append(y)

    X = np.stack(X).astype(np.float32)
    Y = np.stack(Y).astype(np.float32)

    # -----------------------------------------------------
    # 3. Verify shapes
    # -----------------------------------------------------

    print("\n[3/4] Verifying shapes...")

    print(f"X shape: {X.shape}")
    print(f"Y shape: {Y.shape}")

    print("\nExpected:")
    print("X = (samples, time, channels, height, width)")
    print("Y = (samples, channels, height, width)")

    # -----------------------------------------------------
    # 4. Save
    # -----------------------------------------------------

    print("\n[4/4] Saving temporal dataset...")

    np.savez_compressed(
        OUTPUT,
        X=X,
        Y=Y,
        window=np.array(WINDOW),
        variables=dataset["variables"],
        latitude=dataset["latitude"],
        longitude=dataset["longitude"],
    )

    print("\n" + "=" * 60)
    print("TEMPORAL WINDOW CREATION COMPLETE")
    print("=" * 60)

    print(f"\nSaved to:")
    print(OUTPUT)

    print(f"\nFinal X shape: {X.shape}")
    print(f"Final Y shape: {Y.shape}")

    print("\nModule 2 input format:")
    print("(B, T, C, H, W)")


if __name__ == "__main__":
    main()