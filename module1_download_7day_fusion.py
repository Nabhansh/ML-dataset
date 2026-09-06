import os
import re
import requests
import numpy as np
import xarray as xr
from datetime import datetime, timedelta

ERA5_FILE = "data/module1/era5_goes_7day/era5_7day_500hpa.nc"
GOES_DIR = "data/module1/goes_7day"
OUT_DIR = "data/module1/fusion"

os.makedirs(GOES_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)


def goes_latlon(ds):
    p = ds["goes_imager_projection"]

    H = float(p.attrs["perspective_point_height"])
    a = float(p.attrs["semi_major_axis"])
    b = float(p.attrs["semi_minor_axis"])
    lon0 = np.deg2rad(
        float(p.attrs["longitude_of_projection_origin"])
    )

    x = ds["x"].values * H
    y = ds["y"].values * H
    xx, yy = np.meshgrid(x, y)

    xang = xx / H
    yang = yy / H

    H2 = H + a

    a1 = np.sin(xang) ** 2 + np.cos(xang) ** 2 * (
        np.sin(yang) ** 2
        + (a ** 2 / b ** 2) * np.cos(yang) ** 2
    )

    b1 = -2 * H2 * np.cos(xang) * np.cos(yang)
    c1 = H2 ** 2 - a ** 2

    rs = (-b1 - np.sqrt(b1 ** 2 - 4 * a1 * c1)) / (2 * a1)

    sx = rs * np.cos(xang) * np.cos(yang)
    sy = -rs * np.sin(xang)
    sz = rs * np.cos(xang) * np.sin(yang)

    lat = np.arctan(
        (a ** 2 / b ** 2) * sz /
        np.sqrt((H2 - sx) ** 2 + sy ** 2)
    )

    lon = lon0 - np.arctan2(sy, H2 - sx)

    return np.rad2deg(lat), np.rad2deg(lon)


def download_one_goes(date):
    """
    Download ONLY ONE GOES C13 observation for this day.
    """

    year = date.year
    doy = date.timetuple().tm_yday

    prefix = f"ABI-L2-CMIPF/{year}/{doy:03d}/"

    url = (
        "https://noaa-goes16.s3.amazonaws.com/"
        "?list-type=2"
        f"&prefix={prefix}"
        "&max-keys=1000"
    )

    r = requests.get(url, timeout=60)
    r.raise_for_status()

    keys = re.findall(
        r"<Key>(.*?)</Key>",
        r.text
    )

    keys = [
        k for k in keys
        if "M6C13" in k
    ]

    if not keys:
        return None

    # Pick one observation near 12 UTC.
    target = 12 * 60 * 60

    def distance(key):
        m = re.search(
            r"_s\d{4}\d{3}(\d{2})(\d{2})(\d{2})",
            key
        )

        if not m:
            return 999999

        h = int(m.group(1))
        mi = int(m.group(2))
        s = int(m.group(3))

        return abs(
            h * 3600 + mi * 60 + s - target
        )

    key = min(keys, key=distance)

    filename = os.path.basename(key)
    path = os.path.join(GOES_DIR, filename)

    if not os.path.exists(path):
        print("Downloading:", filename)

        data = requests.get(
            "https://noaa-goes16.s3.amazonaws.com/" + key,
            timeout=120
        ).content

        with open(path, "wb") as f:
            f.write(data)
    else:
        print("Already exists:", filename)

    return path


def map_goes(path, target_lat, target_lon):

    ds = xr.open_dataset(path)

    cmi = ds["CMI"].values.astype(np.float32)

    lat, lon = goes_latlon(ds)

    mask = (
        np.isfinite(lat)
        & np.isfinite(lon)
        & np.isfinite(cmi)
        & (lat >= target_lat.min())
        & (lat <= target_lat.max())
        & (lon >= target_lon.min())
        & (lon <= target_lon.max())
    )

    rows, cols = np.where(mask)

    if len(rows) == 0:
        ds.close()
        return None

    r0, r1 = rows.min(), rows.max() + 1
    c0, c1 = cols.min(), cols.max() + 1

    lat = lat[r0:r1, c0:c1]
    lon = lon[r0:r1, c0:c1]
    cmi = cmi[r0:r1, c0:c1]

    valid = (
        np.isfinite(lat)
        & np.isfinite(lon)
        & np.isfinite(cmi)
    )

    src_lat = lat[valid]
    src_lon = lon[valid]
    src_val = cmi[valid]

    result = np.empty(
        (len(target_lat), len(target_lon)),
        dtype=np.float32
    )

    for i, la in enumerate(target_lat):
        for j, lo in enumerate(target_lon):

            d = (
                (src_lat - la) ** 2
                + (src_lon - lo) ** 2
            )

            result[i, j] = src_val[np.argmin(d)]

    ds.close()

    return result


def main():

    print("=" * 60)
    print("FAST 7-DAY ERA5 + GOES FUSION")
    print("=" * 60)

    ds = xr.open_dataset(ERA5_FILE)

    era5 = np.stack(
        [
            ds["t"].squeeze().values,
            ds["u"].squeeze().values,
            ds["v"].squeeze().values,
            ds["q"].squeeze().values,
            ds["z"].squeeze().values,
        ],
        axis=1
    ).astype(np.float32)

    lat = ds["latitude"].values
    lon = ds["longitude"].values
    times = ds["valid_time"].values

    print("ERA5:", era5.shape)

    goes_images = []

    for day in range(7):

        date = datetime(2020, 1, 1) + timedelta(days=day)

        path = download_one_goes(date)

        if path is None:
            print("No GOES file for", date.date())
            continue

        image = map_goes(
            path,
            lat,
            lon
        )

        if image is not None:
            goes_images.append(image)

    if not goes_images:
        raise RuntimeError("No GOES observations available.")

    print(
        "GOES observations:",
        len(goes_images)
    )

    # We have one GOES image per day.
    # Repeat each daily observation across
    # that day's four ERA5 timestamps.

    goes = np.empty(
        (28, 1, len(lat), len(lon)),
        dtype=np.float32
    )

    for day in range(7):

        image = goes_images[
            min(day, len(goes_images) - 1)
        ]

        for hour_index in range(4):

            t = day * 4 + hour_index
            goes[t, 0] = image

    fused = np.concatenate(
        [era5, goes],
        axis=1
    )

    print("GOES:", goes.shape)
    print("FUSED:", fused.shape)

    output = (
        OUT_DIR
        + "/era5_goes_7day_fused_dataset.npz"
    )

    np.savez_compressed(
        output,
        data=fused,
        era5=era5,
        goes=goes,
        latitude=lat,
        longitude=lon,
        times=times,
        channels=np.array([
            "temperature",
            "u_wind",
            "v_wind",
            "specific_humidity",
            "geopotential",
            "GOES_C13"
        ]),
        satellite="GOES-16",
        product="ABI-L2-CMIPF C13"
    )

    ds.close()

    print()
    print("Saved:", output)
    print("=" * 60)
    print("7-DAY FUSION: SUCCESS")
    print("=" * 60)


if __name__ == "__main__":
    main()