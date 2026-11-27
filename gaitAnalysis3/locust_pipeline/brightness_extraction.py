import os
import glob
import numpy as np
import pandas as pd
import tifffile

DATA_DIR = r"A:\Uni hdd\Thesis\Locust FTIR\New plate\regular\avi for DLC 2"
TIF_DIR = r"A:\Uni hdd\Thesis\Locust FTIR\New plate\regular\original tif"
HEADING_CSV = os.path.join(os.path.dirname(__file__), "heading_data.csv")
OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "heading_data_with_brightness.csv")

LEGS = ["frontright", "frontleft", "midright", "midleft", "backright", "backleft"]
SQUARE_SIZE = 22
BRIGHTNESS_THRESHOLD = 17


def find_csv(video_name):
    """Find the DLC CSV file matching the video_name."""
    pattern = os.path.join(DATA_DIR, f"{video_name}*.csv")
    files = glob.glob(pattern)
    return files[0] if files else None


def find_tif(video_name):
    """Find the .tif file matching the video_name.

    video_name is like "2_Locust_plaat_13_MMStack.ome",
    and the .tif is "{video_name}.tif".
    """
    tif_path = os.path.join(TIF_DIR, f"{video_name}.tif")
    return tif_path if os.path.exists(tif_path) else None


def load_dlc_csv(filepath):
    df = pd.read_csv(filepath, header=[0, 1, 2], index_col=0)
    df.columns = pd.MultiIndex.from_tuples(
        [(bp, coord) for _, bp, coord in df.columns],
        names=["bodypart", "coords"],
    )
    return df.astype(float)


def extract_square_region(image, x, y, size=22):
    """
    Extract a square region centered at (x, y), with zero-padding at edges.

    Parameters
    ----------
    image : 2D array
    x, y  : center coordinates
    size  : square size (default 22)

    Returns
    -------
    region : (size, size) array, zero-padded if needed
    """
    h, w = image.shape
    half = size // 2

    x_start = int(np.round(x - half))
    y_start = int(np.round(y - half))
    x_end = x_start + size
    y_end = y_start + size

    # Clip to image bounds
    x_start_clip = max(0, x_start)
    y_start_clip = max(0, y_start)
    x_end_clip = min(w, x_end)
    y_end_clip = min(h, y_end)

    # Extract region
    region = image[y_start_clip:y_end_clip, x_start_clip:x_end_clip]

    # Pad with zeros if needed
    if region.shape != (size, size):
        padded = np.zeros((size, size), dtype=region.dtype)
        dy_in = y_start_clip - y_start
        dx_in = x_start_clip - x_start
        rh, rw = region.shape
        padded[dy_in : dy_in + rh, dx_in : dx_in + rw] = region
        region = padded

    return region


def extract_brightness(image, x, y, threshold=17):
    """
    Extract 22x22 square and compute mean brightness of pixels >= threshold.
    Returns NaN if no pixels meet threshold or coordinates are invalid.
    """
    if np.isnan(x) or np.isnan(y):
        return np.nan

    region = extract_square_region(image, x, y)
    mask = region >= threshold

    if mask.sum() == 0:
        return np.nan

    return float(np.mean(region[mask]))


def main():
    heading_df = pd.read_csv(HEADING_CSV)
    print(f"Loaded {len(heading_df)} heading datapoints")

    # Initialize brightness & likelihood columns
    for leg in LEGS:
        heading_df[f"{leg}_brightness"] = np.nan
        heading_df[f"{leg}_likelihood"] = np.nan

    # Cache for loaded DLC CSVs (keep all) and TIFF stacks (keep only current)
    csv_cache = {}
    current_video = None
    current_tif_stack = None

    processed = 0
    for idx, row in heading_df.iterrows():
        video_name = row["video_name"]
        frame_idx = int(row["frame"])

        # Load DLC CSV if not cached
        if video_name not in csv_cache:
            csv_path = find_csv(video_name)
            if csv_path is None:
                print(f"  WARNING: CSV not found for {video_name}")
                continue
            try:
                csv_cache[video_name] = load_dlc_csv(csv_path)
            except Exception as e:
                print(f"  ERROR loading CSV {video_name}: {e}")
                continue

        dlc_df = csv_cache[video_name]

        # Load TIFF only when switching videos (clear old, load new)
        if video_name != current_video:
            current_video = video_name
            tif_path = find_tif(video_name)
            if tif_path is None:
                print(f"  WARNING: TIF not found for {video_name}")
                continue
            try:
                current_tif_stack = tifffile.imread(tif_path)
            except Exception as e:
                print(f"  ERROR loading TIF {video_name}: {e}")
                current_tif_stack = None
                continue

        tif_stack = current_tif_stack
        if tif_stack is None:
            continue

        # Get frame from TIFF stack
        if frame_idx >= len(tif_stack):
            print(f"  WARNING: Frame {frame_idx} out of range for {video_name} (max {len(tif_stack)-1})")
            continue

        image = tif_stack[frame_idx]

        # Extract brightness for each leg
        for leg in LEGS:
            try:
                x = dlc_df[(leg, "x")].iloc[frame_idx]
                y = dlc_df[(leg, "y")].iloc[frame_idx]
                likelihood = dlc_df[(leg, "likelihood")].iloc[frame_idx]

                brightness = extract_brightness(image, x, y, BRIGHTNESS_THRESHOLD)
                heading_df.at[idx, f"{leg}_brightness"] = brightness
                heading_df.at[idx, f"{leg}_likelihood"] = likelihood
            except Exception as e:
                print(f"  ERROR row {idx}, {leg}: {e}")

        processed += 1
        if processed % 100 == 0:
            print(f"  Processed {processed} datapoints...")

    heading_df.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved {len(heading_df)} rows to {OUTPUT_FILE}")
    print(heading_df[[c for c in heading_df.columns if "brightness" in c or "likelihood" in c]].head(3).to_string())


if __name__ == "__main__":
    main()
