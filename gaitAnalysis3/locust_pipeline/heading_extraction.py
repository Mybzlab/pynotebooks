import os
import glob
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

DATA_DIR = r"A:\Uni hdd\Thesis\Locust FTIR\New plate\regular\avi for DLC 2"
PROB_CUTOFF = 0.6
SAVGOL_WINDOW = 15  # frames, must be odd
SAVGOL_POLY = 4
OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "heading_data.csv")


def load_dlc_csv(filepath):
    df = pd.read_csv(filepath, header=[0, 1, 2], index_col=0)
    # Drop scorer level, keep (bodypart, coord)
    df.columns = pd.MultiIndex.from_tuples(
        [(bp, coord) for _, bp, coord in df.columns],
        names=["bodypart", "coords"],
    )
    return df.astype(float)


def apply_cutoff_and_interpolate(x, y, prob, cutoff):
    """
    Mask frames below confidence cutoff as NaN, then linearly interpolate
    interior gaps. Leading/trailing NaNs are kept (bodypart off-screen).
    """
    x = x.copy().astype(float)
    y = y.copy().astype(float)

    x[prob < cutoff] = np.nan
    y[prob < cutoff] = np.nan

    valid = ~np.isnan(x)
    if not valid.any():
        return x, y

    first = int(np.argmax(valid))
    last = int(len(valid) - 1 - np.argmax(valid[::-1]))

    xs = pd.Series(x)
    ys = pd.Series(y)
    xs.iloc[first : last + 1] = xs.iloc[first : last + 1].interpolate(method="linear")
    ys.iloc[first : last + 1] = ys.iloc[first : last + 1].interpolate(method="linear")

    return xs.values, ys.values


def smooth_valid_segment(arr, window, poly):
    """Apply Savitzky-Golay to the contiguous valid interior of arr."""
    result = arr.copy()
    valid = ~np.isnan(arr)
    if not valid.any():
        return result

    first = int(np.argmax(valid))
    last = int(len(valid) - 1 - np.argmax(valid[::-1]))
    segment = arr[first : last + 1]

    if len(segment) >= window:
        result[first : last + 1] = savgol_filter(segment, window, poly)

    return result


def process_file(filepath, window, poly):
    # Clean video name: strip DLC model suffix
    base = os.path.splitext(os.path.basename(filepath))[0]
    video_name = base[: base.index("DLC_")] if "DLC_" in base else base

    df = load_dlc_csv(filepath)
    frames = np.arange(len(df))

    head_x, head_y = apply_cutoff_and_interpolate(
        df[("head", "x")].values,
        df[("head", "y")].values,
        df[("head", "likelihood")].values,
        PROB_CUTOFF,
    )
    tail_x, tail_y = apply_cutoff_and_interpolate(
        df[("tail", "x")].values,
        df[("tail", "y")].values,
        df[("tail", "likelihood")].values,
        PROB_CUTOFF,
    )

    head_x = smooth_valid_segment(head_x, window, poly)
    head_y = smooth_valid_segment(head_y, window, poly)
    tail_x = smooth_valid_segment(tail_x, window, poly)
    tail_y = smooth_valid_segment(tail_y, window, poly)

    heading = np.arctan2(head_y - tail_y, head_x - tail_x)

    # Compute frame-to-frame heading delta, wrapped to (-π, π]
    delta_heading = np.diff(heading)
    delta_heading_wrapped = np.angle(np.exp(1j * delta_heading))
    # For first frame, use the delta from frame 1 (nearest calculated delta)
    if len(delta_heading_wrapped) > 0:
        delta_heading_rad = np.concatenate([[delta_heading_wrapped[0]], delta_heading_wrapped])
    else:
        delta_heading_rad = np.array([0.0])

    result = pd.DataFrame(
        {
            "video_name": video_name,
            "frame": frames,
            "head_x": head_x,
            "head_y": head_y,
            "tail_x": tail_x,
            "tail_y": tail_y,
            "heading_rad": heading,
            "heading_delta_rad": delta_heading_rad,
            # sin/cos encoding avoids discontinuity at ±π for NN training
            "heading_sin": np.sin(heading),
            "heading_cos": np.cos(heading),
            "heading_delta_sin": np.sin(delta_heading_rad),
            "heading_delta_cos": np.cos(delta_heading_rad),
        }
    )

    # Drop frames where either bodypart is off-screen (still NaN)
    valid = ~(
        np.isnan(head_x) | np.isnan(head_y) | np.isnan(tail_x) | np.isnan(tail_y)
    )
    return result[valid].reset_index(drop=True)


def main():
    csv_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))
    print(f"Found {len(csv_files)} CSV files")

    all_results = []
    for f in csv_files:
        print(f"  {os.path.basename(f)}")
        try:
            df = process_file(f, SAVGOL_WINDOW, SAVGOL_POLY)
            all_results.append(df)
        except Exception as e:
            print(f"    ERROR: {e}")

    combined = pd.concat(all_results, ignore_index=True)
    combined.to_csv(OUTPUT_FILE, index=False)

    print(f"\nSaved {len(combined)} rows across {len(all_results)} videos -> {OUTPUT_FILE}")
    print(combined.head(3).to_string())


if __name__ == "__main__":
    main()
