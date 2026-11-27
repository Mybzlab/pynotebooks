import os
import glob
import numpy as np
import pandas as pd

DATA_DIR = r"A:\Uni hdd\Thesis\Locust FTIR\New plate\regular\avi for DLC 2"
HEADING_CSV = os.path.join(os.path.dirname(__file__), "heading_data_with_brightness.csv")
OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "heading_data_complete.csv")

LEGS = ["frontright", "frontleft", "midright", "midleft", "backright", "backleft"]
COM_FRACTION = 0.41


def find_csv(video_name):
    """Find the DLC CSV file matching the video_name."""
    pattern = os.path.join(DATA_DIR, f"{video_name}*.csv")
    files = glob.glob(pattern)
    return files[0] if files else None


def load_dlc_csv(filepath):
    df = pd.read_csv(filepath, header=[0, 1, 2], index_col=0)
    df.columns = pd.MultiIndex.from_tuples(
        [(bp, coord) for _, bp, coord in df.columns],
        names=["bodypart", "coords"],
    )
    return df.astype(float)


def rotate_to_align_with_y_axis(vector, heading_vector):
    """
    Rotate vector so that heading_vector aligns with the y-axis.

    Parameters
    ----------
    vector : (x, y) tuple or array
    heading_vector : (x, y) tuple or array (e.g., tail direction)

    Returns
    -------
    rotated : (x, y) rotated vector
    """
    # Normalize heading vector
    heading_norm = np.linalg.norm(heading_vector)
    if heading_norm == 0:
        return np.array([np.nan, np.nan])
    heading_unit = np.array(heading_vector) / heading_norm

    # Angle to rotate heading to align with y-axis
    angle_to_y = np.arctan2(heading_unit[0], heading_unit[1])

    # Rotation matrix
    R = np.array([
        [np.cos(angle_to_y), -np.sin(angle_to_y)],
        [np.sin(angle_to_y), np.cos(angle_to_y)],
    ])

    # Rotate vector
    rotated = np.dot(R, vector)
    return rotated


def extract_normalized_y(head_pos, tail_pos, leg_pos, com_fraction=0.41):
    """
    Extract the y-coordinate of a leg in the heading-aligned frame.

    Parameters
    ----------
    head_pos, tail_pos, leg_pos : (x, y) or None
    com_fraction : float, position of COM along head-tail axis

    Returns
    -------
    y_norm : float, y-coordinate in rotated frame (or NaN)
    """
    if head_pos is None or tail_pos is None or leg_pos is None:
        return np.nan

    head_pos = np.array(head_pos)
    tail_pos = np.array(tail_pos)
    leg_pos = np.array(leg_pos)

    # Check for NaN
    if np.any(np.isnan(head_pos)) or np.any(np.isnan(tail_pos)) or np.any(np.isnan(leg_pos)):
        return np.nan

    # Compute COM
    com = head_pos + com_fraction * (tail_pos - head_pos)

    # Normalize leg position relative to COM
    leg_norm = leg_pos - com

    # Heading vector (tail - head)
    heading = tail_pos - head_pos

    # Rotate to align heading with y-axis
    leg_rotated = rotate_to_align_with_y_axis(leg_norm, heading)

    return float(leg_rotated[1])


def main():
    heading_df = pd.read_csv(HEADING_CSV)
    print(f"Loaded {len(heading_df)} datapoints")

    # Initialize columns for normalized y positions
    for leg in LEGS:
        heading_df[f"{leg}_norm_y"] = np.nan

    # Cache for loaded DLC CSVs
    csv_cache = {}
    current_video = None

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

        # Get head and tail positions
        try:
            head_x = dlc_df[("head", "x")].iloc[frame_idx]
            head_y = dlc_df[("head", "y")].iloc[frame_idx]
            tail_x = dlc_df[("tail", "x")].iloc[frame_idx]
            tail_y = dlc_df[("tail", "y")].iloc[frame_idx]

            head_pos = (head_x, head_y) if not (np.isnan(head_x) or np.isnan(head_y)) else None
            tail_pos = (tail_x, tail_y) if not (np.isnan(tail_x) or np.isnan(tail_y)) else None
        except Exception as e:
            print(f"  ERROR getting head/tail at row {idx}: {e}")
            continue

        # Extract normalized y for each leg
        for leg in LEGS:
            try:
                leg_x = dlc_df[(leg, "x")].iloc[frame_idx]
                leg_y = dlc_df[(leg, "y")].iloc[frame_idx]

                leg_pos = (leg_x, leg_y) if not (np.isnan(leg_x) or np.isnan(leg_y)) else None

                norm_y = extract_normalized_y(head_pos, tail_pos, leg_pos, COM_FRACTION)
                heading_df.at[idx, f"{leg}_norm_y"] = norm_y
            except Exception as e:
                print(f"  ERROR row {idx}, {leg}: {e}")

        processed += 1
        if processed % 100 == 0:
            print(f"  Processed {processed} datapoints...")

    # Save output
    heading_df.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved {len(heading_df)} rows to {OUTPUT_FILE}")
    norm_cols = [c for c in heading_df.columns if "norm_y" in c]
    print(heading_df[norm_cols].head(3).to_string())


if __name__ == "__main__":
    main()
