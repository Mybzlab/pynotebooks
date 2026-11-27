from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

# Ensure local analysis modules in 3_Testing are importable when script is run from any cwd.
THREE_TESTING_DIR = Path(r"A:\Uni hdd\Thesis\DLC\3_Testing")
if str(THREE_TESTING_DIR) not in sys.path:
    sys.path.insert(0, str(THREE_TESTING_DIR))

import derivation_math as dm
import math_helpers as mh
from videoanalyzer import VideoAnalyzer


EDGE_EXCLUDE_SECONDS = 0.5


def curvity(i_cm, mass, delta):
    return (mass * delta) / (i_cm + mass * (delta**2))


def insect_properties(video_path: Path):
    # Keep the same property logic as normalized_positions.py.
    # properties are: mass in grams, length in cm, and center of mass fraction (0 to 1 from head to tail)
    path = str(video_path).replace("\\", "/")
    if path.endswith("26517_1_89.avi") or path.endswith("26517_1_89_cropped.avi"):
        return 0.028, 1.5, 0.72
    if path.endswith("crazyant.mp4"):
        return 0.001, 0.5, 0.58
    if path.endswith("26517_1_28.mp4") or path.endswith("locust.mp4"):
        return 1, 3, 0.445
    if path.endswith("firebug_cropped.avi"):
        return 0.045, 0.9, 0.563
    return 1, 3.6, 0.482


def find_video_for_csv(csv_path: Path):
    name = csv_path.name
    if "DLC" not in name:
        return None
    video_name = name.split("DLC", 1)[0] + ".avi"
    candidate = csv_path.with_name(video_name)
    if candidate.exists():
        return candidate
    return None


def first_valid_conversion_rate(rotated_locations, length_cm):
    head_y = np.array([p[1] for p in rotated_locations["head"]], dtype=float)
    tail_y = np.array([p[1] for p in rotated_locations["tail"]], dtype=float)
    delta = tail_y - head_y

    valid = np.isfinite(delta) & (np.abs(delta) > 1e-9)
    if not np.any(valid):
        raise RuntimeError("No valid head-tail distance available for conversion rate.")

    first_idx = int(np.where(valid)[0][0])
    return length_cm / delta[first_idx]


def compute_total_kappa(video_path: Path, csv_path: Path):
    analyzer = VideoAnalyzer(str(video_path), str(csv_path), normal_csv=True)

    mass, length_cm, com_fraction = insect_properties(video_path)
    # i_cm = dm.find_inertia(mass, length_cm, com_fraction)
    # i_cm = 0.782
    i_cm = 0.57
    normalized_locations = analyzer.get_normalized_locations(com_fraction)

    deltas = {bodypart: [] for bodypart in analyzer.bodyparts}
    kappas = {bodypart: [] for bodypart in analyzer.bodyparts}
    rotated_normalized_locations = {bodypart: [] for bodypart in analyzer.bodyparts}

    for i in range(len(normalized_locations["head"])):
        for bodypart in analyzer.bodyparts:
            vector = normalized_locations[bodypart][i]
            if vector == (None, None):
                rotated_normalized_locations[bodypart].append((np.nan, np.nan))
                deltas[bodypart].append(np.nan)
            else:
                rot_vector = mh.rotate_to_align_with_y_axis(
                    np.array(vector, dtype=float),
                    np.array(normalized_locations["tail"][i], dtype=float),
                )
                rotated_normalized_locations[bodypart].append(rot_vector)
                deltas[bodypart].append(rot_vector[1])

    conversion_rate = first_valid_conversion_rate(rotated_normalized_locations, length_cm)

    for bodypart in analyzer.bodyparts:
        deltas[bodypart] = np.array(deltas[bodypart], dtype=float) * conversion_rate
        kappas[bodypart] = curvity(i_cm, mass, deltas[bodypart])

    total_kappa = np.zeros(len(kappas["head"]), dtype=float)
    for bodypart in analyzer.bodyparts:
        if bodypart not in ("head", "tail"):
            total_kappa += np.nan_to_num(kappas[bodypart])

    for i in range(len(total_kappa)):
        missing = 0
        for bodypart in analyzer.bodyparts:
            if bodypart not in ("head", "tail") and np.isnan(kappas[bodypart][i]):
                missing += 1
        denom = (len(analyzer.bodyparts) - 2 - missing)
        total_kappa[i] = total_kappa[i] / denom if denom > 0 else np.nan

    # Keep kappa only where both head and tail are visible (likelihood > cutoff).
    head_like = np.array(analyzer.likelihoods["head"], dtype=float)
    tail_like = np.array(analyzer.likelihoods["tail"], dtype=float)
    valid_head_tail = (head_like > analyzer.cutoff) & (tail_like > analyzer.cutoff)
    total_kappa = np.where(valid_head_tail, total_kappa, np.nan)

    times = np.arange(len(total_kappa), dtype=float) / float(analyzer.fps)
    return times, total_kappa


def main():
    base_dir = Path(r"A:\Uni hdd\Thesis\DLC\Models\locusts5-Mart-2026-01-23\videos")
    output_dir = Path(r"A:\Uni hdd\Thesis\DLC\plotting\robot angle analysis\kappa_per_video_closeup")
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_paths = sorted(
        p for p in base_dir.glob("*.csv") if "closeup" not in p.name.lower()
        # p for p in base_dir.glob("*.csv") if "closeup" in p.name.lower()
    )

    skipped = []
    saved = []
    all_valid_kappas = []

    for csv_path in csv_paths:
        video_path = find_video_for_csv(csv_path)
        if video_path is None:
            skipped.append((csv_path.name, "no matching .avi video"))
            continue

        try:
            times, total_kappa = compute_total_kappa(video_path, csv_path)
        except Exception as exc:
            skipped.append((csv_path.name, str(exc)))
            continue

        if len(times) == 0:
            skipped.append((csv_path.name, "empty time series"))
            continue

        # Exclude the first and last EDGE_EXCLUDE_SECONDS from each video trace.
        end_time = times[-1]
        trimmed_mask = (times >= EDGE_EXCLUDE_SECONDS) & (times <= (end_time - EDGE_EXCLUDE_SECONDS))
        if not np.any(trimmed_mask):
            skipped.append((csv_path.name, "too short after edge exclusion"))
            continue

        times = times[trimmed_mask]
        total_kappa = total_kappa[trimmed_mask]

        valid_values = total_kappa[np.isfinite(total_kappa)]
        if valid_values.size > 0:
            all_valid_kappas.append(valid_values)

        base_name = csv_path.stem
        if "DLC" in base_name:
            base_name = base_name.split("DLC", 1)[0].rstrip("_ ")
        output_path = output_dir / f"kappa_{base_name}.png"

        plt.figure(figsize=(10, 5))
        plt.plot(times, total_kappa, linewidth=1.1)
        plt.title(f"Kappa over time: {base_name}")
        plt.xlabel("Time (s)")
        plt.ylabel("Kappa (cm$^{-1}$)")
        plt.tight_layout()
        plt.savefig(output_path, dpi=220)
        plt.close()

        saved.append(output_path)

    if not saved:
        raise RuntimeError("No per-video kappa plots were generated.")

    if not all_valid_kappas:
        raise RuntimeError("No valid kappa samples remained after all filters.")

    all_valid_kappas = np.concatenate(all_valid_kappas)
    global_average_kappa = float(np.mean(all_valid_kappas))

    print(f"Non-closeup CSV files found: {len(csv_paths)}")
    print(f"Per-video plots saved: {len(saved)}")
    print(f"Skipped traces: {len(skipped)}")
    for name, reason in skipped:
        print(f"  - {name}: {reason}")
    print(f"Output directory: {output_dir}")
    print(f"Edge exclusion per video: first/last {EDGE_EXCLUDE_SECONDS:.1f}s")
    print(f"Total valid kappa samples used for global average: {len(all_valid_kappas)}")
    print(f"Global average kappa: {global_average_kappa:.6f} cm^-1")


if __name__ == "__main__":
    main()
