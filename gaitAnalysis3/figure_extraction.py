import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tifffile


# Set this to True to always use IDE_SETTINGS when clicking Run in the editor.
# Set to False to keep automatic behavior (CLI args -> argparse, no args -> IDE settings).
FORCE_IDE_SETTINGS = False

# Edit these defaults for one-click IDE runs.
IDE_SETTINGS = {
	# Folder containing DLC CSV files with coordinates/likelihoods.
	"labels_dir": "labels",
	# Folder containing source .tif stacks that match the CSV base names.
	"tifs_dir": "tifs",
	# Output folder for extracted grayscale patch images.
	"figures_dir": "figures",
	# Square crop size in pixels (n x n).
	"n": 22,
	# Minimum DLC likelihood required to save a patch for a frame.
	"threshold": 0.6,
	# Optional cap on processed frames per file; use None for all frames.
	"max_frames": None,
	# Bodypart labels to skip entirely, e.g. ["head", "tail"].
	"exclude_labels": ["head", "tail"],
	# Enable global brightness scaling before saving patches.
	"brighten": False,
	# Manual low clip value for brightness scaling; None uses percentile-based auto value.
	"brighten_low": None,
	# Manual high clip value for brightness scaling; None uses percentile-based auto value.
	"brighten_high": None,
	# Percentile range used to auto-compute brightness clip values (low, high).
	"brighten_percentiles": (1.0, 99.0),
	# Output folder for contour-only images derived from each patch.
	"contours_dir": "figures/contours",
	# Pixel-intensity threshold used to build binary mask for contour extraction.
	"contour_threshold": 6.0,
}


def find_matching_tif(csv_path: Path, tifs_dir: Path) -> Path | None:
	base_name = csv_path.stem.split("DLC_")[0]
	candidates = sorted(tifs_dir.glob(f"{base_name}*.tif"))
	if candidates:
		return candidates[0]
	return None


def normalize_tif_frames(tif_data: np.ndarray) -> np.ndarray:
	if tif_data.ndim == 2:
		return tif_data[np.newaxis, ...]
	if tif_data.ndim == 3:
		return tif_data
	if tif_data.ndim == 4:
		return tif_data[..., 0]
	raise ValueError(f"Unsupported tif shape: {tif_data.shape}")


def crop_square_with_padding(frame: np.ndarray, center_x: float, center_y: float, n: int) -> np.ndarray:
	half = n // 2
	cx = int(round(center_x))
	cy = int(round(center_y))

	y1 = cy - half
	x1 = cx - half
	y2 = y1 + n
	x2 = x1 + n

	src_y1 = max(0, y1)
	src_x1 = max(0, x1)
	src_y2 = min(frame.shape[0], y2)
	src_x2 = min(frame.shape[1], x2)

	crop = np.zeros((n, n), dtype=frame.dtype)

	dst_y1 = src_y1 - y1
	dst_x1 = src_x1 - x1
	dst_y2 = dst_y1 + (src_y2 - src_y1)
	dst_x2 = dst_x1 + (src_x2 - src_x1)

	crop[dst_y1:dst_y2, dst_x1:dst_x2] = frame[src_y1:src_y2, src_x1:src_x2]
	return crop


def compute_global_intensity_bounds(tif_paths: list[Path], low_pct: float, high_pct: float) -> tuple[float, float]:
	values = []
	for tif_path in tif_paths:
		tif_data = normalize_tif_frames(tifffile.imread(tif_path))
		flat = tif_data.reshape(-1)
		if flat.size == 0:
			continue
		sample_step = max(1, flat.size // 1_000_000)
		values.append(flat[::sample_step])

	if not values:
		return 0.0, 1.0

	all_values = np.concatenate(values)
	low = float(np.percentile(all_values, low_pct))
	high = float(np.percentile(all_values, high_pct))
	if high <= low:
		high = low + 1.0
	return low, high


def apply_brightness_scale(patch: np.ndarray, low: float, high: float) -> np.ndarray:
	patch_float = patch.astype(np.float32)
	patch_clipped = np.clip(patch_float, low, high)
	patch_norm = (patch_clipped - low) / (high - low)
	patch_scaled = (patch_norm * 255.0).clip(0, 255)
	return patch_scaled.astype(np.uint8)


def make_contour_image(patch: np.ndarray, threshold: float) -> np.ndarray:
	mask = (patch.astype(np.float32) > threshold).astype(np.uint8) * 255
	contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
	contour_img = np.zeros_like(mask)
	if contours:
		cv2.drawContours(contour_img, contours, -1, 255, 1)
	return contour_img


def extract_and_save_patches(
	labels_dir: Path,
	tifs_dir: Path,
	figures_dir: Path,
	n: int,
	threshold: float,
	max_frames: int | None,
	exclude_labels: set[str],
	brighten: bool,
	brighten_low: float | None,
	brighten_high: float | None,
	brighten_percentiles: tuple[float, float],
	contours_dir: Path,
	contour_threshold: float,
) -> None:
	csv_files = sorted(labels_dir.glob("*.csv"))
	if not csv_files:
		print(f"No CSV files found in {labels_dir}")
		return

	tif_paths = [p for p in (find_matching_tif(csv_path, tifs_dir) for csv_path in csv_files) if p is not None]
	if brighten:
		if brighten_low is None or brighten_high is None:
			low_pct, high_pct = brighten_percentiles
			brighten_low, brighten_high = compute_global_intensity_bounds(tif_paths, low_pct, high_pct)
		print(f"Brightness scaling: low={brighten_low:.3f}, high={brighten_high:.3f}")

	figures_dir.mkdir(parents=True, exist_ok=True)
	contours_dir.mkdir(parents=True, exist_ok=True)

	for csv_path in csv_files:
		tif_path = find_matching_tif(csv_path, tifs_dir)
		if tif_path is None:
			print(f"Skipping {csv_path.name}: no matching tif found")
			continue

		df = pd.read_csv(csv_path, header=[0, 1, 2], index_col=0)
		bodyparts = list(dict.fromkeys(df.columns.get_level_values(1)))

		frames = normalize_tif_frames(tifffile.imread(tif_path))
		frame_count = min(len(df), frames.shape[0])
		if max_frames is not None:
			frame_count = min(frame_count, max_frames)

		video_name = csv_path.stem.split("DLC_")[0]
		saved_count = 0

		print(f"Processing {csv_path.name} with {tif_path.name} ({frame_count} frames)")

		for bodypart in bodyparts:
			if bodypart in exclude_labels:
				continue

			bodypart_dir = figures_dir / video_name / bodypart
			bodypart_dir.mkdir(parents=True, exist_ok=True)
			contour_bodypart_dir = contours_dir / video_name / bodypart
			contour_bodypart_dir.mkdir(parents=True, exist_ok=True)

			x_vals = df.xs((bodypart, "x"), axis=1, level=(1, 2)).iloc[:frame_count, 0].to_numpy()
			y_vals = df.xs((bodypart, "y"), axis=1, level=(1, 2)).iloc[:frame_count, 0].to_numpy()
			p_vals = df.xs((bodypart, "likelihood"), axis=1, level=(1, 2)).iloc[:frame_count, 0].to_numpy()

			stride_index = -1
			in_stride = False

			for frame_idx in range(frame_count):
				meets_threshold = p_vals[frame_idx] > threshold
				x = x_vals[frame_idx]
				y = y_vals[frame_idx]
				coords_valid = not np.isnan(x) and not np.isnan(y)

				if not (meets_threshold and coords_valid):
					in_stride = False
					continue

				if not in_stride:
					stride_index += 1
					in_stride = True
					stride_dir = bodypart_dir / f"stride_{stride_index:03d}"
					stride_dir.mkdir(parents=True, exist_ok=True)
					contour_stride_dir = contour_bodypart_dir / f"stride_{stride_index:03d}"
					contour_stride_dir.mkdir(parents=True, exist_ok=True)

				patch = crop_square_with_padding(frames[frame_idx], x, y, n)
				contour_img = make_contour_image(patch, contour_threshold)
				if brighten:
					patch = apply_brightness_scale(patch, brighten_low, brighten_high)
				out_path = stride_dir / f"frame_{frame_idx:05d}.png"
				cv2.imwrite(str(out_path), patch)
				contour_path = contour_stride_dir / f"frame_{frame_idx:05d}_contour.png"
				cv2.imwrite(str(contour_path), contour_img)
				saved_count += 1

		print(f"Saved {saved_count} patches for {video_name}")


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Extract n x n squares around DLC labels from tif stacks."
	)
	script_dir = Path(__file__).resolve().parent

	parser.add_argument("--labels-dir", type=Path, default=script_dir / "labels")
	parser.add_argument("--tifs-dir", type=Path, default=script_dir / "tifs")
	parser.add_argument("--figures-dir", type=Path, default=script_dir / "figures")
	parser.add_argument("--n", type=int, default=22, help="Square crop size (pixels)")
	parser.add_argument("--threshold", type=float, default=0.6, help="Likelihood threshold")
	parser.add_argument("--max-frames", type=int, default=None, help="Optional frame cap for quick tests")
	parser.add_argument("--brighten", action="store_true", help="Apply global brightness scaling")
	parser.add_argument("--brighten-low", type=float, default=None, help="Manual low clip value")
	parser.add_argument("--brighten-high", type=float, default=None, help="Manual high clip value")
	parser.add_argument(
		"--brighten-percentiles",
		nargs=2,
		type=float,
		default=(1.0, 99.0),
		help="Percentiles used to compute global scaling (low high)",
	)
	parser.add_argument(
		"--exclude-labels",
		nargs="*",
		default=[],
		help="Bodypart labels to skip (e.g. head tail)",
	)
	parser.add_argument(
		"--contours-dir",
		type=Path,
		default=script_dir / "figures" / "contours",
		help="Directory to store contour images",
	)
	parser.add_argument(
		"--contour-threshold",
		type=float,
		default=12.0,
		help="Brightness threshold for contour mask",
	)
	return parser.parse_args()


def parse_ide_settings(script_dir: Path) -> argparse.Namespace:
	def _to_path(value: str | Path) -> Path:
		path_value = Path(value)
		if path_value.is_absolute():
			return path_value
		return script_dir / path_value

	return argparse.Namespace(
		labels_dir=_to_path(IDE_SETTINGS["labels_dir"]),
		tifs_dir=_to_path(IDE_SETTINGS["tifs_dir"]),
		figures_dir=_to_path(IDE_SETTINGS["figures_dir"]),
		n=int(IDE_SETTINGS["n"]),
		threshold=float(IDE_SETTINGS["threshold"]),
		max_frames=IDE_SETTINGS["max_frames"],
		exclude_labels=list(IDE_SETTINGS["exclude_labels"]),
		brighten=bool(IDE_SETTINGS["brighten"]),
		brighten_low=IDE_SETTINGS["brighten_low"],
		brighten_high=IDE_SETTINGS["brighten_high"],
		brighten_percentiles=tuple(IDE_SETTINGS["brighten_percentiles"]),
		contours_dir=_to_path(IDE_SETTINGS["contours_dir"]),
		contour_threshold=float(IDE_SETTINGS["contour_threshold"]),
	)


def main() -> None:
	script_dir = Path(__file__).resolve().parent
	use_ide_settings = FORCE_IDE_SETTINGS or len(sys.argv) == 1
	args = parse_ide_settings(script_dir) if use_ide_settings else parse_args()
	if args.n <= 0:
		raise ValueError("n must be a positive integer")

	extract_and_save_patches(
		labels_dir=args.labels_dir,
		tifs_dir=args.tifs_dir,
		figures_dir=args.figures_dir,
		n=args.n,
		threshold=args.threshold,
		max_frames=args.max_frames,
		exclude_labels=set(args.exclude_labels),
		brighten=args.brighten,
		brighten_low=args.brighten_low,
		brighten_high=args.brighten_high,
		brighten_percentiles=tuple(args.brighten_percentiles),
		contours_dir=args.contours_dir,
		contour_threshold=args.contour_threshold,
	)


if __name__ == "__main__":
	main()
