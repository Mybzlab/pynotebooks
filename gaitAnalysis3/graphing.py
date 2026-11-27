import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FORCE_SCALAR_1 = 0.0024 * 0.1
FORCE_SCALAR_2 = 0.0020 * 0.1
FORCE_SCALAR_3 = 0.0017 * 0.1
FORCE_SCALARS = {
	"frontleft": FORCE_SCALAR_1,
	"frontright": FORCE_SCALAR_1,
	"midleft": FORCE_SCALAR_2,
	"midright": FORCE_SCALAR_2,
	"backleft": FORCE_SCALAR_3,
	"backright": FORCE_SCALAR_3,
}


def contour_line_to_inside_mask(contour_img: np.ndarray) -> np.ndarray:
	if contour_img.ndim == 3:
		contour_img = cv2.cvtColor(contour_img, cv2.COLOR_BGR2GRAY)

	line_mask = (contour_img > 0).astype(np.uint8) * 255
	contours, _ = cv2.findContours(line_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

	inside = np.zeros_like(line_mask, dtype=np.uint8)
	if contours:
		cv2.drawContours(inside, contours, -1, 1, thickness=cv2.FILLED)

	return inside.astype(np.float32)


def compute_inside_percentage_matrix(contours_dir: Path) -> tuple[np.ndarray, int]:
	contour_files = sorted(contours_dir.rglob("*_contour.png"))
	if not contour_files:
		raise FileNotFoundError(f"No contour files found in {contours_dir}")

	accumulator = None
	count = 0

	for contour_path in contour_files:
		contour_img = cv2.imread(str(contour_path), cv2.IMREAD_GRAYSCALE)
		if contour_img is None:
			continue

		inside = contour_line_to_inside_mask(contour_img)
		if accumulator is None:
			accumulator = np.zeros_like(inside, dtype=np.float32)

		if inside.shape != accumulator.shape:
			raise ValueError(
				f"Mismatched contour shape at {contour_path}: {inside.shape} vs {accumulator.shape}"
			)

		accumulator += inside
		count += 1

	if count == 0:
		raise RuntimeError("No readable contour images found")

	percentage = (accumulator / count) * 100.0
	return percentage, count


def save_outputs(matrix: np.ndarray, output_csv: Path, output_png: Path) -> None:
	output_csv.parent.mkdir(parents=True, exist_ok=True)
	output_png.parent.mkdir(parents=True, exist_ok=True)

	pd.DataFrame(matrix).to_csv(output_csv, index=False, header=False)

	heatmap = np.clip((matrix / 100.0) * 255.0, 0, 255).astype(np.uint8)
	heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_VIRIDIS)
	cv2.imwrite(str(output_png), heatmap_color)


def get_stride_directories(leg_dir: Path) -> list[Path]:
	stride_dirs = [d for d in leg_dir.iterdir() if d.is_dir() and d.name.startswith("stride_")]
	return sorted(stride_dirs)


def stride_contour_metrics(stride_dir: Path, patch_stride_dir: Path) -> tuple[list[float], list[float], list[float]]:
	frame_files = sorted(stride_dir.glob("*_contour.png"))
	sizes: list[float] = []
	brightness: list[float] = []
	combined: list[float] = []

	for frame_file in frame_files:
		contour_img = cv2.imread(str(frame_file), cv2.IMREAD_GRAYSCALE)
		if contour_img is None:
			continue

		patch_name = frame_file.name.replace("_contour", "")
		patch_path = patch_stride_dir / patch_name
		patch_img = cv2.imread(str(patch_path), cv2.IMREAD_GRAYSCALE)
		if patch_img is None:
			continue

		inside = contour_line_to_inside_mask(contour_img)
		inside_count = float(np.sum(inside))
		if inside_count <= 0:
			continue

		mean_brightness = float(np.sum(patch_img.astype(np.float32) * inside) / inside_count)
		sizes.append(inside_count)
		brightness.append(mean_brightness)
		combined.append(inside_count * mean_brightness)

	return sizes, brightness, combined


def interpolate_stride_to_bins(sizes: list[float], bin_centers: np.ndarray) -> np.ndarray:
	x_original = np.linspace(0.0, 100.0, num=len(sizes))
	return np.interp(bin_centers, x_original, np.array(sizes, dtype=np.float32))


def compute_leg_stride_metrics(
	contours_dir: Path,
	figures_dir: Path,
	min_stride_len: int,
	n_bins: int,
) -> tuple[dict[str, dict[str, np.ndarray]], np.ndarray]:
	bin_edges = np.linspace(0.0, 100.0, n_bins + 1)
	bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0

	metrics_by_leg: dict[str, dict[str, list[np.ndarray]]] = {
		"size": {},
		"brightness": {},
		"combined": {},
	}

	for video_dir in sorted([d for d in contours_dir.iterdir() if d.is_dir()]):
		for leg_dir in sorted([d for d in video_dir.iterdir() if d.is_dir()]):
			stride_dirs = get_stride_directories(leg_dir)
			if len(stride_dirs) <= 2:
				continue

			usable_strides = stride_dirs[1:-1]
			for stride_dir in usable_strides:
				patch_stride_dir = figures_dir / video_dir.name / leg_dir.name / stride_dir.name
				sizes, brightness, combined = stride_contour_metrics(stride_dir, patch_stride_dir)
				if len(sizes) <= min_stride_len:
					continue

				size_profile = interpolate_stride_to_bins(sizes, bin_centers)
				brightness_profile = interpolate_stride_to_bins(brightness, bin_centers)
				combined_profile = interpolate_stride_to_bins(combined, bin_centers)

				metrics_by_leg["size"].setdefault(leg_dir.name, []).append(size_profile)
				metrics_by_leg["brightness"].setdefault(leg_dir.name, []).append(brightness_profile)
				metrics_by_leg["combined"].setdefault(leg_dir.name, []).append(combined_profile)

	stacked_metrics: dict[str, dict[str, np.ndarray]] = {}
	for metric_name, per_leg in metrics_by_leg.items():
		stacked_metrics[metric_name] = {
			leg: np.vstack(profile_list)
			for leg, profile_list in per_leg.items()
			if len(profile_list) > 0
		}

	return stacked_metrics, bin_centers


def save_stride_metric_plot(
	profiles_by_leg: dict[str, np.ndarray],
	bin_centers: np.ndarray,
	output_csv: Path,
	output_png: Path,
	metric_name: str,
	y_label: str,
) -> None:
	output_csv.parent.mkdir(parents=True, exist_ok=True)
	output_png.parent.mkdir(parents=True, exist_ok=True)

	preferred_order = [
		"frontleft",
		"midleft",
		"backleft",
		"frontright",
		"midright",
		"backright",
	]
	label_map = {
		"frontright": "L1",
		"midright": "L2",
		"backright": "L3",
		"frontleft": "R1",
		"midleft": "R2",
		"backleft": "R3",
	}
	legs = [leg for leg in preferred_order if leg in profiles_by_leg] + [
		leg for leg in sorted(profiles_by_leg.keys()) if leg not in preferred_order
	]

	rows = []
	for leg in legs:
		profiles = profiles_by_leg[leg]
		mean_vals = profiles.mean(axis=0)
		std_vals = profiles.std(axis=0)
		n_steps = profiles.shape[0]
		se_vals = std_vals / np.sqrt(n_steps)
		for idx, pct in enumerate(bin_centers):
			rows.append(
				{
					"leg": leg,
					"bin_percent": float(pct),
					"metric": metric_name,
					"mean_value": float(mean_vals[idx]),
					"se_value": float(se_vals[idx]),
					"n_steps": int(n_steps),
				}
			)

	pd.DataFrame(rows).to_csv(output_csv, index=False)

	n_legs = len(legs)
	if n_legs == 0:
		raise RuntimeError("No valid steps found after filtering")

	fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True)
	axes = axes.ravel()

	for idx, leg in enumerate(legs):
		ax = axes[idx]
		profiles = profiles_by_leg[leg]
		mean_vals = profiles.mean(axis=0)
		std_vals = profiles.std(axis=0)
		se_vals = std_vals / np.sqrt(profiles.shape[0])
		label = label_map.get(leg, leg)

		ax.plot(bin_centers, mean_vals, color="tab:blue", linewidth=2)
		ax.fill_between(
			bin_centers,
			mean_vals - se_vals,
			mean_vals + se_vals,
			color="tab:blue",
			alpha=0.25,
		)
		ax.set_xlim(0, 100)
		ax.set_xticks([0, 20, 40, 60, 80, 100])
		ax.set_title(f"{label} (n={profiles.shape[0]} steps)")
		ax.set_xlabel("Step percentage")
		ax.set_ylabel(y_label)
		ax.grid(True, alpha=0.3)

		# Secondary top axis maps normalized step percentage (0-100) to time in ms (0-340).
		ax_top = ax.twiny()
		ax_top.set_xlim(0, 100)
		ax_top.set_xticks([0, 20, 40, 60, 80, 100])
		ax_top.set_xticklabels(["0", "68", "136", "204", "272", "340"])
		ax_top.set_xlabel("Time (ms)")

	for idx in range(n_legs, len(axes)):
		axes[idx].axis("off")

	fig.suptitle(f"Average {metric_name} over step (mean ± SE)")
	fig.tight_layout()
	fig.savefig(output_png, dpi=200)
	plt.close(fig)


def parse_args() -> argparse.Namespace:
	script_dir = Path(__file__).resolve().parent
	default_contours_dir = script_dir / "figures" / "contours"
	default_figures_dir = script_dir / "figures"
	default_matrix_csv = script_dir / "figures" / "contour_inside_percentage_matrix.csv"
	default_matrix_png = script_dir / "figures" / "contour_inside_percentage_heatmap.png"
	default_stride_csv = script_dir / "figures" / "contour_step_size_stats.csv"
	default_stride_png = script_dir / "figures" / "contour_step_size_plot.png"
	default_brightness_csv = script_dir / "figures" / "contour_step_brightness_stats.csv"
	default_brightness_png = script_dir / "figures" / "contour_step_brightness_plot.png"
	default_combined_csv = script_dir / "figures" / "contour_step_combined_stats.csv"
	default_combined_png = script_dir / "figures" / "contour_step_combined_plot.png"
	default_force_csv = script_dir / "figures" / "contour_step_force_stats.csv"
	default_force_png = script_dir / "figures" / "contour_step_force_plot.png"

	parser = argparse.ArgumentParser(
		description="Contour statistics and plotting tools."
	)
	parser.add_argument("--mode", choices=["matrix", "stride"], default="stride")
	parser.add_argument("--contours-dir", type=Path, default=default_contours_dir)
	parser.add_argument("--figures-dir", type=Path, default=default_figures_dir)
	parser.add_argument("--output-csv", type=Path, default=default_matrix_csv)
	parser.add_argument("--output-png", type=Path, default=default_matrix_png)
	parser.add_argument("--stride-output-csv", type=Path, default=default_stride_csv)
	parser.add_argument("--stride-output-png", type=Path, default=default_stride_png)
	parser.add_argument("--brightness-output-csv", type=Path, default=default_brightness_csv)
	parser.add_argument("--brightness-output-png", type=Path, default=default_brightness_png)
	parser.add_argument("--combined-output-csv", type=Path, default=default_combined_csv)
	parser.add_argument("--combined-output-png", type=Path, default=default_combined_png)
	parser.add_argument("--force-output-csv", type=Path, default=default_force_csv)
	parser.add_argument("--force-output-png", type=Path, default=default_force_png)
	parser.add_argument("--min-stride-len", type=int, default=10)
	parser.add_argument("--n-bins", type=int, default=10)
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	if args.mode == "matrix":
		matrix, image_count = compute_inside_percentage_matrix(args.contours_dir)
		save_outputs(matrix, args.output_csv, args.output_png)
		print(f"Processed {image_count} contour images")
		print(f"Saved matrix to: {args.output_csv}")
		print(f"Saved heatmap to: {args.output_png}")
		return

	metrics_by_leg, bin_centers = compute_leg_stride_metrics(
		contours_dir=args.contours_dir,
		figures_dir=args.figures_dir,
		min_stride_len=args.min_stride_len,
		n_bins=args.n_bins,
	)
	if "size" in metrics_by_leg:
		save_stride_metric_plot(
			profiles_by_leg=metrics_by_leg["size"],
			bin_centers=bin_centers,
			output_csv=args.stride_output_csv,
			output_png=args.stride_output_png,
			metric_name="contour size",
			y_label="Contour size (pixels)",
		)
		print(f"Saved step stats to: {args.stride_output_csv}")
		print(f"Saved step plot to: {args.stride_output_png}")

	if "brightness" in metrics_by_leg:
		save_stride_metric_plot(
			profiles_by_leg=metrics_by_leg["brightness"],
			bin_centers=bin_centers,
			output_csv=args.brightness_output_csv,
			output_png=args.brightness_output_png,
			metric_name="mean contour brightness",
			y_label="Mean brightness (0-255)",
		)
		print(f"Saved brightness stats to: {args.brightness_output_csv}")
		print(f"Saved brightness plot to: {args.brightness_output_png}")

	if "combined" in metrics_by_leg:
		save_stride_metric_plot(
			profiles_by_leg=metrics_by_leg["combined"],
			bin_centers=bin_centers,
			output_csv=args.combined_output_csv,
			output_png=args.combined_output_png,
			metric_name="size x brightness",
			y_label="Size x brightness",
		)
		print(f"Saved combined stats to: {args.combined_output_csv}")
		print(f"Saved combined plot to: {args.combined_output_png}")

		force_profiles = {
			leg: profiles * FORCE_SCALARS[leg]
			for leg, profiles in metrics_by_leg["combined"].items()
		}
		save_stride_metric_plot(
			profiles_by_leg=force_profiles,
			bin_centers=bin_centers,
			output_csv=args.force_output_csv,
			output_png=args.force_output_png,
			metric_name="force",
			y_label="Force (mN)",
		)
		print(f"Saved force stats to: {args.force_output_csv}")
		print(f"Saved force plot to: {args.force_output_png}")


if __name__ == "__main__":
	main()
