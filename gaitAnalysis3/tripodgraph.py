import argparse
import re
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FRAME_PATTERN = re.compile(r"frame_(\d+)\.png$")
FRAMES_PER_SECOND = 78.0
ABSOLUTE_BRIGHTNESS_SCALAR = 0.35


def contour_line_to_inside_mask(contour_img: np.ndarray) -> np.ndarray:
	if contour_img.ndim == 3:
		contour_img = cv2.cvtColor(contour_img, cv2.COLOR_BGR2GRAY)

	line_mask = (contour_img > 0).astype(np.uint8) * 255
	contours, _ = cv2.findContours(line_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

	inside = np.zeros_like(line_mask, dtype=np.uint8)
	if contours:
		cv2.drawContours(inside, contours, -1, 1, thickness=cv2.FILLED)

	return inside.astype(np.float32)


def frame_index_from_patch_name(name: str) -> int | None:
	match = FRAME_PATTERN.search(name)
	if match is None:
		return None
	return int(match.group(1))


def leg_frame_brightness(
	patch_leg_dir: Path,
	contour_leg_dir: Path,
	start_frame: int,
	end_frame: int,
) -> dict[int, float]:
	brightness_by_frame: dict[int, float] = {}

	stride_dirs = sorted([d for d in patch_leg_dir.iterdir() if d.is_dir() and d.name.startswith("stride_")])
	for stride_dir in stride_dirs:
		contour_stride_dir = contour_leg_dir / stride_dir.name
		if not contour_stride_dir.exists():
			continue

		for patch_path in sorted(stride_dir.glob("frame_*.png")):
			frame_idx = frame_index_from_patch_name(patch_path.name)
			if frame_idx is None or frame_idx < start_frame or frame_idx > end_frame:
				continue

			contour_path = contour_stride_dir / patch_path.name.replace(".png", "_contour.png")
			if not contour_path.exists():
				continue

			patch_img = cv2.imread(str(patch_path), cv2.IMREAD_GRAYSCALE)
			contour_img = cv2.imread(str(contour_path), cv2.IMREAD_GRAYSCALE)
			if patch_img is None or contour_img is None:
				continue

			inside = contour_line_to_inside_mask(contour_img)
			inside_count = float(np.sum(inside))
			if inside_count <= 0:
				continue

			mean_brightness = float(np.sum(patch_img.astype(np.float32) * inside) / inside_count)
			brightness_by_frame[frame_idx] = mean_brightness

	return brightness_by_frame


def build_tripod_dataframe(
	figures_dir: Path,
	contours_dir: Path,
	video_name: str,
	start_frame: int,
	end_frame: int,
) -> pd.DataFrame:
	leg_to_label = {
		"frontleft": "R1",
		"midright": "L2",
		"backleft": "R3",
		"frontright": "L1",
		"midleft": "R2",
		"backright": "L3",
	}

	tripod_a_legs = ["frontleft", "midright", "backleft"]
	tripod_b_legs = ["frontright", "midleft", "backright"]

	patch_video_dir = figures_dir / video_name
	contour_video_dir = contours_dir / video_name
	if not patch_video_dir.exists() or not contour_video_dir.exists():
		raise FileNotFoundError(f"Video folders not found for {video_name}")

	leg_brightness: dict[str, dict[int, float]] = {}
	for leg in tripod_a_legs + tripod_b_legs:
		patch_leg_dir = patch_video_dir / leg
		contour_leg_dir = contour_video_dir / leg
		if not patch_leg_dir.exists() or not contour_leg_dir.exists():
			raise FileNotFoundError(f"Missing leg directory for {leg}")

		leg_brightness[leg] = leg_frame_brightness(
			patch_leg_dir=patch_leg_dir,
			contour_leg_dir=contour_leg_dir,
			start_frame=start_frame,
			end_frame=end_frame,
		)

	rows: list[dict[str, float | int]] = []

	def safe_nanmean(values: list[float]) -> float:
		arr = np.array(values, dtype=np.float32)
		if np.isnan(arr).all():
			return float(np.nan)
		return float(np.nanmean(arr))

	for frame_idx in range(start_frame, end_frame + 1):
		row: dict[str, float | int] = {
			"frame": frame_idx,
			"seconds": float(frame_idx / FRAMES_PER_SECOND),
		}

		for leg in tripod_a_legs + tripod_b_legs:
			row[f"{leg_to_label[leg]}_brightness"] = float(leg_brightness[leg].get(frame_idx, np.nan))

		tripod_a_vals = [row[f"{leg_to_label[leg]}_brightness"] for leg in tripod_a_legs]
		tripod_b_vals = [row[f"{leg_to_label[leg]}_brightness"] for leg in tripod_b_legs]

		row["R1_L2_R3_mean"] = safe_nanmean(tripod_a_vals)
		row["L1_R2_L3_mean"] = safe_nanmean(tripod_b_vals)
		rows.append(row)

	return pd.DataFrame(rows)


def plot_tripod_means(df: pd.DataFrame, output_png_percent: Path, output_png_absolute: Path, video_name: str) -> None:
	output_png_percent.parent.mkdir(parents=True, exist_ok=True)
	output_png_absolute.parent.mkdir(parents=True, exist_ok=True)

	def normalize_to_percent(series: pd.Series) -> pd.Series:
		min_val = float(series.min(skipna=True))
		max_val = float(series.max(skipna=True))
		if np.isclose(max_val, min_val):
			# Degenerate case: keep a flat 0% line if there is no dynamic range.
			return pd.Series(np.where(series.notna(), 0.0, np.nan), index=series.index)
		return ((series - min_val) / (max_val - min_val)) * 100.0

	df = df.copy()
	df["R1_L2_R3_percent"] = normalize_to_percent(df["R1_L2_R3_mean"])
	df["L1_R2_L3_percent"] = normalize_to_percent(df["L1_R2_L3_mean"])

	# Plot normalized percentages
	fig, ax = plt.subplots(figsize=(10, 5))
	ax.plot(df["seconds"], df["R1_L2_R3_percent"], color="tab:blue", linewidth=2, label="R1 + L2 + R3")
	ax.plot(df["seconds"], df["L1_R2_L3_percent"], color="tab:orange", linewidth=2, label="L1 + R2 + L3")

	ax.set_xlabel("Time (s)")
	ax.set_ylabel("Brightness (%)")
	ax.set_ylim(0, 100)
	ax.set_title("Brightness over time (normalized)")
	ax.grid(True, alpha=0.3)
	ax.legend()
	fig.tight_layout()
	fig.savefig(output_png_percent, dpi=220)
	plt.close(fig)

	# Plot absolute brightness values
	fig, ax = plt.subplots(figsize=(10, 5))
	ax.plot(df["seconds"], df["R1_L2_R3_mean"] * ABSOLUTE_BRIGHTNESS_SCALAR, color="tab:blue", linewidth=2, label="R1 + L2 + R3")
	ax.plot(df["seconds"], df["L1_R2_L3_mean"] * ABSOLUTE_BRIGHTNESS_SCALAR, color="tab:orange", linewidth=2, label="L1 + R2 + L3")

	ax.set_xlabel("Time (s)")
	ax.set_ylabel("Force(mN)")
	ax.set_title("Force over time")
	ax.grid(True, alpha=0.3)
	ax.legend()
	fig.tight_layout()
	fig.savefig(output_png_absolute, dpi=220)
	plt.close(fig)


def parse_args() -> argparse.Namespace:
	script_dir = Path(__file__).resolve().parent
	parser = argparse.ArgumentParser(
		description="Plot frame-wise average contour brightness for both tripods in one closeup video.",
	)
	parser.add_argument("--video-name", default="Locust_closeup_1_MMStack")
	parser.add_argument("--start-frame", type=int, default=15)
	parser.add_argument("--end-frame", type=int, default=180)
	parser.add_argument("--figures-dir", type=Path, default=script_dir / "figures")
	parser.add_argument("--contours-dir", type=Path, default=script_dir / "figures" / "contours")
	parser.add_argument(
		"--output-csv",
		type=Path,
		default=script_dir / "figures" / "tripod_brightness_Locust_closeup_1_MMStack_frames_15_180.csv",
	)
	parser.add_argument(
		"--output-png",
		type=Path,
		default=script_dir / "figures" / "tripod_brightness_Locust_closeup_1_MMStack_frames_15_180.png",
	)
	parser.add_argument(
		"--output-png-absolute",
		type=Path,
		default=script_dir / "figures" / "tripod_brightness_Locust_closeup_1_MMStack_frames_15_180_absolute.png",
	)
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	if args.end_frame < args.start_frame:
		raise ValueError("end-frame must be >= start-frame")

	df = build_tripod_dataframe(
		figures_dir=args.figures_dir,
		contours_dir=args.contours_dir,
		video_name=args.video_name,
		start_frame=args.start_frame,
		end_frame=args.end_frame,
	)

	args.output_csv.parent.mkdir(parents=True, exist_ok=True)

	# Save normalized percentages for downstream analysis alongside raw means.
	def normalize_to_percent(series: pd.Series) -> pd.Series:
		min_val = float(series.min(skipna=True))
		max_val = float(series.max(skipna=True))
		if np.isclose(max_val, min_val):
			return pd.Series(np.where(series.notna(), 0.0, np.nan), index=series.index)
		return ((series - min_val) / (max_val - min_val)) * 100.0

	df["R1_L2_R3_percent"] = normalize_to_percent(df["R1_L2_R3_mean"])
	df["L1_R2_L3_percent"] = normalize_to_percent(df["L1_R2_L3_mean"])
	df.to_csv(args.output_csv, index=False)
	plot_tripod_means(df, args.output_png, args.output_png_absolute, args.video_name)

	print(f"Saved CSV: {args.output_csv}")
	print(f"Saved figure (normalized): {args.output_png}")
	print(f"Saved figure (absolute): {args.output_png_absolute}")


if __name__ == "__main__":
	main()
