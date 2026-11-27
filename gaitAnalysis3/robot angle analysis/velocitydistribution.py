from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CSV_DIR = Path(r"A:\Uni hdd\Thesis\DLC\Models\locusts5-Mart-2026-01-23\videos")
OUTPUT_PATH = Path(r"A:\Uni hdd\Thesis\DLC\plotting\robot angle analysis\head_velocity_histogram.png")
LABEL = "head"
LIKELIHOOD_THRESHOLD = 0.6
ROLLING_WINDOW = 3
BINS = 60


def extract_head_velocity(csv_path: Path) -> pd.Series:
	"""Return rolling-averaged head velocity (pixels/frame) for one DLC CSV."""
	df = pd.read_csv(csv_path, header=[0, 1, 2], index_col=0)

	try:
		x = df.xs((LABEL, "x"), level=[1, 2], axis=1).iloc[:, 0]
		y = df.xs((LABEL, "y"), level=[1, 2], axis=1).iloc[:, 0]
		likelihood = df.xs((LABEL, "likelihood"), level=[1, 2], axis=1).iloc[:, 0]
	except KeyError as exc:
		raise KeyError(f"Missing '{LABEL}' columns in {csv_path.name}") from exc

	valid = likelihood > LIKELIHOOD_THRESHOLD
	x_valid = x.where(valid)
	y_valid = y.where(valid)

	dx = x_valid.diff()
	dy = y_valid.diff()
	speed = np.sqrt(dx.pow(2) + dy.pow(2))

	rolling_speed = speed.rolling(window=ROLLING_WINDOW, min_periods=ROLLING_WINDOW).mean()
	return rolling_speed.dropna()


def main() -> None:
	csv_paths = sorted(
		p for p in CSV_DIR.glob("*.csv") if "closeup" not in p.name.lower()
	)
	if not csv_paths:
		raise FileNotFoundError(f"No CSV files found in: {CSV_DIR}")

	all_speeds = []
	skipped = []

	for csv_path in csv_paths:
		try:
			speeds = extract_head_velocity(csv_path)
		except KeyError:
			skipped.append(csv_path.name)
			continue

		if not speeds.empty:
			all_speeds.append(speeds)

	if not all_speeds:
		raise RuntimeError("No valid head velocities found after filtering likelihood and rolling window.")

	combined = pd.concat(all_speeds, ignore_index=True)

	plt.figure(figsize=(9, 5))
	plt.hist(combined, bins=BINS, edgecolor="black", alpha=0.8)
	plt.xlabel("Head velocity (pixels/frame)")
	plt.ylabel("Count")
	plt.title(
		f"Head velocity distribution (likelihood > {LIKELIHOOD_THRESHOLD}, rolling n={ROLLING_WINDOW})"
	)
	plt.tight_layout()
	plt.savefig(OUTPUT_PATH, dpi=200)
	plt.close()

	print(f"Processed CSV files: {len(csv_paths)}")
	print(f"Skipped files (missing '{LABEL}'): {len(skipped)}")
	if skipped:
		print("Skipped list:")
		for name in skipped:
			print(f"  - {name}")
	print(f"Total velocity samples in histogram: {len(combined)}")
	print(f"Mean velocity: {combined.mean():.4f} px/frame")
	print(f"Median velocity: {combined.median():.4f} px/frame")
	print(f"Saved histogram: {OUTPUT_PATH}")


if __name__ == "__main__":
	main()
