from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def collect_likelihood_values(labels_dir: Path) -> pd.Series:
	values = []
	csv_files = sorted(labels_dir.glob("*.csv"))

	if not csv_files:
		raise FileNotFoundError(f"No CSV files found in: {labels_dir}")

	for csv_file in csv_files:
		data = pd.read_csv(csv_file, header=[0, 1, 2], index_col=0)

		if not isinstance(data.columns, pd.MultiIndex) or data.columns.nlevels < 3:
			continue

		likelihood_columns = data.columns.get_level_values(2) == "likelihood"
		if likelihood_columns.any():
			likelihood_values = pd.to_numeric(
				data.loc[:, likelihood_columns].to_numpy().ravel(),
				errors="coerce",
			)
			values.append(pd.Series(likelihood_values))

	if not values:
		raise ValueError("No likelihood columns found in the provided CSV files.")

	return pd.concat(values, ignore_index=True).dropna()


def plot_likelihood_histogram(values: pd.Series, output_path: Path | None = None) -> None:
	plt.figure(figsize=(10, 6))
	plt.hist(values, bins=50, edgecolor="black")
	plt.title("Likelihood Distribution Across All Label Files")
	plt.xlabel("Likelihood")
	plt.ylabel("Frequency")
	plt.tight_layout()

	if output_path is not None:
		output_path.parent.mkdir(parents=True, exist_ok=True)
		plt.savefig(output_path, dpi=300)
		print(f"Saved histogram to: {output_path}")

	plt.show()


if __name__ == "__main__":
	labels_directory = Path(__file__).resolve().parent / "labels"
	histogram_output = Path(__file__).resolve().parent / "figures" / "likelihood_histogram.png"

	all_likelihood_values = collect_likelihood_values(labels_directory)
	print(f"Files processed: {len(list(labels_directory.glob('*.csv')))}")
	print(f"Total likelihood values: {len(all_likelihood_values)}")

	plot_likelihood_histogram(all_likelihood_values, output_path=histogram_output)
