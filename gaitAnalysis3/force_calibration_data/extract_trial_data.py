from pathlib import Path

import numpy as np
import pandas as pd
import tifffile


PATCH_SIZE = 22
LIKELIHOOD_THRESHOLD = 0.6
EXCLUDED_LABELS = {"head", "tail"}
OUTPUT_NAME_BY_BODYPART = {
	"frontleft": "R1",
	"midleft": "R2",
	"backleft": "R3",
	"frontright": "L1",
	"midright": "L2",
	"backright": "L3",
}


def normalize_tif_frames(tif_data: np.ndarray) -> np.ndarray:
	if tif_data.ndim == 2:
		return tif_data[np.newaxis, ...]
	if tif_data.ndim == 3:
		return tif_data
	if tif_data.ndim == 4:
		return tif_data[..., 0]
	raise ValueError(f"Unsupported tif shape: {tif_data.shape}")


def crop_square_with_padding(frame: np.ndarray, center_x: float, center_y: float, size: int) -> np.ndarray:
	half = size // 2
	x_center = int(round(center_x))
	y_center = int(round(center_y))

	x1 = x_center - half
	y1 = y_center - half
	x2 = x1 + size
	y2 = y1 + size

	src_x1 = max(0, x1)
	src_y1 = max(0, y1)
	src_x2 = min(frame.shape[1], x2)
	src_y2 = min(frame.shape[0], y2)

	crop = np.zeros((size, size), dtype=frame.dtype)

	dst_x1 = src_x1 - x1
	dst_y1 = src_y1 - y1
	dst_x2 = dst_x1 + (src_x2 - src_x1)
	dst_y2 = dst_y1 + (src_y2 - src_y1)

	crop[dst_y1:dst_y2, dst_x1:dst_x2] = frame[src_y1:src_y2, src_x1:src_x2]
	return crop


def find_trial_pair(folder: Path) -> tuple[Path, Path]:
	csv_files = sorted(folder.glob("*.csv"))
	if len(csv_files) != 1:
		raise ValueError(f"Expected exactly one csv in {folder}, found {len(csv_files)} csv(s).")

	base_name = csv_files[0].stem.split("DLC_")[0]
	tif_files = sorted(folder.glob(f"{base_name}*.tif"))
	tif_files = [path for path in tif_files if path.stem == base_name.rstrip("_")]

	if len(tif_files) != 1:
		raise ValueError(
			f"Expected exactly one source tif for {base_name} in {folder}, found {len(tif_files)} tif(s)."
		)

	return tif_files[0], csv_files[0]


def load_dlc_dataframe(csv_path: Path) -> pd.DataFrame:
	return pd.read_csv(csv_path, header=[0, 1, 2], index_col=0)


def get_bodyparts(df: pd.DataFrame) -> list[str]:
	bodyparts = list(dict.fromkeys(df.columns.get_level_values(1)))
	return [bodypart for bodypart in bodyparts if bodypart not in EXCLUDED_LABELS]


def extract_label_stack(df: pd.DataFrame, frames: np.ndarray, bodypart: str, size: int, threshold: float) -> np.ndarray:
	frame_count = min(len(df), frames.shape[0])
	x_values = df.xs((bodypart, "x"), axis=1, level=(1, 2)).iloc[:frame_count, 0].to_numpy()
	y_values = df.xs((bodypart, "y"), axis=1, level=(1, 2)).iloc[:frame_count, 0].to_numpy()
	likelihood_values = df.xs((bodypart, "likelihood"), axis=1, level=(1, 2)).iloc[:frame_count, 0].to_numpy()

	output = np.zeros((frame_count, size, size), dtype=frames.dtype)

	for frame_index in range(frame_count):
		if likelihood_values[frame_index] <= threshold:
			continue

		x_coord = x_values[frame_index]
		y_coord = y_values[frame_index]
		if np.isnan(x_coord) or np.isnan(y_coord):
			continue

		output[frame_index] = crop_square_with_padding(frames[frame_index], x_coord, y_coord, size)

	return output


def output_path_for(bodypart: str, tif_path: Path, folder: Path) -> Path:
	output_name = OUTPUT_NAME_BY_BODYPART[bodypart]
	return folder / f"{output_name}.tif"


def main() -> None:
	trial_folder = Path(__file__).resolve().parent / "Trial full"
	output_folder = Path(__file__).resolve().parent / "Trial extract"
	tif_path, csv_path = find_trial_pair(trial_folder)
	output_folder.mkdir(parents=True, exist_ok=True)

	dataframe = load_dlc_dataframe(csv_path)
	frames = normalize_tif_frames(tifffile.imread(tif_path))
	bodyparts = get_bodyparts(dataframe)

	for bodypart in bodyparts:
		label_stack = extract_label_stack(
			df=dataframe,
			frames=frames,
			bodypart=bodypart,
			size=PATCH_SIZE,
			threshold=LIKELIHOOD_THRESHOLD,
		)
		save_path = output_path_for(bodypart, tif_path, output_folder)
		tifffile.imwrite(save_path, label_stack)
		print(f"Saved {save_path.name} with shape {label_stack.shape}")


if __name__ == "__main__":
	main()
