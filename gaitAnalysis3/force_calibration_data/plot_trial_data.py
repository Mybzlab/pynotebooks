import os
import numpy as np
import tifffile
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from PIL import Image

TRIAL_DIRNAME = "Trial extract"
MASK_THRESHOLD = 6
FPS = 21
GIF_DURATION_SECONDS = 15
GIF_FPS = 20
GIF_FRAME_COUNT = GIF_DURATION_SECONDS * GIF_FPS
CONVERSION_TO_MN = {
	"R1": 0.0024,
	"L1": 0.0024,
	"R2": 0.0020,
	"L2": 0.0020,
	"R3": 0.0017,
	"L3": 0.0017
	# "R3": 0.0038,
	# "L3": 0.0038,
}


def process_tif(tif_path: str) -> tuple[np.ndarray, np.ndarray]:
	stack = tifffile.imread(tif_path)
	n_frames = stack.shape[0]
	t = np.arange(n_frames) / FPS

	mask_sizes = []
	avg_brightnesses = []

	for frame in stack:
		mask = frame >= MASK_THRESHOLD
		mask_sizes.append(np.sum(mask))
		if np.any(mask):
			avg_brightnesses.append(np.mean(frame[mask]))
		else:
			avg_brightnesses.append(np.nan)

	mask_sizes = np.array(mask_sizes)
	avg_brightnesses = np.array(avg_brightnesses)
	product = mask_sizes * avg_brightnesses

	tif_dir = os.path.dirname(tif_path)
	tif_stem = os.path.splitext(os.path.basename(tif_path))[0]
	if tif_stem not in CONVERSION_TO_MN:
		raise ValueError(f"No conversion factor configured for {tif_stem}")

	conversion_factor = CONVERSION_TO_MN[tif_stem]
	product_mn = product * conversion_factor

	# Save extracted values so each trial has a numeric time series.
	out_csv = os.path.join(tif_dir, f"{tif_stem}_brightness_data.csv")
	out_data = np.column_stack((t, mask_sizes, avg_brightnesses, product_mn))
	header = "time_s,mask_size_pixels,avg_brightness,force_product_mN"
	np.savetxt(out_csv, out_data, delimiter=",", header=header, comments="")

	fig, ax = plt.subplots()
	ax.plot(t, mask_sizes)
	ax.set_xlabel("time (s)")
	ax.set_ylabel("contact area size (pixels)")
	ax.set_title(f"{tif_stem} - Contact area size")
	fig.tight_layout()
	fig.savefig(os.path.join(tif_dir, f"{tif_stem}_mask_size.png"), dpi=150)
	plt.close(fig)

	fig, ax = plt.subplots()
	ax.plot(t, avg_brightnesses)
	ax.set_xlabel("time (s)")
	ax.set_ylabel("average brightness")
	ax.set_title(f"{tif_stem} - Average brightness of contact area")
	fig.tight_layout()
	fig.savefig(os.path.join(tif_dir, f"{tif_stem}_avg_brightness.png"), dpi=150)
	plt.close(fig)

	fig, ax = plt.subplots()
	ax.plot(t, product_mn)
	ax.set_xlabel("time (s)")
	ax.set_ylabel("Force (mN)")
	ax.set_title(f"{tif_stem} - Force of contact area (mN)")
	fig.tight_layout()
	fig.savefig(os.path.join(tif_dir, f"{tif_stem}_product.png"), dpi=150)
	plt.close(fig)

	print(f"Processed {tif_stem}: saved csv and 3 plots")
	return t, product_mn


def contrast_enhance_stack(stack: np.ndarray) -> np.ndarray:
	"""Stretch intensities to 8-bit using robust percentiles."""
	p_low, p_high = np.percentile(stack, (2, 98))
	if p_high <= p_low:
		scaled = np.zeros_like(stack, dtype=np.uint8)
	else:
		norm = np.clip((stack - p_low) / (p_high - p_low), 0, 1)
		scaled = (norm * 255).astype(np.uint8)
	return scaled


def resample_indices(source_len: int, target_len: int) -> np.ndarray:
	if source_len <= 0 or target_len <= 0:
		return np.array([], dtype=np.int64)
	if source_len == 1:
		return np.zeros(target_len, dtype=np.int64)
	return np.rint(np.linspace(0, source_len - 1, target_len)).astype(np.int64)


def save_contrast_video_gif(tif_path: str, label: str, output_dir: str) -> None:
	"""Save contrast-enhanced trial frames as a fixed-duration GIF."""
	stack = tifffile.imread(tif_path)
	frames_8bit = contrast_enhance_stack(stack)
	if len(frames_8bit) == 0:
		print(f"Skipped contrast GIF for {label}: empty stack")
		return

	indices = resample_indices(len(frames_8bit), GIF_FRAME_COUNT)
	images = [Image.fromarray(frames_8bit[idx]) for idx in indices]
	out_gif = os.path.join(output_dir, f"{label}_contrast_video.gif")
	duration_ms = int(round(1000 / GIF_FPS))
	images[0].save(
		out_gif,
		save_all=True,
		append_images=images[1:],
		duration=duration_ms,
		loop=0,
		optimize=False,
	)
	print(f"Saved contrast video GIF: {out_gif} ({GIF_DURATION_SECONDS}s)")


def run_live_plot(
	all_times: list[np.ndarray],
	all_forces: list[np.ndarray],
	all_labels: list[str],
	output_dir: str,
) -> None:
	WINDOW = 3.0  # seconds of history shown
	INTERVAL_MS = int(1000 / FPS)

	label_to_data = {
		label: (t, f)
		for label, t, f in zip(all_labels, all_times, all_forces)
	}
	desired_order = ["R1", "L1", "R2", "L2", "R3", "L3"]
	ordered_labels = [label for label in desired_order if label in label_to_data]

	if not ordered_labels:
		print("No matching trial labels found for live plot")
		return

	trials_t = [label_to_data[label][0] for label in ordered_labels]
	trials_f = [label_to_data[label][1] for label in ordered_labels]
	n_subplots = len(ordered_labels)

	min_len = min(len(t) for t in trials_t)
	trials_t = [t[:min_len] for t in trials_t]
	trials_f = [f[:min_len] for f in trials_f]

	ncols = 2
	nrows = 3
	fig, axes = plt.subplots(nrows, ncols, figsize=(10, 10))
	axes = np.array(axes).flatten()

	lines = []
	for i, (t, f, label) in enumerate(zip(trials_t, trials_f, ordered_labels)):
		ax = axes[i]
		(line,) = ax.plot([], [])
		ax.set_xlabel("time (s)")
		ax.set_ylabel("Force (mN)")
		ax.set_title(label)
		f_min = float(np.nanmin(f))
		f_max = float(np.nanmax(f))
		margin = (f_max - f_min) * 0.05 or 0.01
		ax.set_ylim(f_min - margin, f_max + margin)
		lines.append(line)

	for ax in axes[n_subplots:]:
		ax.set_visible(False)

	fig.tight_layout()
	frame_to_source = resample_indices(min_len, GIF_FRAME_COUNT)

	def update(frame: int):
		source_idx = int(frame_to_source[frame])
		t_now = trials_t[0][source_idx]
		t_lo = t_now - WINDOW
		for line, t, f in zip(lines, trials_t, trials_f):
			mask = (t >= t_lo) & (t <= t_now)
			line.set_data(t[mask], f[mask])
			line.axes.set_xlim(t_lo, t_now)
		return lines

	gif_path = os.path.join(output_dir, "live_force_window_3s.gif")
	ani = animation.FuncAnimation(
		fig,
		update,
		frames=GIF_FRAME_COUNT,
		interval=int(round(1000 / GIF_FPS)),
		blit=True,
	)
	writer = animation.PillowWriter(fps=GIF_FPS)
	ani.save(gif_path, writer=writer, dpi=120)
	print(f"Saved live animation GIF: {gif_path} ({GIF_DURATION_SECONDS}s)")
	plt.close(fig)


def main() -> None:
	base_dir = os.path.dirname(os.path.abspath(__file__))
	trial_dir = os.path.join(base_dir, TRIAL_DIRNAME)

	tif_paths = [
		os.path.join(trial_dir, name)
		for name in os.listdir(trial_dir)
		if name.lower().endswith(".tif")
	]
	tif_paths.sort()

	if not tif_paths:
		print(f"No .tif files found in: {trial_dir}")
		return

	total_time = None
	total_force = None

	all_times: list[np.ndarray] = []
	all_forces: list[np.ndarray] = []
	all_labels: list[str] = []

	for tif_path in tif_paths:
		t, product_mn = process_tif(tif_path)
		force_values = np.nan_to_num(product_mn, nan=0.0)
		label = os.path.splitext(os.path.basename(tif_path))[0]
		save_contrast_video_gif(tif_path, label, trial_dir)
		all_times.append(t)
		all_forces.append(force_values)
		all_labels.append(label)

		if total_force is None:
			total_time = t
			total_force = force_values
		elif len(force_values) != len(total_force):
			min_len = min(len(force_values), len(total_force))
			print(
				f"Warning: frame-count mismatch in {os.path.basename(tif_path)}; "
				f"trimming total force sum to {min_len} frames"
			)
			total_force = total_force[:min_len] + force_values[:min_len]
			total_time = total_time[:min_len]
		else:
			total_force = total_force + force_values

	fig, ax = plt.subplots()
	ax.plot(total_time, total_force)
	ax.set_xlabel("time (s)")
	ax.set_ylabel("Force (mN)")
	ax.set_title("Total force")
	fig.tight_layout()
	fig.savefig(os.path.join(trial_dir, "total_force.png"), dpi=150)
	plt.close(fig)

	print("Saved total force plot")

	run_live_plot(all_times, all_forces, all_labels, trial_dir)


if __name__ == "__main__":
	main()
