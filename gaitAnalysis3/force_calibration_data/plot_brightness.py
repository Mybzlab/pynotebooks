import os
import numpy as np
import tifffile
import matplotlib.pyplot as plt

FOLDERS = ["R1", "R2", "R3"]
TIF_NAMES = {"R1": "R1.tif", "R2": "R2.tif", "R3": "R3.tif"}
DATA_LIMITS = {"R3": 8}
MASK_THRESHOLD = 6
MICROMETERS_PER_SLICE = 10


def fit_slope_through_origin(x: np.ndarray, y: np.ndarray) -> float:
    denominator = float(np.sum(x**2))
    if denominator == 0.0:
        raise ValueError("Cannot fit through origin when all x values are zero.")
    return float(np.sum(x * y) / denominator)


base_dir = os.path.dirname(os.path.abspath(__file__))

for folder in FOLDERS:
    tif_path = os.path.join(base_dir, folder, TIF_NAMES[folder])
    stack = tifffile.imread(tif_path)  # shape: (n_slices, height, width)
    if folder in DATA_LIMITS:
        stack = stack[:DATA_LIMITS[folder]]

    n_slices = stack.shape[0]
    x = np.arange(n_slices) * MICROMETERS_PER_SLICE

    mask_sizes = []
    avg_brightnesses = []

    for slice_img in stack:
        mask = slice_img >= MASK_THRESHOLD
        mask_sizes.append(np.sum(mask))
        if np.any(mask):
            avg_brightnesses.append(np.mean(slice_img[mask]))
        else:
            avg_brightnesses.append(np.nan)

    mask_sizes = np.array(mask_sizes)
    avg_brightnesses = np.array(avg_brightnesses)

    # Plot mask size
    fig, ax = plt.subplots()
    ax.plot(x, mask_sizes)
    ax.set_xlabel("distance (µm)")
    ax.set_ylabel("contact area size (pixels)")
    ax.set_title(f"{folder} – Contact area size")
    fig.tight_layout()
    fig.savefig(os.path.join(base_dir, folder, f"{folder}_mask_size.png"), dpi=150)
    plt.close(fig)

    # Plot average brightness
    fig, ax = plt.subplots()
    ax.plot(x, avg_brightnesses)
    ax.set_xlabel("distance (µm)")
    ax.set_ylabel("average brightness")
    ax.set_title(f"{folder} – Average brightness of contact area")
    fig.tight_layout()
    fig.savefig(os.path.join(base_dir, folder, f"{folder}_avg_brightness.png"), dpi=150)
    plt.close(fig)

    # Plot product of mask size and average brightness
    product = mask_sizes * avg_brightnesses
    fig, ax = plt.subplots()
    ax.plot(x, product)
    ax.set_xlabel("distance (µm)")
    ax.set_ylabel("Brightness (contact area size × average brightness)")
    ax.set_title(f"{folder} – Brightness")
    fig.tight_layout()
    fig.savefig(os.path.join(base_dir, folder, f"{folder}_product.png"), dpi=150)
    plt.close(fig)

    valid = np.isfinite(product)
    x_fit = x[valid]
    y_fit = product[valid]

    slope = fit_slope_through_origin(x_fit, y_fit)

    fig, ax = plt.subplots()
    ax.scatter(x_fit, y_fit, s=20, label="product data")
    x_line = np.linspace(0.0, float(np.max(x_fit)), 200)
    ax.plot(x_line, slope * x_line, color="red", linewidth=2, label=f"fit: y = {slope:.6f}x")
    ax.set_xlabel("distance (µm)")
    ax.set_ylabel("Brightness (contact area size × average brightness)")
    ax.set_title(f"{folder} – Brightness regression through origin")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(base_dir, folder, f"{folder}_product_linreg_origin.png"), dpi=150)
    plt.close(fig)

    print(f"{folder}: saved mask size, average brightness, and product plots.")
    print(f"{folder} slope (through origin): {slope:.8f}")
