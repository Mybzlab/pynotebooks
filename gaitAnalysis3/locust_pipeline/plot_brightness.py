import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

LEGS = ["frontright", "frontleft", "midright", "midleft", "backright", "backleft"]
COLORS = plt.cm.tab10(np.linspace(0, 1, len(LEGS)))


def plot_brightness(df: pd.DataFrame, video_name: str = None, save_path: str = None):
    """
    Plot brightness per bodypart for one video.

    Parameters
    ----------
    df          : DataFrame with brightness_data.csv content
    video_name  : If df contains multiple videos, filter to this one.
    save_path   : If given, save figure to this path instead of showing it.
    """
    if video_name is not None:
        df = df[df["video_name"] == video_name].copy()

    if df.empty:
        raise ValueError(f"No data found for video '{video_name}'")

    name = df["video_name"].iloc[0]
    frames = df["frame"].values

    fig, (ax_all, ax_filtered) = plt.subplots(1, 2, figsize=(16, 5))
    fig.suptitle(f"Brightness per bodypart — {name}", fontsize=12)

    # --- Left: All datapoints ---
    for leg, color in zip(LEGS, COLORS):
        brightness = df[f"{leg}_brightness"].values
        ax_all.plot(frames, brightness, marker=".", linewidth=1.5, label=leg, color=color)

    ax_all.set_xlabel("frame")
    ax_all.set_ylabel("brightness (mean of pixels ≥ 17)")
    ax_all.set_title("All datapoints")
    ax_all.legend(loc="best", fontsize=9)
    ax_all.grid(True, alpha=0.3)

    # --- Right: Filtered by likelihood > 0.6 ---
    for leg, color in zip(LEGS, COLORS):
        brightness = df[f"{leg}_brightness"].values
        likelihood = df[f"{leg}_likelihood"].values

        mask = likelihood > 0.6
        brightness_filt = brightness.copy()
        brightness_filt[~mask] = np.nan

        ax_filtered.plot(
            frames, brightness_filt, marker=".", linewidth=1.5, label=leg, color=color
        )

    ax_filtered.set_xlabel("frame")
    ax_filtered.set_ylabel("brightness (mean of pixels ≥ 17)")
    ax_filtered.set_title("Filtered: likelihood > 0.6")
    ax_filtered.legend(loc="best", fontsize=9)
    ax_filtered.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


# --- CLI usage: plot every video in heading_data_with_brightness.csv ---
if __name__ == "__main__":
    import os

    csv_path = os.path.join(os.path.dirname(__file__), "heading_data_with_brightness.csv")
    df = pd.read_csv(csv_path)

    for name in sorted(df["video_name"].unique()):
        print(f"Plotting {name} ...")
        plot_brightness(df, video_name=name)
