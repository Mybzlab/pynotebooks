import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

FPS = 21


def plot_heading(df: pd.DataFrame, video_name: str = None, save_path: str = None):
    """
    Plot head/tail trajectories and heading angle for one video.

    Parameters
    ----------
    df          : DataFrame with columns from heading_extraction.py.
                  Can be the full combined CSV (filtered by video_name) or
                  already a single-video slice.
    video_name  : If df contains multiple videos, filter to this one.
    save_path   : If given, save figure to this path instead of showing it.
    """
    if video_name is not None:
        df = df[df["video_name"] == video_name].copy()

    if df.empty:
        raise ValueError(f"No data found for video '{video_name}'")

    name = df["video_name"].iloc[0]
    frames = df["frame"].values
    time = frames / FPS
    head_x, head_y = df["head_x"].values, df["head_y"].values
    tail_x, tail_y = df["tail_x"].values, df["tail_y"].values
    heading = df["heading_rad"].values

    # Delta heading: wrap difference into (-180, 180]
    delta = np.degrees(np.angle(np.exp(1j * np.diff(heading)))) / np.diff(time)
    delta = np.insert(delta, 0, np.nan)  # first frame has no predecessor

    fig, axes = plt.subplots(1, 3, figsize=(20, 5))
    fig.suptitle(name, fontsize=11)

    # --- Left: 2-D trajectory coloured by time ---
    ax = axes[0]
    norm = mcolors.Normalize(vmin=time[0], vmax=time[-1])
    cmap = plt.cm.viridis

    ax.scatter(head_x, head_y, c=time, cmap=cmap, norm=norm,
               s=6, label="head", zorder=3)
    ax.scatter(tail_x, tail_y, c=time, cmap=cmap, norm=norm,
               s=6, marker="^", label="tail", zorder=3, alpha=0.6)

    # Draw heading arrows at evenly spaced frames
    step = max(1, len(frames) // 20)
    arrow_len = np.hypot(head_x - tail_x, head_y - tail_y).mean() * 0.4
    for i in range(0, len(frames), step):
        ax.annotate(
            "", xy=(head_x[i] + arrow_len * np.cos(heading[i]),
                    head_y[i] + arrow_len * np.sin(heading[i])),
            xytext=(head_x[i], head_y[i]),
            arrowprops=dict(arrowstyle="->", color=cmap(norm(time[i])), lw=0.8),
        )

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    fig.colorbar(sm, ax=ax, label="time (s)")
    ax.set_aspect("equal")
    ax.invert_yaxis()  # image coordinates: y increases downward
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")
    ax.set_title("Head & tail trajectories")
    ax.legend(loc="upper right", markerscale=2)

    # Normalise heading: subtract circular mean so the trial is centred on 0°
    mean_heading = np.arctan2(np.mean(np.sin(heading)), np.mean(np.cos(heading)))
    heading_norm_deg = np.degrees(np.angle(np.exp(1j * (heading - mean_heading))))

    # --- Middle: normalised heading angle over time ---
    ax2 = axes[1]
    ax2.plot(time, heading_norm_deg, color="steelblue", lw=1.2)
    ax2.set_xlabel("time (s)")
    ax2.set_ylabel("heading − mean (°)")
    ax2.set_title("Heading (normalised to 0°)")
    ax2.axhline(0, color="gray", lw=0.5, linestyle="--")
    ax2.margins(y=0.05)  # tight fit with a small breathing room

    # --- Third panel: delta heading ---
    ax3 = axes[2]
    ax3.plot(time, delta, color="tomato", lw=1.2)
    ax3.set_xlabel("time (s)")
    ax3.set_ylabel("Δθ/Δt (°/s)")
    ax3.set_title("Angular velocity (1-frame window)")
    ax3.axhline(0, color="gray", lw=0.5, linestyle="--")

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


# --- CLI usage: plot every video in heading_data.csv ---
if __name__ == "__main__":
    import os

    csv_path = os.path.join(os.path.dirname(__file__), "heading_data.csv")
    df = pd.read_csv(csv_path)

    for name in df["video_name"].unique():
        print(f"Plotting {name} ...")
        plot_heading(df, video_name=name)
