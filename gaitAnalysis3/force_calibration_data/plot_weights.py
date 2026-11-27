import pandas as pd
import matplotlib.pyplot as plt
import os

datasets = {
    "R1": os.path.join(os.path.dirname(__file__), "R1", "R1 weight.csv"),
    "R2": os.path.join(os.path.dirname(__file__), "R2", "R2 weights.csv"),
    "R3": os.path.join(os.path.dirname(__file__), "R3", "R3 weight.csv"),
}

for name, csv_path in datasets.items():
    df = pd.read_csv(csv_path)
    x_col, y_col = df.columns[0], df.columns[1]

    fig, ax = plt.subplots()
    ax.plot(df[x_col], df[y_col], marker="o", markersize=3, linewidth=1)
    ax.set_xlabel("distance (μm)")
    ax.set_ylabel("weight (g)")
    ax.set_title(name + " Weight vs Distance")
    plt.tight_layout()

    out_path = os.path.join(os.path.dirname(csv_path), f"{name}_plot.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")
