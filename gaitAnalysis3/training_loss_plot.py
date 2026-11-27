from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


data_path = Path(__file__).with_name("model5 training loss data.csv")
losses = pd.read_csv(data_path)["losses/train.bodypart_total_loss"]
steps = range(1, len(losses) + 1)

fig, ax = plt.subplots()
ax.plot(steps, losses, label="Training loss")
ax.set_yscale("log")
ax.set_title("DLC training loss")
ax.set_xlabel("Training step")
ax.set_ylabel("Training loss")
ax.legend()
ax.grid(True, which="both", linestyle="--", alpha=0.4)
fig.tight_layout()
plt.show()
