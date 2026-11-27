import os
import numpy as np
import pandas as pd

LEGS = ["frontright", "frontleft", "midright", "midleft", "backright", "backleft"]
INPUT_FILE = os.path.join(os.path.dirname(__file__), "heading_data_4_locust.csv")
OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "heading_data_4_locust_zeroed.csv")

df = pd.read_csv(INPUT_FILE)

for leg in LEGS:
    low_confidence = df[f"{leg}_likelihood"] < 0.6
    df.loc[low_confidence, f"{leg}_brightness"] = 0
    df.loc[low_confidence, f"{leg}_norm_y"] = 0
    zeroed = low_confidence.sum()
    print(f"  {leg}: {zeroed} rows zeroed ({zeroed / len(df) * 100:.1f}%)")

df.to_csv(OUTPUT_FILE, index=False)
print(f"\nSaved to {OUTPUT_FILE}")
print(f"Shape: {df.shape}")
