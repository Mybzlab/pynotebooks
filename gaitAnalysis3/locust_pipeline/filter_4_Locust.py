import os
import pandas as pd

DATA_FILE = os.path.join(os.path.dirname(__file__), "heading_data_complete.csv")
OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "heading_data_4_Locust.csv")

df = pd.read_csv(DATA_FILE)

# Filter to only videos starting with "4_Locust"
df_filtered = df[df["video_name"].str.startswith("4_Locust")].copy()

print(f"Original dataset: {len(df)} rows, {df['video_name'].nunique()} videos")
print(f"Filtered dataset: {len(df_filtered)} rows, {df_filtered['video_name'].nunique()} videos")
print(f"\nVideos in filtered dataset:")
for video in sorted(df_filtered["video_name"].unique()):
    count = len(df_filtered[df_filtered["video_name"] == video])
    print(f"  {video}: {count} rows")

# Save filtered dataset
df_filtered.to_csv(OUTPUT_FILE, index=False)
print(f"\nSaved to {OUTPUT_FILE}")
print(f"Shape: {df_filtered.shape}")
print(f"\nFirst few rows:")
print(df_filtered.head(3).to_string())
