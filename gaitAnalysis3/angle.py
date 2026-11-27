import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

import cv2

# Path to your DLC output file
id = '7'
dlc_file = r'Videos\robot video\processed\all\1 (' + id + ')DLC_Resnet50_robot1Aug21shuffle1_snapshot_020.csv'
video_file = r'Videos\robot video\processed\all\1 (' + id + ').avi'

# Load DLC output (CSV format)
df = pd.read_csv(dlc_file, header=[0, 1, 2])

# Extract x, y, and likelihood columns for left and right
left_x = df[('DLC_Resnet50_robot1Aug21shuffle1_snapshot_020', 'left', 'x')].copy()
left_y = df[('DLC_Resnet50_robot1Aug21shuffle1_snapshot_020', 'left', 'y')].copy()
left_likelihood = df[('DLC_Resnet50_robot1Aug21shuffle1_snapshot_020', 'left', 'likelihood')]
right_x = df[('DLC_Resnet50_robot1Aug21shuffle1_snapshot_020', 'right', 'x')].copy()
right_y = df[('DLC_Resnet50_robot1Aug21shuffle1_snapshot_020', 'right', 'y')].copy()
right_likelihood = df[('DLC_Resnet50_robot1Aug21shuffle1_snapshot_020', 'right', 'likelihood')]

# Set values with likelihood < 0.6 to NaN
left_x[left_likelihood < 0.6] = np.nan
left_y[left_likelihood < 0.6] = np.nan
right_x[right_likelihood < 0.6] = np.nan
right_y[right_likelihood < 0.6] = np.nan

# Interpolate missing values (linear interpolation)
left_x = left_x.interpolate(limit_direction='both')
left_y = left_y.interpolate(limit_direction='both')
right_x = right_x.interpolate(limit_direction='both')
right_y = right_y.interpolate(limit_direction='both')

# --- Outlier detection and interpolation ---
def interpolate_outliers(series, threshold=4):
    # Calculate rolling median and MAD (Median Absolute Deviation)
    rolling_median = series.rolling(window=5, center=True, min_periods=1).median()
    mad = (series - rolling_median).abs().rolling(window=5, center=True, min_periods=1).median()
    # Identify outliers
    outliers = ((series - rolling_median).abs() > threshold * mad)
    # Set outliers to NaN
    series[outliers] = np.nan
    # Interpolate again
    return series.interpolate(limit_direction='both')

left_x = interpolate_outliers(left_x)
left_y = interpolate_outliers(left_y)
right_x = interpolate_outliers(right_x)
right_y = interpolate_outliers(right_y)

# Get frame numbers and time
frames = df.index
time = frames / 60  # 60 frames per second


# --- Smooth the trajectory of the positions (left/right x/y) ---
window_size = 7  # You can adjust this (must be odd)
left_x_smooth = pd.Series(left_x).rolling(window=window_size, center=True, min_periods=1).mean().values
left_y_smooth = pd.Series(left_y).rolling(window=window_size, center=True, min_periods=1).mean().values
right_x_smooth = pd.Series(right_x).rolling(window=window_size, center=True, min_periods=1).mean().values
right_y_smooth = pd.Series(right_y).rolling(window=window_size, center=True, min_periods=1).mean().values

# Compute vector from left to right using smoothed positions
dx = right_x_smooth - left_x_smooth
dy = right_y_smooth - left_y_smooth

# Compute angle (in radians) relative to the horizontal axis (x-axis)
angles = np.arctan2(dy, dx)  # angle in radians

# No need to smooth angle again, as positions are already smoothed
angles_deg = np.degrees(angles)
angles_unwrapped = np.unwrap(angles)

# --- Compute angular velocity over a window of half a second (30 frames) ---
window = 9  # half a second at 60 fps

# Use central difference over the window
angular_velocity = np.full_like(angles_unwrapped, np.nan)
for i in range(window, len(angles_unwrapped) - window):
    delta_angle = angles_unwrapped[i + window] - angles_unwrapped[i - window]
    delta_time = time[i + window] - time[i - window]
    angular_velocity[i] = delta_angle / delta_time  # radians per second

angular_velocity_deg = np.degrees(angular_velocity)  # convert to degrees per second

# Plot angle over time
plt.figure(figsize=(12, 6))
plt.subplot(2, 1, 1)
plt.plot(time, angles_deg)
plt.ylabel('Angle (degrees)')
plt.title('Smoothed Angle between Left and Right Points Over Time')
plt.xlim((time[0], time[-1]))  # Ensure full x-axis

# Plot angular velocity over time
plt.subplot(2, 1, 2)
plt.plot(time, angular_velocity_deg)
plt.axhline(0, color='gray', linestyle='--', linewidth=1)  # Horizontal line at y=0
plt.xlabel('Time (s)')
plt.ylabel('Angular Velocity (degrees/s)')
plt.title(f'Angular Velocity Over Time ({window/60}s window)')
plt.xlim((time[0], time[-1]))  # Ensure full x-axis

plt.tight_layout()
plt.savefig("robotangles/angle_and_angular_velocity_"+ id +".png")  # Save the figure to a file in the current folder
# plt.show()  # Optionally comment this out if you don't want to display

# --- Extract and plot max brightness in 5x5 square around left and right points ---

# Option to select brightness extraction method: 'max', 'mean', or 'median'
BRIGHTNESS_METHOD = 'max'  # Change to 'mean' or 'median' as needed

def get_brightness(video_path, xs, ys, half_size=3, method='max'):
    cap = cv2.VideoCapture(video_path)
    brightness = []
    for i in range(len(xs)):
        ret, frame = cap.read()
        if not ret or np.isnan(xs[i]) or np.isnan(ys[i]):
            brightness.append(np.nan)
            continue
        x, y = int(round(xs[i])), int(round(ys[i]))
        h, w = frame.shape[:2]
        x_min = max(x - half_size, 0)
        x_max = min(x + half_size + 1, w)
        y_min = max(y - half_size, 0)
        y_max = min(y + half_size + 1, h)
        square = frame[y_min:y_max, x_min:x_max, 0]
        if method == 'max':
            val = np.max(square)
        elif method == 'mean':
            val = np.mean(square)
        elif method == 'median':
            val = np.median(square)
        else:
            raise ValueError(f"Unknown brightness method: {method}")
        brightness.append(val)
    cap.release()
    return np.array(brightness)


# Ensure brightness arrays are float to avoid unsigned integer overflow
half_size = 3
left_brightness = get_brightness(video_file, left_x, left_y, half_size, method=BRIGHTNESS_METHOD).astype(float)
right_brightness = get_brightness(video_file, right_x, right_y, half_size, method=BRIGHTNESS_METHOD).astype(float)

# Only save the composite image with both plots
brightness_diff = left_brightness - right_brightness

# Combined figure: brightness values and brightness difference in one image (two subplots)
fig, axs = plt.subplots(2, 1, figsize=(12, 6))
axs[0].plot(time, left_brightness, label=f'Left {BRIGHTNESS_METHOD} brightness (5x5)')
axs[0].plot(time, right_brightness, label=f'Right {BRIGHTNESS_METHOD} brightness (5x5)')
axs[0].set_xlabel('Time (s)')
axs[0].set_ylabel(f'{BRIGHTNESS_METHOD.capitalize()} Brightness (5x5)')
axs[0].set_title(f'{BRIGHTNESS_METHOD.capitalize()} Brightness in 5x5 Square Around Left and Right Points')
axs[0].legend()

    # Add horizontal line at y=0 for brightness difference
axs[1].plot(time, brightness_diff, label=f'Left - Right {BRIGHTNESS_METHOD} brightness (5x5)')
axs[1].axhline(0, color='gray', linestyle='--', linewidth=1)  # Horizontal line at y=0
axs[1].set_xlabel('Time (s)')  # Add x-axis label
axs[1].set_ylabel(f'{BRIGHTNESS_METHOD.capitalize()} Brightness Difference (5x5)')
axs[1].set_title(f'{BRIGHTNESS_METHOD.capitalize()} Brightness Difference (Left - Right) in 5x5 Square')
axs[1].legend()

plt.tight_layout()
plt.savefig('robotangles/brightness_and_difference_combined_'+ id +'.png')
# plt.show()
