import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import os


def extract_head_trajectory(csv_file, likelihood_threshold=0.6):
    """
    Extract head (x, y) coordinates from a DeepLabCut CSV file, filtering by likelihood.
    
    :param csv_file: Path to the CSV file
    :param likelihood_threshold: Minimum likelihood threshold (default 0.6)
    :return: numpy array of shape (n_frames, 2) with x, y coordinates (filtered by likelihood)
    """
    # Read CSV with proper header structure (DeepLabCut format)
    df = pd.read_csv(csv_file, header=[0, 1, 2], skiprows=0)
    
    # Get the scorer name (skip 'scorer' which is the first item)
    scorers = df.columns.get_level_values(0).unique()
    scorer = [s for s in scorers if s != 'scorer'][0]
    
    # Extract head x, y, and likelihood coordinates
    try:
        head_x = df[(scorer, 'head', 'x')].values
        head_y = df[(scorer, 'head', 'y')].values
        head_likelihood = df[(scorer, 'head', 'likelihood')].values
    except KeyError as e:
        print(f"Warning: Could not find 'head' label in {csv_file}. Error: {e}")
        return None
    
    # Create mask for points with likelihood > threshold
    mask = head_likelihood > likelihood_threshold
    
    # Filter trajectory to only include high-likelihood points
    trajectory = np.column_stack((head_x[mask], head_y[mask]))
    
    return trajectory, head_likelihood, mask


def calculate_initial_heading(trajectory):
    """
    Calculate the initial heading angle using the average heading over the first 5 frame-to-frame vectors.
    
    :param trajectory: numpy array of shape (n_frames, 2)
    :return: angle in radians
    """
    if trajectory is None or len(trajectory) < 2:
        return 0

    # Use up to the first 5 frame-to-frame vectors
    num_vectors = min(5, len(trajectory) - 1)
    deltas = trajectory[1:num_vectors + 1] - trajectory[:num_vectors]

    # Average vector for robust initial heading
    mean_delta = deltas.mean(axis=0)

    # Fallback if the average vector is effectively zero
    if np.allclose(mean_delta, 0):
        mean_delta = deltas[0]

    angle = np.arctan2(mean_delta[1], mean_delta[0])
    return angle


def normalize_trajectory(trajectory):
    """
    Normalize trajectory so it starts at origin and has initial heading pointing north (+y axis).
    
    :param trajectory: numpy array of shape (n_frames, 2)
    :return: normalized trajectory array
    """
    if trajectory is None or len(trajectory) == 0:
        return None
    
    # Calculate initial heading
    initial_heading = calculate_initial_heading(trajectory)
    
    # Rotate so initial heading aligns to north (pi/2 radians)
    target_heading = np.pi / 2
    rotation_angle = target_heading - initial_heading

    cos_angle = np.cos(rotation_angle)
    sin_angle = np.sin(rotation_angle)
    rotation_matrix = np.array([
        [cos_angle, -sin_angle],
        [sin_angle, cos_angle]
    ])
    
    # Translate trajectory to start at origin
    translated = trajectory - trajectory[0]
    
    # Rotate trajectory
    rotated = translated @ rotation_matrix.T
    
    return rotated


def load_all_trajectories(data_dir, likelihood_threshold=0.6):
    """
    Load and normalize all head trajectories from CSV files in a directory.
    
    :param data_dir: Path to directory containing CSV files
    :param likelihood_threshold: Minimum likelihood threshold (default 0.6)
    :return: list of normalized trajectories and list of file names
    """
    csv_files = sorted(Path(data_dir).glob('*.csv'))
    
    trajectories = []
    file_names = []
    
    for csv_file in csv_files:
        print(f"Processing {csv_file.name}...")
        result = extract_head_trajectory(str(csv_file), likelihood_threshold)
        
        if result is not None:
            trajectory, likelihood, mask = result
            if trajectory is not None and len(trajectory) > 0:
                normalized = normalize_trajectory(trajectory)
                if normalized is not None:
                    trajectories.append(normalized)
                    file_names.append(csv_file.stem)
    
    return trajectories, file_names


def plot_normalized_trajectories(trajectories, file_names, output_path=None):
    """
    Plot all normalized trajectories in a single figure.
    
    :param trajectories: list of normalized trajectory arrays
    :param file_names: list of file names (for legend)
    :param output_path: optional path to save the figure
    """
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Define colors for different trajectories
    colors = plt.cm.tab20(np.linspace(0, 1, len(trajectories)))
    
    for i, (trajectory, file_name) in enumerate(zip(trajectories, file_names)):
        ax.plot(trajectory[:, 0], trajectory[:, 1], '-', 
                label=file_name, color=colors[i], linewidth=2, alpha=0.7)
        
        # Mark starting point
        ax.plot(trajectory[0, 0], trajectory[0, 1], 'o', 
                color=colors[i], markersize=8)
    
    ax.set_xlabel('X (pixels)', fontsize=12)
    ax.set_ylabel('Y (pixels)', fontsize=12)
    ax.set_title('Normalized Head Trajectories (All Starting at Origin, Initial Heading = North)', 
                 fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    ax.set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {output_path}")
    
    plt.show()


if __name__ == "__main__":
    # Define paths
    data_dir = r'a:/Uni hdd/Thesis/DLC/trajectory data'
    output_figure = r'a:/Uni hdd/Thesis/DLC/normalized_head_trajectories.png'
    
    # Load all trajectories
    print("Loading trajectories...")
    trajectories, file_names = load_all_trajectories(data_dir)
    
    print(f"\nLoaded {len(trajectories)} trajectories")
    print(f"Trajectory lengths: {[len(t) for t in trajectories]}")
    
    # Plot trajectories
    print("\nGenerating plot...")
    plot_normalized_trajectories(trajectories, file_names, output_figure)
