import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

DATA_FILE = os.path.join(os.path.dirname(__file__), "heading_data_complete.csv")
SEQUENCE_LENGTH = 10  # frames
LEGS = ["frontright", "frontleft", "midright", "midleft", "backright", "backleft"]
NUM_FOLDS = 5


def angular_error(y_true, y_pred):
    """Mean absolute angular error (in degrees)."""
    angle_true = np.arctan2(y_true[:, 0], y_true[:, 1])
    angle_pred = np.arctan2(y_pred[:, 0], y_pred[:, 1])
    error = np.abs(np.angle(np.exp(1j * (angle_pred - angle_true))))
    return np.degrees(np.mean(error))


def prepare_sequences(X, y, video_ids, seq_len=SEQUENCE_LENGTH):
    """Create sequences from time series data, ensuring no cross-video leakage."""
    X_sequences = []
    y_sequences = []
    video_groups = []

    unique_videos = np.unique(video_ids)
    for video in unique_videos:
        mask = video_ids == video
        X_video = X[mask]
        y_video = y[mask]

        for i in range(len(X_video) - seq_len):
            X_sequences.append(X_video[i : i + seq_len])
            y_sequences.append(y_video[i + seq_len])
            video_groups.append(video)

    return (
        np.array(X_sequences),
        np.array(y_sequences),
        np.array(video_groups),
    )


def main():
    print("Loading data...")
    df = pd.read_csv(DATA_FILE)

    # Extract features
    feature_cols = []
    for leg in LEGS:
        feature_cols.extend([
            f"{leg}_norm_y",
            f"{leg}_brightness",
            f"{leg}_likelihood",
        ])

    X = df[feature_cols].values
    y = df[["heading_delta_sin", "heading_delta_cos"]].values
    video_ids = df["video_name"].values

    # Handle NaNs
    X_df = pd.DataFrame(X, columns=feature_cols)
    X_df = X_df.fillna(method="ffill").fillna(method="bfill").fillna(0)
    X = X_df.values

    print(f"Shape: X={X.shape}, y={y.shape}")
    print(f"Unique videos: {len(np.unique(video_ids))}")

    # Standardize features (for consistency with NN, even though baseline doesn't use them)
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Create sequences
    print("Creating sequences...")
    X_seq, y_seq, video_groups = prepare_sequences(X, y, video_ids, SEQUENCE_LENGTH)
    print(f"Sequences: X_seq={X_seq.shape}, y_seq={y_seq.shape}")

    # K-Fold cross-validation
    gkf = GroupKFold(n_splits=NUM_FOLDS)
    fold_test_errors = []

    for fold, (train_idx, test_idx) in enumerate(
        gkf.split(X_seq, y_seq, groups=video_groups)
    ):
        print(f"\nFold {fold + 1}/{NUM_FOLDS}")

        y_test = y_seq[test_idx]

        # Baseline: always predict 0 degrees (sin=0, cos=1)
        y_pred = np.tile([0.0, 1.0], (len(y_test), 1))

        # Compute metrics
        mse_loss = np.mean((y_test - y_pred) ** 2)
        mae = np.mean(np.abs(y_test - y_pred))
        test_angle_error = angular_error(y_test, y_pred)

        print(f"  Test Loss: {mse_loss:.4f}")
        print(f"  Test MAE: {mae:.4f}")
        print(f"  Angular Error: {test_angle_error:.2f}°")

        fold_test_errors.append(
            {"loss": mse_loss, "mae": mae, "angle_error": test_angle_error}
        )

    # Summary statistics
    print("\n" + "=" * 60)
    print("BASELINE MODEL - CROSS-VALIDATION SUMMARY")
    print("=" * 60)

    losses = [e["loss"] for e in fold_test_errors]
    maes = [e["mae"] for e in fold_test_errors]
    angles = [e["angle_error"] for e in fold_test_errors]

    print(f"Loss:          {np.mean(losses):.4f} ± {np.std(losses):.4f}")
    print(f"MAE:           {np.mean(maes):.4f} ± {np.std(maes):.4f}")
    print(f"Angular Error: {np.mean(angles):.2f}° ± {np.std(angles):.2f}°")

    # Plot cross-validation results
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    fold_nums = np.arange(1, NUM_FOLDS + 1)
    axes[0].bar(fold_nums, losses, alpha=0.7, color="coral")
    axes[0].set_xlabel("Fold")
    axes[0].set_ylabel("Loss (MSE)")
    axes[0].set_title("Baseline - Test Loss per Fold")
    axes[0].grid(True, alpha=0.3)

    axes[1].bar(fold_nums, maes, alpha=0.7, color="coral")
    axes[1].set_xlabel("Fold")
    axes[1].set_ylabel("MAE")
    axes[1].set_title("Baseline - Test MAE per Fold")
    axes[1].grid(True, alpha=0.3)

    axes[2].bar(fold_nums, angles, alpha=0.7, color="coral")
    axes[2].set_xlabel("Fold")
    axes[2].set_ylabel("Angular Error (°)")
    axes[2].set_title("Baseline - Angular Error per Fold")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "baseline_results.png"), dpi=150)
    print("\nSaved baseline plot to baseline_results.png")

    # Create comparison plot
    print("\nCreating comparison plot...")
    # NN results (from train_heading_model.py output)
    nn_results = {
        "loss": 0.0010,
        "loss_std": 0.0009,
        "mae": 0.0223,
        "mae_std": 0.0124,
        "angle": 0.42,
        "angle_std": 0.10,
    }

    baseline_results = {
        "loss": np.mean(losses),
        "loss_std": np.std(losses),
        "mae": np.mean(maes),
        "mae_std": np.std(maes),
        "angle": np.mean(angles),
        "angle_std": np.std(angles),
    }

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Loss comparison
    ax = axes[0]
    x_pos = [0, 1]
    losses_vals = [nn_results["loss"], baseline_results["loss"]]
    losses_err = [nn_results["loss_std"], baseline_results["loss_std"]]
    ax.bar(x_pos, losses_vals, yerr=losses_err, capsize=5, alpha=0.7, color=["steelblue", "coral"])
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["LSTM NN", "Baseline (0°)"])
    ax.set_ylabel("Loss (MSE)")
    ax.set_title("Test Loss Comparison")
    ax.grid(True, alpha=0.3, axis="y")

    # MAE comparison
    ax = axes[1]
    maes_vals = [nn_results["mae"], baseline_results["mae"]]
    maes_err = [nn_results["mae_std"], baseline_results["mae_std"]]
    ax.bar(x_pos, maes_vals, yerr=maes_err, capsize=5, alpha=0.7, color=["steelblue", "coral"])
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["LSTM NN", "Baseline (0°)"])
    ax.set_ylabel("MAE")
    ax.set_title("Test MAE Comparison")
    ax.grid(True, alpha=0.3, axis="y")

    # Angular error comparison
    ax = axes[2]
    angles_vals = [nn_results["angle"], baseline_results["angle"]]
    angles_err = [nn_results["angle_std"], baseline_results["angle_std"]]
    ax.bar(x_pos, angles_vals, yerr=angles_err, capsize=5, alpha=0.7, color=["steelblue", "coral"])
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["LSTM NN", "Baseline (0°)"])
    ax.set_ylabel("Angular Error (°)")
    ax.set_title("Angular Error Comparison")
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "model_comparison.png"), dpi=150)
    print("Saved comparison plot to model_comparison.png")

    # Print comparison and context
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    print(f"\nNotes on the baseline:")
    print("- Delta heading has mean ~0.02 deg and std ~0.40 deg")
    print("- Predicting 0 deg is a very strong baseline for such a tight distribution")
    print("- The NN captures subtle non-zero changes while avoiding overfit to the mode")
    print(f"\nBaseline (always 0 deg):")
    print(f"  Loss:          {baseline_results['loss']:.4f}")
    print(f"  MAE:           {baseline_results['mae']:.4f}")
    print(f"  Angular Error: {baseline_results['angle']:.2f} deg")
    print(f"\nLSTM Neural Network:")
    print(f"  Loss:          {nn_results['loss']:.4f}")
    print(f"  MAE:           {nn_results['mae']:.4f}")
    print(f"  Angular Error: {nn_results['angle']:.2f} deg")

    # Relative metrics
    if baseline_results["angle"] > nn_results["angle"]:
        improvement = (baseline_results["angle"] - nn_results["angle"]) / baseline_results["angle"] * 100
        print(f"\nNeural Network is {improvement:.1f}% better than baseline")


if __name__ == "__main__":
    main()
