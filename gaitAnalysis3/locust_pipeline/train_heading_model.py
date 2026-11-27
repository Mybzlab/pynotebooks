import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import warnings

warnings.filterwarnings("ignore")

# DATA_FILE = os.path.join(os.path.dirname(__file__), "heading_data_complete.csv")
DATA_FILE = os.path.join(os.path.dirname(__file__), "heading_data_4_Locust.csv")
SEQUENCE_LENGTH = 10  # frames
LEGS = ["frontright", "frontleft", "midright", "midleft", "backright", "backleft"]
NUM_FOLDS = 2
EPOCHS = 100
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.05


def angular_error(y_true, y_pred):
    """Mean absolute angular error (in degrees)."""
    # y_true, y_pred shape: (batch, 2) for [sin, cos]
    angle_true = np.arctan2(y_true[:, 0], y_true[:, 1])
    angle_pred = np.arctan2(y_pred[:, 0], y_pred[:, 1])
    error = np.abs(np.angle(np.exp(1j * (angle_pred - angle_true))))
    return np.degrees(np.mean(error))


def prepare_sequences(X, y, video_ids, seq_len=SEQUENCE_LENGTH):
    """
    Create sequences from time series data, ensuring no cross-video leakage.

    Returns: X_seq, y_seq, video_groups (for cross-validation grouping)
    """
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
            y_sequences.append(y_video[i + seq_len])  # Predict next frame
            video_groups.append(video)

    return (
        np.array(X_sequences),
        np.array(y_sequences),
        np.array(video_groups),
    )


class AngularErrorCallback(keras.callbacks.Callback):
    """Compute angular error on validation set at each epoch."""
    def __init__(self, X_val, y_val):
        super().__init__()
        self.X_val = X_val
        self.y_val = y_val
        self.angular_errors = []

    def on_epoch_end(self, epoch, logs=None):
        y_pred = self.model.predict(self.X_val, verbose=0)
        angle_error = angular_error(self.y_val, y_pred)
        self.angular_errors.append(angle_error)
        if (epoch + 1) % 50 == 0:
            logs["val_angular_error"] = angle_error


def build_model(input_shape):
    """Build LSTM model for heading delta prediction."""
    model = models.Sequential([
        layers.LSTM(64, return_sequences=True, input_shape=input_shape),
        layers.Dropout(0.2),
        layers.LSTM(32),
        layers.Dropout(0.2),
        layers.Dense(16, activation="relu"),
        layers.Dense(2),  # sin and cos for circular prediction
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
        metrics=["mae"],
    )

    return model


def main():
    print("Loading data...")
    df = pd.read_csv(DATA_FILE)

    # Extract features: normalized positions, brightness, likelihood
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

    # Handle NaNs by forward-filling then back-filling
    X_df = pd.DataFrame(X, columns=feature_cols)
    X_df = X_df.fillna(method="ffill").fillna(method="bfill").fillna(0)
    X = X_df.values

    print(f"Shape: X={X.shape}, y={y.shape}")
    print(f"Unique videos: {len(np.unique(video_ids))}")

    # Standardize features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Create sequences
    print("Creating sequences...")
    X_seq, y_seq, video_groups = prepare_sequences(X, y, video_ids, SEQUENCE_LENGTH)
    print(f"Sequences: X_seq={X_seq.shape}, y_seq={y_seq.shape}")

    # K-Fold cross-validation using GroupKFold to avoid video leakage
    gkf = GroupKFold(n_splits=NUM_FOLDS)
    fold_histories = []
    fold_test_errors = []
    fold_angular_errors = []

    for fold, (train_idx, test_idx) in enumerate(
        gkf.split(X_seq, y_seq, groups=video_groups)
    ):
        print(f"\nFold {fold + 1}/{NUM_FOLDS}")

        X_train, X_test = X_seq[train_idx], X_seq[test_idx]
        y_train, y_test = y_seq[train_idx], y_seq[test_idx]

        print(f"  Train: {X_train.shape}, Test: {X_test.shape}")

        # Split training data into train and validation
        n_val = int(len(X_train) * VALIDATION_SPLIT)
        X_train_split, X_val_split = X_train[:-n_val], X_train[-n_val:]
        y_train_split, y_val_split = y_train[:-n_val], y_train[-n_val:]

        # Build and train model
        model = build_model((SEQUENCE_LENGTH, X.shape[1]))
        ang_error_callback = AngularErrorCallback(X_val_split, y_val_split)
        history = model.fit(
            X_train,
            y_train,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            validation_split=VALIDATION_SPLIT,
            callbacks=[ang_error_callback],
            verbose=0,
        )

        # Evaluate
        y_pred = model.predict(X_test, verbose=0)
        test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
        test_angle_error = angular_error(y_test, y_pred)

        print(f"  Test Loss: {test_loss:.4f}")
        print(f"  Test MAE: {test_mae:.4f}")
        print(f"  Angular Error: {test_angle_error:.2f}°")

        fold_histories.append(history)
        fold_test_errors.append(
            {"loss": test_loss, "mae": test_mae, "angle": test_angle_error}
        )
        fold_angular_errors.append(ang_error_callback.angular_errors)

    # Summary statistics
    print("\n" + "=" * 60)
    print("CROSS-VALIDATION SUMMARY")
    print("=" * 60)

    losses = [e["loss"] for e in fold_test_errors]
    maes = [e["mae"] for e in fold_test_errors]
    angles = [e["angle"] for e in fold_test_errors]

    print(f"Loss:          {np.mean(losses):.4f} ± {np.std(losses):.4f}")
    print(f"MAE:           {np.mean(maes):.4f} ± {np.std(maes):.4f}")
    print(f"Angular Error: {np.mean(angles):.2f}° ± {np.std(angles):.2f}°")

    # Plot cross-validation results
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    fold_nums = np.arange(1, NUM_FOLDS + 1)
    axes[0].bar(fold_nums, losses, alpha=0.7, color="steelblue")
    axes[0].set_xlabel("Fold")
    axes[0].set_ylabel("Loss (MSE)")
    axes[0].set_title("Test Loss per Fold")
    axes[0].grid(True, alpha=0.3)

    axes[1].bar(fold_nums, maes, alpha=0.7, color="steelblue")
    axes[1].set_xlabel("Fold")
    axes[1].set_ylabel("MAE")
    axes[1].set_title("Test MAE per Fold")
    axes[1].grid(True, alpha=0.3)

    axes[2].bar(fold_nums, angles, alpha=0.7, color="steelblue")
    axes[2].set_xlabel("Fold")
    axes[2].set_ylabel("Angular Error (°)")
    axes[2].set_title("Angular Error per Fold")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "cv_results.png"), dpi=150)
    print("\nSaved cross-validation plot to cv_results.png")

    # Plot training history for all folds with log scale and angular error
    fig, axes = plt.subplots(2, NUM_FOLDS, figsize=(6 * NUM_FOLDS, 10))
    if NUM_FOLDS == 1:
        axes = [[axes[0]], [axes[1]]]
    else:
        axes = [axes[0].tolist(), axes[1].tolist()]

    # Top row: Loss and MAE
    for fold, history in enumerate(fold_histories):
        ax = axes[0][fold]

        epochs = range(1, len(history.history["loss"]) + 1)

        # Plot loss and MAE on same axis with log scale
        ax.plot(epochs, history.history["loss"], "b-", linewidth=1.5, label="train loss", alpha=0.7)
        ax.plot(epochs, history.history["val_loss"], "b--", linewidth=1.5, label="val loss", alpha=0.7)
        ax.plot(epochs, history.history["mae"], "orange", linewidth=1.5, label="train MAE", alpha=0.7)
        ax.plot(epochs, history.history["val_mae"], color="darkorange", linestyle="--", linewidth=1.5, label="val MAE", alpha=0.7)

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss (MSE) / MAE")
        ax.set_yscale("log")
        ax.set_title(f"Fold {fold + 1} - Loss & MAE (log scale)")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3, which="both")

    # Bottom row: Angular error
    for fold, ang_errors in enumerate(fold_angular_errors):
        ax = axes[1][fold]

        epochs = range(1, len(ang_errors) + 1)
        ax.plot(epochs, ang_errors, "g-", linewidth=1.5)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Angular Error (deg)")
        ax.set_title(f"Fold {fold + 1} - Angular Error")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "training_history_all_folds.png"), dpi=150)
    print("Saved training history (all folds, log scale, angular error) to training_history_all_folds.png")


if __name__ == "__main__":
    main()
