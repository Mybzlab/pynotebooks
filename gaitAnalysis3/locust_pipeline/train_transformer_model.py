import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")

# choose between various datasets for comparison
DATA_FILE = os.path.join(os.path.dirname(__file__), "heading_data_4_locust_zeroed.csv")
SEQUENCE_LENGTH = 20
LEGS = ["frontright", "frontleft", "midright", "midleft", "backright", "backleft"]
NUM_FOLDS = 5
EPOCHS = 300
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.05

# Transformer hyperparameters
D_MODEL = 64       # embedding dimension
NUM_HEADS = 4      # attention heads (must divide D_MODEL)
FF_DIM = 128       # feed-forward inner dimension
NUM_LAYERS = 2     # stacked encoder blocks
DROPOUT = 0.1


# ── helpers ──────────────────────────────────────────────────────────────────

def angular_error(y_true, y_pred):
    """Mean absolute angular error in degrees."""
    angle_true = np.arctan2(y_true[:, 0], y_true[:, 1])
    angle_pred = np.arctan2(y_pred[:, 0], y_pred[:, 1])
    error = np.abs(np.angle(np.exp(1j * (angle_pred - angle_true))))
    return np.degrees(np.mean(error))


def prepare_sequences(X, y, video_ids, seq_len=SEQUENCE_LENGTH):
    """Build (seq_len, n_features) → scalar sequences, no cross-video leakage."""
    X_sequences, y_sequences, video_groups = [], [], []
    for video in np.unique(video_ids):
        mask = video_ids == video
        Xv, yv = X[mask], y[mask]
        for i in range(len(Xv) - seq_len):
            X_sequences.append(Xv[i : i + seq_len])
            y_sequences.append(yv[i + seq_len])
            video_groups.append(video)
    return np.array(X_sequences), np.array(y_sequences), np.array(video_groups)


# ── model ─────────────────────────────────────────────────────────────────────

class PositionalEncoding(layers.Layer):
    """Learnable positional encoding added to the token embeddings."""
    def __init__(self, seq_len, d_model, **kwargs):
        super().__init__(**kwargs)
        self.pos_embedding = self.add_weight(
            name="pos_emb",
            shape=(1, seq_len, d_model),
            initializer="random_normal",
            trainable=True,
        )

    def call(self, x):
        return x + self.pos_embedding


class TransformerEncoderBlock(layers.Layer):
    """Single transformer encoder block: multi-head attention + FFN."""
    def __init__(self, d_model, num_heads, ff_dim, dropout, **kwargs):
        super().__init__(**kwargs)
        self.attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads, dropout=dropout)
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(d_model),
        ])
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.drop1 = layers.Dropout(dropout)
        self.drop2 = layers.Dropout(dropout)

    def call(self, x, training=False):
        attn_out = self.attn(x, x, training=training)
        x = self.norm1(x + self.drop1(attn_out, training=training))
        ffn_out = self.ffn(x)
        return self.norm2(x + self.drop2(ffn_out, training=training))


def build_transformer(seq_len, n_features):
    """
    Transformer encoder that maps (seq_len, n_features) → 2 outputs (sin, cos).

    All seq_len frames are projected to D_MODEL, passed through NUM_LAYERS
    encoder blocks, then globally averaged to produce a single output vector.
    """
    inputs = keras.Input(shape=(seq_len, n_features))

    # Project input features to d_model
    x = layers.Dense(D_MODEL)(inputs)
    x = PositionalEncoding(seq_len, D_MODEL)(x)

    for _ in range(NUM_LAYERS):
        x = TransformerEncoderBlock(D_MODEL, NUM_HEADS, FF_DIM, DROPOUT)(x)

    # Aggregate over the sequence dimension
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(DROPOUT)(x)
    x = layers.Dense(32, activation="relu")(x)
    outputs = layers.Dense(2)(x)  # sin, cos

    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
        metrics=["mae"],
    )
    return model


# ── angular error callback ────────────────────────────────────────────────────

class AngularErrorCallback(keras.callbacks.Callback):
    """Records angular error on validation set and updates a tqdm progress bar."""
    def __init__(self, X_val, y_val, pbar):
        super().__init__()
        self.X_val = X_val
        self.y_val = y_val
        self.pbar = pbar
        self.angular_errors = []

    def on_epoch_end(self, epoch, logs=None):
        y_pred = self.model.predict(self.X_val, verbose=0)
        ang_err = angular_error(self.y_val, y_pred)
        self.angular_errors.append(ang_err)
        self.pbar.set_postfix({
            "loss": f"{logs.get('loss', 0):.5f}",
            "val_loss": f"{logs.get('val_loss', 0):.5f}",
            "ang_err": f"{ang_err:.3f} deg",
        })
        self.pbar.update(1)


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    print("Loading data...")
    df = pd.read_csv(DATA_FILE)

    feature_cols = []
    for leg in LEGS:
        feature_cols.extend([f"{leg}_norm_y", f"{leg}_brightness", f"{leg}_likelihood"])

    X = df[feature_cols].values
    y = df[["heading_delta_sin", "heading_delta_cos"]].values
    video_ids = df["video_name"].values

    X_df = pd.DataFrame(X, columns=feature_cols)
    X_df = X_df.ffill().bfill().fillna(0)
    X = StandardScaler().fit_transform(X_df.values)

    print(f"Shape: X={X.shape}, y={y.shape}")
    print(f"Unique videos: {len(np.unique(video_ids))}")

    print("Creating sequences...")
    X_seq, y_seq, video_groups = prepare_sequences(X, y, video_ids, SEQUENCE_LENGTH)
    print(f"Sequences: X_seq={X_seq.shape}, y_seq={y_seq.shape}")
    print(f"  Each input: {SEQUENCE_LENGTH} frames x {X.shape[1]} features -> 1 delta heading")

    gkf = GroupKFold(n_splits=NUM_FOLDS)
    fold_histories, fold_test_errors, fold_angular_errors = [], [], []

    for fold, (train_idx, test_idx) in enumerate(gkf.split(X_seq, y_seq, groups=video_groups)):
        print(f"\nFold {fold + 1}/{NUM_FOLDS}")

        X_train, X_test = X_seq[train_idx], X_seq[test_idx]
        y_train, y_test = y_seq[train_idx], y_seq[test_idx]
        print(f"  Train: {X_train.shape}, Test: {X_test.shape}")

        n_val = int(len(X_train) * VALIDATION_SPLIT)
        X_val_split = X_train[-n_val:]
        y_val_split = y_train[-n_val:]

        model = build_transformer(SEQUENCE_LENGTH, X.shape[1])

        with tqdm(total=EPOCHS, desc=f"  Fold {fold + 1}/{NUM_FOLDS}", unit="epoch", leave=True) as pbar:
            ang_cb = AngularErrorCallback(X_val_split, y_val_split, pbar)
            history = model.fit(
                X_train, y_train,
                epochs=EPOCHS,
                batch_size=BATCH_SIZE,
                validation_split=VALIDATION_SPLIT,
                callbacks=[ang_cb],
                verbose=0,
            )

        y_pred = model.predict(X_test, verbose=0)
        test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
        test_angle_err = angular_error(y_test, y_pred)

        print(f"  Test Loss: {test_loss:.4f}")
        print(f"  Test MAE:  {test_mae:.4f}")
        print(f"  Angular Error: {test_angle_err:.2f} deg")

        fold_histories.append(history)
        fold_test_errors.append({"loss": test_loss, "mae": test_mae, "angle": test_angle_err})
        fold_angular_errors.append(ang_cb.angular_errors)

    # ── summary ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("TRANSFORMER - CROSS-VALIDATION SUMMARY")
    print("=" * 60)

    losses = [e["loss"] for e in fold_test_errors]
    maes   = [e["mae"]  for e in fold_test_errors]
    angles = [e["angle"] for e in fold_test_errors]

    print(f"Loss:          {np.mean(losses):.4f} +/- {np.std(losses):.4f}")
    print(f"MAE:           {np.mean(maes):.4f} +/- {np.std(maes):.4f}")
    print(f"Angular Error: {np.mean(angles):.2f} +/- {np.std(angles):.2f} deg")

    # ── cv bar chart ─────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fold_nums = np.arange(1, NUM_FOLDS + 1)

    for ax, vals, label in zip(
        axes,
        [losses, maes, angles],
        ["Loss (MSE)", "MAE", "Angular Error (deg)"],
    ):
        ax.bar(fold_nums, vals, alpha=0.7, color="mediumseagreen")
        ax.set_xlabel("Fold")
        ax.set_ylabel(label)
        ax.set_title(f"Transformer - {label} per Fold")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "transformer_cv_results.png"), dpi=150)
    print("\nSaved transformer_cv_results.png")

    # ── per-fold training curves (log scale + angular error) ─────────────────
    fig, axes = plt.subplots(2, NUM_FOLDS, figsize=(6 * NUM_FOLDS, 10))
    top_row = axes[0] if NUM_FOLDS > 1 else [axes[0]]
    bot_row = axes[1] if NUM_FOLDS > 1 else [axes[1]]

    for fold, history in enumerate(fold_histories):
        ax = top_row[fold]
        ep = range(1, len(history.history["loss"]) + 1)
        ax.plot(ep, history.history["loss"],     "b-",  lw=1.5, label="train loss", alpha=0.7)
        ax.plot(ep, history.history["val_loss"], "b--", lw=1.5, label="val loss",   alpha=0.7)
        ax.plot(ep, history.history["mae"],      color="orange",     lw=1.5, label="train MAE", alpha=0.7)
        ax.plot(ep, history.history["val_mae"],  color="darkorange", lw=1.5, linestyle="--", label="val MAE", alpha=0.7)
        ax.set_yscale("log")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss / MAE")
        ax.set_title(f"Fold {fold + 1} - Loss & MAE (log scale)")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=0.3, which="both")

    baseline_angular_error = 0.28
    for fold, ang_errors in enumerate(fold_angular_errors):
        ax = bot_row[fold]
        ax.plot(range(1, len(ang_errors) + 1), ang_errors, "g-", lw=1.5)
        ax.axhline(
            baseline_angular_error,
            color="crimson",
            linestyle="--",
            lw=1.2,
            label=f"baseline model ({baseline_angular_error:.2f})",
        )
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Angular Error (deg)")
        ax.set_title(f"Fold {fold + 1} - Angular Error")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "transformer_training_history.png"), dpi=150)
    print("Saved transformer_training_history.png")

    # Print model summary once
    print("\nModel architecture:")
    build_transformer(SEQUENCE_LENGTH, X.shape[1]).summary()


if __name__ == "__main__":
    main()
