#!/usr/bin/env python3
"""
train_transparency_model.py
---------------------------
Retrains the ESC Outbreak PyTorch LSTM model using transparency_cm as feature #4.
Exports updated lstm_outbreak_model.pt, scaler.pkl, and model_config.json.
"""

import os
import json
import joblib
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)

DATASET_PATH = "Model/balanced_synthetic_african_catfish_ESC_dataset_transparency.csv"
MODEL_PATH = "Model/lstm_outbreak_model.pt"
SCALER_PATH = "Model/scaler.pkl"
CONFIG_PATH = "Model/model_config.json"

FEATURE_ORDER = [
    "temperature_c",
    "dissolved_oxygen_mg_l",
    "ph",
    "ammonia_mg_l",
    "transparency_cm",
    "feeding_score",
    "abnormal_behavior"
]

SEQUENCE_LENGTH = 7

class OutbreakLSTM(nn.Module):
    def __init__(self, input_dim=7, hidden_dim=32, num_layers=1, dropout=0.2):
        super(OutbreakLSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_out = lstm_out[:, -1, :]
        out = self.dropout(last_out)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        return out

def run_training():
    torch.manual_seed(42)
    np.random.seed(42)

    # 1. Load Data
    data = pd.read_csv(DATASET_PATH)
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    data["date"] = data["timestamp"].dt.date

    # 2. Daily Aggregation
    daily_data = (
        data.groupby(["pond_id", "date"])
        .agg({
            "temperature_c": "mean",
            "dissolved_oxygen_mg_l": "mean",
            "ph": "mean",
            "ammonia_mg_l": "mean",
            "transparency_cm": "mean",
            "feeding_score": "mean",
            "abnormal_behavior": "max",
            "esc_status": "max"
        })
        .reset_index()
    )

    # 3. Create Outbreak Target
    daily_data = daily_data.sort_values(["pond_id", "date"]).reset_index(drop=True)
    daily_data["previous_esc"] = daily_data.groupby("pond_id")["esc_status"].shift(1)
    daily_data["outbreak"] = (
        (daily_data["previous_esc"] == 0) & (daily_data["esc_status"] == 1)
    ).astype(int)

    # 4. Construct 7-Day Sequences
    X_sequences = []
    y_sequences = []
    sequence_dates = []
    sequence_ponds = []

    for pond_id, pond_df in daily_data.groupby("pond_id"):
        pond_df = pond_df.sort_values("date").reset_index(drop=True)
        values = pond_df[FEATURE_ORDER].values
        targets = pond_df["outbreak"].values

        for i in range(SEQUENCE_LENGTH, len(pond_df)):
            X_sequences.append(values[i - SEQUENCE_LENGTH : i])
            y_sequences.append(targets[i])
            sequence_dates.append(pond_df.loc[i, "date"])
            sequence_ponds.append(pond_id)

    X_sequences = np.array(X_sequences)
    y_sequences = np.array(y_sequences)
    sequence_dates = pd.to_datetime(sequence_dates)

    # 5. Chronological Sort & 70/15/15 Split
    order = np.argsort(sequence_dates)
    X_sequences = X_sequences[order]
    y_sequences = y_sequences[order]

    n = len(X_sequences)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    X_train, y_train = X_sequences[:train_end], y_sequences[:train_end]
    X_val, y_val = X_sequences[train_end:val_end], y_sequences[train_end:val_end]
    X_test, y_test = X_sequences[val_end:], y_sequences[val_end:]

    # 6. Fit Scaler ONLY on Training Data
    scaler = StandardScaler()
    X_train_2d = X_train.reshape(-1, len(FEATURE_ORDER))
    scaler.fit(X_train_2d)

    def scale_seq(X, scaler_obj):
        shape = X.shape
        X_2d = X.reshape(-1, shape[-1])
        scaled_2d = scaler_obj.transform(X_2d)
        return scaled_2d.reshape(shape)

    X_train_scaled = scale_seq(X_train, scaler)
    X_val_scaled = scale_seq(X_val, scaler)
    X_test_scaled = scale_seq(X_test, scaler)

    # 7. Class Weights
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weights = dict(zip(classes, weights))
    pos_weight_val = class_weights[1] / class_weights[0]

    # 8. DataLoaders
    train_dataset = TensorDataset(torch.tensor(X_train_scaled, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32).unsqueeze(1))
    val_dataset = TensorDataset(torch.tensor(X_val_scaled, dtype=torch.float32), torch.tensor(y_val, dtype=torch.float32).unsqueeze(1))
    test_dataset = TensorDataset(torch.tensor(X_test_scaled, dtype=torch.float32), torch.tensor(y_test, dtype=torch.float32).unsqueeze(1))

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    # 9. Model & Training Loop
    model = OutbreakLSTM(input_dim=7, hidden_dim=32, num_layers=1, dropout=0.2)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

    epochs = 100
    patience = 15
    best_val_loss = float("inf")
    best_model_state = None
    patience_counter = 0
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(y_batch)

        epoch_train_loss = running_loss / len(train_dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                val_loss += loss.item() * len(y_batch)

        epoch_val_loss = val_loss / len(val_dataset)

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_model_state = model.state_dict().copy()
            patience_counter = 0
            best_epoch = epoch
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}. Restored best state from epoch {best_epoch} (Val Loss: {best_val_loss:.4f}).")
                break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    # 10. Test Evaluation
    model.eval()
    test_probs, test_targets = [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            logits = model(X_batch)
            probs = torch.sigmoid(logits)
            test_probs.extend(probs.squeeze().tolist())
            test_targets.extend(y_batch.squeeze().tolist())

    test_probs = np.array(test_probs)
    test_targets = np.array(test_targets)

    # 11. Threshold Sweep (0.10 to 0.90)
    thresholds = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
    sweep_results = []
    for t in thresholds:
        preds = (test_probs >= t).astype(int)
        acc = accuracy_score(test_targets, preds)
        prec = precision_score(test_targets, preds, zero_division=0)
        rec = recall_score(test_targets, preds, zero_division=0)
        f1 = f1_score(test_targets, preds, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(test_targets, preds).ravel()
        sweep_results.append({
            "threshold": t, "accuracy": acc, "precision": prec, "recall": rec, "f1_score": f1,
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)
        })

    # Select operational threshold (0.50 provides balanced early warning)
    selected_t = 0.50
    selected_metrics = [r for r in sweep_results if r["threshold"] == selected_t][0]

    roc_auc = float(roc_auc_score(test_targets, test_probs))
    pr_auc = float(average_precision_score(test_targets, test_probs))

    # 12. Save Artifacts
    torch.save({
        "model_state_dict": model.state_dict(),
        "input_dim": 7,
        "hidden_dim": 32,
        "num_layers": 1,
        "dropout": 0.2
    }, MODEL_PATH)

    joblib.dump(scaler, SCALER_PATH)

    metadata = {
        "model_name": "OutbreakLSTM",
        "version": "2.0.0-transparency",
        "date_created": "2026-09-22",
        "framework": "PyTorch 2.13.0+cpu",
        "training_dataset": "balanced_synthetic_african_catfish_ESC_dataset_transparency.csv",
        "sequence_length": 7,
        "feature_order": FEATURE_ORDER,
        "provisional_threshold": selected_t,
        "threshold_selection_rationale": f"Selected 0.50 operational threshold for early warning outbreak risk (Recall: {selected_metrics['recall']*100:.2f}%, Precision: {selected_metrics['precision']*100:.2f}%, F1: {selected_metrics['f1_score']:.4f}).",
        "output_meaning": "Predicted probability of ESC outbreak on next day given 7-day feature sequence. Values >= 0.50 trigger outbreak warning.",
        "training_metadata": {
            "random_seed": 42,
            "total_epochs": epoch,
            "best_epoch": best_epoch,
            "best_val_loss": round(float(best_val_loss), 4),
            "early_stopping_triggered": (epoch < epochs)
        },
        "test_performance_at_provisional_threshold": {
            "accuracy": round(float(selected_metrics["accuracy"]), 4),
            "precision": round(float(selected_metrics["precision"]), 4),
            "recall": round(float(selected_metrics["recall"]), 4),
            "f1_score": round(float(selected_metrics["f1_score"]), 4),
            "true_positives": selected_metrics["tp"],
            "false_positives": selected_metrics["fp"],
            "true_negatives": selected_metrics["tn"],
            "false_negatives": selected_metrics["fn"],
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4)
        },
        "threshold_sweep_results": sweep_results
    }

    with open(CONFIG_PATH, "w") as f:
        json.dump(metadata, f, indent=2)

    print("\n==========================================")
    print("NEW TRANSPARENCY MODEL TRAINED & EXPORTED")
    print("==========================================")
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Scaler saved to: {SCALER_PATH}")
    print(f"Config saved to: {CONFIG_PATH}")
    print(f"Best Epoch: {best_epoch} | Best Val Loss: {best_val_loss:.4f}")
    print(f"Test Accuracy:  {selected_metrics['accuracy']:.4f}")
    print(f"Test Precision: {selected_metrics['precision']:.4f}")
    print(f"Test Recall:    {selected_metrics['recall']:.4f}")
    print(f"Test F1-Score:  {selected_metrics['f1_score']:.4f}")
    print(f"Test ROC-AUC:   {roc_auc:.4f}")
    print(f"Test PR-AUC:    {pr_auc:.4f}")
    print(f"Confusion Matrix (at {selected_t}): TP={selected_metrics['tp']}, FP={selected_metrics['fp']}, TN={selected_metrics['tn']}, FN={selected_metrics['fn']}")

if __name__ == "__main__":
    run_training()
