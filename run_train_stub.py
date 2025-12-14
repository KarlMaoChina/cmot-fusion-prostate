"""Minimal training entrypoint stub for CMOT-Fusion.

This script is intended for code sharing and demonstration purposes.
It is not wired to this repository's private data.

Expected inputs:
- A preprocessed data folder containing files like:
  <PatientID>_t2_resampled_cropped.nii.gz
  <PatientID>_adc_resampled_cropped.nii.gz
  <PatientID>_mask_t2_resampled_cropped.nii.gz
  <PatientID>_mask_adc_resampled_cropped.nii.gz
- A label CSV with at least:
  PatientID, RiskCategory

You can adapt this stub to your environment (paths, splits, hyperparameters).
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from models.cmot_fusion import CMOTFusion
from data.datasets import ProstateCMOTDataset
from training.trainer import train_model


def main():
    logging.basicConfig(level=logging.INFO)

    # ---- Example config skeleton (adapt to your environment) ----
    config = {
        "paths": {
            "preprocessed_data_path": "/path/to/preprocessed",  # TODO
            "label_csv": "/path/to/labels.csv",                 # TODO
        },
        "cmot_params": {
            "num_patches_k": 32,
            "patch_size": (32, 32, 8),
        },
        "data": {
            "patient_id_column": "PatientID",
            "label_column": "RiskCategory",
        },
    }

    # TODO: Replace with your train/val split patient ID lists.
    train_ids = []
    val_ids = []

    train_ds = ProstateCMOTDataset(config=config, patient_ids=train_ids, is_train=True)
    val_ds = ProstateCMOTDataset(config=config, patient_ids=val_ids, is_train=False, deterministic_patches=True)

    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, num_workers=4, collate_fn=ProstateCMOTDataset.collate_fn)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=4, collate_fn=ProstateCMOTDataset.collate_fn)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CMOTFusion(num_classes=2, embedding_dim=256, entropic_alpha=0.5, sinkhorn_iterations=30).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.3, patience=6, min_lr=1e-6)
    criterion = torch.nn.CrossEntropyLoss()

    exp_dir = Path("./experiments/example")
    exp_dir.mkdir(parents=True, exist_ok=True)

    _ = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        external_loader=None,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        device=device,
        fold=0,
        exp_dir=exp_dir,
        num_epochs=50,
        early_stopping_patience=10,
        num_classes=2,
    )


if __name__ == "__main__":
    main()
