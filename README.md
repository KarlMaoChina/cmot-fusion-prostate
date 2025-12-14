# CMOT-Fusion: Robust Prostate Cancer Risk Stratification from Unregistered mpMRI

This repository contains the core implementation of **CMOT-Fusion** (Cross-Modal Optimal Transport Fusion), a deep learning framework designed to robustly fuse unregistered T2-weighted (T2WI) and Apparent Diffusion Coefficient (ADC) MRI sequences for prostate cancer risk stratification.

## Overview

Inter-sequence misalignment is a common challenge in multi-parametric MRI (mpMRI). CMOT-Fusion addresses this by learning a direct functional correspondence between modalities using optimal transport (OT), removing the need for explicit image registration preprocessing.

This code release supports the manuscript:
**"Robust Prostate Cancer Risk Stratification from Unregistered mpMRI via Learned Cross-Modal Correspondence"**

## Repository Structure

This repository provides the minimal code required to reproduce the model architecture, training loop, and data loading logic described in the paper. Note that patient imaging data is **not** included due to privacy restrictions.

```
cmot-fusion-prostate/
├── models/
│   └── cmot_fusion.py       # CMOT-Fusion model definition (Twin Encoders + Sinkhorn OT)
├── data/
│   └── datasets.py          # Dataset class for loading and patching MRI volumes
├── training/
│   └── trainer.py           # Training loop and metric calculation
├── utils/
│   └── utils.py             # NIfTI I/O and helper functions
└── run_train_stub.py        # Example entrypoint script (requires adaptation)
```

## Requirements

- Python 3.8+
- PyTorch (tested with 1.12+)
- MONAI
- NumPy, Pandas, Scikit-learn, Nibabel

See `requirements.txt` for details.

## Usage

1. **Prepare Data**:
   Ensure your data is preprocessed (resampled, normalized) and organized. The default dataset class expects NIfTI files (`.nii.gz`) for T2, ADC, and their respective prostate masks.

2. **Configure Paths**:
   Edit `run_train_stub.py` to point to your local data directory and label CSV file.

   ```python
   config = {
       "paths": {
           "preprocessed_data_path": "/path/to/your/data",
           "label_csv": "/path/to/your/labels.csv",
       },
       # ...
   }
   ```

3. **Train**:
   Run the training script:
   ```bash
   python run_train_stub.py
   ```

## License

This code is released for academic research use.

## Citation

If you use this code in your research, please cite our paper (details to be updated upon publication).
