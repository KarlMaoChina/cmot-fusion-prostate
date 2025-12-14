"""Dataset and patch processing classes."""

import numpy as np
import logging
from typing import Tuple, Dict, Optional, Union, List
import pandas as pd
from pathlib import Path
import torch
from torch.utils.data import Dataset
from monai.transforms import (
    Compose,
    LoadImage,
    EnsureChannelFirst,
    ScaleIntensity,
    RandGaussianNoise,
    RandAdjustContrast,
    RandGaussianSmooth,
    RandScaleIntensity,
    RandShiftIntensity,
    RandCoarseDropout,
    ResizeWithPadOrCrop
)
import os
from utils.utils import NiftiIO
import nibabel as nib

class FixedPatchProcessor:
    """Extract fixed-size patches from 3D volumes."""
    
    def __init__(self, patch_size=(80, 112, 96)):
        """Initialize patch processor with desired patch size.
        
        Args:
            patch_size: 3D size of the output patch (D, H, W)
        """
        self.patch_size = np.array(patch_size)
        self.logger = logging.getLogger(__name__)

    def get_fixed_patch(self, image: np.ndarray, center: Tuple[int, int, int]) -> np.ndarray:
        """Extract a fixed-size patch centered at the specified location.
        
        Args:
            image: Input 3D volume
            center: Center coordinates (x, y, z)
            
        Returns:
            Fixed-size patch extracted from the image
        """
        half_size = self.patch_size // 2
        
        # Ensure center is within image bounds
        center = np.array(center)
        center = np.minimum(np.maximum(center, half_size), np.array(image.shape) - half_size)
        
        min_coords = np.maximum(center - half_size, 0)
        max_coords = np.minimum(center + half_size, image.shape)
        
        # Ensure valid coordinate range
        for axis in range(3):
            if min_coords[axis] >= max_coords[axis]:
                self.logger.error(f"Invalid coordinate range: min_coords[{axis}]={min_coords[axis]}, max_coords[{axis}]={max_coords[axis]}")
                return np.zeros(self.patch_size, dtype=image.dtype)
        
        # Log extraction details
        self.logger.info(f"Patch extraction - Center: {center}")
        self.logger.info(f"Patch extraction - Min coords: {min_coords}")
        self.logger.info(f"Patch extraction - Max coords: {max_coords}")
        self.logger.info(f"Image shape: {image.shape}")
        
        # Extract patch
        slices = tuple(slice(start, end) for start, end in zip(min_coords, max_coords))
        patch = image[slices]

        # Pad if needed to reach target size
        pad_width = [(0, max(0, self.patch_size[i] - patch.shape[i])) for i in range(3)]
        patch = np.pad(patch, pad_width, mode='constant', constant_values=0)

        return patch 

class ProstateCMOTDataset(Dataset):
    """Dataset for extracting matched T2-ADC patch pairs from prostate MRI volumes.
    
    This dataset:
    1. Loads preprocessed T2 & ADC volumes along with their masks
    2. Extracts K 3D patches from regions indicated by the combined mask
    3. Creates patch-level validity masks based on overlap with the original mask
    4. Returns patches and validity information for OT-fusion
    """
    
    def __init__(
        self, 
        config: Dict, 
        patient_ids: List[str],
        transforms=None,
        patch_overlap_threshold: float = 0.5,
        is_train: bool = True,
        deterministic_patches: bool = False,
        augmentation_strength: float = 1.0
    ):
        """Initialize the dataset.
        
        Args:
            config: Configuration dictionary containing paths and parameters
            patient_ids: List of patient IDs to include in this dataset
            transforms: Optional transforms to apply to patches
            patch_overlap_threshold: Minimum fraction of patch voxels that must 
                                    overlap with the mask to be valid
            is_train: Whether this is training set (enables augmentations)
            deterministic_patches: Whether to use deterministic patch selection
            augmentation_strength: Strength of augmentations (0.0-1.0)
        """
        self.config = config
        self.patient_ids = patient_ids
        self.transforms = transforms
        self.patch_overlap_threshold = patch_overlap_threshold
        self.is_train = is_train
        self.deterministic_patches = deterministic_patches
        self.augmentation_strength = augmentation_strength
        
        # Extract relevant configuration
        self.preprocessed_data_path = config['paths']['preprocessed_data_path']
        self.label_csv_path = config['paths']['label_csv']
        self.K = config['cmot_params']['num_patches_k']
        self.patch_size = config['cmot_params']['patch_size']
        
        # Whether to enable debug output (default to False if not specified)
        self.enable_debug_output = config.get('debug', {}).get('enable_patch_debug', False)
        
        # Set up logging
        self.logger = logging.getLogger(__name__)
        
        # Load patient data and labels from CSV
        self._load_data_index()
        
        # Set up augmentations
        self._setup_augmentations()
        
        # Set up basic transforms (normalization, etc.)
        self.base_transforms = lambda x: (x - x.mean()) / (x.std() + 1e-5)  # Simple z-score normalization
    
    def _load_data_index(self):
        """Load data index from CSV file."""
        try:
            df = pd.read_csv(self.label_csv_path)
            self.logger.info(f"Loaded {len(df)} samples from {self.label_csv_path}")
            
            label_column = self.config.get('data', {}).get('label_column', 'RiskCategory')
            patient_id_column = self.config.get('data', {}).get('patient_id_column', 'PatientID')
            
            self.logger.info(f"Using label column: {label_column}")
            self.logger.info(f"Using patient ID column: {patient_id_column}")
            
            # Filter by patient IDs
            if self.patient_ids:
                df = df[df[patient_id_column].isin(self.patient_ids)]
                self.logger.info(f"Filtered to {len(df)} samples by patient IDs")
                
            # Check for missing required column
            if label_column not in df.columns:
                raise ValueError(f"Label column '{label_column}' not found in {self.label_csv_path}")
                
            if patient_id_column not in df.columns:
                raise ValueError(f"Patient ID column '{patient_id_column}' not found in {self.label_csv_path}")
            
            # Create data index
            self.data_index = []
            
            for i, row in df.iterrows():
                # Get patient ID and label
                patient_id = str(row[patient_id_column])
                label = int(row[label_column])
                
                # Generate paths
                t2_img_path = os.path.join(self.preprocessed_data_path, f"{patient_id}_t2_resampled_cropped.nii.gz")
                t2_mask_path = os.path.join(self.preprocessed_data_path, f"{patient_id}_mask_t2_resampled_cropped.nii.gz")
                adc_img_path = os.path.join(self.preprocessed_data_path, f"{patient_id}_adc_resampled_cropped.nii.gz")
                adc_mask_path = os.path.join(self.preprocessed_data_path, f"{patient_id}_mask_adc_resampled_cropped.nii.gz")
                
                # Verify files exist
                if not (os.path.exists(t2_img_path) and os.path.exists(t2_mask_path) and 
                        os.path.exists(adc_img_path) and os.path.exists(adc_mask_path)):
                    missing_files = []
                    if not os.path.exists(t2_img_path): missing_files.append(t2_img_path)
                    if not os.path.exists(t2_mask_path): missing_files.append(t2_mask_path)
                    if not os.path.exists(adc_img_path): missing_files.append(adc_img_path)
                    if not os.path.exists(adc_mask_path): missing_files.append(adc_mask_path)
                    self.logger.warning(f"Skipping patient {patient_id} due to missing files: {missing_files}")
                    continue
                
                # Add to index
                self.data_index.append({
                    'patient_id': patient_id,
                    't2_img_path': t2_img_path,
                    't2_mask_path': t2_mask_path,
                    'adc_img_path': adc_img_path,
                    'adc_mask_path': adc_mask_path,
                    'label': label
                })
            
            self.logger.info(f"Created data index with {len(self.data_index)} valid samples")
            
        except Exception as e:
            self.logger.error(f"Error loading data index: {e}")
            raise
    
    def _setup_augmentations(self):
        """Set up augmentation transforms."""
        if self.is_train:
            # using the same random seed to maintain registration between modalities
            self.spatial_transforms = Compose([
                RandCoarseDropout(
                    prob=0.2 * self.augmentation_strength,
                    holes=max(1, int(3 * self.augmentation_strength)),
                    spatial_size=3,
                    fill_value=0.0
                ),
            ])
            
            # T2-specific intensity transforms
            self.t2_intensity_transforms = Compose([
                RandAdjustContrast(prob=0.5, gamma=(0.9, 1.1 * self.augmentation_strength)),
                RandGaussianNoise(prob=0.5, mean=0.0, std=0.05 * self.augmentation_strength),
                RandGaussianSmooth(
                    prob=0.5,
                    sigma_x=(0.25, 1.0 * self.augmentation_strength),
                    sigma_y=(0.25, 1.0 * self.augmentation_strength),
                    sigma_z=(0.25, 1.0 * self.augmentation_strength)
                ),
                RandScaleIntensity(prob=0.5, factors=0.15 * self.augmentation_strength),
                RandShiftIntensity(prob=0.2, offsets=0.05 * self.augmentation_strength),
            ])
            
            # ADC-specific intensity transforms
            # ADC has different contrast characteristics than T2, so we use slightly different parameters
            self.adc_intensity_transforms = Compose([
                RandAdjustContrast(prob=0.5, gamma=(0.85, 1.15 * self.augmentation_strength)),
                RandGaussianNoise(prob=0.5, mean=0.0, std=0.03 * self.augmentation_strength),
                RandGaussianSmooth(
                    prob=0.5,
                    sigma_x=(0.25, 0.8 * self.augmentation_strength),
                    sigma_y=(0.25, 0.8 * self.augmentation_strength),
                    sigma_z=(0.25, 0.8 * self.augmentation_strength)
                ),
                RandScaleIntensity(prob=0.5, factors=0.1 * self.augmentation_strength),
                RandShiftIntensity(prob=0.2, offsets=0.03 * self.augmentation_strength),
            ])
        else:
            self.spatial_transforms = None
            self.t2_intensity_transforms = None
            self.adc_intensity_transforms = None
        
    def __len__(self):
        """Return the number of patients in the dataset."""
        return len(self.data_index)
    
    def __getitem__(self, index):
        """Get the data for a single patient.
        
        Args:
            index: Index into the data_index list
            
        Returns:
            Dict containing:
                't2_patches': Tensor of shape (K, 1, D, H, W)
                'adc_patches': Tensor of shape (K, 1, D, H, W)
                'patch_mask': Tensor of shape (K,) with 0/1 validity values
                'label': Class label tensor
        """
        # Get patient data entry
        entry = self.data_index[index]
        
        # If deterministic patch selection is enabled, set a fixed seed based on patient ID
        if self.deterministic_patches:
            np.random.seed(hash(entry['patient_id']) % 2**32)
        
        # Load images and masks
        t2_img_data, _ = NiftiIO.load_nifti(entry['t2_img_path'])
        t2_mask_data, _ = NiftiIO.load_nifti(entry['t2_mask_path'])
        adc_img_data, _ = NiftiIO.load_nifti(entry['adc_img_path'])
        adc_mask_data, _ = NiftiIO.load_nifti(entry['adc_mask_path'])
        
        # Convert mask data to uint8
        t2_mask_data = t2_mask_data.astype(np.uint8)
        adc_mask_data = adc_mask_data.astype(np.uint8)
        
        # Create combined mask
        combined_mask = np.logical_or(t2_mask_data, adc_mask_data).astype(np.uint8)
        
        # Get dimensions
        depth, height, width = combined_mask.shape
        patch_d, patch_h, patch_w = self.patch_size
        
        # Find all possible centers where mask == 1
        nonzero_indices = np.nonzero(combined_mask)
        potential_centers = list(zip(nonzero_indices[0], nonzero_indices[1], nonzero_indices[2]))
        
        # Filter centers to ensure at least 50% of patch voxels fit within volume
        valid_centers = []
        half_d, half_h, half_w = patch_d // 2, patch_h // 2, patch_w // 2
        
        # For debugging: count centers that would pass the strict check
        strict_valid_count = 0
        
        for z, y, x in potential_centers:
            # Check with original strict criteria (full patch must fit)
            strict_valid = (z - half_d >= 0 and z + half_d < depth and
                           y - half_h >= 0 and y + half_h < height and
                           x - half_w >= 0 and x + half_w < width)
            if strict_valid:
                strict_valid_count += 1
            
            # New 50% inclusion rule:
            # For each dimension, calculate how much of the patch is inside the volume
            # In each dimension, at least 50% must be inside
            
            # Z-dimension check
            z_min = max(0, z - half_d)
            z_max = min(depth, z + half_d + (0 if patch_d % 2 == 0 else 1))
            z_inclusion = (z_max - z_min) / patch_d
            
            # Y-dimension check
            y_min = max(0, y - half_h)
            y_max = min(height, y + half_h + (0 if patch_h % 2 == 0 else 1))
            y_inclusion = (y_max - y_min) / patch_h
            
            # X-dimension check
            x_min = max(0, x - half_w)
            x_max = min(width, x + half_w + (0 if patch_w % 2 == 0 else 1))
            x_inclusion = (x_max - x_min) / patch_w
            
            # Check if at least 50% of the patch is inside the volume in each dimension
            if z_inclusion >= 0.5 and y_inclusion >= 0.5 and x_inclusion >= 0.5:
                valid_centers.append((z, y, x))
        
        # Log comparison of strict vs 50% inclusion rules
        if len(valid_centers) == 0 or (index == 0 and self.enable_debug_output):  # Log for first sample or when no valid centers found
            self.logger.info(f"Patient {entry['patient_id']} - Image shape: {t2_img_data.shape}, Patch size: ({patch_d}, {patch_h}, {patch_w})")
            self.logger.info(f"Potential centers (mask==1): {len(potential_centers)}")
            self.logger.info(f"Strict valid centers (full patch fits): {strict_valid_count}")
            self.logger.info(f"Valid centers with 50% inclusion rule: {len(valid_centers)}")
        
        # Handle insufficient candidates
        if len(valid_centers) == 0:
            self.logger.warning(f"No valid patch centers found for patient {entry['patient_id']}")
            # Return zero tensors for padding
            t2_patches = torch.zeros((self.K, 1, patch_d, patch_h, patch_w), dtype=torch.float32)
            adc_patches = torch.zeros((self.K, 1, patch_d, patch_h, patch_w), dtype=torch.float32)
            patch_masks = torch.zeros(self.K, dtype=torch.long)
            return {
                't2_patches': t2_patches,
                'adc_patches': adc_patches,
                'patch_mask': patch_masks,
                'label': torch.tensor(entry['label'], dtype=torch.long)
            }
        
        # Select K centers (with replacement if necessary)
        if len(valid_centers) >= self.K:
            selected_centers = np.random.choice(len(valid_centers), size=self.K, replace=False)
            selected_centers = [valid_centers[i] for i in selected_centers]
            num_padding = 0
        else:
            selected_centers = valid_centers
            num_padding = self.K - len(valid_centers)
            self.logger.info(f"Only {len(valid_centers)} valid centers found for patient {entry['patient_id']}, adding {num_padding} padding")
        
        # Extract patches
        t2_patches = []
        adc_patches = []
        patch_masks = []
        
        for z, y, x in selected_centers:
            # Calculate patch bounds (may be partially outside volume)
            z_start, z_end = z - half_d, z + half_d + (0 if patch_d % 2 == 0 else 1)
            y_start, y_end = y - half_h, y + half_h + (0 if patch_h % 2 == 0 else 1)
            x_start, x_end = x - half_w, x + half_w + (0 if patch_w % 2 == 0 else 1)
            
            # Calculate padding amounts for each dimension
            pad_z_before, pad_z_after = max(0, -z_start), max(0, z_end - depth)
            pad_y_before, pad_y_after = max(0, -y_start), max(0, y_end - height)
            pad_x_before, pad_x_after = max(0, -x_start), max(0, x_end - width)
            
            # Adjust extraction boundaries to be within volume
            z_start, z_end = max(0, z_start), min(depth, z_end)
            y_start, y_end = max(0, y_start), min(height, y_end)
            x_start, x_end = max(0, x_start), min(width, x_end)
            
            # Extract patches (these may be smaller than the desired patch size)
            t2_patch = t2_img_data[z_start:z_end, y_start:y_end, x_start:x_end]
            adc_patch = adc_img_data[z_start:z_end, y_start:y_end, x_start:x_end]
            mask_region = combined_mask[z_start:z_end, y_start:y_end, x_start:x_end]
            
            # Pad the patches to the desired size
            if pad_z_before > 0 or pad_z_after > 0 or pad_y_before > 0 or pad_y_after > 0 or pad_x_before > 0 or pad_x_after > 0:
                pad_width = ((pad_z_before, pad_z_after), (pad_y_before, pad_y_after), (pad_x_before, pad_x_after))
                t2_patch = np.pad(t2_patch, pad_width, mode='constant', constant_values=0)
                adc_patch = np.pad(adc_patch, pad_width, mode='constant', constant_values=0)
                mask_region = np.pad(mask_region, pad_width, mode='constant', constant_values=0)
                
                # Debug info if this is an edge case
                if index == 0 and self.enable_debug_output:  # Only log for first sample when debug enabled
                    self.logger.info(f"[Debug First Sample] Padded patch at center ({z}, {y}, {x}): "
                                    f"padding={pad_width}, final shape={t2_patch.shape}")
            
            # Add channel dimension and convert to tensor
            t2_patch = torch.from_numpy(t2_patch).unsqueeze(0).float()  # (1, D, H, W)
            adc_patch = torch.from_numpy(adc_patch).unsqueeze(0).float()  # (1, D, H, W)
            
            # Calculate patch validity: If center is in mask, it's valid.
            # Since selected_centers are already filtered to be in the mask,
            # all extracted patches (non-padding) are considered valid.
            is_valid = 1
            
            # Append to lists
            t2_patches.append(t2_patch)
            adc_patches.append(adc_patch)
            patch_masks.append(is_valid)
        
        # Add padding if needed
        for _ in range(num_padding):
            t2_patches.append(torch.zeros((1, patch_d, patch_h, patch_w), dtype=torch.float32))
            adc_patches.append(torch.zeros((1, patch_d, patch_h, patch_w), dtype=torch.float32))
            patch_masks.append(0)  # Padding patches are invalid
        
        # Stack into tensors
        t2_patches = torch.stack(t2_patches)  # (K, 1, D, H, W)
        adc_patches = torch.stack(adc_patches)  # (K, 1, D, H, W)
        patch_masks = torch.tensor(patch_masks, dtype=torch.long)  # (K,)
        
        # Apply base transforms (normalization, etc.)
        for i in range(t2_patches.shape[0]):
            if patch_masks[i] == 1:  # Only process valid patches
                t2_patches[i] = self.base_transforms(t2_patches[i])
                adc_patches[i] = self.base_transforms(adc_patches[i])
        
        # Apply data augmentation during training
        if self.is_train and self.spatial_transforms is not None:
            for i in range(t2_patches.shape[0]):
                if patch_masks[i] == 1:  # Only augment valid patches
                    # Apply the same spatial transformations to both modalities
                    # using the same random seed
                    seed = np.random.randint(2147483647)
                    
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    t2_patches[i] = self.spatial_transforms(t2_patches[i])
                    
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    adc_patches[i] = self.spatial_transforms(adc_patches[i])
                    
                    # Apply modality-specific intensity transformations
                    if self.t2_intensity_transforms is not None:
                        t2_patches[i] = self.t2_intensity_transforms(t2_patches[i])
                    
                    if self.adc_intensity_transforms is not None:
                        adc_patches[i] = self.adc_intensity_transforms(adc_patches[i])
        
        # Apply external transforms if provided
        if self.transforms is not None:
            # Note: transforms would need to handle batched patches appropriately
            transformed = self.transforms({
                't2_patches': t2_patches, 
                'adc_patches': adc_patches,
                'patch_mask': patch_masks
            })
            t2_patches = transformed['t2_patches']
            adc_patches = transformed['adc_patches']
            patch_masks = transformed['patch_mask']
        
        # Return dictionary
        result = {
            't2_patches': t2_patches,
            'adc_patches': adc_patches,
            'patch_mask': patch_masks,
            'label': torch.tensor(entry['label'], dtype=torch.long)
        }
        
        # Debug first sample
        if index == 0 and self.enable_debug_output:
            self.logger.info(f"[Debug First Sample] Processing Patient ID: {entry['patient_id']}")
            self.logger.info(f"[Debug First Sample] T2 Path: {entry['t2_img_path']}")
            self.logger.info(f"[Debug First Sample] ADC Path: {entry['adc_img_path']}")
            self.logger.info(f"[Debug First Sample] T2 Image Shape: {t2_img_data.shape}")
            self.logger.info(f"[Debug First Sample] ADC Image Shape: {adc_img_data.shape}")
            self.logger.info(f"[Debug First Sample] Combined Mask Shape: {combined_mask.shape}")
            self.logger.info(f"[Debug First Sample] Found {len(valid_centers)} valid patch centers.")
            self.logger.info(f"[Debug First Sample] Selected Centers (first 5): {selected_centers[:min(5, len(selected_centers))]}")
            self.logger.info(f"[Debug First Sample] Extracted Patch Shapes (T2): {t2_patches.shape}")
            self.logger.info(f"[Debug First Sample] Generated Patch Mask: {patch_masks}")
            self.logger.info(f"[Debug First Sample] Deterministic patches: {self.deterministic_patches}")
            
            # --- Debug Save Patches Start ---
            if self.config.get('debug', {}).get('save_debug_patches', False):
                debug_save_dir = os.path.join(self.preprocessed_data_path, '..', 'debug_patches', str(entry['patient_id']))
                os.makedirs(debug_save_dir, exist_ok=True)
                self.logger.info(f"[Debug First Sample] Saving debug patches to: {debug_save_dir}")

                # Create a dummy affine matrix
                dummy_affine = np.eye(4)

                for i in range(len(patch_masks)):
                    if patch_masks[i].item() == 1:  # Only save valid patches
                        t2_patch_np = t2_patches[i, 0].detach().cpu().numpy()
                        adc_patch_np = adc_patches[i, 0].detach().cpu().numpy()

                        t2_filename = os.path.join(debug_save_dir, f"patch_{i:03d}_t2.nii.gz")
                        adc_filename = os.path.join(debug_save_dir, f"patch_{i:03d}_adc.nii.gz")

                        nib.save(nib.Nifti1Image(t2_patch_np, dummy_affine), t2_filename)
                        nib.save(nib.Nifti1Image(adc_patch_np, dummy_affine), adc_filename)
            # --- Debug Save Patches End ---
        
        return result
    
    @staticmethod
    def collate_fn(batch):
        """Custom collate function to handle potential None values.
        
        Args:
            batch: List of dictionaries from __getitem__
            
        Returns:
            Collated batch dictionary
        """
        # Filter out None values
        batch = [b for b in batch if b is not None]
        
        if len(batch) == 0:
            return None
        
        # Collate valid samples
        t2_patches = torch.stack([b['t2_patches'] for b in batch])
        adc_patches = torch.stack([b['adc_patches'] for b in batch])
        patch_masks = torch.stack([b['patch_mask'] for b in batch])
        labels = torch.stack([b['label'] for b in batch])
        
        return {
            't2_patches': t2_patches,
            'adc_patches': adc_patches,
            'patch_mask': patch_masks,
            'label': labels
        }

class VolumeProstateDataset(Dataset):
    """Dataset for loading full preprocessed volumes for baseline models.
    
    This dataset loads entire volumes rather than extracting patches,
    for use with the VolumeResNet3D model and other baselines.
    """
    
    def __init__(self, 
                 data_path,
                 label_csv,
                 modality='both',  # 't2', 'adc', or 'both'
                 transform=None,
                 mode='train',
                 label_column='RiskCategory',
                 patient_id_column='PatientID',
                 filter_patient_ids=None,
                 target_size=None):  # New parameter for fixed size (needed for ViT)
        """
        Initialize dataset to load preprocessed prostate MRI volumes.
        
        Args:
            data_path: Path to the preprocessed data directory 
                      containing resampled_cropped volumes
            label_csv: Path to CSV file with class labels
            modality: Which modality to use ('t2', 'adc', or 'both')
            transform: Optional transform to apply to the volumes
            mode: 'train', 'val', or 'test'
            label_column: Name of the column in the CSV containing class labels
            patient_id_column: Name of the column in the CSV containing patient IDs
            filter_patient_ids: Optional list of patient IDs to include (for train/val split)
            target_size: Optional tuple (D, H, W) to resize volumes to fixed size (required for ViT)
        """
        self.data_path = Path(data_path)
        self.modality = modality
        self.transform = transform
        self.mode = mode
        self.target_size = target_size
        
        # Create a resizer if target_size is specified
        if self.target_size is not None:
            self.resizer = ResizeWithPadOrCrop(spatial_size=self.target_size, mode='constant')
        else:
            self.resizer = None
        
        # Load labels
        self.df = pd.read_csv(label_csv)
        
        # Filter by specific patient IDs if provided
        if filter_patient_ids is not None:
            self.df = self.df[self.df[patient_id_column].isin(filter_patient_ids)].reset_index(drop=True)
        
        # Get patient IDs
        self.patient_ids = self.df[patient_id_column].values
        
        # Get labels directly from the label column, assuming they're already numeric
        # or will be converted to numeric by the caller if needed
        self.labels = self.df[label_column].values
    
    def __len__(self):
        """Return the number of samples in the dataset."""
        return len(self.patient_ids)
    
    def __getitem__(self, idx):
        """Get a single sample from the dataset.
        
        Returns a tuple of (volume(s), label, patient_id) where volume(s) is either
        a single modality tensor or a tuple of (t2_volume, adc_volume)
        depending on the modality parameter.
        """
        patient_id = self.patient_ids[idx]
        label = int(self.labels[idx])  # Ensure label is an integer
        
        # Load volumes based on requested modality
        if self.modality in ['t2', 'both']:
            t2_path = self.data_path / f"{patient_id}_t2_resampled_cropped.nii.gz"
            t2_volume = self._load_nifti(t2_path)
            
            # Add channel dimension to match (B, C, D, H, W) format for 3D CNNs
            t2_volume = t2_volume[np.newaxis, :]
            
            # Convert to tensor
            t2_tensor = torch.from_numpy(t2_volume.astype(np.float32))
            
            # Apply fixed-size resizing if needed (required for ViT)
            if self.resizer is not None:
                t2_tensor = self.resizer(t2_tensor)
        
        if self.modality in ['adc', 'both']:
            adc_path = self.data_path / f"{patient_id}_adc_resampled_cropped.nii.gz"
            adc_volume = self._load_nifti(adc_path)
            
            # Add channel dimension
            adc_volume = adc_volume[np.newaxis, :]
            
            # Convert to tensor
            adc_tensor = torch.from_numpy(adc_volume.astype(np.float32))
            
            # Apply fixed-size resizing if needed (required for ViT)
            if self.resizer is not None:
                adc_tensor = self.resizer(adc_tensor)
        
        # Apply transforms if available
        if self.transform:
            if self.modality == 't2':
                t2_tensor = self.transform(t2_tensor)
            elif self.modality == 'adc':
                adc_tensor = self.transform(adc_tensor)
            elif self.modality == 'both':
                # Apply the same transform to both modalities
                # This assumes transform preserves tensor shape
                t2_tensor = self.transform(t2_tensor)
                adc_tensor = self.transform(adc_tensor)
        
        # Return appropriate tensors based on modality, along with patient ID
        if self.modality == 't2':
            return t2_tensor, label, patient_id
        elif self.modality == 'adc':
            return adc_tensor, label, patient_id
        else:  # both
            return (t2_tensor, adc_tensor), label, patient_id
    
    def _load_nifti(self, file_path):
        """Load NIfTI file and normalize values."""
        nii = nib.load(file_path)
        volume = nii.get_fdata()
        
        # Basic normalization to [0, 1] range
        # More sophisticated normalization can be applied if needed
        if volume.max() > 0:
            volume = (volume - volume.min()) / (volume.max() - volume.min())
        
        return volume 

def collate_variable_volumes(batch):
    """
    Custom collate function for handling variable-sized volumes in a batch.
    Pads volumes to the maximum size in the batch along each dimension.
    
    Args:
        batch: List of tuples (volume, label, patient_id)
        
    Returns:
        Tuple of (padded_volumes, labels, patient_ids)
    """
    # Extract data from batch
    volumes = []
    labels = []
    patient_ids = []
    
    for item in batch:
        volumes.append(item[0])
        labels.append(item[1])
        patient_ids.append(item[2])
    
    # Handle single modality vs dual modality
    is_dual_modality = isinstance(volumes[0], tuple) and len(volumes[0]) == 2
    
    if is_dual_modality:
        # Dual modality case (t2, adc)
        t2_volumes, adc_volumes = zip(*volumes)
        
        # Get maximum shapes for each modality
        max_t2_shape = [max(dim) for dim in zip(*[vol.shape for vol in t2_volumes])]
        max_adc_shape = [max(dim) for dim in zip(*[vol.shape for vol in adc_volumes])]
        
        # Pad each volume to the maximum size
        padded_t2 = []
        for vol in t2_volumes:
            # Calculate padding needed for each dimension
            pad_size = []
            for i in range(len(vol.shape)):
                pad_size.append(0)  # No padding at start
                pad_size.append(max_t2_shape[i] - vol.shape[i])  # Padding at end
            
            # Apply padding - pad_size needs to be in reverse order of dimensions
            pad_size.reverse()
            padded_vol = torch.nn.functional.pad(vol, pad_size)
            padded_t2.append(padded_vol)
        
        padded_adc = []
        for vol in adc_volumes:
            # Calculate padding needed for each dimension
            pad_size = []
            for i in range(len(vol.shape)):
                pad_size.append(0)  # No padding at start
                pad_size.append(max_adc_shape[i] - vol.shape[i])  # Padding at end
            
            # Apply padding - pad_size needs to be in reverse order of dimensions
            pad_size.reverse()
            padded_vol = torch.nn.functional.pad(vol, pad_size)
            padded_adc.append(padded_vol)
        
        # Stack volumes
        stacked_t2 = torch.stack(padded_t2)
        stacked_adc = torch.stack(padded_adc)
        stacked_volumes = (stacked_t2, stacked_adc)
        
    else:
        # Single modality case
        max_shape = [max(dim) for dim in zip(*[vol.shape for vol in volumes])]
        
        padded_volumes = []
        for vol in volumes:
            # Calculate padding needed for each dimension
            pad_size = []
            for i in range(len(vol.shape)):
                pad_size.append(0)  # No padding at start
                pad_size.append(max_shape[i] - vol.shape[i])  # Padding at end
            
            # Apply padding - pad_size needs to be in reverse order of dimensions
            pad_size.reverse()
            padded_vol = torch.nn.functional.pad(vol, pad_size)
            padded_volumes.append(padded_vol)
        
        # Stack volumes
        stacked_volumes = torch.stack(padded_volumes)
    
    # Convert labels to tensor
    stacked_labels = torch.tensor(labels)
    
    # Return with patient IDs
    return stacked_volumes, stacked_labels, patient_ids 