"""Utility functions for IO, Image processing, and metrics."""

import os
import numpy as np
import nibabel as nib
from pathlib import Path
from typing import Tuple, Dict, Optional, Union
import logging
import pandas as pd

class NiftiIO:
    """Nifti file IO operations."""
    
    @staticmethod
    def load_nifti(file_path: str) -> Tuple[np.ndarray, nib.Nifti1Image]:
        """Load a nifti file and return data array and nifti object.
        
        Args:
            file_path: Path to the nifti file
            
        Returns:
            Tuple containing the data array and nifti object
        """
        nifti_img = nib.load(file_path)
        return nifti_img.get_fdata(), nifti_img

    @staticmethod
    def save_nifti(data: np.ndarray, 
                  reference_nifti: nib.Nifti1Image, 
                  output_path: str, 
                  new_spacing: Optional[Tuple[float, float, float]] = None):
        """Save data as a nifti file.
        
        Args:
            data: Data to save
            reference_nifti: Reference nifti image for header info
            output_path: Output file path
            new_spacing: New voxel spacing if provided
        """
        # Ensure correct data type
        if data.dtype != np.float32:
            data = data.astype(np.float32)
            
        # Validate data
        if np.all(data == 0):
            raise ValueError("Attempting to save empty data")
            
        # Create new header
        new_header = reference_nifti.header.copy()
        new_header.set_data_dtype(data.dtype)
        
        # Update affine matrix if new spacing is provided
        if new_spacing is not None:
            # Get original affine
            original_affine = reference_nifti.affine.copy()
            
            # Create new affine matrix
            new_affine = original_affine.copy()
            
            # Update spacing information
            for i in range(3):
                new_affine[i, i] = new_spacing[i] * np.sign(original_affine[i, i])
                
            new_img = nib.Nifti1Image(data, new_affine, new_header)
            
            # Update pixdim in header
            new_img.header.set_zooms(new_spacing)
        else:
            new_img = nib.Nifti1Image(data, reference_nifti.affine, new_header)
            
        nib.save(new_img, output_path)

class ImageProcessor:
    """Image processing operations."""
    
    @staticmethod
    def apply_window(image: np.ndarray, center: int, width: int) -> np.ndarray:
        """Apply window level adjustment.
        
        Args:
            image: Input image
            center: Window center
            width: Window width
            
        Returns:
            Window-adjusted image
        """
        min_value = center - width//2
        max_value = center + width//2
        return np.clip(image, min_value, max_value)

    @staticmethod
    def normalize_ct(image: np.ndarray) -> np.ndarray:
        """Normalize CT values using z-score normalization.
        
        Args:
            image: Input CT image
            
        Returns:
            Normalized image
        """
        return (image - np.mean(image)) / np.std(image)

def create_external_test_split(
    df: pd.DataFrame, 
    patient_id_col: str = 'PatientID',
    timestamp_col: str = 'Date',
    external_size: int = 50,
    internal_size: int = 250,
    seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split dataset into external test set (earliest cases) and internal cases.
    
    Args:
        df: DataFrame containing patient data
        patient_id_col: Column name for patient IDs
        timestamp_col: Column name for timestamp/date information
        external_size: Number of samples for external test set
        internal_size: Number of samples for internal set
        seed: Random seed for reproducibility
        
    Returns:
        Tuple of (internal_df, external_df)
    """
    # Ensure reproducibility
    np.random.seed(seed)
    
    # Create a copy to avoid modifying the original
    df_copy = df.copy()
    
    # If timestamp column exists, sort by it to get earliest cases
    if timestamp_col in df_copy.columns:
        df_copy = df_copy.sort_values(by=timestamp_col)
        external_df = df_copy.iloc[:external_size].copy()
        remaining_df = df_copy.iloc[external_size:].copy()
    else:
        # If no timestamp column, use a deterministic selection based on index
        logging.warning(f"No timestamp column '{timestamp_col}' found. Using first {external_size} samples as external test set.")
        external_df = df_copy.iloc[:external_size].copy()
        remaining_df = df_copy.iloc[external_size:].copy()
    
    # Take internal_size samples from remaining data
    if len(remaining_df) <= internal_size:
        internal_df = remaining_df
        logging.warning(f"Only {len(internal_df)} samples available for internal set (requested {internal_size}).")
    else:
        # Create internal set with exactly internal_size samples
        internal_df = remaining_df.sample(n=internal_size, random_state=seed)
    
    logging.info(f"Created external test set with {len(external_df)} samples and internal set with {len(internal_df)} samples.")
    
    # Set a marker in the dataframes to identify each set
    external_df['data_split'] = 'external'
    internal_df['data_split'] = 'internal'
    
    return internal_df, external_df 