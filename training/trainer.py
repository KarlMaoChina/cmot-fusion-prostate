"""Training loop and related functions for the prostate CMOT-Fusion classifier."""

import os
import logging
import csv
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from sklearn.metrics import roc_auc_score, accuracy_score, precision_recall_fscore_support, classification_report
from tqdm import tqdm

# Import gradient monitor
from utils.gradient_monitor import GradientMonitor

# It's generally better to pass hyperparameters like learning rate, weight decay,
# scheduler params, etc., as arguments rather than hardcoding them.
# These will be loaded from config in the main script.

def calculate_weighted_auc(auc_history: List[float], window_size: int) -> float:
    """Calculate weighted average AUC with exponentially increasing weights.

    Args:
        auc_history: List of historical AUC values.
        window_size: Number of recent values to consider for weighted average.

    Returns:
        Weighted average AUC.
    """
    if not auc_history:
        return 0.0  # Or handle as an error, or return NaN
    if len(auc_history) < window_size:
        return np.mean(auc_history)  # Simple average if history is short

    recent_values = auc_history[-window_size:]
    # Exponential weights: [1, 3, 9, 27, ...] emphasizing recent epochs
    weights = np.array([3**i for i in range(window_size)])
    weights = weights / weights.sum()  # Normalize weights

    return np.average(recent_values, weights=weights)

def calculate_combined_auc(internal_auc: float, external_auc: float, 
                           internal_weight: float = 0.75, external_weight: float = 0.25) -> float:
    """Calculate weighted average of internal and external AUC scores.
    
    Args:
        internal_auc: AUC score on internal validation set
        external_auc: AUC score on external test set
        internal_weight: Weight for internal AUC (default: 0.75)
        external_weight: Weight for external AUC (default: 0.25)
        
    Returns:
        Weighted average AUC score
    """
    # Validate weights
    if not np.isclose(internal_weight + external_weight, 1.0):
        logging.warning(f"Weights do not sum to 1.0: internal={internal_weight}, external={external_weight}")
        # Normalize weights
        total = internal_weight + external_weight
        internal_weight /= total
        external_weight /= total
        
    # Handle NaN or invalid values
    if np.isnan(internal_auc) or internal_auc < 0:
        logging.warning(f"Invalid internal AUC: {internal_auc}. Using only external AUC.")
        return external_auc
    if np.isnan(external_auc) or external_auc < 0:
        logging.warning(f"Invalid external AUC: {external_auc}. Using only internal AUC.")
        return internal_auc
        
    return internal_weight * internal_auc + external_weight * external_auc

def train_model(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    external_loader: Optional[DataLoader] = None,
    optimizer: torch.optim.Optimizer = None,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau = None,
    criterion: torch.nn.Module = None,
    device: torch.device = None,
    fold: int = 0,
    exp_dir: Path = None,
    num_epochs: int = 100,
    early_stopping_patience: int = 15,
    num_classes: int = 3,
    internal_weight: float = 0.75,
    external_weight: float = 0.25
) -> Dict[str, Any]:
    """Trains the CMOT-Fusion model for prostate cancer risk classification.

    Args:
        model: The PyTorch model to train
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        external_loader: DataLoader for external test data (optional)
        optimizer: The optimizer
        scheduler: The learning rate scheduler
        criterion: Loss function for multi-class classification
        device: The device to train on (CPU or CUDA)
        fold: The current cross-validation fold number
        exp_dir: The experiment directory to save logs and models
        num_epochs: Maximum number of epochs to train
        early_stopping_patience: Patience for early stopping
        num_classes: Number of output classes (2 for binary, 3 for multi-class)
        internal_weight: Weight for internal validation AUC (default: 0.75)
        external_weight: Weight for external test AUC (default: 0.25)

    Returns:
        A dictionary containing the best model path and corresponding metrics
    """
    logger = logging.getLogger(__name__)
    logger.info(f"Starting training for Fold {fold} on device: {device}")

    best_val_auc = -float('inf')
    best_combined_auc = -float('inf')
    best_model_path = None
    no_improve_count = 0
    scaler = GradScaler()  # For mixed-precision training

    # Store final validation and external metrics
    final_val_metrics = {}
    final_ext_metrics = {}

    # Prepare directories and CSV file for metrics
    models_dir = exp_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    csv_path = exp_dir / f"metrics_fold{fold}.csv"

    # Initialize gradient monitor for tracking weights and gradients
    monitor_dir = exp_dir / "gradient_monitor" / f"fold{fold}"
    monitor_dir.mkdir(parents=True, exist_ok=True)
    
    # Due to compatibility issues with MONAI models and hooks, we'll start with monitoring disabled
    # and only enable it after a few successful iterations
    gradient_monitor = None
    enable_monitoring_after = 5  # Enable after 5 successful batches
    batches_completed = 0
    logger.info(f"Gradient monitoring will be enabled after {enable_monitoring_after} successful batches")

    csv_headers = [
        'epoch', 'train_loss', 'train_auc', 'train_accuracy', 
        'train_precision', 'train_recall', 'train_f1',
        'val_loss', 'val_auc', 'val_accuracy', 
        'val_precision', 'val_recall', 'val_f1',
        'external_auc', 'external_accuracy', 'external_f1',
        'combined_auc', 'learning_rate'
    ]
    
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(csv_headers)

    # --- Main Training Loop --- #
    for epoch in range(num_epochs):
        current_lr = optimizer.param_groups[0]['lr']
        logger.info(f"\nEpoch {epoch+1}/{num_epochs} --- LR: {current_lr:.2e}")

        # Reset gradient monitor stats for the new epoch
        if gradient_monitor is not None:
            gradient_monitor.reset_stats()

        # --- Training Phase --- #
        model.train()
        train_loss_accum = 0.0
        train_preds_all = []
        train_labels_all = []

        logger.info(f"Epoch {epoch+1}/{num_epochs} - Training")
        progress_bar_train = tqdm(train_loader, desc="Training", leave=False)
        
        for batch_idx, batch in enumerate(progress_bar_train):
            t2_patches = batch['t2_patches'].to(device)      # (B, K, 1, D, H, W)
            adc_patches = batch['adc_patches'].to(device)    # (B, K, 1, D, H, W)
            patch_mask = batch['patch_mask'].to(device)      # (B, K)
            labels = batch['label'].to(device)               # (B,)
            
            # --- Debug First Batch ---
            if epoch == 0 and batch_idx == 0:
                logger.info(f"[Debug First Batch] Epoch {epoch+1}, Batch {batch_idx}")
                logger.info(f"[Debug First Batch] t2_patches shape: {t2_patches.shape}")  # Expect (B, K, 1, D, H, W)
                logger.info(f"[Debug First Batch] adc_patches shape: {adc_patches.shape}")  # Expect (B, K, 1, D, H, W)
                logger.info(f"[Debug First Batch] patch_mask shape: {patch_mask.shape}")    # Expect (B, K)
                logger.info(f"[Debug First Batch] labels shape: {labels.shape}")          # Expect (B,)
            # --- Debug First Batch End ---

            optimizer.zero_grad()

            with autocast():  # Mixed precision
                outputs = model(t2_patches, adc_patches, patch_mask)  # (B, num_classes)

                # --- NaN/Inf Check 1: Model Output ---
                if torch.isnan(outputs).any() or torch.isinf(outputs).any():
                    logger.error(f"NaN/Inf detected in model output at Epoch {epoch+1}, Batch {batch_idx}. Stopping training.")
                    # Optionally save problematic batch data here
                    return {
                        'path': best_model_path,
                        'val_auc': -float('inf'), # Indicate failure
                        'val_accuracy': -float('inf'),
                        'val_f1': -float('inf')
                    }

                loss = criterion(outputs, labels)

                # --- NaN/Inf Check 2: Loss ---
                if torch.isnan(loss).any() or torch.isinf(loss).any():
                    logger.error(f"NaN/Inf detected in loss at Epoch {epoch+1}, Batch {batch_idx}. Loss: {loss.item()}. Stopping training.")
                    logger.error(f"Model outputs leading to NaN loss: {outputs}")
                    logger.error(f"Labels for NaN loss: {labels}")
                    # Optionally save problematic batch data here
                    return {
                        'path': best_model_path,
                        'val_auc': -float('inf'), # Indicate failure
                        'val_accuracy': -float('inf'),
                        'val_f1': -float('inf')
                    }

            scaler.scale(loss).backward()
            
            # --- NaN/Inf Check 3: Gradients (after backward, before step) ---
            # Unscale gradients before checking/clipping (required with GradScaler)
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0) # Clip and get norm

            # Run gradient monitor checks after backward pass and unscaling
            if gradient_monitor is not None:
                gradient_monitor.check_gradients()

            # Check individual parameter gradients for NaN/Inf
            found_nan_grad = False
            nan_params_count = 0
            for name, parameter in model.named_parameters():
                if parameter.grad is not None:
                    if torch.isnan(parameter.grad).any() or torch.isinf(parameter.grad).any():
                        # Log the error without printing the full tensor
                        logger.warning(f"NaN/Inf detected in gradient for parameter: {name} at Epoch {epoch+1}, Batch {batch_idx}. Zeroing out this gradient.")
                        found_nan_grad = True
                        nan_params_count += 1
                        # Zero out the problematic gradient instead of stopping
                        parameter.grad.zero_()
            
            if found_nan_grad:
                 logger.warning(f"NaN/Inf detected in gradients at Epoch {epoch+1}, Batch {batch_idx}. Overall Grad Norm: {grad_norm}. Zeroed out {nan_params_count} parameter gradients.")
                 
                 # --- Save problematic batch data for debugging ---
                 debug_path = exp_dir / f"debug_batch_data_epoch{epoch+1}_batch{batch_idx}.pt"
                 logger.warning(f"Saving problematic batch data to {debug_path}")
                 try:
                     debug_data = {
                         't2_patches': t2_patches.cpu().detach(),
                         'adc_patches': adc_patches.cpu().detach(),
                         'patch_mask': patch_mask.cpu().detach(),
                         'labels': labels.cpu().detach(),
                         'model_outputs': outputs.cpu().detach() if 'outputs' in locals() else None,
                         'loss_value': loss.item() if 'loss' in locals() else None,
                         # Add any other relevant tensors you want to inspect
                     }
                     torch.save(debug_data, debug_path)
                     logger.info(f"Debug data saved successfully to {debug_path}")
                 except Exception as e:
                     logger.error(f"Failed to save debug data: {e}")
                 # --- End save problematic batch ---

            # Monitor CMOT internal values if available
            if gradient_monitor is not None and hasattr(model, 'last_cost_matrix') and hasattr(model, 'last_transport_plan'):
                if model.last_cost_matrix is not None and model.last_transport_plan is not None:
                    gradient_monitor.check_cmot_values(model.last_cost_matrix, model.last_transport_plan)

            scaler.step(optimizer)
            scaler.update()

            train_loss_accum += loss.item() * t2_patches.size(0)  # Weighted by batch size
            
            # Store predictions and labels for metrics calculation
            # Convert to float32 before storing to numpy
            train_preds_all.append(outputs.detach().cpu().to(torch.float32).numpy())
            train_labels_all.append(labels.cpu().numpy())
            
            progress_bar_train.set_postfix(loss=loss.item())
            
            # Track successful batches and enable monitoring when ready
            batches_completed += 1
            if gradient_monitor is None and batches_completed >= enable_monitoring_after:
                try:
                    logger.info(f"Enabling gradient monitoring after {batches_completed} successful batches")
                    gradient_monitor = GradientMonitor(model, monitor_dir, threshold=5.0)
                    logger.info(f"Gradient monitoring enabled: results will be saved to {monitor_dir}")
                except Exception as e:
                    logger.warning(f"Failed to enable gradient monitoring: {e}")
                    gradient_monitor = None  # Keep it disabled if initialization fails

        # Concatenate all predictions and labels
        train_preds_all = np.concatenate(train_preds_all, axis=0)  # (N, num_classes)
        train_labels_all = np.concatenate(train_labels_all, axis=0)  # (N,)
        
        train_loss_epoch = train_loss_accum / len(train_loader.dataset)

        # --- Validation Phase --- #
        model.eval()
        val_loss_accum = 0.0
        val_preds_all = []
        val_labels_all = []

        logger.info(f"Epoch {epoch+1}/{num_epochs} - Validating")
        progress_bar_val = tqdm(val_loader, desc="Validation", leave=False)
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(progress_bar_val):
                t2_patches = batch['t2_patches'].to(device)      # (B, K, 1, D, H, W)
                adc_patches = batch['adc_patches'].to(device)    # (B, K, 1, D, H, W)
                patch_mask = batch['patch_mask'].to(device)      # (B, K)
                labels = batch['label'].to(device)               # (B,)
                
                # --- Debug First Validation Batch ---
                if epoch == 0 and batch_idx == 0:
                    logger.info(f"[Debug First Val Batch] Epoch {epoch+1}, Batch {batch_idx}")
                    logger.info(f"[Debug First Val Batch] t2_patches shape: {t2_patches.shape}")
                    logger.info(f"[Debug First Val Batch] adc_patches shape: {adc_patches.shape}")
                    logger.info(f"[Debug First Val Batch] patch_mask shape: {patch_mask.shape}")
                    logger.info(f"[Debug First Val Batch] labels shape: {labels.shape}")
                # --- Debug First Validation Batch End ---

                with autocast():
                    outputs = model(t2_patches, adc_patches, patch_mask)  # (B, num_classes)
                    loss = criterion(outputs, labels)

                val_loss_accum += loss.item() * t2_patches.size(0)
                
                # Store predictions and labels for metrics calculation
                # Convert to float32 before storing to numpy
                val_preds_all.append(outputs.detach().cpu().to(torch.float32).numpy())
                val_labels_all.append(labels.cpu().numpy())
                
                progress_bar_val.set_postfix(loss=loss.item())

        # Concatenate all predictions and labels
        val_preds_all = np.concatenate(val_preds_all, axis=0)  # (N, num_classes)
        val_labels_all = np.concatenate(val_labels_all, axis=0)  # (N,)
        
        val_loss_epoch = val_loss_accum / len(val_loader.dataset)

        # --- Calculate Metrics --- #
        # Convert raw logits to probabilities
        # Ensure we're using float32 for softmax
        train_probs = torch.nn.functional.softmax(torch.from_numpy(train_preds_all).float(), dim=1).numpy()
        val_probs = torch.nn.functional.softmax(torch.from_numpy(val_preds_all).float(), dim=1).numpy()
        
        # Get class predictions
        train_pred_classes = np.argmax(train_probs, axis=1)
        val_pred_classes = np.argmax(val_probs, axis=1)
        
        # Calculate multi-class AUC (one-vs-rest approach, macro average)
        try:
            # For binary classification (2 classes), we need to pass the probability of the positive class (class 1)
            if num_classes == 2:
                train_auc = roc_auc_score(train_labels_all, train_probs[:, 1])
                val_auc = roc_auc_score(val_labels_all, val_probs[:, 1])
            else:
                train_auc = roc_auc_score(train_labels_all, train_probs, multi_class='ovr', average='macro')
                val_auc = roc_auc_score(val_labels_all, val_probs, multi_class='ovr', average='macro')
        except ValueError as e:
            logger.warning(f"Could not calculate AUC (epoch {epoch+1}): {e}. Assigning 0.5.")
            train_auc = 0.5
            val_auc = 0.5

        # Accuracy
        train_accuracy = accuracy_score(train_labels_all, train_pred_classes)
        val_accuracy = accuracy_score(val_labels_all, val_pred_classes)
        
        # Precision, Recall, F1 (macro average)
        train_precision, train_recall, train_f1, _ = precision_recall_fscore_support(
            train_labels_all, train_pred_classes, average='macro')
        val_precision, val_recall, val_f1, _ = precision_recall_fscore_support(
            val_labels_all, val_pred_classes, average='macro')

        # Generate visualizations from gradient monitor
        if gradient_monitor is not None:
            gradient_monitor.visualize(epoch + 1, fold)

        # Log detailed metrics
        logger.info(
            f"Results (Ep {epoch+1}) - "
            f"Train Loss: {train_loss_epoch:.4f}, Train AUC: {train_auc:.4f}, Train Acc: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss_epoch:.4f}, Val AUC: {val_auc:.4f}, Val Acc: {val_accuracy:.4f}"
        )
        
        # Log detailed classification report for validation set
        if epoch % 5 == 0 or epoch == num_epochs - 1:
            logger.info(f"Validation Classification Report (Epoch {epoch+1}):\n"
                      f"{classification_report(val_labels_all, val_pred_classes)}")

        # --- External Test Evaluation --- #
        external_metrics = {}
        if external_loader is not None:
            logger.info(f"Epoch {epoch+1}/{num_epochs} - External Test")
            ext_metrics_dict, _, _, _ = calculate_metrics(model, external_loader, criterion, device, num_classes)
            external_metrics = ext_metrics_dict
            external_auc = external_metrics['auc']
            
            # Calculate combined weighted AUC
            combined_auc = calculate_combined_auc(
                val_auc, external_auc, 
                internal_weight=internal_weight, 
                external_weight=external_weight
            )
            
            logger.info(f"Epoch {epoch+1}/{num_epochs} - Combined AUC: {combined_auc:.4f} "
                      f"(Internal: {val_auc:.4f}, External: {external_auc:.4f})")
        else:
            external_auc = -1.0
            combined_auc = val_auc
            external_metrics = {
                'loss': -1.0, 'auc': -1.0, 'accuracy': -1.0, 
                'precision': -1.0, 'recall': -1.0, 'f1': -1.0
            }
        
        # --- Write Metrics to CSV --- #
        with open(csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch + 1,
                # Train metrics
                train_loss_epoch,
                train_auc,
                train_accuracy,
                train_precision,
                train_recall,
                train_f1,
                # Validation metrics
                val_loss_epoch,
                val_auc,
                val_accuracy,
                val_precision,
                val_recall,
                val_f1,
                # External test metrics
                external_metrics['auc'],
                external_metrics['accuracy'],
                external_metrics['f1'],
                # Combined metric
                combined_auc,
                # Learning rate
                current_lr
            ])
        
        # --- Update Scheduler --- #
        # Use combined AUC for scheduler and early stopping
        if scheduler is not None:
            scheduler.step(combined_auc)  # Note: Using combined AUC for scheduling
        
        # --- Save Best Model --- #
        if combined_auc > best_combined_auc:
            best_combined_auc = combined_auc
            best_val_auc = val_auc  # Store for return value
            
            # Calculate model weight checksum before saving
            model_checksum = sum(p.sum().item() for p in model.parameters())
            logger.info(f"Model weight checksum before saving: {model_checksum:.6f}")
            
            # Create filename with AUC values included
            auc_filename = f"best_model_fold{fold}_int{val_auc:.4f}_ext{external_auc:.4f}_comb{combined_auc:.4f}_ep{epoch+1}.pth"
            best_model_path = models_dir / auc_filename
            
            # Also create a standard name for loading in main script
            standard_filename = models_dir / f"best_model_fold{fold}.pth"
            
            # Save model checkpoint
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                'internal_val_auc': val_auc,
                'external_test_auc': external_auc,
                'combined_auc': combined_auc,
                'model_checksum': model_checksum  # Store checksum in checkpoint
            }, best_model_path)
            
            # Create a copy with the standard filename for compatibility
            try:
                import shutil
                shutil.copy2(best_model_path, standard_filename)
                logger.info(f"Saved new best model at epoch {epoch+1} with AUCs in filename: {auc_filename}")
                logger.info(f"Also created copy with standard name: {standard_filename.name}")
            except Exception as e:
                logger.warning(f"Failed to create standard filename copy: {e}")
            
            no_improve_count = 0
        else:
            no_improve_count += 1
            logger.info(f"No improvement in combined AUC for {no_improve_count} epochs.")
            
            if no_improve_count >= early_stopping_patience:
                logger.info(f"Early stopping triggered after {epoch+1} epochs.")
                break
                
    # --- Return Best Model and Metrics --- #
    logger.info(f"Training complete. Best combined AUC: {best_combined_auc:.4f} (internal: {best_val_auc:.4f})")
    if external_loader is not None:
        # Compute validation dataset checksum
        val_data_items = []
        for batch in val_loader:
            for i in range(len(batch['label'])):
                # Use a tuple of (patient_id, label) if possible
                # Create a default list with the same length as batch['label'] if 'patient_id' doesn't exist
                patient_ids = batch.get('patient_id', [None] * len(batch['label']))
                patient_id = patient_ids[i] if i < len(patient_ids) else None
                val_data_items.append((patient_id, batch['label'][i].item()))
        val_data_checksum = hash(tuple(sorted(val_data_items)))
        logger.info(f"Validation dataset checksum before final evaluation: {val_data_checksum}")
        
        # Find the latest best model file
        standard_model_path = models_dir / f"best_model_fold{fold}.pth"
        
        # Also look for AUC-specific models as backup
        import glob
        auc_model_pattern = str(models_dir / f"best_model_fold{fold}_*.pth")
        auc_model_files = sorted(glob.glob(auc_model_pattern), reverse=True)
        
        if auc_model_files and not standard_model_path.exists():
            logger.warning(f"Standard best model path {standard_model_path} not found, using latest AUC model: {auc_model_files[0]}")
            best_model_path = auc_model_files[0]
        else:
            best_model_path = standard_model_path
            
        logger.info(f"Loading best model from: {best_model_path}")
        
        # Load best model for final evaluation
        checkpoint = torch.load(best_model_path)
        
        # Log model metadata before loading
        logger.info(f"Model metadata - Epoch: {checkpoint.get('epoch')}, "
                  f"Internal AUC: {checkpoint.get('internal_val_auc', 'N/A')}, "
                  f"External AUC: {checkpoint.get('external_test_auc', 'N/A')}, "
                  f"Combined AUC: {checkpoint.get('combined_auc', 'N/A')}")
        
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Compute and compare model checksum after loading
        loaded_model_checksum = sum(p.sum().item() for p in model.parameters())
        orig_model_checksum = checkpoint.get('model_checksum', None)
        
        if orig_model_checksum:
            logger.info(f"Model checksums - Original: {orig_model_checksum:.6f}, After loading: {loaded_model_checksum:.6f}")
            checksum_match = np.isclose(orig_model_checksum, loaded_model_checksum)
            logger.info(f"Model checksum match: {checksum_match}")
            if not checksum_match:
                logger.warning("⚠️ MODEL CHECKSUM MISMATCH! Saved and loaded models differ! ⚠️")
        else:
            logger.info(f"Model checksum after loading: {loaded_model_checksum:.6f} (original not saved)")
        
        # Compute validation dataset checksum again
        val_data_items_final = []
        for batch in val_loader:
            for i in range(len(batch['label'])):
                # Fix the same issue here too
                patient_ids = batch.get('patient_id', [None] * len(batch['label']))
                patient_id = patient_ids[i] if i < len(patient_ids) else None
                val_data_items_final.append((patient_id, batch['label'][i].item()))
        val_data_checksum_final = hash(tuple(sorted(val_data_items_final)))
        
        logger.info(f"Validation dataset checksum after loading model: {val_data_checksum_final}")
        if val_data_checksum != val_data_checksum_final:
            logger.warning("⚠️ VALIDATION DATASET CHANGED! Before and after evaluations differ! ⚠️")
        
        # Evaluate on both sets
        logger.info("Running final evaluation on internal validation set...")
        val_metrics, val_pids, val_preds, val_gts = calculate_metrics(model, val_loader, criterion, device, num_classes)
        final_val_metrics = val_metrics # Store for return

        # Save validation predictions
        try:
            # Prepare data for DataFrame
            # Assuming binary classification: use prob of positive class (index 1)
            # Adjust if multi-class probabilities are needed
            val_pred_probs = [p[1] if len(p) > 1 else p[0] for p in val_preds] # Prob of class 1
            val_pred_classes = np.argmax(val_preds, axis=1) # Predicted class index

            preds_df = pd.DataFrame({
                'patient_id': val_pids,
                'ground_truth': val_gts,
                'pred_prob_class1': val_pred_probs,
                'pred_class': val_pred_classes
            })
            preds_csv_path = exp_dir / f"fold_{fold}_validation_predictions.csv"
            preds_df.to_csv(preds_csv_path, index=False)
            logger.info(f"Saved validation predictions for fold {fold} to {preds_csv_path}")
        except Exception as e:
            logger.error(f"Failed to save validation predictions for fold {fold}: {e}")

        if external_loader:
            logger.info("Running final evaluation on external test set...")
            # Updated call to receive preds, labels, and IDs (though not saved here)
            ext_metrics, _, _, _ = calculate_metrics(model, external_loader, criterion, device, num_classes)
            final_ext_metrics = ext_metrics # Store for return
        else:
             ext_metrics = {'auc': None, 'accuracy': None, 'f1': None} # Default if no external set

        logger.info(f"Final best model metrics:")
        logger.info(f"  Internal - AUC: {val_metrics['auc']:.4f}, Accuracy: {val_metrics['accuracy']:.4f}, F1: {val_metrics['f1']:.4f}")
        if external_loader:
            logger.info(f"  External - AUC: {ext_metrics['auc']:.4f}, Accuracy: {ext_metrics['accuracy']:.4f}, F1: {ext_metrics['f1']:.4f}")

    return {
        'path': str(best_model_path) if best_model_path else None, # Convert Path to string
        'val_auc': final_val_metrics.get('auc', best_val_auc), # Use metric from final eval or best during training
        'val_accuracy': final_val_metrics.get('accuracy'),
        'val_f1': final_val_metrics.get('f1'),
        'external_auc': final_ext_metrics.get('auc'),
        'external_accuracy': final_ext_metrics.get('accuracy'),
        'external_f1': final_ext_metrics.get('f1'),
        'combined_auc': best_combined_auc, # Keep the best combined AUC achieved during training
    }

def calculate_metrics(
    model: torch.nn.Module,
    data_loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    num_classes: int = 3
) -> Tuple[Dict[str, float], List[str], List[np.ndarray], List[int]]:
    """Calculate metrics for the given model and data loader.

    Args:
        model: Trained model
        data_loader: DataLoader for evaluation
        criterion: Loss function
        device: Device to run evaluation on
        num_classes: Number of classes

    Returns:
        A tuple containing:
         - Dictionary of metrics (loss, accuracy, auc, precision, recall, f1)
         - List of patient IDs
         - List of raw model outputs (probabilities as numpy arrays)
         - List of ground truth labels
    """
    logger = logging.getLogger(__name__)
    model.eval()

    loss_accum = 0.0
    all_preds = [] # Store raw outputs/probabilities
    all_labels = []
    all_patient_ids = [] # Store patient IDs

    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Calculating metrics"):
            t2_patches = batch['t2_patches'].to(device)
            adc_patches = batch['adc_patches'].to(device)
            patch_mask = batch['patch_mask'].to(device)
            labels = batch['label'].to(device)
            patient_ids = batch.get('patient_id', [None] * len(labels)) # Get patient IDs, default to None

            with autocast():
                outputs = model(t2_patches, adc_patches, patch_mask)
                loss = criterion(outputs, labels)

            loss_accum += loss.item() * t2_patches.size(0)
            # Convert outputs to float32 before storing
            # Calculate probabilities here
            batch_probs = torch.nn.functional.softmax(outputs.float(), dim=1).cpu().numpy()
            all_preds.extend(list(batch_probs)) # Store probs as list of arrays
            all_labels.extend(labels.cpu().numpy().tolist()) # Store labels as list
            all_patient_ids.extend(patient_ids) # Store patient IDs as list

    # Concatenate is not needed if we store lists directly
    # all_preds = np.concatenate(all_preds, axis=0) # Now a list of arrays
    # all_labels = np.concatenate(all_labels, axis=0) # Now a list

    # Convert lists back to numpy arrays for metric calculation
    all_labels_np = np.array(all_labels)
    all_probs_np = np.array(all_preds) # This is already probabilities

    # Calculate predicted classes from probabilities
    pred_classes = np.argmax(all_probs_np, axis=1)

    # Calculate metrics
    avg_loss = loss_accum / len(data_loader.dataset) if len(data_loader.dataset) > 0 else 0
    accuracy = accuracy_score(all_labels_np, pred_classes)

    # Calculate ROC AUC
    try:
        # For binary classification (2 classes), use the probability of the positive class
        if num_classes == 2:
            auc = roc_auc_score(all_labels_np, all_probs_np[:, 1])
        else:
            # Ensure all_probs_np has shape (n_samples, n_classes)
            if all_probs_np.ndim == 1: # Handle case where model might output single value
                 auc = 0.5 # Or handle error appropriately
                 logger.warning("Predictions seem 1D, cannot calculate multi-class AUC reliably. Assigning 0.5.")
            else:
                 auc = roc_auc_score(all_labels_np, all_probs_np, multi_class='ovr', average='macro')
    except ValueError as e:
        logger.warning(f"Could not calculate AUC: {e}. Assigning 0.5.")
        auc = 0.5

    # Calculate per-class metrics
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels_np, pred_classes, average='macro', zero_division=0) # Added zero_division=0

    # Per-class metrics (for detailed analysis)
    per_class_precision, per_class_recall, per_class_f1, _ = precision_recall_fscore_support(
        all_labels_np, pred_classes, average=None, zero_division=0) # Added zero_division=0

    metrics = {
        'loss': avg_loss,
        'accuracy': accuracy,
        'auc': auc,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }

    # Add per-class metrics
    if num_classes > 1 and len(per_class_precision) == num_classes: # Check length matches num_classes
        for i in range(num_classes):
            metrics[f'precision_class{i}'] = per_class_precision[i]
            metrics[f'recall_class{i}'] = per_class_recall[i]
            metrics[f'f1_class{i}'] = per_class_f1[i]
    else:
        logger.warning(f"Skipping per-class metrics calculation. Expected {num_classes} classes, but got {len(per_class_precision)} sets of metrics.")


    # Add confusion matrix as string representation for logging
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(all_labels_np, pred_classes)
    metrics['confusion_matrix'] = str(cm)

    # Return metrics dictionary and the collected lists
    return metrics, all_patient_ids, all_preds, all_labels # Return lists 