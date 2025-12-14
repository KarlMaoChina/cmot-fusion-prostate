"""Utilities for monitoring gradients, weights, and activations during training."""

import torch
import numpy as np
import logging
from collections import defaultdict
import matplotlib.pyplot as plt
from pathlib import Path

class GradientMonitor:
    """Monitor gradients, weights, activations, and other values during training."""
    
    def __init__(self, model, log_dir, threshold=5.0, activation_threshold=10.0):
        """
        Initialize the gradient monitor.
        
        Args:
            model: The PyTorch model to monitor
            log_dir: Directory to save visualizations and logs
            threshold: Threshold for logging large gradients/weights
            activation_threshold: Threshold for logging large activations
        """
        self.model = model
        self.log_dir = Path(log_dir)
        self.threshold = threshold
        self.activation_threshold = activation_threshold
        self.logger = logging.getLogger(__name__)
        
        # Create log directory
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Metrics storage
        self.stats = {
            'weight_norms': defaultdict(list),
            'grad_norms': defaultdict(list),
            'activation_norms': defaultdict(list),
            'cost_matrix_stats': [],
            'transport_plan_stats': [],
        }
        
        # We're not using hooks anymore to avoid in-place operation conflicts
        self.logger.info(f"GradientMonitor initialized with threshold={threshold} using manual tracking")
    
    def check_gradients(self):
        """Manually check gradients of the model's parameters after backward pass."""
        # Skip gradient check if no training is happening
        if not self.model.training:
            return
        
        # Track gradient and weight norms
        for name, parameter in self.model.named_parameters():
            # Skip parameters without gradients
            if parameter.grad is None:
                continue
                
            # Skip certain layers to reduce logging
            if name.startswith('encoder') and not any(s in name for s in ['bn', 'layer3', 'layer4']):
                continue
                
            # Create detached copies to avoid any in-place operations
            grad = parameter.grad.detach().clone()
            weight = parameter.detach().clone()
            
            # Check for NaN/Inf
            if torch.isnan(grad).any() or torch.isinf(grad).any():
                self.logger.error(f"NaN/Inf detected in gradient of {name}")
                
            # Check for large gradients
            max_grad = grad.abs().max().item()
            if max_grad > self.threshold:
                self.logger.warning(f"Large gradient detected in {name}: {max_grad:.4f}")
            
            # Store norm for tracking
            grad_norm = grad.norm().item()
            weight_norm = weight.norm().item()
            self.stats['grad_norms'][name].append(grad_norm)
            self.stats['weight_norms'][name].append(weight_norm)
    
    def check_cmot_values(self, cost_matrix, transport_plan):
        """
        Monitor cost matrix and transport plan values.
        
        Args:
            cost_matrix: Cost matrix from the model
            transport_plan: Transport plan from Sinkhorn
        """
        # Create detached copies to avoid any in-place operations
        cost_matrix = cost_matrix.detach().clone()
        transport_plan = transport_plan.detach().clone()
        
        # Cost matrix stats
        cm_stats = {
            'min': cost_matrix.min().item(),
            'max': cost_matrix.max().item(),
            'mean': cost_matrix.mean().item(),
            'std': cost_matrix.std().item(),
            'has_nan': torch.isnan(cost_matrix).any().item(),
            'has_inf': torch.isinf(cost_matrix).any().item(),
        }
        self.stats['cost_matrix_stats'].append(cm_stats)
        
        # Transport plan stats
        tp_stats = {
            'min': transport_plan.min().item(),
            'max': transport_plan.max().item(),
            'mean': transport_plan.mean().item(),
            'std': transport_plan.std().item(),
            'row_sum_min': transport_plan.sum(dim=2).min().item(),
            'row_sum_max': transport_plan.sum(dim=2).max().item(),
            'col_sum_min': transport_plan.sum(dim=1).min().item(),
            'col_sum_max': transport_plan.sum(dim=1).max().item(),
            'has_nan': torch.isnan(transport_plan).any().item(),
            'has_inf': torch.isinf(transport_plan).any().item(),
        }
        self.stats['transport_plan_stats'].append(tp_stats)
        
        # Log any issues
        if cm_stats['has_nan'] or cm_stats['has_inf']:
            self.logger.error(f"NaN/Inf detected in cost matrix: {cm_stats}")
        
        if tp_stats['has_nan'] or tp_stats['has_inf']:
            self.logger.error(f"NaN/Inf detected in transport plan: {tp_stats}")
        
        # Check for large deviations from doubly-stochastic property
        if abs(tp_stats['row_sum_max'] - 1.0) > 0.1 or abs(tp_stats['col_sum_max'] - 1.0) > 0.1:
            self.logger.warning(f"Transport plan not doubly-stochastic: {tp_stats}")
    
    def visualize(self, epoch, fold):
        """
        Create visualizations of monitored statistics.
        
        Args:
            epoch: Current epoch
            fold: Current fold
        """
        # Only visualize every 5 epochs or on the last epoch
        if isinstance(epoch, (int, float)) and epoch % 5 != 0 and epoch != 'final':
            return
            
        # Create folder for this epoch
        epoch_dir = self.log_dir / f"fold{fold}_epoch{epoch}"
        epoch_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. Plot weight norms
        self._plot_metric(self.stats['weight_norms'], 
                         epoch_dir / 'weight_norms.png', 
                         'Weight Norms', log_scale=True)
        
        # 2. Plot grad norms
        self._plot_metric(self.stats['grad_norms'], 
                         epoch_dir / 'grad_norms.png', 
                         'Gradient Norms', log_scale=True)
        
        # 4. Plot cost matrix stats
        if self.stats['cost_matrix_stats']:
            self._plot_cmot_stats(self.stats['cost_matrix_stats'], 
                                epoch_dir / 'cost_matrix_stats.png', 
                                'Cost Matrix Statistics')
        
        # 5. Plot transport plan stats
        if self.stats['transport_plan_stats']:
            self._plot_cmot_stats(self.stats['transport_plan_stats'], 
                                epoch_dir / 'transport_plan_stats.png', 
                                'Transport Plan Statistics')
        
        # 6. Create summary report
        self._create_summary_report(epoch_dir / 'summary.txt')
    
    def _plot_metric(self, data_dict, save_path, title, log_scale=False):
        """Plot a line chart of a metric for each layer."""
        plt.figure(figsize=(12, 8))
        
        # Sort by average value to identify problematic layers
        avg_values = [(name, np.mean(values)) for name, values in data_dict.items()]
        sorted_items = sorted(avg_values, key=lambda x: x[1], reverse=True)
        
        # Plot top 10 layers
        for name, _ in sorted_items[:10]:
            values = data_dict[name]
            plt.plot(range(len(values)), values, label=name)
        
        if log_scale and plt.gca().get_ylim()[1] > 100:
            plt.yscale('log')
            
        plt.title(title)
        plt.xlabel('Iteration')
        plt.ylabel('Norm Value')
        plt.legend()
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
    
    def _plot_cmot_stats(self, stats_list, save_path, title):
        """Plot statistics for cost matrix or transport plan."""
        # Extract metrics
        steps = range(len(stats_list))
        min_vals = [stats['min'] for stats in stats_list]
        max_vals = [stats['max'] for stats in stats_list]
        mean_vals = [stats['mean'] for stats in stats_list]
        std_vals = [stats['std'] for stats in stats_list]
        
        plt.figure(figsize=(12, 8))
        plt.plot(steps, min_vals, label='Min')
        plt.plot(steps, max_vals, label='Max')
        plt.plot(steps, mean_vals, label='Mean')
        plt.plot(steps, std_vals, label='Std')
        
        plt.title(title)
        plt.xlabel('Iteration')
        plt.ylabel('Value')
        plt.legend()
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
    
    def _create_summary_report(self, save_path):
        """Create a text summary of potential issues."""
        with open(save_path, 'w') as f:
            # Summary header
            f.write("GRADIENT MONITOR SUMMARY\n")
            f.write("=======================\n\n")
            
            # 1. Largest gradient norms
            f.write("TOP 5 LARGEST GRADIENT NORMS:\n")
            for name, values in sorted(
                self.stats['grad_norms'].items(), 
                key=lambda x: np.max(x[1]) if x[1] else 0, 
                reverse=True
            )[:5]:
                if values:
                    f.write(f"{name}: max={np.max(values):.4f}, mean={np.mean(values):.4f}\n")
            f.write("\n")
            
            # 2. Largest weight norms
            f.write("TOP 5 LARGEST WEIGHT NORMS:\n")
            for name, values in sorted(
                self.stats['weight_norms'].items(), 
                key=lambda x: np.max(x[1]) if x[1] else 0, 
                reverse=True
            )[:5]:
                if values:
                    f.write(f"{name}: max={np.max(values):.4f}, mean={np.mean(values):.4f}\n")
            f.write("\n")
            
            # 4. Cost matrix stats
            if self.stats['cost_matrix_stats']:
                f.write("COST MATRIX STATISTICS:\n")
                last_stats = self.stats['cost_matrix_stats'][-1]
                f.write(f"Last batch: min={last_stats['min']:.4f}, max={last_stats['max']:.4f}, ")
                f.write(f"mean={last_stats['mean']:.4f}, std={last_stats['std']:.4f}\n")
                
                # Check if there were any NaN/Inf values
                nan_count = sum(1 for stats in self.stats['cost_matrix_stats'] if stats['has_nan'])
                inf_count = sum(1 for stats in self.stats['cost_matrix_stats'] if stats['has_inf'])
                if nan_count or inf_count:
                    f.write(f"WARNING: {nan_count} batches had NaN values, {inf_count} had Inf values\n")
                f.write("\n")
            
            # 5. Transport plan stats
            if self.stats['transport_plan_stats']:
                f.write("TRANSPORT PLAN STATISTICS:\n")
                last_stats = self.stats['transport_plan_stats'][-1]
                f.write(f"Last batch: min={last_stats['min']:.4f}, max={last_stats['max']:.4f}, ")
                f.write(f"mean={last_stats['mean']:.4f}, std={last_stats['std']:.4f}\n")
                f.write(f"Row sums: min={last_stats['row_sum_min']:.4f}, max={last_stats['row_sum_max']:.4f}\n")
                f.write(f"Col sums: min={last_stats['col_sum_min']:.4f}, max={last_stats['col_sum_max']:.4f}\n")
                
                # Check if there were any NaN/Inf values
                nan_count = sum(1 for stats in self.stats['transport_plan_stats'] if stats['has_nan'])
                inf_count = sum(1 for stats in self.stats['transport_plan_stats'] if stats['has_inf'])
                if nan_count or inf_count:
                    f.write(f"WARNING: {nan_count} batches had NaN values, {inf_count} had Inf values\n")
                f.write("\n")
    
    def reset_stats(self):
        """Reset all stats for a new epoch."""
        self.stats = {
            'weight_norms': defaultdict(list),
            'grad_norms': defaultdict(list),
            'activation_norms': defaultdict(list),
            'cost_matrix_stats': [],
            'transport_plan_stats': [],
        }
    
    def close(self):
        """Clean up any resources."""
        pass 