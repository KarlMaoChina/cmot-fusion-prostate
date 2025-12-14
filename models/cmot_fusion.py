"""Neural network definitions for CMOT-Fusion prostate MRI classification."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets import ResNet

class EncoderCNN(nn.Module):
    """3D CNN encoder for extracting feature embeddings from 3D patches."""
    
    def __init__(self, feature_scale=0.3, embedding_dim=256):
        """
        Args:
            feature_scale: Multiplier for the number of channels in ResNet blocks.
            embedding_dim: Dimension of the output embedding.
        """
        super().__init__()
        
        # Define ResNet block channel counts based on feature_scale
        block_inplanes = [
            int(64 * feature_scale),
            int(128 * feature_scale),
            int(256 * feature_scale),
            int(512 * feature_scale)
        ]

        # Base ResNet model configuration
        self.resnet = ResNet(
            block="basic",  # Use basic ResNet blocks
            layers=[2, 2, 2, 2],  # Number of blocks per layer (ResNet-18 style)
            block_inplanes=block_inplanes,
            spatial_dims=3,  # 3D convolutions
            n_input_channels=1,  # Grayscale input
            num_classes=embedding_dim  # Output embedding dimension
        )
        
        # Replace all ReLU layers with non-inplace versions
        self._replace_relu_layers(self.resnet)
        
    def _replace_relu_layers(self, module):
        """Recursively replace all inplace ReLU with non-inplace ReLU."""
        for name, child in module.named_children():
            if isinstance(child, nn.ReLU) and child.inplace:
                # Replace with non-inplace ReLU
                setattr(module, name, nn.ReLU(inplace=False))
            else:
                # Recursively process child modules
                self._replace_relu_layers(child)
        
    def forward(self, x):
        """
        Forward pass through the encoder.
        
        Args:
            x: Input patches (B, 1, D, H, W)
            
        Returns:
            Feature embeddings (B, embedding_dim)
        """
        # Ensure input is contiguous to avoid view issues
        return self.resnet(x.contiguous())

class CostNetwork(nn.Module):
    """MLP for computing the cost of transporting features between patch pairs."""
    
    def __init__(self, input_dim, hidden_dim=512, depth=2, dropout=0.3):
        """
        Args:
            input_dim: Input dimension (2 * embedding_dim).
            hidden_dim: Hidden layer dimension.
            depth: Number of hidden layers.
            dropout: Dropout probability.
        """
        super().__init__()
        
        layers = []
        # First layer: input_dim -> hidden_dim
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.ReLU(inplace=False))  # Changed to non-inplace ReLU
        layers.append(nn.Dropout(dropout))
        
        # Hidden layers: hidden_dim -> hidden_dim
        for _ in range(depth - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU(inplace=False))  # Changed to non-inplace ReLU
            layers.append(nn.Dropout(dropout))
        
        # Output layer: hidden_dim -> 1
        layers.append(nn.Linear(hidden_dim, 1))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        """
        Forward pass through the cost network.
        
        Args:
            x: Concatenated feature vectors [f_t2, f_adc] (B, 2 * embedding_dim)
            
        Returns:
            Cost values (B, 1)
        """
        # Add small epsilon to prevent numerical instability
        return self.network(x.contiguous())  # Using contiguous to avoid view issues

class SinkhornLayer(nn.Module):
    """Sinkhorn algorithm implementation for computing optimal transport plans."""
    
    def __init__(self, alpha=0.1, iterations=50, epsilon=1e-6):
        """
        Args:
            alpha: Entropic regularization weight.
            iterations: Number of Sinkhorn iterations.
            epsilon: Small value for numerical stability.
        """
        super().__init__()
        self.alpha = alpha
        self.iterations = iterations
        self.epsilon = epsilon
        
    def forward(self, cost_matrix, mask=None):
        """
        Compute the optimal transport plan using stabilized Sinkhorn algorithm.
        
        Args:
            cost_matrix: Cost matrix C (B, K, K)
            mask: Optional mask for constraints (B, K)
            
        Returns:
            transport_plan: Optimal transport plan P (B, K, K)
        """
        # Initialize cost matrix in the log domain for better stability
        log_mu = cost_matrix.new_zeros(cost_matrix.size(0), cost_matrix.size(1))
        log_nu = cost_matrix.new_zeros(cost_matrix.size(0), cost_matrix.size(1))
        
        if mask is not None:
            # Apply mask to marginals (uniform distribution over valid entries)
            valid_entries = mask.sum(dim=1, keepdim=True)
            log_mu = torch.where(mask > 0, -torch.log(valid_entries + self.epsilon), 
                                torch.finfo(cost_matrix.dtype).min)
            log_nu = log_mu.clone()
        else:
            # Uniform distribution when no mask
            K = cost_matrix.size(1)
            log_mu = -torch.log(torch.tensor(K, device=cost_matrix.device, 
                                             dtype=cost_matrix.dtype))
            log_nu = log_mu.clone()
        
        # Initialize dual variables
        u = cost_matrix.new_zeros(cost_matrix.size(0), cost_matrix.size(1))
        v = cost_matrix.new_zeros(cost_matrix.size(0), cost_matrix.size(1))
        
        # Scaled cost matrix (C/alpha)
        C = cost_matrix / self.alpha
        
        # Apply mask constraints if provided
        if mask is not None:
            # Create mask matrix to zero out entries outside masked regions
            mask_matrix = mask.unsqueeze(2) * mask.unsqueeze(1)
            # Use large values to block transport where mask is zero
            C = torch.where(mask_matrix > 0, C, 
                           torch.tensor(1e5, device=C.device, dtype=C.dtype))
        
        # Stabilized Sinkhorn iterations in log domain
        for _ in range(self.iterations):
            # u step: u ← u + log(μ) - log(exp(u) K exp(v))
            # First compute the inner log term efficiently avoiding overflow
            u_prev, v_prev = u, v
            
            # Compute log of row sum of exp(u_i + v_j - C_ij) for each batch
            log_K_v = torch.logsumexp(v.unsqueeze(1) - C, dim=2)
            u = log_mu - log_K_v
            
            # Compute log of column sum of exp(u_i + v_j - C_ij) for each batch
            log_K_u = torch.logsumexp(u.unsqueeze(2) - C, dim=1)
            v = log_nu - log_K_u
            
            # Clip values to prevent extreme gradients
            u = torch.clamp(u, min=-20, max=20)
            v = torch.clamp(v, min=-20, max=20)
            
            # Optional: Check convergence of dual variables
            # max_change = torch.max(torch.abs(u - u_prev)).item() + torch.max(torch.abs(v - v_prev)).item()
            # if max_change < 1e-5:
            #     break
        
        # Compute final transport plan P in numerically stable way
        # P_ij = exp(u_i + v_j - C_ij)
        log_P = u.unsqueeze(2) + v.unsqueeze(1) - C
        P = torch.exp(torch.clamp(log_P, min=-30, max=30))
        
        # Apply mask constraints if provided (again, to be sure)
        if mask is not None:
            P = P * mask_matrix
        
        # Make sure P is doubly-stochastic (row and column sum to 1)
        # This is a numerical correction step for any small errors
        row_sum = P.sum(dim=2, keepdim=True) + self.epsilon
        P = P / row_sum
        
        col_sum = P.sum(dim=1, keepdim=True) + self.epsilon
        P = P / col_sum
        
        return P

class CMOTFusion(nn.Module):
    """Cross-Modal Optimal Transport Fusion for prostate MRI classification."""
    
    def __init__(self, num_classes=3, embedding_dim=256, cost_network_depth=2, 
                 entropic_alpha=0.01, sinkhorn_iterations=30, feature_scale=0.3):
        """
        Args:
            num_classes: Number of output classes.
            embedding_dim: Dimension of patch embeddings.
            cost_network_depth: Number of hidden layers in the cost network.
            entropic_alpha: Entropic regularization weight for Sinkhorn.
            sinkhorn_iterations: Number of Sinkhorn iterations.
            feature_scale: Multiplier for the number of channels in ResNet blocks.
        """
        super().__init__()
        
        # Twin encoder networks (separate weights but same architecture)
        self.encoder_t2 = EncoderCNN(feature_scale, embedding_dim)
        self.encoder_adc = EncoderCNN(feature_scale, embedding_dim)
        
        # Cost network for computing pairwise costs
        self.cost_network = CostNetwork(
            input_dim=2 * embedding_dim,
            hidden_dim=512,
            depth=cost_network_depth,
            dropout=0.5  # Increased dropout for better regularization
        )
        
        # Sinkhorn layer for computing optimal transport plans
        # Using lower entropic_alpha (0.01) and fewer iterations (30) for stability
        self.sinkhorn = SinkhornLayer(
            alpha=entropic_alpha,
            iterations=sinkhorn_iterations,
            epsilon=1e-6  # Increased epsilon for numerical stability
        )
        
        # Add batch normalization for feature normalization before OT
        self.bn_t2 = nn.BatchNorm1d(embedding_dim)
        self.bn_adc = nn.BatchNorm1d(embedding_dim)
        
        # Add layer normalization for cost matrix computation stability
        self.ln_t2 = nn.LayerNorm(embedding_dim)
        self.ln_adc = nn.LayerNorm(embedding_dim)
        
        # Add Layer Normalization for the combined features before pooling
        self.ln_combined = nn.LayerNorm(embedding_dim)
        
        # Classification head
        self.classifier_head = nn.Sequential(
            nn.Linear(embedding_dim, 256),
            nn.ReLU(inplace=False),  # Changed to non-inplace ReLU
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
        # Store intermediate values for monitoring
        self.last_cost_matrix = None
        self.last_transport_plan = None
        
    def forward(self, t2_patches, adc_patches, mask=None):
        """
        Forward pass through the CMOT-Fusion model.
        
        Args:
            t2_patches: T2-weighted MRI patches (B, K, 1, D, H, W)
            adc_patches: ADC patches (B, K, 1, D, H, W)
            mask: Optional mask for patches (B, K)
            
        Returns:
            logits: Classification logits (B, num_classes)
        """
        batch_size, num_patches = t2_patches.shape[:2]
        
        # Reshape patches for batch processing through encoder
        t2_patches_flat = t2_patches.view(-1, *t2_patches.shape[2:])
        adc_patches_flat = adc_patches.view(-1, *adc_patches.shape[2:])
        
        # Extract feature embeddings
        f_t2 = self.encoder_t2(t2_patches_flat)  # (B*K, embedding_dim)
        f_adc = self.encoder_adc(adc_patches_flat)  # (B*K, embedding_dim)
        
        # Reshape embeddings
        f_t2 = f_t2.view(batch_size, num_patches, -1)  # (B, K, embedding_dim)
        f_adc = f_adc.view(batch_size, num_patches, -1)  # (B, K, embedding_dim)
        
        # Normalize features before OT (important for stability)
        f_t2_flat = f_t2.view(-1, f_t2.size(-1))
        f_adc_flat = f_adc.view(-1, f_adc.size(-1))
        
        f_t2_norm = self.bn_t2(f_t2_flat).view(batch_size, num_patches, -1)
        f_adc_norm = self.bn_adc(f_adc_flat).view(batch_size, num_patches, -1)
        
        # Scale features to have appropriate magnitude for OT
        f_t2_scaled = f_t2_norm * 0.1
        f_adc_scaled = f_adc_norm * 0.1
        
        # Apply layer normalization for cost matrix stability
        # This helps normalize each feature vector individually across dimensions
        # Which improves numerical stability when computing pairwise costs
        f_t2_ln = torch.stack([self.ln_t2(f_t2_scaled[b]) for b in range(batch_size)])
        f_adc_ln = torch.stack([self.ln_adc(f_adc_scaled[b]) for b in range(batch_size)])
        
        # Compute cost matrix
        # We need all pairwise costs between t2 and adc patches
        cost_matrix = torch.zeros(batch_size, num_patches, num_patches, device=t2_patches.device)
        
        for i in range(num_patches):
            for j in range(num_patches):
                # Concatenate t2 and adc features for each pair
                # Use the layer-normalized features for cost computation
                pair_features = torch.cat([
                    f_t2_ln[:, i, :],  # (B, embedding_dim)
                    f_adc_ln[:, j, :]  # (B, embedding_dim)
                ], dim=1)  # (B, 2*embedding_dim)
                
                # Compute cost for this pair
                cost = self.cost_network(pair_features)  # (B, 1)
                cost_matrix[:, i, j] = cost.squeeze(-1)
        
        # Monitor cost matrix before clamping (helpful for identifying sources of instability)
        self.pre_clamp_cost_matrix = cost_matrix.detach().clone()
        
        # Clip cost matrix for stability
        cost_matrix = torch.clamp(cost_matrix, min=-5.0, max=5.0)
        
        # Save cost matrix for monitoring
        self.last_cost_matrix = cost_matrix.detach().clone()
        
        # Compute optimal transport plan
        transport_plan = self.sinkhorn(cost_matrix, mask)  # (B, K, K)
        
        # Save transport plan for monitoring
        self.last_transport_plan = transport_plan.detach().clone()
        
        # Fuse features using barycentric projection (map normalized ADC features based on P)
        # Use f_adc_norm here as it corresponds to the normalized space used for cost/OT
        f_transported_adc = torch.bmm(transport_plan, f_adc_norm)  # (B, K, embedding_dim)
        
        # Combine Features: Add normalized T2 features to the transported ADC features
        f_combined = f_t2_norm + f_transported_adc # (B, K, embedding_dim)
        
        # Stabilize combined features using LayerNorm before aggregation
        # Apply LayerNorm per batch item across features
        f_combined_norm = torch.stack([self.ln_combined(f_combined[b]) for b in range(batch_size)]) # (B, K, embedding_dim)

        # Aggregate features (masked average pooling)
        if mask is not None:
            # Apply mask and compute masked average on normalized combined features
            mask = mask.unsqueeze(-1)  # (B, K, 1)
            f_combined_masked = f_combined_norm * mask
            aggregated_features = f_combined_masked.sum(dim=1) / (mask.sum(dim=1) + 1e-8)  # (B, embedding_dim)
        else:
            # Simple average pooling on normalized combined features
            aggregated_features = f_combined_norm.mean(dim=1)  # (B, embedding_dim)
        
        # Final classification
        logits = self.classifier_head(aggregated_features)  # (B, num_classes)
        
        return logits 