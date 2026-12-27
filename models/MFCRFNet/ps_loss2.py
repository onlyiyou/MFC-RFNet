import torch
import torch.nn as nn
import torch.nn.functional as F

class RainfallPSLoss(nn.Module):
    """
    Patch-wise Structural Loss for Rainfall Prediction
    Inputs have shape [B, T, H, W].
    """
    def __init__(self, temporal_patch_size=4, spatial_patch_size=8, 
                 temporal_stride=2, spatial_stride=4, 
                 adaptive_patching=True, lambda_temporal=1.0, lambda_spatial=1.0):
        super().__init__()
        self.temporal_patch_size = temporal_patch_size
        self.spatial_patch_size = spatial_patch_size
        self.temporal_stride = temporal_stride
        self.spatial_stride = spatial_stride
        self.adaptive_patching = adaptive_patching
        self.lambda_temporal = lambda_temporal
        self.lambda_spatial = lambda_spatial
        self.kl_loss = nn.KLDivLoss(reduction='none')
        
    def fourier_based_temporal_patching(self, x):
        """
        Select a temporal patch size from the dominant Fourier frequency.
        x: [B, T, H, W]
        """
        B, T, H, W = x.shape
        
        # Average spatially before analyzing temporal frequencies.
        x_temporal = x.mean(dim=(2, 3))  # [B, T]
        
        if torch.isnan(x_temporal).any() or torch.isinf(x_temporal).any():
            temporal_patch_len = min(self.temporal_patch_size, T//2)
            temporal_stride = max(temporal_patch_len // 2, 1)
            return temporal_patch_len, temporal_stride
            
        x_fft = torch.fft.rfft(x_temporal, dim=1)  # [B, T//2+1]
        frequency_magnitude = torch.abs(x_fft).mean(0)  # [T//2+1]
        frequency_magnitude[0] = 0.0
        
        if frequency_magnitude.sum() > 0:
            top_index = torch.argmax(frequency_magnitude)
            period = max(T // max(top_index.item(), 1), 2)
            temporal_patch_len = min(period // 2, self.temporal_patch_size, T//2)
            temporal_stride = max(temporal_patch_len // 2, 1)
        else:
            temporal_patch_len = min(self.temporal_patch_size, T//2)
            temporal_stride = max(temporal_patch_len // 2, 1)
            
        return temporal_patch_len, temporal_stride
    
    def create_temporal_patches(self, x, patch_len, stride):
        """
        Extract overlapping temporal patches.
        x: [B, T, H, W] -> patches: [B, num_patches, patch_len, H, W]
        """
        B, T, H, W = x.shape
        num_patches = (T - patch_len) // stride + 1
        
        patches = []
        for i in range(num_patches):
            start_idx = i * stride
            end_idx = start_idx + patch_len
            patch = x[:, start_idx:end_idx, :, :]  # [B, patch_len, H, W]
            patches.append(patch)
        
        patches = torch.stack(patches, dim=1)  # [B, num_patches, patch_len, H, W]
        return patches
    
    def create_spatial_patches(self, x, patch_size, stride):
        """
        Extract overlapping spatial patches.
        x: [B, T, H, W] -> patches: [B, T, num_patches_h, num_patches_w, patch_size, patch_size]
        """
        B, T, H, W = x.shape
        
        patch_size = min(patch_size, H, W)
        stride = min(stride, patch_size)
        
        num_patches_h = (H - patch_size) // stride + 1
        num_patches_w = (W - patch_size) // stride + 1
        
        patches = x.unfold(2, patch_size, stride).unfold(3, patch_size, stride)
        # [B, T, num_patches_h, num_patches_w, patch_size, patch_size]
        patches = patches.contiguous().view(B, T, num_patches_h, num_patches_w, patch_size, patch_size)
        
        return patches
    
    def calculate_patch_statistics(self, patches):
        """
        Compute the mean and variance of each patch.
        """
        patch_mean = torch.mean(patches, dim=-1, keepdim=True)
        if patches.dim() > patch_mean.dim():
            patch_mean = torch.mean(patches, dim=(-2, -1), keepdim=True)
        
        if patches.dim() > patch_mean.dim():
            patch_var = torch.var(patches.view(*patches.shape[:-2], -1), dim=-1, keepdim=True, unbiased=False)
        else:
            patch_var = torch.var(patches, dim=-1, keepdim=True, unbiased=False)
        
        patch_std = torch.sqrt(torch.clamp(patch_var, min=1e-8))
        
        return patch_mean, patch_var, patch_std
    
    def temporal_structural_loss(self, true_patches, pred_patches):
        """
        Measure structural differences across time.
        patches: [B, num_patches, patch_len, H, W]
        """
        B, num_patches, patch_len, H, W = true_patches.shape
        true_flat = true_patches.view(B, num_patches, patch_len, -1)  # [B, num_patches, patch_len, H*W]
        pred_flat = pred_patches.view(B, num_patches, patch_len, -1)
        
        true_mean = torch.mean(true_flat, dim=2, keepdim=True)  # [B, num_patches, 1, H*W]
        pred_mean = torch.mean(pred_flat, dim=2, keepdim=True)
        
        true_var = torch.var(true_flat, dim=2, keepdim=True, unbiased=False)
        pred_var = torch.var(pred_flat, dim=2, keepdim=True, unbiased=False)
        true_std = torch.sqrt(torch.clamp(true_var, min=1e-8))
        pred_std = torch.sqrt(torch.clamp(pred_var, min=1e-8))
        
        true_centered = true_flat - true_mean
        pred_centered = pred_flat - pred_mean
        covariance = torch.mean(true_centered * pred_centered, dim=2, keepdim=True)
        
        correlation = (covariance + 1e-8) / (true_std * pred_std + 1e-8)
        correlation = torch.clamp(correlation, -1.0 + 1e-6, 1.0 - 1e-6)
        corr_loss = (1.0 - correlation).mean()
        
        true_flat_clipped = torch.clamp(true_flat, -10, 10)
        pred_flat_clipped = torch.clamp(pred_flat, -10, 10)
        
        true_softmax = torch.softmax(true_flat_clipped, dim=2)
        pred_log_softmax = torch.log_softmax(pred_flat_clipped, dim=2)
        
        true_softmax = torch.clamp(true_softmax, min=1e-8)
        
        var_loss = self.kl_loss(pred_log_softmax, true_softmax).sum(dim=2).mean()
        var_loss = torch.clamp(var_loss, max=100.0)
        
        mean_loss = torch.abs(true_mean - pred_mean).mean()
        
        return corr_loss, var_loss, mean_loss
    
    def spatial_structural_loss(self, true_patches, pred_patches):
        """
        Measure structural differences within spatial patches.
        patches: [B, T, num_patches_h, num_patches_w, patch_size, patch_size]
        """
        B, T, nh, nw, ps1, ps2 = true_patches.shape
        true_flat = true_patches.view(B, T, nh, nw, -1)  # [B, T, nh, nw, ps1*ps2]
        pred_flat = pred_patches.view(B, T, nh, nw, -1)
        
        true_mean = torch.mean(true_flat, dim=-1, keepdim=True)
        pred_mean = torch.mean(pred_flat, dim=-1, keepdim=True)
        
        true_var = torch.var(true_flat, dim=-1, keepdim=True, unbiased=False)
        pred_var = torch.var(pred_flat, dim=-1, keepdim=True, unbiased=False)
        true_std = torch.sqrt(torch.clamp(true_var, min=1e-8))
        pred_std = torch.sqrt(torch.clamp(pred_var, min=1e-8))
        
        true_centered = true_flat - true_mean
        pred_centered = pred_flat - pred_mean
        covariance = torch.mean(true_centered * pred_centered, dim=-1, keepdim=True)
        
        correlation = (covariance + 1e-8) / (true_std * pred_std + 1e-8)
        correlation = torch.clamp(correlation, -1.0 + 1e-6, 1.0 - 1e-6)
        corr_loss = (1.0 - correlation).mean()
        
        true_flat_clipped = torch.clamp(true_flat, -10, 10)
        pred_flat_clipped = torch.clamp(pred_flat, -10, 10)
        
        true_softmax = torch.softmax(true_flat_clipped, dim=-1)
        pred_log_softmax = torch.log_softmax(pred_flat_clipped, dim=-1)
        
        true_softmax = torch.clamp(true_softmax, min=1e-8)
        
        var_loss = self.kl_loss(pred_log_softmax, true_softmax).sum(dim=-1).mean()
        var_loss = torch.clamp(var_loss, max=100.0)
        
        mean_loss = torch.abs(true_mean - pred_mean).mean()
        
        return corr_loss, var_loss, mean_loss
    
    def gradient_based_weighting(self, losses, model_params):
        """
        Balance the loss components using their gradient norms.
        """
        corr_loss, var_loss, mean_loss = losses
        
        if model_params is None:
            return torch.tensor(1.0, device=corr_loss.device), torch.tensor(1.0, device=corr_loss.device), torch.tensor(1.0, device=corr_loss.device)
        
        try:
            corr_grad = torch.autograd.grad(corr_loss, model_params, 
                                          retain_graph=True, create_graph=False)[0]
            var_grad = torch.autograd.grad(var_loss, model_params, 
                                         retain_graph=True, create_graph=False)[0]
            mean_grad = torch.autograd.grad(mean_loss, model_params, 
                                          retain_graph=True, create_graph=False)[0]
            
            corr_norm = torch.clamp(corr_grad.norm().detach(), min=1e-8)
            var_norm = torch.clamp(var_grad.norm().detach(), min=1e-8)
            mean_norm = torch.clamp(mean_grad.norm().detach(), min=1e-8)
            
            avg_norm = (corr_norm + var_norm + mean_norm) / 3.0
            
            alpha = torch.clamp(avg_norm / corr_norm, 0.1, 10.0)
            beta = torch.clamp(avg_norm / var_norm, 0.1, 10.0)
            gamma = torch.clamp(avg_norm / mean_norm, 0.1, 10.0)
            
            return alpha, beta, gamma
            
        except Exception:
            return torch.tensor(1.0, device=corr_loss.device), torch.tensor(1.0, device=corr_loss.device), torch.tensor(1.0, device=corr_loss.device)
    
    def forward(self, true, pred, model_params=None):
        """
        Compute temporal and spatial losses.
        true, pred: [B, T, H, W]
        Pass model_params to enable gradient-based weighting.
        """
        B, T, H, W = true.shape
        
        if torch.isnan(true).any() or torch.isnan(pred).any() or torch.isinf(true).any() or torch.isinf(pred).any():
            device = true.device
            return {
                'total_loss': torch.tensor(0.0, device=device, requires_grad=True),
                'temporal_loss': torch.tensor(0.0, device=device),
                'spatial_loss': torch.tensor(0.0, device=device),
                'temporal_components': (torch.tensor(0.0, device=device), torch.tensor(0.0, device=device), torch.tensor(0.0, device=device)),
                'spatial_components': (torch.tensor(0.0, device=device), torch.tensor(0.0, device=device), torch.tensor(0.0, device=device)),
                'temporal_weights': (torch.tensor(1.0, device=device), torch.tensor(1.0, device=device), torch.tensor(1.0, device=device)),
                'spatial_weights': (torch.tensor(1.0, device=device), torch.tensor(1.0, device=device), torch.tensor(1.0, device=device))
            }
        
        if self.adaptive_patching:
            temporal_patch_len, temporal_stride = self.fourier_based_temporal_patching(true)
        else:
            temporal_patch_len = self.temporal_patch_size
            temporal_stride = self.temporal_stride
        
        true_temporal_patches = self.create_temporal_patches(true, temporal_patch_len, temporal_stride)
        pred_temporal_patches = self.create_temporal_patches(pred, temporal_patch_len, temporal_stride)
        
        temporal_losses = self.temporal_structural_loss(true_temporal_patches, pred_temporal_patches)
        
        true_spatial_patches = self.create_spatial_patches(true, self.spatial_patch_size, self.spatial_stride)
        pred_spatial_patches = self.create_spatial_patches(pred, self.spatial_patch_size, self.spatial_stride)
        
        spatial_losses = self.spatial_structural_loss(true_spatial_patches, pred_spatial_patches)
        
        temporal_weights = self.gradient_based_weighting(temporal_losses, model_params)
        temporal_ps_loss = (temporal_weights[0] * temporal_losses[0] + 
                           temporal_weights[1] * temporal_losses[1] + 
                           temporal_weights[2] * temporal_losses[2])
        
        spatial_weights = self.gradient_based_weighting(spatial_losses, model_params)
        spatial_ps_loss = (spatial_weights[0] * spatial_losses[0] + 
                          spatial_weights[1] * spatial_losses[1] + 
                          spatial_weights[2] * spatial_losses[2])
        
        total_loss = (self.lambda_temporal * temporal_ps_loss + 
                     self.lambda_spatial * spatial_ps_loss)
        
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            total_loss = torch.tensor(0.0, device=true.device, requires_grad=True)
            
        # return {
        #     'total_loss': total_loss,
        #     'temporal_loss': temporal_ps_loss,
        #     'spatial_loss': spatial_ps_loss,
        #     'temporal_components': temporal_losses,
        #     'spatial_components': spatial_losses,
        #     'temporal_weights': temporal_weights,
        #     'spatial_weights': spatial_weights
        # }

        return total_loss

def example_usage_T9_288():
    """Evaluate the loss on nine 288 x 288 rainfall frames."""
    
    rainfall_loss = RainfallPSLoss(
        temporal_patch_size=3,
        spatial_patch_size=24,
        temporal_stride=2,
        spatial_stride=12,
        adaptive_patching=True,
        lambda_temporal=1.0,
        lambda_spatial=1.0
    )
    
    batch_size, time_steps, height, width = 2, 9, 288, 288
    true_rainfall = torch.randn(batch_size, time_steps, height, width)
    pred_rainfall = torch.randn(batch_size, time_steps, height, width)
    
    print(f"Input shape: {true_rainfall.shape}")
    print(f"Patch counts for nine frames")
    print(f"  - Temporal patches: {(time_steps - 3) // 2 + 1} (expected 4)")
    print(f"  - Spatial patches: {((288 - 24) // 12 + 1) ** 2} (expected 529)")
    print(f"  - Total patch pairs: 4 x 529 = 2,116")
    
    loss_dict = rainfall_loss(true_rainfall, pred_rainfall, model_params=None)
    
    print(f"\nLoss components")
    print(f"  - Total Loss: {loss_dict['total_loss'].item():.4f}")
    print(f"  - Temporal Loss: {loss_dict['temporal_loss'].item():.4f}")
    print(f"  - Spatial Loss: {loss_dict['spatial_loss'].item():.4f}")
    
    return loss_dict




# example_usage_T9_288()