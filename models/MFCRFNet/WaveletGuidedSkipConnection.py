import torch
import torch.nn as nn
import torch.nn.functional as F
import pywt
import numpy as np


class WaveletGuidedSkipConnection(nn.Module):
    """
    Fuse skip features using wavelet guidance from the conditioning encoder.
    
    Args:
        in_channels: Number of channels in each feature map.
        wavelet_type: PyWavelets wavelet name, such as db4, haar, or bior2.2.
        reduction_ratio: Channel reduction factor for attention.
    """
    
    def __init__(self, in_channels, wavelet_type='db4', reduction_ratio=8):
        super(WaveletGuidedSkipConnection, self).__init__()
        
        self.in_channels = in_channels
        self.wavelet_type = wavelet_type
        
        self.wavelet_processor = WaveletProcessor(in_channels, wavelet_type)
        
        self.condition_attention = ConditionGuidedAttention(
            in_channels, reduction_ratio
        )
        
        self.fusion_net = FeatureFusionNet(in_channels)
        
        self.output_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, 1, 1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, encoder_feat, decoder_feat, condition_feat):
        """
        Args:
            encoder_feat: Encoder features [B, C, H, W].
            decoder_feat: Decoder features [B, C, H, W].
            condition_feat: Conditioning features [B, C, H, W].
        
        Returns:
            Fused features [B, C, H, W].
        """
        B, C, H, W = encoder_feat.shape
        
        wavelet_guidance = self.wavelet_processor(condition_feat)
        
        attention_weights = self.condition_attention(
            encoder_feat, decoder_feat, wavelet_guidance
        )
        
        fused_feat = self.fusion_net(
            encoder_feat, decoder_feat, attention_weights
        )
        
        output = self.output_conv(fused_feat)
        
        return output


class WaveletProcessor(nn.Module):
    """Generate guidance from low- and high-frequency wavelet coefficients."""
    
    def __init__(self, channels, wavelet_type='db4'):
        super(WaveletProcessor, self).__init__()
        
        self.wavelet_type = wavelet_type
        self.channels = channels
        
        self.low_freq_conv = nn.Sequential(
            nn.Conv2d(channels, channels//2, 3, 1, 1),
            nn.BatchNorm2d(channels//2),
            nn.ReLU(inplace=True)
        )
        
        self.high_freq_conv = nn.Sequential(
            nn.Conv2d(channels*3, channels//2, 3, 1, 1),
            nn.BatchNorm2d(channels//2),
            nn.ReLU(inplace=True)
        )
        
        self.wavelet_fusion = nn.Sequential(
            nn.Conv2d(channels, channels, 1, 1, 0),
            nn.BatchNorm2d(channels),
            nn.Sigmoid()
        )
    
    def dwt_2d(self, x):
        """Compute the four 2D wavelet subbands for each batch and channel."""
        B, C, H, W = x.shape
        
        x_np = x.detach().cpu().numpy()
        
        coeffs_list = []
        
        for b in range(B):
            batch_coeffs = []
            for c in range(C):
                coeffs = pywt.dwt2(x_np[b, c], self.wavelet_type, mode='periodization')
                batch_coeffs.append(coeffs)
            coeffs_list.append(batch_coeffs)
        
        LL_list, (LH_list, HL_list, HH_list) = [], ([], [], [])
        
        for b in range(B):
            LL_batch, LH_batch, HL_batch, HH_batch = [], [], [], []
            for c in range(C):
                LL, (LH, HL, HH) = coeffs_list[b][c]
                LL_batch.append(LL)
                LH_batch.append(LH)
                HL_batch.append(HL)
                HH_batch.append(HH)
            
            LL_list.append(np.stack(LL_batch, axis=0))
            LH_list.append(np.stack(LH_batch, axis=0))
            HL_list.append(np.stack(HL_batch, axis=0))
            HH_list.append(np.stack(HH_batch, axis=0))
        
        device = x.device
        LL = torch.tensor(np.stack(LL_list, axis=0), dtype=x.dtype, device=device)
        LH = torch.tensor(np.stack(LH_list, axis=0), dtype=x.dtype, device=device)
        HL = torch.tensor(np.stack(HL_list, axis=0), dtype=x.dtype, device=device)
        HH = torch.tensor(np.stack(HH_list, axis=0), dtype=x.dtype, device=device)
        
        return LL, LH, HL, HH
    
    def forward(self, condition_feat):
        """
        Derive guidance weights at the original feature resolution.
        """
        LL, LH, HL, HH = self.dwt_2d(condition_feat)
        
        low_freq_feat = self.low_freq_conv(LL)
        
        high_freq_combined = torch.cat([LH, HL, HH], dim=1)
        high_freq_feat = self.high_freq_conv(high_freq_combined)
        
        _, _, H, W = condition_feat.shape
        low_freq_feat = F.interpolate(low_freq_feat, size=(H, W), mode='bilinear', align_corners=False)
        high_freq_feat = F.interpolate(high_freq_feat, size=(H, W), mode='bilinear', align_corners=False)
        
        wavelet_feat = torch.cat([low_freq_feat, high_freq_feat], dim=1)
        guidance_weights = self.wavelet_fusion(wavelet_feat)
        
        return guidance_weights


class ConditionGuidedAttention(nn.Module):
    """Compute attention from encoder, decoder, and wavelet features."""
    
    def __init__(self, channels, reduction_ratio=8):
        super(ConditionGuidedAttention, self).__init__()
        
        reduced_channels = max(channels // reduction_ratio, 1)
        
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(channels * 3, reduced_channels, 1, 1, 0),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced_channels, 1, 1, 1, 0),
            nn.Sigmoid()
        )
        
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 3, reduced_channels, 1, 1, 0),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced_channels, channels, 1, 1, 0),
            nn.Sigmoid()
        )
        
        self.wavelet_weight_gen = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.BatchNorm2d(channels),
            nn.Sigmoid()
        )
    
    def forward(self, encoder_feat, decoder_feat, wavelet_guidance):
        """
        Return spatial, channel, and wavelet attention weights.
        """
        combined_feat = torch.cat([encoder_feat, decoder_feat, wavelet_guidance], dim=1)
        
        spatial_attn = self.spatial_attention(combined_feat)
        
        channel_attn = self.channel_attention(combined_feat)
        
        wavelet_weights = self.wavelet_weight_gen(wavelet_guidance)
        
        return {
            'spatial': spatial_attn,
            'channel': channel_attn,
            'wavelet': wavelet_weights
        }


class FeatureFusionNet(nn.Module):
    """Combine attended encoder and decoder features."""
    
    def __init__(self, channels):
        super(FeatureFusionNet, self).__init__()
        
        self.encoder_proc = nn.Conv2d(channels, channels, 3, 1, 1)
        
        self.decoder_proc = nn.Conv2d(channels, channels, 3, 1, 1)
        
        self.fusion_weights = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, 1, 0),
            nn.Sigmoid()
        )
        
        self.final_fusion = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, 1, 1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, encoder_feat, decoder_feat, attention_weights):
        """
        Fuse features using a learned mixing weight at each location.
        """
        enc_weighted = encoder_feat * attention_weights['spatial'] * attention_weights['channel']
        dec_weighted = decoder_feat * attention_weights['wavelet']
        
        enc_processed = self.encoder_proc(enc_weighted)
        dec_processed = self.decoder_proc(dec_weighted)
        
        fusion_input = torch.cat([enc_processed, dec_processed], dim=1)
        adaptive_weights = self.fusion_weights(fusion_input)
        
        fused = enc_processed * adaptive_weights + dec_processed * (1 - adaptive_weights)
        
        final_input = torch.cat([fused, encoder_feat], dim=1)
        output = self.final_fusion(final_input)
        
        return output


if __name__ == "__main__":
    skip_connection = WaveletGuidedSkipConnection(in_channels=64)
    
    B, C, H, W = 2, 64, 128, 128
    encoder_feat = torch.randn(B, C, H, W)
    decoder_feat = torch.randn(B, C, H, W) 
    condition_feat = torch.randn(B, C, H, W)
    
    output = skip_connection(encoder_feat, decoder_feat, condition_feat)
    
    print(f"Input shape: {encoder_feat.shape}")
    print(f"Output shape: {output.shape}")
    print("Parameter count:", sum(p.numel() for p in skip_connection.parameters()))