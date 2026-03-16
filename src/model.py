"""
CRN (Convolutional Recurrent Network) for Speech Enhancement.

Why CRN instead of U-Net (which we used in Project 1)?

1. TEMPORAL MODELING: Speech is inherently sequential. U-Net uses 2D convolutions 
   that treat time frames independently. CRN adds a GRU layer between encoder 
   and decoder that captures temporal dependencies — how speech evolves over time.

2. CAUSAL PROCESSING: For real-time applications (Bose headphones), we can only 
   use current and past frames — no future look-ahead.

3. SMALLER FOOTPRINT: For single-speaker enhancement, CRN achieves comparable 
   quality to U-Net with fewer parameters.

Two versions:
    - Teacher (CRN-Large): ~3M params — trains well, good quality
    - Student (CRN-Tiny): ~200K params — compressed for edge deployment
"""

import torch
import torch.nn as nn
from typing import List


class EncoderBlock(nn.Module):
    """
    Encoder block: Conv2d → BatchNorm → PReLU
    Downsamples frequency by 2x via stride=(1,2).
    Time dimension is preserved (stride=1 in time).
    """
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=(1, 3), stride=(1, 2), padding=(0, 1)),
            nn.BatchNorm2d(out_ch),
            nn.PReLU(),
        )
    
    def forward(self, x):
        return self.block(x)


class DecoderBlock(nn.Module):
    """
    Decoder block: ConvTranspose2d → BatchNorm → PReLU
    Upsamples frequency by 2x.
    """
    def __init__(self, in_ch: int, out_ch: int, is_last: bool = False):
        super().__init__()
        layers = [
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=(1, 3), stride=(1, 2),
                               padding=(0, 1), output_padding=(0, 1)),
        ]
        if not is_last:
            layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.PReLU())
        self.block = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.block(x)


class CRN(nn.Module):
    """
    Convolutional Recurrent Network for speech enhancement.
    
    Architecture:
        Encoder (Conv2d stack, downsamples freq) 
        → GRU (temporal modeling across time frames)
        → Decoder (ConvTranspose2d, upsamples freq) 
        → Sigmoid mask
    
    Skip connections from encoder to decoder preserve spectral detail.
    """
    
    def __init__(
        self,
        encoder_channels: List[int] = [16, 32, 64, 128],
        gru_hidden: int = 256,
        gru_layers: int = 2,
        n_fft: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder_channels = encoder_channels
        n_freq = n_fft // 2 + 1  # 257
        
        # ============ ENCODER ============
        enc_blocks = []
        in_ch = 1
        for out_ch in encoder_channels:
            enc_blocks.append(EncoderBlock(in_ch, out_ch))
            in_ch = out_ch
        self.encoder = nn.ModuleList(enc_blocks)
        
        # Compute actual frequency size after encoder by running dummy
        dummy = torch.randn(1, 1, n_freq, 4)
        with torch.no_grad():
            for enc in self.encoder:
                dummy = enc(dummy)
        self.freq_compressed = dummy.shape[2]
        
        # ============ GRU ============
        gru_input = encoder_channels[-1] * self.freq_compressed
        self.gru = nn.GRU(
            input_size=gru_input,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            dropout=dropout if gru_layers > 1 else 0.0,
            bidirectional=False,  # Causal: unidirectional only
        )
        self.gru_proj = nn.Linear(gru_hidden, gru_input)
        
        # ============ DECODER ============
        dec_channels = list(reversed(encoder_channels))
        dec_blocks = []
        for i in range(len(dec_channels)):
            in_c = dec_channels[i]
            if i < len(dec_channels) - 1:
                out_c = dec_channels[i + 1]
                dec_blocks.append(DecoderBlock(in_c, out_c, is_last=False))
            else:
                dec_blocks.append(DecoderBlock(in_c, 1, is_last=True))
        self.decoder = nn.ModuleList(dec_blocks)
        
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, 1, freq, time) — normalized magnitude spectrogram
        Returns:
            mask: (batch, 1, freq, time) — values in [0, 1]
        """
        orig_freq = x.shape[2]
        orig_time = x.shape[3]
        
        # Encode — downsample frequency, preserve time
        skip_connections = []
        out = x
        for enc in self.encoder:
            out = enc(out)
            skip_connections.append(out)
        
        # GRU — process across time dimension
        # Reshape: (B, C, F, T) → (B, T, C*F)
        B, C, F, T = out.shape
        gru_in = out.permute(0, 3, 1, 2).reshape(B, T, C * F)
        gru_out, _ = self.gru(gru_in)
        gru_out = self.gru_proj(gru_out)
        # Reshape back: (B, T, C*F) → (B, C, F, T)
        out = gru_out.reshape(B, T, C, F).permute(0, 2, 3, 1)
        
        # Decode with skip connections
        for i, dec in enumerate(self.decoder):
            skip_idx = len(skip_connections) - 1 - i
            if skip_idx >= 0 and out.shape == skip_connections[skip_idx].shape:
                out = out + skip_connections[skip_idx]
            out = dec(out)
        
        # Trim to match original dimensions
        out = out[:, :, :orig_freq, :orig_time]
        
        return self.sigmoid(out)
    
    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_model_size_mb(self) -> float:
        param_size = sum(p.nelement() * p.element_size() for p in self.parameters())
        buffer_size = sum(b.nelement() * b.element_size() for b in self.buffers())
        return (param_size + buffer_size) / (1024 * 1024)


def create_teacher(n_fft: int = 512, config: dict = None) -> CRN:
    """Create the large teacher model."""
    if config:
        return CRN(encoder_channels=config.get('encoder_channels', [16, 32, 64, 128]),
                    gru_hidden=config.get('gru_hidden', 256), gru_layers=config.get('gru_layers', 2),
                    n_fft=n_fft, dropout=config.get('dropout', 0.1))
    return CRN(encoder_channels=[16, 32, 64, 128], gru_hidden=256, gru_layers=2, n_fft=n_fft)


def create_student(n_fft: int = 512, config: dict = None) -> CRN:
    """Create the small student model for edge deployment."""
    if config:
        return CRN(encoder_channels=config.get('encoder_channels', [8, 16, 32]),
                    gru_hidden=config.get('gru_hidden', 64), gru_layers=config.get('gru_layers', 1),
                    n_fft=n_fft, dropout=config.get('dropout', 0.0))
    return CRN(encoder_channels=[8, 16, 32], gru_hidden=64, gru_layers=1, n_fft=n_fft, dropout=0.0)


if __name__ == "__main__":
    print("=" * 50)
    print("Teacher Model (CRN-Large)")
    print("=" * 50)
    teacher = create_teacher()
    print(f"Parameters: {teacher.count_parameters():,}")
    print(f"Size: {teacher.get_model_size_mb():.2f} MB")
    
    dummy = torch.randn(2, 1, 257, 126)
    with torch.no_grad():
        mask = teacher(dummy)
    print(f"Input:  {dummy.shape}")
    print(f"Output: {mask.shape}")
    print(f"Mask range: [{mask.min():.4f}, {mask.max():.4f}]")
    
    print(f"\n{'=' * 50}")
    print("Student Model (CRN-Tiny)")
    print("=" * 50)
    student = create_student()
    print(f"Parameters: {student.count_parameters():,}")
    print(f"Size: {student.get_model_size_mb():.2f} MB")
    
    with torch.no_grad():
        mask_s = student(dummy)
    print(f"Input:  {dummy.shape}")
    print(f"Output: {mask_s.shape}")
    print(f"Mask range: [{mask_s.min():.4f}, {mask_s.max():.4f}]")
    
    print(f"\nCompression ratio: {teacher.count_parameters() / student.count_parameters():.1f}x")