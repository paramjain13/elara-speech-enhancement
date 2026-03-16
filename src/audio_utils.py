"""
Audio utility functions for Elara speech enhancement.
Handles waveform ↔ spectrogram conversion and audio I/O.
"""

import torch
import numpy as np
import soundfile as sf
from typing import Tuple, Optional


def load_audio(path: str, sample_rate: int = 16000) -> np.ndarray:
    """Load audio file, convert to mono, normalize to [-1, 1]."""
    audio, sr = sf.read(path, dtype='float32')
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sr != sample_rate:
        try:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=sample_rate)
        except ImportError:
            raise ValueError(f"Sample rate mismatch ({sr} vs {sample_rate}). Install librosa.")
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val
    return audio


def save_audio(path: str, audio: np.ndarray, sample_rate: int = 16000):
    """Save audio array to wav file."""
    audio = np.clip(audio, -1.0, 1.0)
    sf.write(path, audio, sample_rate)


def compute_stft(audio: torch.Tensor, n_fft: int = 512, hop_length: int = 256,
                 win_length: int = 512) -> torch.Tensor:
    """Compute STFT. Returns complex tensor (batch, freq_bins, time_frames)."""
    if audio.dim() == 1:
        audio = audio.unsqueeze(0)
    window = torch.hann_window(win_length, device=audio.device)
    stft = torch.stft(audio, n_fft=n_fft, hop_length=hop_length, win_length=win_length,
                      window=window, return_complex=True, center=True, pad_mode='reflect')
    return stft


def stft_to_mag_phase(stft: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decompose complex STFT into magnitude and phase."""
    return torch.abs(stft), torch.angle(stft)


def mag_phase_to_stft(magnitude: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
    """Reconstruct complex STFT from magnitude and phase."""
    return torch.complex(magnitude * torch.cos(phase), magnitude * torch.sin(phase))


def compute_istft(stft: torch.Tensor, hop_length: int = 256, win_length: int = 512,
                  length: Optional[int] = None) -> torch.Tensor:
    """Inverse STFT — convert spectrogram back to waveform."""
    n_fft = (stft.shape[-2] - 1) * 2
    window = torch.hann_window(win_length, device=stft.device)
    return torch.istft(stft, n_fft=n_fft, hop_length=hop_length, win_length=win_length,
                       window=window, center=True, length=length)


def normalize_spectrogram(magnitude: torch.Tensor, eps: float = 1e-8):
    """Log-normalize magnitude spectrogram. Returns (normalized, mean, std)."""
    log_mag = torch.log(magnitude + eps)
    mean = log_mag.mean(dim=(-2, -1), keepdim=True)
    std = log_mag.std(dim=(-2, -1), keepdim=True)
    normalized = (log_mag - mean) / (std + eps)
    return normalized, mean, std


def denormalize_spectrogram(normalized: torch.Tensor, mean: torch.Tensor,
                            std: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Reverse log-normalization to get magnitude values."""
    log_mag = normalized * (std + eps) + mean
    return torch.clamp(torch.exp(log_mag) - eps, min=0)
