"""
Evaluation metrics for speech enhancement.
Same metrics as Project 1 — SDR, SI-SDR, PESQ, STOI.
"""

import torch
import numpy as np
from typing import Dict


def si_sdr(estimated: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Scale-Invariant Signal-to-Distortion Ratio."""
    if estimated.dim() == 1:
        estimated = estimated.unsqueeze(0)
        target = target.unsqueeze(0)
    estimated = estimated - estimated.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)
    dot = torch.sum(estimated * target, dim=-1, keepdim=True)
    s_target = dot * target / (torch.sum(target ** 2, dim=-1, keepdim=True) + eps)
    e_noise = estimated - s_target
    return 10 * torch.log10(torch.sum(s_target ** 2, dim=-1) / (torch.sum(e_noise ** 2, dim=-1) + eps) + eps)


def sdr(estimated: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Signal-to-Distortion Ratio."""
    if estimated.dim() == 1:
        estimated = estimated.unsqueeze(0)
        target = target.unsqueeze(0)
    noise = target - estimated
    return 10 * torch.log10(torch.sum(target ** 2, dim=-1) / (torch.sum(noise ** 2, dim=-1) + eps) + eps)


def compute_pesq(estimated: np.ndarray, target: np.ndarray, sr: int = 16000) -> float:
    """PESQ score (-0.5 to 4.5). Requires: pip install pesq"""
    try:
        from pesq import pesq
        return pesq(sr, target, estimated, 'wb')
    except:
        return float('nan')


def compute_stoi(estimated: np.ndarray, target: np.ndarray, sr: int = 16000) -> float:
    """STOI score (0 to 1). Requires: pip install pystoi"""
    try:
        from pystoi import stoi
        return stoi(target, estimated, sr, extended=False)
    except:
        return float('nan')


def evaluate_enhancement(estimated: torch.Tensor, target: torch.Tensor,
                         sr: int = 16000, compute_perceptual: bool = True) -> Dict[str, float]:
    """Compute all metrics."""
    if isinstance(estimated, np.ndarray):
        estimated = torch.from_numpy(estimated).float()
    if isinstance(target, np.ndarray):
        target = torch.from_numpy(target).float()
    
    min_len = min(estimated.shape[-1], target.shape[-1])
    estimated = estimated[..., :min_len]
    target = target[..., :min_len]
    
    metrics = {
        'SDR': sdr(estimated, target).mean().item(),
        'SI-SDR': si_sdr(estimated, target).mean().item(),
    }
    
    if compute_perceptual:
        metrics['PESQ'] = compute_pesq(estimated.squeeze().numpy(), target.squeeze().numpy(), sr)
        metrics['STOI'] = compute_stoi(estimated.squeeze().numpy(), target.squeeze().numpy(), sr)
    
    return metrics
