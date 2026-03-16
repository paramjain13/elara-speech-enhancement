"""
Dataset module for Elara speech enhancement.
Generates synthetic noisy speech mixtures for training.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Tuple, Dict, Optional

from audio_utils import compute_stft, stft_to_mag_phase, normalize_spectrogram


class SpeechEnhancementDataset(Dataset):
    """
    Generates synthetic speech + noise mixtures.
    
    For speech enhancement, the task is simpler than source separation:
    - Input: noisy speech (speech + noise)
    - Output: clean speech
    - We predict a mask that suppresses noise frequencies
    """
    
    def __init__(self, num_samples: int = 2000, segment_length: int = 32000,
                 sample_rate: int = 16000, n_fft: int = 512, hop_length: int = 256,
                 win_length: int = 512, snr_range: Tuple[float, float] = (-5.0, 20.0),
                 seed: Optional[int] = None):
        
        self.num_samples = num_samples
        self.segment_length = segment_length
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.snr_range = snr_range
        self.rng = np.random.RandomState(seed) if seed else np.random.RandomState()
        
        # Padding for model compatibility
        num_frames = segment_length // hop_length + 1
        num_freq = n_fft // 2 + 1
        self.target_frames = num_frames
        self.target_freq = num_freq
    
    @staticmethod
    def _next_mult(n, m):
        return ((n + m - 1) // m) * m
    
    def _generate_speech(self) -> np.ndarray:
        """Generate synthetic speech-like signal with harmonics and modulation."""
        t = np.linspace(0, self.segment_length / self.sample_rate,
                        self.segment_length, dtype=np.float32)
        f0 = self.rng.uniform(85, 300)
        signal = np.zeros_like(t)
        
        for h in range(1, self.rng.randint(5, 15)):
            freq = f0 * h
            if freq > self.sample_rate / 2:
                break
            amp = 1.0 / (h ** self.rng.uniform(0.5, 1.5))
            signal += amp * np.sin(2 * np.pi * freq * t + self.rng.uniform(0, 2*np.pi))
        
        # Formant shaping
        for _ in range(self.rng.randint(2, 5)):
            ff = self.rng.uniform(300, 3500)
            bw = self.rng.uniform(50, 200)
            formant = np.exp(-0.5 * ((np.fft.rfftfreq(self.segment_length,
                            1/self.sample_rate) - ff) / bw) ** 2)
            spec = np.fft.rfft(signal)
            signal = np.fft.irfft(spec * formant, n=self.segment_length).astype(np.float32)
        
        # Amplitude modulation
        mod = 0.5 + 0.5 * np.sin(2 * np.pi * self.rng.uniform(2, 6) * t)
        signal = signal * mod
        
        # Random pauses
        for _ in range(self.rng.randint(1, 4)):
            start = self.rng.randint(0, len(signal) - 3200)
            length = self.rng.randint(800, 3200)
            fade = np.linspace(1, 0, min(400, length // 2))
            signal[start:start + len(fade)] *= fade
            signal[start + len(fade):start + length] = 0
        
        mx = np.max(np.abs(signal))
        if mx > 0:
            signal /= mx
        return signal.astype(np.float32)
    
    def _generate_noise(self) -> np.ndarray:
        """Generate various noise types."""
        t = np.linspace(0, self.segment_length / self.sample_rate,
                        self.segment_length, dtype=np.float32)
        ntype = self.rng.choice(['white', 'pink', 'babble', 'ambient'])
        
        if ntype == 'white':
            noise = self.rng.randn(self.segment_length).astype(np.float32)
        elif ntype == 'pink':
            white = self.rng.randn(self.segment_length)
            spec = np.fft.rfft(white)
            freqs = np.fft.rfftfreq(self.segment_length, 1/self.sample_rate)
            freqs[0] = 1
            noise = np.fft.irfft(spec / np.sqrt(freqs), n=self.segment_length).astype(np.float32)
        elif ntype == 'babble':
            noise = np.zeros(self.segment_length, dtype=np.float32)
            for _ in range(self.rng.randint(3, 8)):
                noise += self._generate_speech() * self.rng.uniform(0.3, 1.0)
        else:
            white = self.rng.randn(self.segment_length)
            spec = np.fft.rfft(white)
            freqs = np.fft.rfftfreq(self.segment_length, 1/self.sample_rate)
            lo, hi = self.rng.uniform(50, 500), self.rng.uniform(1000, 4000)
            mask = ((freqs >= lo) & (freqs <= hi)).astype(np.float32)
            noise = np.fft.irfft(spec * mask, n=self.segment_length).astype(np.float32)
        
        mx = np.max(np.abs(noise))
        if mx > 0:
            noise /= mx
        return noise
    
    def _mix_at_snr(self, clean, noise, snr_db):
        """Mix clean + noise at target SNR."""
        clean_pow = np.mean(clean ** 2) + 1e-8
        noise_pow = np.mean(noise ** 2) + 1e-8
        scale = np.sqrt(clean_pow / (noise_pow * 10 ** (snr_db / 10)))
        noise_scaled = noise * scale
        mixture = clean + noise_scaled
        mx = np.max(np.abs(mixture))
        if mx > 1.0:
            mixture /= mx
            clean /= mx
        return mixture, clean
    
    def _pad_spec(self, spec):
        fp = self.target_freq - spec.shape[-2]
        tp = self.target_frames - spec.shape[-1]
        if fp > 0 or tp > 0:
            spec = torch.nn.functional.pad(spec, (0, tp, 0, fp))
        return spec
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        clean = self._generate_speech()
        noise = self._generate_noise()
        snr = self.rng.uniform(self.snr_range[0], self.snr_range[1])
        mixture, clean = self._mix_at_snr(clean, noise, snr)
        
        mix_t = torch.from_numpy(mixture)
        cln_t = torch.from_numpy(clean)
        
        mix_stft = compute_stft(mix_t, self.n_fft, self.hop_length, self.win_length).squeeze(0)
        cln_stft = compute_stft(cln_t, self.n_fft, self.hop_length, self.win_length).squeeze(0)
        
        mix_mag, mix_phase = stft_to_mag_phase(mix_stft)
        cln_mag, _ = stft_to_mag_phase(cln_stft)
        
        ideal_mask = torch.clamp(cln_mag / (mix_mag + 1e-8), 0.0, 1.0)
        mix_mag_norm, mean, std = normalize_spectrogram(mix_mag.unsqueeze(0))
        
        return {
            'mixture_mag': self._pad_spec(mix_mag_norm.squeeze(0).unsqueeze(0)),
            'ideal_mask': self._pad_spec(ideal_mask.unsqueeze(0)),
            'mixture_phase': self._pad_spec(mix_phase.unsqueeze(0)),
            'mixture_mag_raw': self._pad_spec(mix_mag.unsqueeze(0)),
            'clean_audio': cln_t,
            'mixture_audio': mix_t,
            'norm_mean': mean.squeeze(),
            'norm_std': std.squeeze(),
        }


def create_dataloaders(config: dict):
    audio_cfg = config['audio']
    data_cfg = config['data']
    train_cfg = config['training']
    
    kw = dict(segment_length=audio_cfg['segment_length'], sample_rate=audio_cfg['sample_rate'],
              n_fft=audio_cfg['n_fft'], hop_length=audio_cfg['hop_length'],
              win_length=audio_cfg['win_length'], snr_range=tuple(data_cfg['snr_range']))
    
    train_ds = SpeechEnhancementDataset(num_samples=data_cfg['num_train'], seed=42, **kw)
    val_ds = SpeechEnhancementDataset(num_samples=data_cfg['num_val'], seed=123, **kw)
    test_ds = SpeechEnhancementDataset(num_samples=data_cfg['num_test'], seed=456, **kw)
    
    return (
        DataLoader(train_ds, batch_size=train_cfg['batch_size'], shuffle=True, num_workers=0, pin_memory=True),
        DataLoader(val_ds, batch_size=train_cfg['batch_size'], shuffle=False, num_workers=0, pin_memory=True),
        DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0),
    )
