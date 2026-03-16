"""
Inference script for Elara speech enhancement.
Runs enhancement on audio files with latency measurement.

Usage:
    python src/inference.py --input noisy.wav --output clean.wav --checkpoint models/student_best.pth
"""

import os
import sys
import argparse
import time
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import create_student, create_teacher
from audio_utils import (load_audio, save_audio, compute_stft, stft_to_mag_phase,
                         mag_phase_to_stft, compute_istft, normalize_spectrogram)
from evaluate import evaluate_enhancement


class SpeechEnhancer:
    """Speech enhancement inference wrapper."""
    
    def __init__(self, checkpoint_path: str, n_fft: int = 512, hop_length: int = 256,
                 win_length: int = 512, sample_rate: int = 16000, device: str = 'auto'):
        
        if device == 'auto':
            if torch.cuda.is_available():
                self.device = torch.device('cuda')
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                self.device = torch.device('mps')
            else:
                self.device = torch.device('cpu')
        else:
            self.device = torch.device(device)
        
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.sample_rate = sample_rate
        
        # Load model
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        config = ckpt.get('config', {})
        model_type = ckpt.get('model_type', 'student')
        
        if 'teacher' in model_type:
            self.model = create_teacher(n_fft, config.get('teacher_model')).to(self.device)
        else:
            self.model = create_student(n_fft, config.get('student_model')).to(self.device)
        
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.model.eval()
        print(f"Loaded {model_type} model from epoch {ckpt.get('epoch', '?')}")
        print(f"Device: {self.device}")
    
    @torch.no_grad()
    def enhance(self, audio: np.ndarray) -> np.ndarray:
        """Enhance a single audio signal."""
        original_len = len(audio)
        audio_t = torch.from_numpy(audio).float().to(self.device)
        
        stft = compute_stft(audio_t, self.n_fft, self.hop_length, self.win_length)
        mag, phase = stft_to_mag_phase(stft)
        orig_mag = mag.clone()
        
        mag_norm, mean, std = normalize_spectrogram(mag)
        mag_input = mag_norm.unsqueeze(1)
        
        # Pad to multiple of 16
        f, t = mag_input.shape[2], mag_input.shape[3]
        pf = ((f + 15) // 16) * 16 - f
        pt = ((t + 15) // 16) * 16 - t
        if pf > 0 or pt > 0:
            mag_input = torch.nn.functional.pad(mag_input, (0, pt, 0, pf))
        
        mask = self.model(mag_input)
        mask = mask[:, :, :f, :t]
        
        est_mag = orig_mag * mask.squeeze(1)
        est_stft = mag_phase_to_stft(est_mag, phase)
        est_audio = compute_istft(est_stft, self.hop_length, self.win_length, length=original_len)
        
        return est_audio.squeeze().cpu().numpy()
    
    def enhance_file(self, input_path: str, output_path: str):
        """Enhance an audio file."""
        audio = load_audio(input_path, self.sample_rate)
        print(f"Input: {input_path} ({len(audio)/self.sample_rate:.2f}s)")
        
        start = time.perf_counter()
        enhanced = self.enhance(audio)
        elapsed = (time.perf_counter() - start) * 1000
        
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        save_audio(output_path, enhanced, self.sample_rate)
        
        rtf = elapsed / (len(audio) / self.sample_rate * 1000)
        print(f"Output: {output_path}")
        print(f"Latency: {elapsed:.1f}ms | RTF: {rtf:.3f} ({'real-time' if rtf < 1 else 'NOT real-time'})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, default='models/student_best.pth')
    parser.add_argument('--device', type=str, default='auto')
    args = parser.parse_args()
    
    enhancer = SpeechEnhancer(args.checkpoint, device=args.device)
    enhancer.enhance_file(args.input, args.output)


if __name__ == "__main__":
    main()
