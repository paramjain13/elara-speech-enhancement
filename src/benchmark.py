"""
Benchmark script — compare all model versions side by side.

Compares: Teacher, Student, Student+Pruned, Student+Pruned+Quantized
Metrics: Parameter count, model size, inference latency, separation quality

Usage:
    python src/benchmark.py --config configs/config.yaml
"""

import os
import sys
import time
import argparse
import yaml
import torch
import numpy as np
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import create_teacher, create_student
from dataset import SpeechEnhancementDataset
from audio_utils import compute_stft, stft_to_mag_phase, mag_phase_to_stft, compute_istft, normalize_spectrogram
from evaluate import evaluate_enhancement
from compress import benchmark_latency, get_model_size


def load_model(checkpoint_path: str, model_fn, n_fft: int, config: dict = None):
    """Load a model from checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model = model_fn(n_fft, config)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model


def evaluate_model(model, dataset, n_fft, hop_length, win_length, device='cpu', num_samples=20):
    """Run evaluation on a few test samples."""
    model.eval()
    model = model.to(device)
    
    all_metrics = []
    
    for i in range(min(num_samples, len(dataset))):
        sample = dataset[i]
        mix_mag = sample['mixture_mag'].unsqueeze(0).to(device)
        
        with torch.no_grad():
            pred_mask = model(mix_mag)
        
        # Reconstruct audio
        mix_mag_raw = sample['mixture_mag_raw'].to(device)
        mix_phase = sample['mixture_phase'].to(device)
        
        est_mag = mix_mag_raw * pred_mask.squeeze(0)
        est_stft = mag_phase_to_stft(est_mag.squeeze(0), mix_phase.squeeze(0))
        est_audio = compute_istft(
            est_stft.unsqueeze(0), hop_length=hop_length,
            win_length=win_length, length=sample['clean_audio'].shape[-1]
        ).squeeze().cpu()
        
        metrics = evaluate_enhancement(est_audio, sample['clean_audio'], compute_perceptual=False)
        all_metrics.append(metrics)
    
    # Average metrics
    avg = {}
    for key in all_metrics[0]:
        avg[key] = np.mean([m[key] for m in all_metrics])
    
    return avg


def run_benchmark(config: dict):
    """Run full benchmark comparing all model versions."""
    n_fft = config['audio']['n_fft']
    hop = config['audio']['hop_length']
    win = config['audio']['win_length']
    
    models_dir = Path('models')
    results = []
    
    # Test dataset
    dataset = SpeechEnhancementDataset(
        num_samples=20, seed=789,
        segment_length=config['audio']['segment_length'],
        sample_rate=config['audio']['sample_rate'],
        n_fft=n_fft, hop_length=hop, win_length=win,
        snr_range=tuple(config['data']['snr_range']),
    )
    
    # Input shape for latency benchmark
    sample = dataset[0]
    input_shape = sample['mixture_mag'].unsqueeze(0).shape
    
    # 1. Teacher
    teacher_path = models_dir / 'teacher_best.pth'
    if teacher_path.exists():
        print("Evaluating Teacher...")
        teacher = load_model(str(teacher_path), create_teacher, n_fft, config.get('teacher_model'))
        metrics = evaluate_model(teacher, dataset, n_fft, hop, win)
        latency = benchmark_latency(teacher, input_shape, num_runs=50)
        results.append({
            'name': 'Teacher (CRN-Large)',
            'params': teacher.count_parameters(),
            'size_mb': get_model_size(teacher),
            'latency_ms': latency['mean_ms'],
            **metrics
        })
    
    # 2. Student (distilled)
    student_path = models_dir / 'student_best.pth'
    if student_path.exists():
        print("Evaluating Student...")
        student = load_model(str(student_path), create_student, n_fft, config.get('student_model'))
        metrics = evaluate_model(student, dataset, n_fft, hop, win)
        latency = benchmark_latency(student, input_shape, num_runs=50)
        results.append({
            'name': 'Student (CRN-Tiny)',
            'params': student.count_parameters(),
            'size_mb': get_model_size(student),
            'latency_ms': latency['mean_ms'],
            **metrics
        })
    
    # 3. Student Pruned
    pruned_path = models_dir / 'student_pruned.pth'
    if pruned_path.exists():
        print("Evaluating Pruned Student...")
        pruned = create_student(n_fft, config.get('student_model'))
        ckpt = torch.load(str(pruned_path), map_location='cpu', weights_only=False)
        pruned.load_state_dict(ckpt['model_state_dict'])
        pruned.eval()
        metrics = evaluate_model(pruned, dataset, n_fft, hop, win)
        latency = benchmark_latency(pruned, input_shape, num_runs=50)
        results.append({
            'name': 'Student + Pruned (50%)',
            'params': pruned.count_parameters(),
            'size_mb': get_model_size(pruned),
            'latency_ms': latency['mean_ms'],
            **metrics
        })
    
    # Print results
    print("\n" + "=" * 90)
    print("BENCHMARK RESULTS")
    print("=" * 90)
    print(f"{'Model':<28} {'Params':>10} {'Size':>8} {'Latency':>10} {'SDR':>8} {'SI-SDR':>8}")
    print("-" * 90)
    for r in results:
        print(f"{r['name']:<28} {r['params']:>10,} {r['size_mb']:>6.2f}MB "
              f"{r['latency_ms']:>8.2f}ms {r.get('SDR', 0):>7.2f} {r.get('SI-SDR', 0):>7.2f}")
    print("=" * 90)
    
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/config.yaml')
    args = parser.parse_args()
    
    with open(args.config) as f:
        config = yaml.safe_load(f)
    
    run_benchmark(config)


if __name__ == "__main__":
    main()
