"""
Training script for Elara speech enhancement.
Trains either the Teacher or Student model.

Usage:
    python src/train.py --config configs/config.yaml --model teacher
    python src/train.py --config configs/config.yaml --model student
"""

import os
import sys
import time
import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import create_teacher, create_student
from dataset import create_dataloaders
from audio_utils import mag_phase_to_stft, compute_istft
from evaluate import si_sdr


class EnhancementLoss(nn.Module):
    """Combined L1 spectrogram + SI-SDR waveform loss."""
    
    def __init__(self, l1_weight: float = 0.7, sisdr_weight: float = 0.3):
        super().__init__()
        self.l1_weight = l1_weight
        self.sisdr_weight = sisdr_weight
        self.l1 = nn.L1Loss()
    
    def forward(self, pred_mask, ideal_mask, est_audio=None, clean_audio=None):
        l1_loss = self.l1(pred_mask, ideal_mask)
        total = self.l1_weight * l1_loss
        losses = {'l1': l1_loss.item()}
        
        if est_audio is not None and clean_audio is not None:
            min_len = min(est_audio.shape[-1], clean_audio.shape[-1])
            sisdr_loss = -si_sdr(est_audio[..., :min_len], clean_audio[..., :min_len]).mean()
            total += self.sisdr_weight * sisdr_loss
            losses['si_sdr'] = -sisdr_loss.item()
        
        losses['total'] = total.item()
        return total, losses


def train_one_epoch(model, loader, optimizer, criterion, device, epoch):
    model.train()
    running = {}
    n = 0
    for i, batch in enumerate(loader):
        mix_mag = batch['mixture_mag'].to(device)
        ideal_mask = batch['ideal_mask'].to(device)
        
        pred_mask = model(mix_mag)
        loss, losses = criterion(pred_mask, ideal_mask)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        
        for k, v in losses.items():
            running[k] = running.get(k, 0) + v
        n += 1
        
        if (i + 1) % 10 == 0 or (i + 1) == len(loader):
            print(f"  Epoch {epoch+1} | Batch {i+1}/{len(loader)} | Loss: {running['total']/n:.4f}")
    
    return {k: v / n for k, v in running.items()}


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    running = {}
    n = 0
    for batch in loader:
        mix_mag = batch['mixture_mag'].to(device)
        ideal_mask = batch['ideal_mask'].to(device)
        
        pred_mask = model(mix_mag)
        loss, losses = criterion(pred_mask, ideal_mask)
        
        for k, v in losses.items():
            running[k] = running.get(k, 0) + v
        n += 1
    
    return {k: v / n for k, v in running.items()}


def train(config: dict, model_type: str = 'teacher'):
    """Main training function."""
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}")
    
    n_fft = config['audio']['n_fft']
    
    if model_type == 'teacher':
        model = create_teacher(n_fft, config.get('teacher_model')).to(device)
    else:
        model = create_student(n_fft, config.get('student_model')).to(device)
    
    print(f"\n{model_type.upper()} Model")
    print(f"Parameters: {model.count_parameters():,}")
    print(f"Size: {model.get_model_size_mb():.2f} MB")
    
    train_loader, val_loader, _ = create_dataloaders(config)
    print(f"Train: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)}")
    
    criterion = EnhancementLoss()
    optimizer = optim.Adam(model.parameters(), lr=config['training']['learning_rate'],
                           weight_decay=config['training']['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                      patience=config['training']['scheduler_patience'],
                                                      factor=config['training']['scheduler_factor'])
    
    save_dir = Path('models')
    save_dir.mkdir(exist_ok=True)
    best_loss = float('inf')
    patience = 0
    history = {'train': [], 'val': []}
    
    print(f"\nTraining for {config['training']['epochs']} epochs...")
    print("=" * 60)
    
    for epoch in range(config['training']['epochs']):
        t0 = time.time()
        train_losses = train_one_epoch(model, train_loader, optimizer, criterion, device, epoch)
        val_losses = validate(model, val_loader, criterion, device)
        scheduler.step(val_losses['total'])
        
        dt = time.time() - t0
        print(f"\nEpoch {epoch+1}/{config['training']['epochs']} ({dt:.1f}s)")
        print(f"  Train: {train_losses['total']:.4f} | Val: {val_losses['total']:.4f}")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        history['train'].append(train_losses)
        history['val'].append(val_losses)
        
        if val_losses['total'] < best_loss:
            best_loss = val_losses['total']
            patience = 0
            save_path = save_dir / f'{model_type}_best.pth'
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_loss,
                'config': config,
                'model_type': model_type,
            }, save_path)
            print(f"  ✓ Saved best model ({best_loss:.4f})")
        else:
            patience += 1
            print(f"  No improvement ({patience}/{config['training']['early_stopping_patience']})")
        
        if patience >= config['training']['early_stopping_patience']:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break
        print("-" * 60)
    
    print(f"\nTraining complete! Best loss: {best_loss:.4f}")
    return model, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/config.yaml')
    parser.add_argument('--model', type=str, default='teacher', choices=['teacher', 'student'])
    args = parser.parse_args()
    
    with open(args.config) as f:
        config = yaml.safe_load(f)
    
    train(config, args.model)


if __name__ == "__main__":
    main()
