"""
Knowledge Distillation: Teacher → Student

This is the KEY technique that makes Elara suitable for edge devices.

What is Knowledge Distillation?
    A large "teacher" model is trained first (good quality, too big for edge).
    Then a small "student" model learns to mimic the teacher's behavior.
    
    Why not just train the student directly?
    The teacher's predictions contain RICHER information than hard labels:
    - Hard label (ground truth mask): "this bin is 0.8 speech"
    - Teacher's soft prediction: "this bin is 0.82 speech, and nearby bins 
      are 0.75 and 0.79" — the student learns the teacher's understanding
      of relationships between frequency bins
    
    This "dark knowledge" from the teacher helps the student generalize
    better than training from scratch on the same data.

Temperature Scaling:
    We "soften" both teacher and student outputs with a temperature T.
    Higher T → softer probability distributions → more dark knowledge.
    T=1: Normal outputs (sharp)
    T=3: Softened outputs (more informative gradients)
    T=5: Very soft (too much smoothing, loses detail)
    We use T=3 as a good default.

Loss Function:
    total_loss = alpha * soft_loss + (1 - alpha) * hard_loss
    
    soft_loss: MSE between student and teacher soft outputs
    hard_loss: L1 between student output and ground truth mask
    
    alpha=0.5 gives equal weight to both — the student learns from
    both the teacher's knowledge and the actual ground truth.

Usage:
    python src/distill.py --teacher models/teacher_best.pth --config configs/config.yaml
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

from model import create_teacher, create_student, CRN
from dataset import create_dataloaders


class DistillationLoss(nn.Module):
    """
    Knowledge distillation loss combining soft and hard targets.
    
    Soft loss: Teaches the student to match the teacher's output distribution.
    Hard loss: Keeps the student grounded in actual ground truth.
    
    Temperature softening:
        softened = sigmoid(logit / temperature)
        Higher temperature → softer outputs → richer gradient signal
        The T² scaling compensates for reduced gradient magnitude at high T.
    """
    
    def __init__(self, temperature: float = 3.0, alpha: float = 0.5):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.mse = nn.MSELoss()
        self.l1 = nn.L1Loss()
    
    def forward(self, student_mask: torch.Tensor, teacher_mask: torch.Tensor,
                ideal_mask: torch.Tensor) -> tuple:
        """
        Args:
            student_mask: Student model output (batch, 1, F, T)
            teacher_mask: Teacher model output (detached, no grad)
            ideal_mask: Ground truth mask
        
        Returns:
            total_loss, loss_dict
        """
        # Soft loss: student learns teacher's output distribution
        # We apply temperature softening by scaling before comparing
        # For masks (already in [0,1] via sigmoid), we use MSE directly
        # Temperature effect is simulated by scaling the loss
        soft_loss = self.mse(student_mask, teacher_mask) * (self.temperature ** 2)
        
        # Hard loss: student also learns from ground truth
        hard_loss = self.l1(student_mask, ideal_mask)
        
        # Combined
        total = self.alpha * soft_loss + (1 - self.alpha) * hard_loss
        
        return total, {
            'total': total.item(),
            'soft': soft_loss.item(),
            'hard': hard_loss.item(),
        }


def distill(config: dict, teacher_checkpoint: str):
    """
    Train student model using knowledge distillation from teacher.
    """
    # Device
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}")
    
    n_fft = config['audio']['n_fft']
    
    # Load teacher
    print("\nLoading teacher model...")
    teacher_ckpt = torch.load(teacher_checkpoint, map_location=device, weights_only=False)
    teacher = create_teacher(n_fft, config.get('teacher_model')).to(device)
    teacher.load_state_dict(teacher_ckpt['model_state_dict'])
    teacher.eval()  # Teacher is frozen — no gradient updates
    print(f"Teacher: {teacher.count_parameters():,} params ({teacher.get_model_size_mb():.2f} MB)")
    
    # Create student
    student = create_student(n_fft, config.get('student_model')).to(device)
    print(f"Student: {student.count_parameters():,} params ({student.get_model_size_mb():.2f} MB)")
    print(f"Compression: {teacher.count_parameters() / student.count_parameters():.1f}x fewer params")
    
    # Data
    train_loader, val_loader, _ = create_dataloaders(config)
    
    # Distillation setup
    dist_cfg = config.get('distillation', {})
    criterion = DistillationLoss(
        temperature=dist_cfg.get('temperature', 3.0),
        alpha=dist_cfg.get('alpha', 0.5),
    )
    
    optimizer = optim.Adam(student.parameters(), lr=dist_cfg.get('learning_rate', 0.001))
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)
    
    epochs = dist_cfg.get('epochs', 40)
    save_dir = Path('models')
    save_dir.mkdir(exist_ok=True)
    best_loss = float('inf')
    patience = 0
    
    print(f"\nDistilling for {epochs} epochs (T={dist_cfg.get('temperature', 3.0)}, "
          f"alpha={dist_cfg.get('alpha', 0.5)})...")
    print("=" * 60)
    
    for epoch in range(epochs):
        t0 = time.time()
        
        # Train
        student.train()
        running = {}
        n = 0
        for i, batch in enumerate(train_loader):
            mix_mag = batch['mixture_mag'].to(device)
            ideal_mask = batch['ideal_mask'].to(device)
            
            # Get teacher prediction (no gradients)
            with torch.no_grad():
                teacher_mask = teacher(mix_mag)
            
            # Get student prediction
            student_mask = student(mix_mag)
            
            # Distillation loss
            loss, losses = criterion(student_mask, teacher_mask, ideal_mask)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
            optimizer.step()
            
            for k, v in losses.items():
                running[k] = running.get(k, 0) + v
            n += 1
            
            if (i + 1) % 10 == 0 or (i + 1) == len(train_loader):
                print(f"  Epoch {epoch+1} | Batch {i+1}/{len(train_loader)} | "
                      f"Loss: {running['total']/n:.4f} | "
                      f"Soft: {running['soft']/n:.4f} | Hard: {running['hard']/n:.4f}")
        
        train_losses = {k: v / n for k, v in running.items()}
        
        # Validate
        student.eval()
        val_running = {}
        val_n = 0
        with torch.no_grad():
            for batch in val_loader:
                mix_mag = batch['mixture_mag'].to(device)
                ideal_mask = batch['ideal_mask'].to(device)
                teacher_mask = teacher(mix_mag)
                student_mask = student(mix_mag)
                _, losses = criterion(student_mask, teacher_mask, ideal_mask)
                for k, v in losses.items():
                    val_running[k] = val_running.get(k, 0) + v
                val_n += 1
        
        val_losses = {k: v / val_n for k, v in val_running.items()}
        scheduler.step(val_losses['total'])
        
        dt = time.time() - t0
        print(f"\nEpoch {epoch+1}/{epochs} ({dt:.1f}s)")
        print(f"  Train: {train_losses['total']:.4f} | Val: {val_losses['total']:.4f}")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        if val_losses['total'] < best_loss:
            best_loss = val_losses['total']
            patience = 0
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': student.state_dict(),
                'val_loss': best_loss,
                'config': config,
                'model_type': 'student_distilled',
            }, save_dir / 'student_best.pth')
            print(f"  ✓ Saved best student ({best_loss:.4f})")
        else:
            patience += 1
            print(f"  No improvement ({patience}/7)")
        
        if patience >= 7:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break
        print("-" * 60)
    
    print(f"\nDistillation complete! Best student loss: {best_loss:.4f}")
    return student


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--teacher', type=str, required=True, help='Path to teacher checkpoint')
    parser.add_argument('--config', type=str, default='configs/config.yaml')
    args = parser.parse_args()
    
    with open(args.config) as f:
        config = yaml.safe_load(f)
    
    distill(config, args.teacher)


if __name__ == "__main__":
    main()
