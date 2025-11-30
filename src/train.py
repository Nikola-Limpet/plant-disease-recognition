"""
Training script for Plant Disease Recognition System.
Supports both baseline CNN and transfer learning models.
"""

import os
import sys
import yaml
import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from data.dataset import DataManager
from models.baseline_cnn import create_baseline_model
from models.transfer_learning import create_transfer_model


class EarlyStopping:
    """Early stopping to stop training when validation loss doesn't improve."""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.001):
        """
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.should_stop = False
        
    def __call__(self, val_loss: float) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
            
        return self.should_stop


class Trainer:
    """Handles model training, validation, and checkpointing."""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Dict,
        device: Optional[str] = None
    ):
        """
        Initialize trainer.
        
        Args:
            model: PyTorch model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            config: Training configuration dictionary
            device: Device to train on (auto-detected if None)
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        
        # Set device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
            
        print(f"Using device: {self.device}")
        
        # Move model to device
        self.model = self.model.to(self.device)
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Optimizer
        train_config = config['training']
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=train_config['learning_rate']
        )
        
        # Learning rate scheduler
        if train_config['lr_scheduler']['enabled']:
            self.scheduler = ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=train_config['lr_scheduler']['factor'],
                patience=train_config['lr_scheduler']['patience'],
                min_lr=train_config['lr_scheduler']['min_lr']
            )
        else:
            self.scheduler = None
            
        # Early stopping
        if train_config['early_stopping']['enabled']:
            self.early_stopping = EarlyStopping(
                patience=train_config['early_stopping']['patience']
            )
        else:
            self.early_stopping = None
            
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
        
    def train_epoch(self) -> Tuple[float, float]:
        """
        Train for one epoch.
        
        Returns:
            Tuple of (average_loss, accuracy)
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc="Training")
        
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.0 * correct / total:.2f}%'
            })
            
        avg_loss = total_loss / len(self.train_loader)
        accuracy = 100.0 * correct / total
        
        return avg_loss, accuracy
    
    def validate(self) -> Tuple[float, float]:
        """
        Validate the model.
        
        Returns:
            Tuple of (average_loss, accuracy)
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in tqdm(self.val_loader, desc="Validating"):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
        avg_loss = total_loss / len(self.val_loader)
        accuracy = 100.0 * correct / total
        
        return avg_loss, accuracy
    
    def train(
        self,
        epochs: int,
        save_dir: str = "models/saved",
        model_name: str = "model"
    ) -> Dict:
        """
        Full training loop.
        
        Args:
            epochs: Number of epochs to train
            save_dir: Directory to save checkpoints
            model_name: Name for saved model files
            
        Returns:
            Training history dictionary
        """
        os.makedirs(save_dir, exist_ok=True)
        best_val_acc = 0.0
        
        print(f"\nStarting training for {epochs} epochs...")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Validation samples: {len(self.val_loader.dataset)}")
        print("-" * 50)
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Validate
            val_loss, val_acc = self.validate()
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            # Print epoch results
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
            
            # Learning rate scheduling
            if self.scheduler:
                self.scheduler.step(val_loss)
                current_lr = self.optimizer.param_groups[0]['lr']
                print(f"Learning Rate: {current_lr:.6f}")
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                checkpoint_path = os.path.join(save_dir, f"{model_name}_best.pth")
                self.save_checkpoint(checkpoint_path, epoch, val_acc)
                print(f"New best model saved! Val Acc: {val_acc:.2f}%")
            
            # Early stopping
            if self.early_stopping and self.early_stopping(val_loss):
                print(f"\nEarly stopping triggered at epoch {epoch + 1}")
                break
        
        # Save final model
        final_path = os.path.join(save_dir, f"{model_name}_final.pth")
        self.save_checkpoint(final_path, epochs - 1, val_acc)
        
        print("\nTraining completed!")
        print(f"Best validation accuracy: {best_val_acc:.2f}%")
        
        return self.history
    
    def save_checkpoint(
        self,
        path: str,
        epoch: int,
        val_acc: float
    ) -> None:
        """Save model checkpoint."""
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_acc': val_acc,
            'history': self.history
        }, path)
    
    def load_checkpoint(self, path: str) -> None:
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.history = checkpoint.get('history', self.history)


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train Plant Disease Recognition Model")
    parser.add_argument(
        '--model', type=str, default='baseline',
        choices=['baseline', 'improved', 'resnet50', 'mobilenet_v2', 'efficientnet_b0'],
        help='Model architecture to use'
    )
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--data_dir', type=str, default='data/raw/PlantVillage', help='Data directory')
    parser.add_argument('--config', type=str, default='configs/config.yaml', help='Config file')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Override config with command line arguments
    config['training']['batch_size'] = args.batch_size
    config['training']['learning_rate'] = args.lr
    config['training']['epochs'] = args.epochs
    
    # Initialize data manager
    data_manager = DataManager(args.config)
    
    # Check if data exists
    if not os.path.exists(args.data_dir):
        print(f"Data directory not found: {args.data_dir}")
        print("Please download the PlantVillage dataset first.")
        print("Run: python src/data/dataset.py")
        return
    
    # Create data loaders
    print("Loading data...")
    dataloaders = data_manager.create_dataloaders(args.data_dir, args.batch_size)
    
    # Get number of classes
    num_classes = len(data_manager.class_names)
    print(f"Number of classes: {num_classes}")
    
    # Create model
    print(f"\nCreating {args.model} model...")
    
    if args.model in ['baseline', 'improved']:
        model = create_baseline_model(
            num_classes=num_classes,
            model_type=args.model
        )
    else:
        model = create_transfer_model(
            model_name=args.model,
            num_classes=num_classes,
            pretrained=True,
            freeze_base=True,
            fine_tune_layers=config['transfer_learning']['models'][0].get('fine_tune_layers', 20)
        )
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=dataloaders['train'],
        val_loader=dataloaders['val'],
        config=config
    )
    
    # Resume from checkpoint if specified
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)
    
    # Train model
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = f"{args.model}_{timestamp}"
    
    history = trainer.train(
        epochs=args.epochs,
        save_dir="models/saved",
        model_name=model_name
    )
    
    print("\nTraining history saved.")
    print(f"Model saved to: models/saved/{model_name}_best.pth")


if __name__ == "__main__":
    main()
