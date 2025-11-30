"""
Data loading and preprocessing module for Plant Disease Recognition System.
Handles PlantVillage dataset loading, preprocessing, and augmentation.
"""

import os
import yaml
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Tuple, Optional, Dict, List

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split


class PlantDiseaseDataset(Dataset):
    """Custom PyTorch Dataset for plant disease images."""
    
    def __init__(
        self,
        image_paths: List[str],
        labels: List[int],
        transform: Optional[transforms.Compose] = None,
        class_names: Optional[List[str]] = None
    ):
        """
        Initialize the dataset.
        
        Args:
            image_paths: List of paths to images
            labels: List of integer labels
            transform: Optional torchvision transforms
            class_names: Optional list of class names
        """
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.class_names = class_names
        
    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        # Load image
        image = Image.open(self.image_paths[idx]).convert('RGB')
        label = self.labels[idx]
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
            
        return image, label
    
    def get_class_name(self, label: int) -> str:
        """Get class name from label index."""
        if self.class_names:
            return self.class_names[label]
        return str(label)


class DataManager:
    """Manages data loading, splitting, and augmentation."""
    
    def __init__(self, config_path: str = "configs/config.yaml"):
        """
        Initialize DataManager with configuration.
        
        Args:
            config_path: Path to YAML configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            
        self.dataset_config = self.config['dataset']
        self.aug_config = self.config['augmentation']
        
        self.image_size = self.dataset_config['image_size']
        self.class_names = []
        self.class_to_idx = {}
        
    def get_transforms(self, mode: str = 'train') -> transforms.Compose:
        """
        Get image transforms for training or evaluation.
        
        Args:
            mode: 'train', 'val', or 'test'
            
        Returns:
            Composed transforms
        """
        if mode == 'train' and self.aug_config['enabled']:
            return transforms.Compose([
                transforms.Resize((self.image_size, self.image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(self.aug_config['rotation_range']),
                transforms.RandomAffine(
                    degrees=0,
                    translate=(
                        self.aug_config['width_shift_range'],
                        self.aug_config['height_shift_range']
                    )
                ),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        else:
            return transforms.Compose([
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
    
    def load_dataset(
        self,
        data_dir: str,
        extensions: Tuple[str, ...] = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')
    ) -> Tuple[List[str], List[int], List[str]]:
        """
        Load dataset from directory structure.
        
        Expected structure:
        data_dir/
            class_1/
                image1.jpg
                image2.jpg
            class_2/
                image1.jpg
                ...
                
        Args:
            data_dir: Root directory of dataset
            extensions: Valid image extensions
            
        Returns:
            Tuple of (image_paths, labels, class_names)
        """
        image_paths = []
        labels = []
        
        data_path = Path(data_dir)
        
        # Get sorted class directories
        class_dirs = sorted([d for d in data_path.iterdir() if d.is_dir()])
        self.class_names = [d.name for d in class_dirs]
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        
        print(f"Found {len(self.class_names)} classes")
        
        # Collect all images
        for class_dir in class_dirs:
            class_idx = self.class_to_idx[class_dir.name]
            
            for img_path in class_dir.iterdir():
                if img_path.suffix in extensions:
                    image_paths.append(str(img_path))
                    labels.append(class_idx)
                    
        print(f"Total images: {len(image_paths)}")
        
        return image_paths, labels, self.class_names
    
    def split_dataset(
        self,
        image_paths: List[str],
        labels: List[int]
    ) -> Dict[str, Tuple[List[str], List[int]]]:
        """
        Split dataset into train, validation, and test sets.
        
        Args:
            image_paths: List of image paths
            labels: List of labels
            
        Returns:
            Dictionary with 'train', 'val', 'test' splits
        """
        train_split = self.dataset_config['train_split']
        val_split = self.dataset_config['val_split']
        seed = self.dataset_config['random_seed']
        
        # First split: train+val vs test
        train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
            image_paths, labels,
            test_size=self.dataset_config['test_split'],
            random_state=seed,
            stratify=labels
        )
        
        # Second split: train vs val
        val_ratio = val_split / (train_split + val_split)
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            train_val_paths, train_val_labels,
            test_size=val_ratio,
            random_state=seed,
            stratify=train_val_labels
        )
        
        splits = {
            'train': (train_paths, train_labels),
            'val': (val_paths, val_labels),
            'test': (test_paths, test_labels)
        }
        
        for split_name, (paths, lbls) in splits.items():
            print(f"{split_name}: {len(paths)} images")
            
        return splits
    
    def create_dataloaders(
        self,
        data_dir: str,
        batch_size: Optional[int] = None
    ) -> Dict[str, DataLoader]:
        """
        Create PyTorch DataLoaders for train, val, and test sets.
        
        Args:
            data_dir: Root directory of dataset
            batch_size: Batch size (uses config default if None)
            
        Returns:
            Dictionary with DataLoaders for each split
        """
        if batch_size is None:
            batch_size = self.config['training']['batch_size']
            
        # Load and split dataset
        image_paths, labels, class_names = self.load_dataset(data_dir)
        splits = self.split_dataset(image_paths, labels)
        
        dataloaders = {}
        
        for split_name, (paths, lbls) in splits.items():
            transform = self.get_transforms(mode=split_name)
            
            dataset = PlantDiseaseDataset(
                image_paths=paths,
                labels=lbls,
                transform=transform,
                class_names=class_names
            )
            
            dataloaders[split_name] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=(split_name == 'train'),
                num_workers=4,
                pin_memory=True
            )
            
        return dataloaders
    
    def get_class_weights(self, labels: List[int]) -> torch.Tensor:
        """
        Calculate class weights for imbalanced datasets.
        
        Args:
            labels: List of integer labels
            
        Returns:
            Tensor of class weights
        """
        from collections import Counter
        
        counts = Counter(labels)
        total = len(labels)
        num_classes = len(counts)
        
        weights = []
        for i in range(num_classes):
            weight = total / (num_classes * counts[i])
            weights.append(weight)
            
        return torch.FloatTensor(weights)


def download_plantvillage_kaggle(output_dir: str = "data/raw") -> None:
    """
    Download PlantVillage dataset from Kaggle.
    
    Requires Kaggle API credentials to be configured.
    
    Args:
        output_dir: Directory to save dataset
    """
    try:
        import kaggle
        
        os.makedirs(output_dir, exist_ok=True)
        
        print("Downloading PlantVillage dataset from Kaggle...")
        kaggle.api.dataset_download_files(
            'emmarex/plantdisease',
            path=output_dir,
            unzip=True
        )
        print(f"Dataset downloaded to {output_dir}")
        
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        print("\nManual download instructions:")
        print("1. Go to https://www.kaggle.com/datasets/emmarex/plantdisease")
        print("2. Download and extract to data/raw/")
        print("\nAlternatively, download from PlantVillage directly:")
        print("https://github.com/spMohanty/PlantVillage-Dataset")


if __name__ == "__main__":
    # Example usage
    dm = DataManager()
    
    # Check if data exists
    data_dir = "data/raw/PlantVillage"
    if os.path.exists(data_dir):
        dataloaders = dm.create_dataloaders(data_dir)
        
        # Print sample batch info
        for images, labels in dataloaders['train']:
            print(f"Batch shape: {images.shape}")
            print(f"Labels shape: {labels.shape}")
            break
    else:
        print("Dataset not found. Downloading...")
        download_plantvillage_kaggle()
