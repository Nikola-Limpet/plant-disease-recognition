"""
Transfer Learning Models for Plant Disease Classification.
Implements ResNet50, MobileNetV2, and EfficientNet-B0 with custom classifiers.
"""

import torch
import torch.nn as nn
from torchvision import models
from typing import Optional, List, Tuple
from enum import Enum


class PretrainedModel(Enum):
    """Available pretrained models."""
    RESNET50 = "resnet50"
    MOBILENET_V2 = "mobilenet_v2"
    EFFICIENTNET_B0 = "efficientnet_b0"
    VGG16 = "vgg16"
    DENSENET121 = "densenet121"


class TransferLearningModel(nn.Module):
    """
    Transfer learning wrapper for pretrained models.
    
    Supports freezing base layers and adding custom classifier head.
    """
    
    def __init__(
        self,
        model_name: str,
        num_classes: int = 38,
        pretrained: bool = True,
        freeze_base: bool = True,
        fine_tune_layers: int = 0,
        dropout_rate: float = 0.5
    ):
        """
        Initialize transfer learning model.
        
        Args:
            model_name: Name of pretrained model (resnet50, mobilenet_v2, etc.)
            num_classes: Number of output classes
            pretrained: Whether to use pretrained weights
            freeze_base: Whether to freeze base model weights
            fine_tune_layers: Number of layers to unfreeze from the end
            dropout_rate: Dropout rate for classifier
        """
        super(TransferLearningModel, self).__init__()
        
        self.model_name = model_name.lower()
        self.num_classes = num_classes
        
        # Load pretrained model and get features
        self.base_model, self.num_features = self._load_base_model(pretrained)
        
        # Freeze base model if requested
        if freeze_base:
            self._freeze_base_model()
            
        # Unfreeze last N layers for fine-tuning
        if fine_tune_layers > 0:
            self._unfreeze_last_layers(fine_tune_layers)
        
        # Custom classifier head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(self.num_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(512, num_classes)
        )
        
    def _load_base_model(self, pretrained: bool) -> Tuple[nn.Module, int]:
        """
        Load pretrained base model and return features extractor.
        
        Args:
            pretrained: Whether to use pretrained weights
            
        Returns:
            Tuple of (base_model, num_features)
        """
        weights = "IMAGENET1K_V1" if pretrained else None
        
        if self.model_name == "resnet50":
            base = models.resnet50(weights=weights)
            num_features = base.fc.in_features
            base.fc = nn.Identity()  # Remove original classifier
            
        elif self.model_name == "mobilenet_v2":
            base = models.mobilenet_v2(weights=weights)
            num_features = base.classifier[1].in_features
            base.classifier = nn.Identity()
            
        elif self.model_name == "efficientnet_b0":
            base = models.efficientnet_b0(weights=weights)
            num_features = base.classifier[1].in_features
            base.classifier = nn.Identity()
            
        elif self.model_name == "vgg16":
            base = models.vgg16(weights=weights)
            num_features = base.classifier[0].in_features
            base.classifier = nn.Identity()
            
        elif self.model_name == "densenet121":
            base = models.densenet121(weights=weights)
            num_features = base.classifier.in_features
            base.classifier = nn.Identity()
            
        else:
            raise ValueError(f"Unsupported model: {self.model_name}")
            
        return base, num_features
    
    def _freeze_base_model(self) -> None:
        """Freeze all parameters in the base model."""
        for param in self.base_model.parameters():
            param.requires_grad = False
            
    def _unfreeze_last_layers(self, num_layers: int) -> None:
        """
        Unfreeze the last N layers of the base model.
        
        Args:
            num_layers: Number of layers to unfreeze
        """
        # Get all named parameters
        params = list(self.base_model.named_parameters())
        
        # Unfreeze last N layers
        for name, param in params[-num_layers:]:
            param.requires_grad = True
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, channels, height, width)
            
        Returns:
            Output logits of shape (batch, num_classes)
        """
        # Extract features
        features = self.base_model(x)
        
        # Flatten if needed
        if len(features.shape) > 2:
            features = features.view(features.size(0), -1)
        
        # Classify
        output = self.classifier(features)
        
        return output
    
    def get_trainable_params(self) -> List[nn.Parameter]:
        """Get list of trainable parameters."""
        return [p for p in self.parameters() if p.requires_grad]
    
    def count_parameters(self) -> Tuple[int, int]:
        """
        Count total and trainable parameters.
        
        Returns:
            Tuple of (total_params, trainable_params)
        """
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


class EnsembleModel(nn.Module):
    """
    Ensemble of multiple transfer learning models.
    Combines predictions through averaging or learned weights.
    """
    
    def __init__(
        self,
        model_names: List[str],
        num_classes: int = 38,
        ensemble_method: str = "average"
    ):
        """
        Initialize ensemble model.
        
        Args:
            model_names: List of model names to ensemble
            num_classes: Number of output classes
            ensemble_method: "average" or "learned"
        """
        super(EnsembleModel, self).__init__()
        
        self.models = nn.ModuleList([
            TransferLearningModel(name, num_classes=num_classes)
            for name in model_names
        ])
        
        self.ensemble_method = ensemble_method
        
        if ensemble_method == "learned":
            self.weights = nn.Parameter(torch.ones(len(model_names)))
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with ensemble combination."""
        outputs = [model(x) for model in self.models]
        
        if self.ensemble_method == "average":
            return torch.stack(outputs).mean(dim=0)
        else:
            weights = torch.softmax(self.weights, dim=0)
            weighted = sum(w * o for w, o in zip(weights, outputs))
            return weighted


def create_transfer_model(
    model_name: str,
    num_classes: int = 38,
    pretrained: bool = True,
    freeze_base: bool = True,
    fine_tune_layers: int = 0
) -> TransferLearningModel:
    """
    Factory function to create transfer learning models.
    
    Args:
        model_name: Name of pretrained model
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights
        freeze_base: Whether to freeze base model weights
        fine_tune_layers: Number of layers to unfreeze
        
    Returns:
        Initialized model
    """
    return TransferLearningModel(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_base=freeze_base,
        fine_tune_layers=fine_tune_layers
    )


def get_available_models() -> List[str]:
    """Get list of available pretrained models."""
    return [m.value for m in PretrainedModel]


if __name__ == "__main__":
    # Test the models
    batch_size = 4
    num_classes = 38
    input_tensor = torch.randn(batch_size, 3, 224, 224)
    
    print("Available models:", get_available_models())
    
    # Test each model
    for model_name in ["resnet50", "mobilenet_v2", "efficientnet_b0"]:
        print(f"\nTesting {model_name}...")
        
        model = create_transfer_model(
            model_name=model_name,
            num_classes=num_classes,
            pretrained=True,
            freeze_base=True,
            fine_tune_layers=10
        )
        
        output = model(input_tensor)
        total, trainable = model.count_parameters()
        
        print(f"Output shape: {output.shape}")
        print(f"Total parameters: {total:,}")
        print(f"Trainable parameters: {trainable:,}")
