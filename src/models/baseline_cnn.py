"""
Baseline CNN Model for Plant Disease Classification.
Custom CNN architecture with configurable layers.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


class BaselineCNN(nn.Module):
    """
    Custom CNN architecture for plant disease classification.
    
    Architecture:
    - 3 Convolutional blocks (Conv2D -> BatchNorm -> ReLU -> MaxPool)
    - 2 Fully connected layers with dropout
    - Softmax output layer
    """
    
    def __init__(
        self,
        num_classes: int = 38,
        input_channels: int = 3,
        input_size: int = 224,
        filters: List[int] = [32, 64, 128],
        kernel_size: int = 3,
        pool_size: int = 2,
        dense_units: List[int] = [256, 128],
        dropout_rate: float = 0.5
    ):
        """
        Initialize the baseline CNN.
        
        Args:
            num_classes: Number of output classes
            input_channels: Number of input channels (3 for RGB)
            input_size: Input image size (assumes square images)
            filters: List of filter counts for each conv layer
            kernel_size: Convolution kernel size
            pool_size: Max pooling kernel size
            dense_units: List of units for dense layers
            dropout_rate: Dropout probability
        """
        super(BaselineCNN, self).__init__()
        
        self.num_classes = num_classes
        
        # Convolutional layers
        self.conv_blocks = nn.ModuleList()
        in_channels = input_channels
        
        for out_channels in filters:
            block = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels,
                    kernel_size=kernel_size,
                    padding=kernel_size // 2
                ),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=pool_size, stride=pool_size)
            )
            self.conv_blocks.append(block)
            in_channels = out_channels
        
        # Calculate flattened size after conv layers
        self.flatten_size = self._get_flatten_size(input_size, input_channels, filters)
        
        # Fully connected layers
        self.fc_layers = nn.ModuleList()
        fc_input = self.flatten_size
        
        for units in dense_units:
            self.fc_layers.append(
                nn.Sequential(
                    nn.Linear(fc_input, units),
                    nn.ReLU(inplace=True),
                    nn.Dropout(dropout_rate)
                )
            )
            fc_input = units
        
        # Output layer
        self.output = nn.Linear(dense_units[-1], num_classes)
        
    def _get_flatten_size(
        self,
        input_size: int,
        input_channels: int,
        filters: List[int]
    ) -> int:
        """Calculate the flattened feature size after conv layers."""
        size = input_size
        for _ in filters:
            size = size // 2  # MaxPool with stride 2
        return filters[-1] * size * size
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, channels, height, width)
            
        Returns:
            Output logits of shape (batch, num_classes)
        """
        # Convolutional layers
        for conv_block in self.conv_blocks:
            x = conv_block(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        for fc_layer in self.fc_layers:
            x = fc_layer(x)
        
        # Output
        x = self.output(x)
        
        return x
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features before the final classification layer.
        
        Args:
            x: Input tensor
            
        Returns:
            Feature tensor
        """
        for conv_block in self.conv_blocks:
            x = conv_block(x)
        
        x = x.view(x.size(0), -1)
        
        for fc_layer in self.fc_layers:
            x = fc_layer(x)
        
        return x


class ImprovedCNN(nn.Module):
    """
    Improved CNN with residual connections and global average pooling.
    """
    
    def __init__(
        self,
        num_classes: int = 38,
        input_channels: int = 3,
        base_filters: int = 32
    ):
        super(ImprovedCNN, self).__init__()
        
        # Initial convolution
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_channels, base_filters, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(base_filters),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        
        # Residual blocks
        self.res_block1 = self._make_res_block(base_filters, base_filters * 2)
        self.res_block2 = self._make_res_block(base_filters * 2, base_filters * 4)
        self.res_block3 = self._make_res_block(base_filters * 4, base_filters * 8)
        
        # Global Average Pooling
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(base_filters * 8, num_classes)
        )
        
    def _make_res_block(self, in_channels: int, out_channels: int) -> nn.Module:
        """Create a residual block with skip connection."""
        return ResidualBlock(in_channels, out_channels)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.res_block1(x)
        x = self.res_block2(x)
        x = self.res_block3(x)
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


class ResidualBlock(nn.Module):
    """Residual block with skip connection."""
    
    def __init__(self, in_channels: int, out_channels: int):
        super(ResidualBlock, self).__init__()
        
        self.conv1 = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=3, stride=2, padding=1
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        
        self.conv2 = nn.Conv2d(
            out_channels, out_channels,
            kernel_size=3, stride=1, padding=1
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # Skip connection with 1x1 conv if dimensions change
        self.skip = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=2),
            nn.BatchNorm2d(out_channels)
        )
        
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out += identity
        out = self.relu(out)
        
        return out


def create_baseline_model(
    num_classes: int = 38,
    model_type: str = "basic",
    **kwargs
) -> nn.Module:
    """
    Factory function to create baseline models.
    
    Args:
        num_classes: Number of output classes
        model_type: "basic" or "improved"
        **kwargs: Additional arguments for the model
        
    Returns:
        Initialized model
    """
    if model_type == "basic":
        return BaselineCNN(num_classes=num_classes, **kwargs)
    elif model_type == "improved":
        return ImprovedCNN(num_classes=num_classes, **kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


if __name__ == "__main__":
    # Test the models
    batch_size = 4
    num_classes = 38
    input_tensor = torch.randn(batch_size, 3, 224, 224)
    
    # Test BaselineCNN
    print("Testing BaselineCNN...")
    model = BaselineCNN(num_classes=num_classes)
    output = model(input_tensor)
    print(f"Input shape: {input_tensor.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test ImprovedCNN
    print("\nTesting ImprovedCNN...")
    model = ImprovedCNN(num_classes=num_classes)
    output = model(input_tensor)
    print(f"Output shape: {output.shape}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
