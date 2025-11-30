#!/usr/bin/env python3
"""
Download PlantVillage dataset from Kaggle.

This script provides automated download of the PlantVillage dataset
using the Kaggle API or provides manual download instructions.

Usage:
    python scripts/download_dataset.py

Requirements:
    - kaggle package installed (pip install kaggle)
    - Kaggle API credentials configured (~/.kaggle/kaggle.json)
"""

import os
import sys
import zipfile
import shutil
from pathlib import Path


def get_project_root():
    """Get the project root directory."""
    return Path(__file__).parent.parent


def check_kaggle_credentials():
    """Check if Kaggle API credentials are configured."""
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    return kaggle_json.exists()


def download_with_kaggle():
    """Download dataset using Kaggle API."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()

        project_root = get_project_root()
        raw_path = project_root / "data" / "raw"

        print("Downloading PlantVillage dataset from Kaggle...")
        print(f"Destination: {raw_path}")

        # Download the dataset
        api.dataset_download_files(
            "emmarex/plantdisease",
            path=str(raw_path),
            unzip=True
        )

        print("Download complete!")
        return True

    except Exception as e:
        print(f"Error downloading with Kaggle API: {e}")
        return False


def download_with_huggingface():
    """Alternative download using HuggingFace datasets."""
    try:
        print("Attempting download via HuggingFace...")

        # Try using huggingface_hub if available
        from huggingface_hub import hf_hub_download, snapshot_download

        project_root = get_project_root()
        raw_path = project_root / "data" / "raw"

        # PlantVillage is available on HuggingFace
        print("Downloading from HuggingFace Hub...")
        snapshot_download(
            repo_id="sagar29/PlantVillage",
            repo_type="dataset",
            local_dir=str(raw_path / "PlantVillage")
        )

        print("Download complete!")
        return True

    except ImportError:
        print("huggingface_hub not installed. Install with: pip install huggingface_hub")
        return False
    except Exception as e:
        print(f"Error downloading from HuggingFace: {e}")
        return False


def print_manual_instructions():
    """Print manual download instructions."""
    project_root = get_project_root()
    raw_path = project_root / "data" / "raw"

    print("\n" + "=" * 60)
    print("MANUAL DOWNLOAD INSTRUCTIONS")
    print("=" * 60)
    print("\nOption 1: Kaggle Website (Easiest)")
    print("-" * 40)
    print("1. Go to: https://www.kaggle.com/datasets/emmarex/plantdisease")
    print("2. Click 'Download' button (requires Kaggle account)")
    print(f"3. Extract the contents to: {raw_path}")
    print("\nOption 2: Setup Kaggle API")
    print("-" * 40)
    print("1. Create Kaggle account at https://www.kaggle.com")
    print("2. Go to Account Settings -> API -> Create New Token")
    print("3. Save kaggle.json to ~/.kaggle/kaggle.json")
    print("4. Run: chmod 600 ~/.kaggle/kaggle.json")
    print("5. Re-run this script")
    print("\nOption 3: Using Kaggle CLI")
    print("-" * 40)
    print(f"kaggle datasets download -d emmarex/plantdisease -p {raw_path} --unzip")
    print("\nOption 4: Using HuggingFace")
    print("-" * 40)
    print("pip install huggingface_hub")
    print("Then re-run this script")
    print("\n" + "=" * 60)


def verify_dataset():
    """Verify the dataset is correctly downloaded."""
    project_root = get_project_root()
    raw_path = project_root / "data" / "raw"

    # Check for PlantVillage directory structure
    possible_paths = [
        raw_path / "PlantVillage",
        raw_path / "plantvillage dataset" / "color",
        raw_path / "PlantVillage-Dataset",
    ]

    for path in possible_paths:
        if path.exists() and path.is_dir():
            # Count subdirectories (each class is a subdirectory)
            subdirs = [d for d in path.iterdir() if d.is_dir()]
            if len(subdirs) > 0:
                print(f"\nDataset found at: {path}")
                print(f"Number of classes: {len(subdirs)}")

                # Count total images
                total_images = 0
                for subdir in subdirs:
                    images = list(subdir.glob("*.jpg")) + list(subdir.glob("*.JPG")) + \
                             list(subdir.glob("*.png")) + list(subdir.glob("*.PNG"))
                    total_images += len(images)

                print(f"Total images: {total_images}")
                return True

    return False


def main():
    """Main function to download the dataset."""
    print("=" * 60)
    print("PlantVillage Dataset Downloader")
    print("=" * 60)

    # Check if dataset already exists
    if verify_dataset():
        print("\nDataset already exists. Skipping download.")
        return

    # Try Kaggle API first
    if check_kaggle_credentials():
        print("\nKaggle credentials found. Attempting download...")
        if download_with_kaggle():
            if verify_dataset():
                print("\nDataset downloaded and verified successfully!")
                return
    else:
        print("\nKaggle credentials not found.")

    # Try HuggingFace as backup
    print("\nAttempting download via HuggingFace...")
    if download_with_huggingface():
        if verify_dataset():
            print("\nDataset downloaded and verified successfully!")
            return

    # If all else fails, print manual instructions
    print_manual_instructions()

    print("\nAfter downloading manually, run this script again to verify.")


if __name__ == "__main__":
    main()
