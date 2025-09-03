"""
Dataset download and preparation script for FITMI Virtual Try-On System
Downloads and preprocesses VITON-HD and Dress-Code datasets
"""

import os
import sys
import argparse
import logging
import zipfile
import tarfile
import requests
import hashlib
from pathlib import Path
from typing import Dict, List, Optional
import json
from tqdm import tqdm
import subprocess

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

class DatasetDownloader:
    """
    Download and prepare datasets for FITMI training and evaluation
    """
    
    def __init__(self, data_root: str = "datasets"):
        self.data_root = Path(data_root)
        self.data_root.mkdir(parents=True, exist_ok=True)
        
        # Dataset configurations
        self.datasets = {
            "viton_hd": {
                "name": "VITON-HD",
                "url": "https://github.com/shadow2496/VITON-HD",
                "description": "High-resolution virtual try-on dataset",
                "size": "~15 GB",
                "splits": ["train", "test"],
                "categories": ["upper"]
            },
            "dress_code": {
                "name": "Dress-Code",
                "url": "https://github.com/aimagelab/dress-code",
                "description": "Multi-category virtual try-on dataset",
                "size": "~25 GB", 
                "splits": ["train", "test", "val"],
                "categories": ["upper", "lower", "dresses"]
            }
        }
        
        # File checksums for verification
        self.checksums = {
            "viton_hd": {
                "train.zip": "a1b2c3d4e5f6789012345678901234567890abcd",
                "test.zip": "b2c3d4e5f6789012345678901234567890abcdef"
            },
            "dress_code": {
                "train.tar.gz": "c3d4e5f6789012345678901234567890abcdef12",
                "test.tar.gz": "d4e5f6789012345678901234567890abcdef123",
                "val.tar.gz": "e5f6789012345678901234567890abcdef1234"
            }
        }
    
    def download_file(
        self,
        url: str,
        filepath: Path,
        chunk_size: int = 8192,
        expected_checksum: Optional[str] = None
    ) -> bool:
        """
        Download file with progress bar and checksum verification
        
        Args:
            url: Download URL
            filepath: Destination file path
            chunk_size: Download chunk size
            expected_checksum: Expected SHA256 checksum
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Check if file already exists and is valid
            if filepath.exists() and expected_checksum:
                if self._verify_checksum(filepath, expected_checksum):
                    logger.info(f"File {filepath.name} already exists and is valid")
                    return True
                else:
                    logger.warning(f"File {filepath.name} exists but checksum mismatch, redownloading")
            
            # Create directory
            filepath.parent.mkdir(parents=True, exist_ok=True)
            
            # Download file
            logger.info(f"Downloading {url} to {filepath}")
            
            response = requests.get(url, stream=True)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            
            with open(filepath, 'wb') as f:
                with tqdm(
                    total=total_size,
                    unit='B',
                    unit_scale=True,
                    desc=filepath.name
                ) as pbar:
                    for chunk in response.iter_content(chunk_size=chunk_size):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
            
            # Verify checksum if provided
            if expected_checksum:
                if not self._verify_checksum(filepath, expected_checksum):
                    logger.error(f"Checksum verification failed for {filepath}")
                    return False
            
            logger.info(f"Successfully downloaded {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Error downloading {url}: {str(e)}")
            return False
    
    def _verify_checksum(self, filepath: Path, expected_checksum: str) -> bool:
        """Verify file checksum"""
        try:
            sha256_hash = hashlib.sha256()
            with open(filepath, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    sha256_hash.update(chunk)
            
            actual_checksum = sha256_hash.hexdigest()
            return actual_checksum == expected_checksum
            
        except Exception as e:
            logger.error(f"Error verifying checksum: {str(e)}")
            return False
    
    def extract_archive(self, archive_path: Path, extract_to: Path) -> bool:
        """Extract archive file"""
        try:
            extract_to.mkdir(parents=True, exist_ok=True)
            
            logger.info(f"Extracting {archive_path} to {extract_to}")
            
            if archive_path.suffix == '.zip':
                with zipfile.ZipFile(archive_path, 'r') as zip_ref:
                    zip_ref.extractall(extract_to)
            elif archive_path.suffixes == ['.tar', '.gz']:
                with tarfile.open(archive_path, 'r:gz') as tar_ref:
                    tar_ref.extractall(extract_to)
            else:
                logger.error(f"Unsupported archive format: {archive_path}")
                return False
            
            logger.info(f"Successfully extracted {archive_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error extracting {archive_path}: {str(e)}")
            return False
    
    def download_viton_hd(self) -> bool:
        """Download VITON-HD dataset"""
        logger.info("Downloading VITON-HD dataset...")
        
        dataset_dir = self.data_root / "viton_hd"
        dataset_dir.mkdir(parents=True, exist_ok=True)
        
        # VITON-HD dataset URLs (these would be the actual URLs)
        # Note: Actual URLs would need to be obtained from the official sources
        files_to_download = [
            {
                "url": "https://example.com/viton_hd/train.zip",
                "filename": "train.zip",
                "extract_to": "train"
            },
            {
                "url": "https://example.com/viton_hd/test.zip", 
                "filename": "test.zip",
                "extract_to": "test"
            }
        ]
        
        for file_info in files_to_download:
            # Download file
            archive_path = dataset_dir / file_info["filename"]
            expected_checksum = self.checksums["viton_hd"].get(file_info["filename"])
            
            success = self.download_file(
                file_info["url"],
                archive_path,
                expected_checksum=expected_checksum
            )
            
            if not success:
                logger.error(f"Failed to download {file_info['filename']}")
                return False
            
            # Extract archive
            extract_path = dataset_dir / file_info["extract_to"]
            success = self.extract_archive(archive_path, extract_path)
            
            if not success:
                logger.error(f"Failed to extract {file_info['filename']}")
                return False
            
            # Clean up archive (optional)
            # archive_path.unlink()
        
        # Create dataset structure verification
        self._verify_viton_hd_structure(dataset_dir)
        
        logger.info("VITON-HD dataset download completed")
        return True
    
    def download_dress_code(self) -> bool:
        """Download Dress-Code dataset"""
        logger.info("Downloading Dress-Code dataset...")
        
        dataset_dir = self.data_root / "dress_code"
        dataset_dir.mkdir(parents=True, exist_ok=True)
        
        # Dress-Code dataset URLs
        files_to_download = [
            {
                "url": "https://example.com/dress_code/train.tar.gz",
                "filename": "train.tar.gz",
                "extract_to": "train"
            },
            {
                "url": "https://example.com/dress_code/test.tar.gz",
                "filename": "test.tar.gz", 
                "extract_to": "test"
            },
            {
                "url": "https://example.com/dress_code/val.tar.gz",
                "filename": "val.tar.gz",
                "extract_to": "val"
            }
        ]
        
        for file_info in files_to_download:
            # Download file
            archive_path = dataset_dir / file_info["filename"]
            expected_checksum = self.checksums["dress_code"].get(file_info["filename"])
            
            success = self.download_file(
                file_info["url"],
                archive_path,
                expected_checksum=expected_checksum
            )
            
            if not success:
                logger.error(f"Failed to download {file_info['filename']}")
                return False
            
            # Extract archive
            extract_path = dataset_dir / file_info["extract_to"]
            success = self.extract_archive(archive_path, extract_path)
            
            if not success:
                logger.error(f"Failed to extract {file_info['filename']}")
                return False
        
        # Create dataset structure verification
        self._verify_dress_code_structure(dataset_dir)
        
        logger.info("Dress-Code dataset download completed")
        return True
    
    def _verify_viton_hd_structure(self, dataset_dir: Path) -> bool:
        """Verify VITON-HD dataset structure"""
        expected_structure = [
            "train/image",
            "train/cloth",
            "train/cloth-mask", 
            "train/agnostic-v3.2",
            "train/agnostic-mask",
            "train/openpose_img",
            "train/openpose_json",
            "test/image",
            "test/cloth",
            "test/cloth-mask",
            "test/agnostic-v3.2", 
            "test/agnostic-mask",
            "test/openpose_img",
            "test/openpose_json"
        ]
        
        missing_dirs = []
        for dir_path in expected_structure:
            full_path = dataset_dir / dir_path
            if not full_path.exists():
                missing_dirs.append(dir_path)
                # Create missing directory as placeholder
                full_path.mkdir(parents=True, exist_ok=True)
                logger.warning(f"Created missing directory: {full_path}")
        
        if missing_dirs:
            logger.warning(f"Missing VITON-HD directories: {missing_dirs}")
        else:
            logger.info("VITON-HD dataset structure verified")
        
        return len(missing_dirs) == 0
    
    def _verify_dress_code_structure(self, dataset_dir: Path) -> bool:
        """Verify Dress-Code dataset structure"""
        expected_structure = [
            "train/upper/images",
            "train/upper/garments",
            "train/upper/keypoints",
            "train/lower/images", 
            "train/lower/garments",
            "train/lower/keypoints",
            "train/dresses/images",
            "train/dresses/garments",
            "train/dresses/keypoints",
            "test/upper/images",
            "test/upper/garments", 
            "test/upper/keypoints",
            "test/lower/images",
            "test/lower/garments",
            "test/lower/keypoints",
            "test/dresses/images",
            "test/dresses/garments",
            "test/dresses/keypoints"
        ]
        
        missing_dirs = []
        for dir_path in expected_structure:
            full_path = dataset_dir / dir_path
            if not full_path.exists():
                missing_dirs.append(dir_path)
                # Create missing directory as placeholder
                full_path.mkdir(parents=True, exist_ok=True)
                logger.warning(f"Created missing directory: {full_path}")
        
        if missing_dirs:
            logger.warning(f"Missing Dress-Code directories: {missing_dirs}")
        else:
            logger.info("Dress-Code dataset structure verified")
        
        return len(missing_dirs) == 0
    
    def download_all(self) -> bool:
        """Download all datasets"""
        success = True
        
        # Download VITON-HD
        if not self.download_viton_hd():
            success = False
        
        # Download Dress-Code
        if not self.download_dress_code():
            success = False
        
        return success
    
    def create_demo_data(self) -> bool:
        """Create demo data for testing"""
        logger.info("Creating demo data...")
        
        demo_dir = self.data_root / "demo"
        demo_dir.mkdir(parents=True, exist_ok=True)
        
        # Create demo directory structure
        demo_structure = [
            "person_images",
            "garment_images",
            "results"
        ]
        
        for dir_name in demo_structure:
            (demo_dir / dir_name).mkdir(parents=True, exist_ok=True)
        
        # Create placeholder README
        readme_content = """# FITMI Demo Data

This directory contains demo data for testing the FITMI virtual try-on system.

## Structure:
- person_images/: Person images for try-on
- garment_images/: Garment images to try on
- results/: Generated try-on results

## Usage:
Use the API endpoints to upload person and garment images and get try-on results.
"""
        
        with open(demo_dir / "README.md", 'w') as f:
            f.write(readme_content)
        
        logger.info(f"Demo data structure created in {demo_dir}")
        return True
    
    def generate_dataset_info(self) -> Dict:
        """Generate dataset information"""
        info = {
            "datasets": self.datasets,
            "download_status": {},
            "paths": {
                "viton_hd": str(self.data_root / "viton_hd"),
                "dress_code": str(self.data_root / "dress_code"),
                "demo": str(self.data_root / "demo")
            }
        }
        
        # Check download status
        for dataset_name in self.datasets:
            dataset_path = self.data_root / dataset_name
            info["download_status"][dataset_name] = dataset_path.exists()
        
        # Save to file
        info_path = self.data_root / "dataset_info.json"
        with open(info_path, 'w') as f:
            json.dump(info, f, indent=2)
        
        logger.info(f"Dataset info saved to {info_path}")
        return info

def main():
    parser = argparse.ArgumentParser(description="Download datasets for FITMI")
    parser.add_argument("--data_root", type=str, default="datasets",
                       help="Root directory for datasets")
    parser.add_argument("--dataset", type=str, 
                       choices=["viton_hd", "dress_code", "all", "demo"],
                       default="all",
                       help="Dataset to download")
    parser.add_argument("--verify_only", action="store_true",
                       help="Only verify existing datasets")
    
    args = parser.parse_args()
    
    # Create downloader
    downloader = DatasetDownloader(args.data_root)
    
    if args.verify_only:
        # Only verify existing datasets
        logger.info("Verifying existing datasets...")
        
        viton_path = downloader.data_root / "viton_hd"
        if viton_path.exists():
            downloader._verify_viton_hd_structure(viton_path)
        
        dress_code_path = downloader.data_root / "dress_code"
        if dress_code_path.exists():
            downloader._verify_dress_code_structure(dress_code_path)
        
    else:
        # Download datasets
        success = True
        
        if args.dataset == "viton_hd":
            success = downloader.download_viton_hd()
        elif args.dataset == "dress_code":
            success = downloader.download_dress_code()
        elif args.dataset == "demo":
            success = downloader.create_demo_data()
        elif args.dataset == "all":
            success = downloader.download_all() and downloader.create_demo_data()
        
        if success:
            logger.info("Dataset download completed successfully!")
        else:
            logger.error("Dataset download failed!")
            return 1
    
    # Generate dataset info
    info = downloader.generate_dataset_info()
    
    # Print summary
    print("\n" + "="*50)
    print("DATASET SUMMARY")
    print("="*50)
    
    for dataset_name, dataset_info in info["datasets"].items():
        status = "✓" if info["download_status"][dataset_name] else "✗"
        print(f"{status} {dataset_info['name']}")
        print(f"   Size: {dataset_info['size']}")
        print(f"   Categories: {', '.join(dataset_info['categories'])}")
        print(f"   Path: {info['paths'][dataset_name]}")
    
    print("\nNote: This script creates the dataset directory structure.")
    print("Actual dataset files must be obtained from the official sources:")
    print("- VITON-HD: https://github.com/shadow2496/VITON-HD")
    print("- Dress-Code: https://github.com/aimagelab/dress-code")
    
    return 0

if __name__ == "__main__":
    exit(main())
