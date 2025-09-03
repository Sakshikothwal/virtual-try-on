"""
Configuration settings for FITMI Virtual Try-On System
"""

import os
from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    """Application settings"""
    
    # API Configuration
    API_V1_STR: str = "/api"
    PROJECT_NAME: str = "FITMI Virtual Try-On"
    
    # Model Configuration
    MODEL_CHECKPOINT_PATH: str = os.getenv("MODEL_CHECKPOINT_PATH", "checkpoints/fitmi_best.pth")
    DEVICE: str = os.getenv("DEVICE", "cuda" if os.path.exists("/usr/bin/nvidia-smi") else "cpu")
    
    # Dataset Configuration
    VITON_HD_PATH: str = os.getenv("VITON_HD_PATH", "datasets/viton_hd")
    DRESS_CODE_PATH: str = os.getenv("DRESS_CODE_PATH", "datasets/dress_code")
    
    # Image Processing Configuration
    IMAGE_SIZE: int = 512
    PERSON_IMAGE_SIZE: tuple = (512, 768)
    GARMENT_IMAGE_SIZE: tuple = (512, 512)
    
    # Training Configuration
    BATCH_SIZE: int = 4
    LEARNING_RATE: float = 1e-4
    NUM_EPOCHS: int = 50
    
    # Loss Weights (from paper)
    LAMBDA_L1: float = 1.0
    LAMBDA_VGG: float = 10.0
    LAMBDA_STYLE: float = 120.0
    LAMBDA_HOLE: float = 6.0
    LAMBDA_TV: float = 0.1
    
    # Diffusion Configuration
    NUM_INFERENCE_STEPS: int = 50
    GUIDANCE_SCALE: float = 7.5
    
    # Pose Estimation Configuration
    OPENPOSE_MODEL_PATH: str = os.getenv("OPENPOSE_MODEL_PATH", "models/openpose")
    DENSEPOSE_MODEL_PATH: str = os.getenv("DENSEPOSE_MODEL_PATH", "models/densepose")
    
    # Recommendation Configuration
    RECOMMENDATION_TOP_K: int = 5
    SIMILARITY_THRESHOLD: float = 0.7
    
    # Output Configuration
    OUTPUT_DIR: str = "outputs"
    CHECKPOINT_DIR: str = "checkpoints"
    LOGS_DIR: str = "logs"
    
    # Evaluation Configuration
    EVAL_BATCH_SIZE: int = 1
    EVAL_NUM_WORKERS: int = 4
    
    class Config:
        env_file = ".env"
        case_sensitive = True

# Create global settings instance
settings = Settings()

# Ensure directories exist
for directory in [settings.OUTPUT_DIR, settings.CHECKPOINT_DIR, settings.LOGS_DIR]:
    os.makedirs(directory, exist_ok=True)
