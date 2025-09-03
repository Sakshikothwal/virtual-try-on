# FITMI Virtual Try-On System

## Overview

FITMI is a cutting-edge virtual try-on system that uses Enhanced Latent Diffusion Models with Textual Inversion to create realistic virtual clothing try-on experiences. The system leverages state-of-the-art computer vision and deep learning techniques to generate high-quality, photorealistic results where users can virtually try on different garments.

The core innovation lies in combining three key architectural components:
- Enhanced Latent Diffusion Model as the generative backbone
- Textual Inversion Network for learning garment-specific embeddings
- Enhanced Mask-Aware Skip Connection (EMASC) module for improved feature fusion

The system supports multiple datasets (VITON-HD and Dress-Code) and provides comprehensive evaluation metrics including SSIM, FID, LPIPS, and IoU to ensure research-grade quality and reproducibility.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Core Model Architecture
The system is built around the FITMI model (`FITMIModel`) which integrates three main components:
- **Enhanced Latent Diffusion Model**: Handles the core image generation using a diffusion process with 1000 timesteps and configurable beta scheduling
- **Textual Inversion Network**: Learns garment-specific embeddings with 4 learnable tokens and 768-dimensional embeddings to better condition the generation process
- **EMASC Module**: Implements multi-scale feature fusion with mask-aware attention across 4 scales to improve garment-person integration

### Data Processing Pipeline
The system uses a sophisticated preprocessing pipeline:
- **Pose Estimation**: Integrates both OpenPose and DensePose for extracting human pose information
- **Image Preprocessing**: Custom preprocessing for different datasets (VITON-HD at 512x768, Dress-Code with multiple categories)
- **Dataset Management**: Unified dataset interface supporting both VITON-HD and Dress-Code with automatic category selection

### Loss Function Design
The training uses a combined loss function with multiple components and specific weights from the paper:
- L1 reconstruction loss (λ=1.0)
- VGG perceptual loss (λ=10.0) 
- Style loss (λ=120.0)
- Hole loss (λ=6.0)
- Total variation loss (λ=0.1)

### API Architecture
Built with FastAPI framework providing three main endpoints:
- Single garment try-on (`/api/virtual-try-on`)
- Multi-garment try-on (`/api/multi-garment-tryon`)
- Fashion recommendation system (`/api/recommend`)

The API handles image upload, preprocessing, model inference, and result delivery with proper error handling and logging.

### Training and Evaluation Framework
Comprehensive training pipeline with:
- Configurable hyperparameters matching paper specifications
- Distributed training support
- Tensorboard logging for monitoring
- Reproducibility through fixed seeds
- Complete evaluation suite reproducing paper metrics and visualizations

### Recommendation System
Advanced recommendation engine providing:
- Color harmony analysis
- Texture-based similarity matching
- Style classification and compatibility rules
- Complementary item suggestions

## External Dependencies

### Core ML Frameworks
- **PyTorch 2.0+**: Primary deep learning framework for model implementation and training
- **torchvision**: Image processing and pre-trained model utilities
- **diffusers**: Hugging Face library for diffusion model components

### Computer Vision Libraries
- **OpenCV**: Image processing, pose estimation, and computer vision operations
- **PIL/Pillow**: Image loading, saving, and basic manipulations
- **scikit-image**: Advanced image metrics like SSIM calculation

### API and Web Framework
- **FastAPI**: Modern Python web framework for building the REST API
- **Uvicorn**: ASGI server for running the FastAPI application
- **Pydantic**: Data validation and settings management

### Scientific Computing
- **NumPy**: Numerical computations and array operations
- **SciPy**: Scientific computing for metrics like FID calculation
- **scikit-learn**: Machine learning utilities for clustering and similarity metrics

### Visualization and Monitoring
- **Matplotlib**: Plotting and visualization for evaluation results
- **seaborn**: Statistical data visualization
- **tensorboard**: Training monitoring and logging
- **tqdm**: Progress bars for long-running operations

### Dataset and Storage
- **pandas**: Data manipulation for dataset management
- **requests**: HTTP library for dataset downloads
- **pathlib**: Modern path handling throughout the codebase

### Development and Utilities
- **logging**: Comprehensive logging throughout the application
- **yaml**: Configuration file parsing
- **argparse**: Command-line argument parsing for scripts

### External Models and Datasets
- **VITON-HD Dataset**: High-resolution virtual try-on dataset for training and evaluation
- **Dress-Code Dataset**: Multi-category fashion dataset supporting upper, lower, and dress categories
- **OpenPose Models**: Pre-trained pose estimation models for human pose detection
- **DensePose Models**: Dense pose estimation for detailed human body understanding
- **InceptionV3**: Pre-trained model for FID metric calculation
- **LPIPS Models**: Learned perceptual similarity models for evaluation