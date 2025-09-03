# FITMI: Enhanced Latent Diffusion Model for Virtual Try-On

🎯 **Revolutionizing online shopping with FITMI: a realistic virtual try-on solution**

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 📖 Overview

FITMI is a state-of-the-art virtual try-on system that leverages Enhanced Latent Diffusion Models with Textual Inversion to generate high-quality, realistic virtual try-on results. Unlike traditional GAN-based approaches, FITMI produces superior image quality with detailed textures and accurate garment fitting.

### 🔥 Key Features

- **Enhanced Latent Diffusion Model**: Advanced generative architecture for high-quality image synthesis
- **Textual Inversion Network**: Learns garment-specific embeddings for improved conditioning
- **EMASC Module**: Enhanced Mask-Aware Skip Connection for better feature fusion
- **Multi-Dataset Support**: Works with VITON-HD and Dress-Code datasets
- **Comprehensive Evaluation**: SSIM, FID, LPIPS, and IoU metrics
- **RESTful API**: FastAPI-based endpoints for easy integration
- **Recommendation System**: Color and texture-based garment suggestions

### 🏆 Performance

| Dataset | SSIM ↑ | FID ↓ | LPIPS ↓ |
|---------|--------|-------|---------|
| VITON-HD | **0.825** | **9.71** | **0.174** |
| Dress-Code | **0.812** | **11.43** | **0.189** |

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended)
- 16GB+ RAM
- 50GB+ storage for datasets

### Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd fitmi-virtual-tryon
