"""
Training script for FITMI Virtual Try-On System
Implements exact training procedure as described in the paper
"""

import os
import sys
import argparse
import logging
import yaml
import random
from pathlib import Path
from typing import Dict, Optional
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from models.fitmi_model import FITMIModel
from data.datasets import create_dataloader
from utils.metrics import FITMIMetrics, MetricTracker
from utils.image_utils import save_image, create_visualization_grid
from app.core.config import settings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

def set_seed(seed: int = 42):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def setup_distributed():
    """Setup distributed training"""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ['WORLD_SIZE'])
        gpu = int(os.environ['LOCAL_RANK'])
        
        dist.init_process_group(backend='nccl', rank=rank, world_size=world_size)
        #torch.cuda.set_device(gpu)
        device = torch.device("cpu")
        
        return rank, world_size, gpu
    else:
        return 0, 1, 0

class FITMITrainer:
    """
    FITMI model trainer implementing exact paper specifications
    """
    
    def __init__(
        self,
        config: Dict,
        model: FITMIModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: str = "cpu",
        rank: int = 0,
        world_size: int = 1
    ):
        self.config = config
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.rank = rank
        self.world_size = world_size
        
        # Training parameters from paper
        self.num_epochs = config["training"]["num_epochs"]
        self.learning_rate = config["training"]["learning_rate"]
        self.batch_size = config["training"]["batch_size"]
        self.gradient_clip = config["training"].get("gradient_clip", 1.0)
        self.save_interval = config["training"].get("save_interval", 5)
        self.val_interval = config["training"].get("val_interval", 1)
        
        # Setup optimizer - Adam as specified in paper
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=config["training"].get("weight_decay", 1e-4)
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.num_epochs,
            eta_min=self.learning_rate * 0.01
        )
        
        # Metrics and tracking
        self.metrics = FITMIMetrics(device=device)
        self.metric_tracker = MetricTracker()
        
        # Logging
        self.log_dir = Path(config["logging"]["log_dir"])
        if rank == 0:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self.writer = SummaryWriter(self.log_dir)
        else:
            self.writer = None
        
        # Checkpointing
        self.checkpoint_dir = Path(config["training"]["checkpoint_dir"])
        if rank == 0:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Current training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.best_ssim = 0.0
        
        logger.info(f"Trainer initialized for rank {rank}/{world_size}")
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        epoch_losses = {}
        num_batches = len(self.train_loader)
        
        for batch_idx, batch in enumerate(self.train_loader):
            # Move batch to device
            for key in batch:
                if isinstance(batch[key], torch.Tensor):
                    batch[key] = batch[key].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            
            try:
                # Sample random timestep for diffusion training
                batch_size = batch["person_image"].shape[0]
                timesteps = torch.randint(
                    0, 1000, (batch_size,), device=self.device
                ).long()
                
                # Forward pass through model
                outputs = self.model.forward(
                    batch["person_image"],
                    batch["cloth_image"],
                    batch["pose_map"],
                    timesteps
                )
                
                # Prepare targets for loss computation
                targets = {
                    "target_image": batch["person_image"],
                    "mask": batch.get("agnostic_mask", None)
                }
                
                # Model outputs for loss
                model_outputs = {
                    "generated_image": outputs,
                    "mask": batch.get("agnostic_mask", None)
                }
                
                # Compute losses
                losses = self.model.compute_loss(model_outputs, targets)
                total_loss = losses["total_loss"]
                
                # Backward pass
                total_loss.backward()
                
                # Gradient clipping
                if self.gradient_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), 
                        self.gradient_clip
                    )
                
                self.optimizer.step()
                
                # Accumulate losses
                for key, value in losses.items():
                    if key not in epoch_losses:
                        epoch_losses[key] = 0.0
                    epoch_losses[key] += value.item()
                
                # Logging
                if batch_idx % 50 == 0 and self.rank == 0:
                    logger.info(
                        f"Epoch {self.current_epoch}, Batch {batch_idx}/{num_batches}, "
                        f"Loss: {total_loss.item():.4f}, "
                        f"LR: {self.optimizer.param_groups[0]['lr']:.6f}"
                    )
                    
                    # Log to tensorboard
                    if self.writer:
                        for key, value in losses.items():
                            self.writer.add_scalar(
                                f"train/{key}", value.item(), self.global_step
                            )
                        self.writer.add_scalar(
                            "train/learning_rate", 
                            self.optimizer.param_groups[0]['lr'], 
                            self.global_step
                        )
                
                self.global_step += 1
                
            except Exception as e:
                logger.error(f"Error in batch {batch_idx}: {str(e)}")
                continue
        
        # Average losses
        for key in epoch_losses:
            epoch_losses[key] /= num_batches
        
        return epoch_losses
    
    def validate(self) -> Dict[str, float]:
        """Validate model"""
        self.model.eval()
        val_losses = {}
        val_metrics = {}
        num_batches = len(self.val_loader)
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(self.val_loader):
                # Move batch to device
                for key in batch:
                    if isinstance(batch[key], torch.Tensor):
                        batch[key] = batch[key].to(self.device)
                
                try:
                    # Generate try-on result
                    generated = self.model.generate_tryon(
                        batch["person_image"],
                        batch["cloth_image"],
                        batch["pose_map"],
                        category=batch["category"][0] if isinstance(batch["category"], list) else "upper"
                    )
                    
                    # Compute metrics
                    batch_metrics = self.metrics.compute_all_metrics(
                        generated,
                        batch["person_image"],
                        masks=batch.get("agnostic_mask", None)
                    )
                    
                    # Accumulate metrics
                    for key, value in batch_metrics.items():
                        if key not in val_metrics:
                            val_metrics[key] = 0.0
                        val_metrics[key] += value
                    
                    # Save visualization for first batch
                    if batch_idx == 0 and self.rank == 0:
                        self._save_validation_images(batch, generated)
                        
                except Exception as e:
                    logger.error(f"Error in validation batch {batch_idx}: {str(e)}")
                    continue
        
        # Average metrics
        for key in val_metrics:
            val_metrics[key] /= num_batches
        
        return val_metrics
    
    def _save_validation_images(self, batch: Dict, generated: torch.Tensor):
        """Save validation images for visualization"""
        try:
            # Create visualization grid
            vis_grid = create_visualization_grid(
                batch["person_image"][0],
                batch["cloth_image"][0],
                generated[0],
                batch.get("pose_map", [None])[0],
                batch.get("agnostic_mask", [None])[0]
            )
            
            # Save image
            save_path = self.log_dir / f"validation_epoch_{self.current_epoch}.jpg"
            save_image(vis_grid, str(save_path))
            
            # Log to tensorboard
            if self.writer:
                self.writer.add_image(
                    "validation/results", vis_grid, self.current_epoch
                )
                
        except Exception as e:
            logger.error(f"Error saving validation images: {str(e)}")
    
    def save_checkpoint(self, is_best: bool = False):
        """Save model checkpoint"""
        if self.rank != 0:
            return
        
        checkpoint = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "best_ssim": self.best_ssim,
            "config": self.config
        }
        
        # Save regular checkpoint
        checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{self.current_epoch}.pth"
        torch.save(checkpoint, checkpoint_path)
        
        # Save best checkpoint
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pth"
            torch.save(checkpoint, best_path)
            logger.info(f"Saved best model at epoch {self.current_epoch}")
        
        # Save latest checkpoint
        latest_path = self.checkpoint_dir / "latest_model.pth"
        torch.save(checkpoint, latest_path)
        
        logger.info(f"Saved checkpoint at epoch {self.current_epoch}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        
        self.current_epoch = checkpoint["epoch"] + 1
        self.global_step = checkpoint["global_step"]
        self.best_val_loss = checkpoint["best_val_loss"]
        self.best_ssim = checkpoint["best_ssim"]
        
        logger.info(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    
    def train(self):
        """Main training loop"""
        logger.info("Starting training...")
        
        for epoch in range(self.current_epoch, self.num_epochs):
            self.current_epoch = epoch
            
            # Train epoch
            train_losses = self.train_epoch()
            
            # Update learning rate
            self.scheduler.step()
            
            # Validation
            if epoch % self.val_interval == 0:
                val_metrics = self.validate()
                
                # Check for best model
                val_loss = val_metrics.get("l1", float('inf'))
                val_ssim = val_metrics.get("ssim", 0.0)
                
                is_best = val_ssim > self.best_ssim
                if is_best:
                    self.best_ssim = val_ssim
                    self.best_val_loss = val_loss
                
                # Log metrics
                if self.rank == 0:
                    logger.info(f"Epoch {epoch} - Val SSIM: {val_ssim:.4f}, Val Loss: {val_loss:.4f}")
                    
                    if self.writer:
                        for key, value in val_metrics.items():
                            self.writer.add_scalar(f"val/{key}", value, epoch)
                
                # Save checkpoint
                if epoch % self.save_interval == 0 or is_best:
                    self.save_checkpoint(is_best)
            
            # Log training metrics
            if self.rank == 0:
                for key, value in train_losses.items():
                    if self.writer:
                        self.writer.add_scalar(f"train_epoch/{key}", value, epoch)
                
                self.metric_tracker.update(train_losses, epoch)
        
        # Save final checkpoint
        if self.rank == 0:
            self.save_checkpoint()
            self.metric_tracker.save_metrics(self.log_dir / "training_metrics.json")
            
            if self.writer:
                self.writer.close()
        
        logger.info("Training completed!")

def main():
    parser = argparse.ArgumentParser(description="Train FITMI Virtual Try-On Model")
    parser.add_argument("--config", type=str, default="configs/paper.yaml",
                       help="Path to configuration file")
    parser.add_argument("--resume", type=str, default=None,
                       help="Path to checkpoint to resume from")
    parser.add_argument("--category", type=str, default="upper",
                       choices=["upper", "lower", "dresses"],
                       help="Garment category to train on")
    parser.add_argument("--ablation", type=str, default=None,
                       choices=["no_emasc", "no_textual_inversion", "no_pose"],
                       help="Ablation study flag")
    
    args = parser.parse_args()
    
    # Setup distributed training
    rank, world_size, gpu = setup_distributed()
    device = f"cuda:{gpu}" if torch.cuda.is_available() else "cpu"
    
    # Load configuration
    config = load_config(args.config)
    
    # Set seeds for reproducibility
    set_seed(config.get("seed", 42))
    
    # Create model
    model = FITMIModel(
        image_size=config["model"]["image_size"],
        latent_dim=config["model"]["latent_dim"],
        num_inference_steps=config["model"]["num_inference_steps"],
        guidance_scale=config["model"]["guidance_scale"],
        device=device
    )
    
    # Apply ablations if specified
    if args.ablation == "no_emasc":
        # Disable EMASC module
        model.emasc_module = nn.Identity()
        logger.info("Ablation: EMASC module disabled")
    elif args.ablation == "no_textual_inversion":
        # Disable textual inversion
        model.textual_inversion = nn.Identity()
        logger.info("Ablation: Textual inversion disabled")
    elif args.ablation == "no_pose":
        # Disable pose encoding
        model.pose_encoder = nn.Identity()
        logger.info("Ablation: Pose encoding disabled")
    
    model = model.to(device)
    
    # Wrap with DDP for distributed training
    if world_size > 1:
        model = DDP(model, device_ids=[gpu])
    
    # Create data loaders
    train_loader = create_dataloader(
        viton_hd_path=config["data"]["viton_hd_path"],
        dress_code_path=config["data"]["dress_code_path"],
        category=args.category,
        split="train",
        batch_size=config["training"]["batch_size"],
        num_workers=config["data"]["num_workers"],
        shuffle=True,
        image_size=tuple(config["data"]["image_size"])
    )
    
    val_loader = create_dataloader(
        viton_hd_path=config["data"]["viton_hd_path"],
        dress_code_path=config["data"]["dress_code_path"],
        category=args.category,
        split="test",
        batch_size=config["training"]["val_batch_size"],
        num_workers=config["data"]["num_workers"],
        shuffle=False,
        image_size=tuple(config["data"]["image_size"])
    )
    
    # Create trainer
    trainer = FITMITrainer(
        config=config,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        rank=rank,
        world_size=world_size
    )
    
    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Start training
    trainer.train()

if __name__ == "__main__":
    main()
