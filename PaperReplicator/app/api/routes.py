"""
API routes for FITMI Virtual Try-On System
"""

import os
import uuid
import logging
from typing import List, Optional
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
import torch
import numpy as np
from PIL import Image
import cv2

from models.fitmi_model import FITMIModel
from data.preprocessing import preprocess_person_image, preprocess_garment_image
from data.pose_estimation import extract_pose_maps
from utils.recommendation import GarmentRecommendationSystem
from utils.image_utils import save_image, load_image
from app.core.config import settings

logger = logging.getLogger(__name__)
router = APIRouter()

# Global model instance
fitmi_model = None
recommendation_system = None

def get_fitmi_model():
    """Get or initialize FITMI model"""
    global fitmi_model
    if fitmi_model is None:
        logger.info("Loading FITMI model...")
        fitmi_model = FITMIModel()
        # Load pre-trained weights if available
        checkpoint_path = settings.MODEL_CHECKPOINT_PATH
        if os.path.exists(checkpoint_path):
            fitmi_model.load_checkpoint(checkpoint_path)
            logger.info(f"Loaded model checkpoint from {checkpoint_path}")
        else:
            logger.warning(f"No checkpoint found at {checkpoint_path}, using random weights")
    return fitmi_model

def get_recommendation_system():
    """Get or initialize recommendation system"""
    global recommendation_system
    if recommendation_system is None:
        recommendation_system = GarmentRecommendationSystem()
    return recommendation_system

class VirtualTryOnResponse(BaseModel):
    success: bool
    message: str
    output_url: Optional[str] = None
    metadata: dict = {}

class MultiGarmentTryOnRequest(BaseModel):
    categories: List[str]

class RecommendationResponse(BaseModel):
    success: bool
    recommendations: List[dict]
    styling_advice: str

@router.post("/virtual-try-on", response_model=VirtualTryOnResponse)
async def virtual_try_on(
    user_image: UploadFile = File(...),
    garment: UploadFile = File(...),
    category: str = Form(default="upper")
):
    """
    Single garment virtual try-on endpoint
    
    Args:
        user_image: Person image file
        garment: Garment image file
        category: Garment category (upper, lower, dresses)
    """
    try:
        logger.info(f"Processing virtual try-on request for category: {category}")
        
        # Validate category
        if category not in ["upper", "lower", "dresses"]:
            raise HTTPException(status_code=400, detail="Invalid category. Must be 'upper', 'lower', or 'dresses'")
        
        # Load and validate images
        try:
            person_img = Image.open(user_image.file).convert("RGB")
            garment_img = Image.open(garment.file).convert("RGB")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid image format: {str(e)}")
        
        # Get model
        model = get_fitmi_model()
        
        # Preprocess images
        person_processed = preprocess_person_image(person_img, category)
        garment_processed = preprocess_garment_image(garment_img, category)
        
        # Extract pose maps
        pose_maps = extract_pose_maps(person_img)
        
        # Perform virtual try-on
        with torch.no_grad():
            result_image = model.generate_tryon(
                person_processed,
                garment_processed,
                pose_maps,
                category=category
            )
        
        # Save result
        output_id = str(uuid.uuid4())
        output_path = f"outputs/{output_id}.jpg"
        save_image(result_image, output_path)
        
        return VirtualTryOnResponse(
            success=True,
            message="Virtual try-on completed successfully",
            output_url=f"/outputs/{output_id}.jpg",
            metadata={
                "category": category,
                "output_id": output_id,
                "person_image_size": person_img.size,
                "garment_image_size": garment_img.size
            }
        )
        
    except Exception as e:
        logger.error(f"Error in virtual try-on: {str(e)}")
        return VirtualTryOnResponse(
            success=False,
            message=f"Virtual try-on failed: {str(e)}"
        )

@router.post("/multi-garment-tryon", response_model=VirtualTryOnResponse)
async def multi_garment_tryon(
    user_image: UploadFile = File(...),
    garments: List[UploadFile] = File(...),
    categories: str = Form(...)
):
    """
    Multiple garment virtual try-on endpoint
    
    Args:
        user_image: Person image file
        garments: List of garment image files
        categories: Comma-separated list of categories
    """
    try:
        logger.info("Processing multi-garment try-on request")
        
        # Parse categories
        category_list = [cat.strip() for cat in categories.split(",")]
        
        if len(garments) != len(category_list):
            raise HTTPException(
                status_code=400, 
                detail="Number of garments must match number of categories"
            )
        
        # Validate categories
        valid_categories = {"upper", "lower", "dresses"}
        for cat in category_list:
            if cat not in valid_categories:
                raise HTTPException(
                    status_code=400, 
                    detail=f"Invalid category '{cat}'. Must be one of: {valid_categories}"
                )
        
        # Load person image
        try:
            person_img = Image.open(user_image.file).convert("RGB")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid person image: {str(e)}")
        
        # Get model
        model = get_fitmi_model()
        
        # Process multiple garments sequentially
        current_result = person_img
        
        for i, (garment_file, category) in enumerate(zip(garments, category_list)):
            try:
                garment_img = Image.open(garment_file.file).convert("RGB")
            except Exception as e:
                raise HTTPException(
                    status_code=400, 
                    detail=f"Invalid garment image {i+1}: {str(e)}"
                )
            
            # Preprocess
            person_processed = preprocess_person_image(current_result, category)
            garment_processed = preprocess_garment_image(garment_img, category)
            pose_maps = extract_pose_maps(current_result)
            
            # Generate try-on
            with torch.no_grad():
                current_result = model.generate_tryon(
                    person_processed,
                    garment_processed,
                    pose_maps,
                    category=category
                )
        
        # Save final result
        output_id = str(uuid.uuid4())
        output_path = f"outputs/{output_id}.jpg"
        save_image(current_result, output_path)
        
        return VirtualTryOnResponse(
            success=True,
            message="Multi-garment try-on completed successfully",
            output_url=f"/outputs/{output_id}.jpg",
            metadata={
                "categories": category_list,
                "num_garments": len(garments),
                "output_id": output_id
            }
        )
        
    except Exception as e:
        logger.error(f"Error in multi-garment try-on: {str(e)}")
        return VirtualTryOnResponse(
            success=False,
            message=f"Multi-garment try-on failed: {str(e)}"
        )

@router.post("/recommend", response_model=RecommendationResponse)
async def recommend_items(
    garment_image: UploadFile = File(...),
    user_image: Optional[UploadFile] = File(None),
    gender: str = Form(default="unspecified"),
    category: str = Form(default="upper")
):
    """
    Fashion recommendation and styling advice endpoint
    
    Args:
        garment_image: Input garment image
        user_image: Optional user image for personalized recommendations
        gender: User gender for complementary recommendations
        category: Garment category
    """
    try:
        logger.info(f"Processing recommendation request for category: {category}")
        
        # Load garment image
        try:
            garment_img = Image.open(garment_image.file).convert("RGB")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid garment image: {str(e)}")
        
        # Load user image if provided
        user_img = None
        if user_image:
            try:
                user_img = Image.open(user_image.file).convert("RGB")
            except Exception as e:
                logger.warning(f"Could not load user image: {str(e)}")
        
        # Get recommendation system
        rec_system = get_recommendation_system()
        
        # Generate recommendations
        recommendations = rec_system.recommend_similar_items(
            garment_img, 
            category=category,
            top_k=5
        )
        
        # Generate complementary recommendations
        complementary_items = rec_system.recommend_complementary_items(
            garment_img,
            category=category,
            gender=gender,
            top_k=3
        )
        
        # Generate styling advice
        styling_advice = rec_system.generate_styling_advice(
            garment_img,
            category=category,
            gender=gender,
            user_image=user_img
        )
        
        # Combine all recommendations
        all_recommendations = []
        
        # Add similar items
        for item in recommendations:
            all_recommendations.append({
                "type": "similar",
                "confidence": item.get("similarity_score", 0.0),
                "description": item.get("description", ""),
                "color_match": item.get("color_match", False),
                "texture_match": item.get("texture_match", False)
            })
        
        # Add complementary items
        for item in complementary_items:
            all_recommendations.append({
                "type": "complementary",
                "confidence": item.get("compatibility_score", 0.0),
                "description": item.get("description", ""),
                "category": item.get("category", ""),
                "gender_specific": True
            })
        
        return RecommendationResponse(
            success=True,
            recommendations=all_recommendations,
            styling_advice=styling_advice
        )
        
    except Exception as e:
        logger.error(f"Error in recommendation: {str(e)}")
        return RecommendationResponse(
            success=False,
            recommendations=[],
            styling_advice=f"Recommendation failed: {str(e)}"
        )

@router.get("/model-status")
async def get_model_status():
    """Get current model status and configuration"""
    try:
        model = get_fitmi_model()
        return {
            "model_loaded": model is not None,
            "model_type": "Enhanced Latent Diffusion with Textual Inversion",
            "supported_categories": ["upper", "lower", "dresses"],
            "version": "1.0.0"
        }
    except Exception as e:
        return {
            "model_loaded": False,
            "error": str(e)
        }
