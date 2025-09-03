"""
Garment recommendation system for FITMI Virtual Try-On
Implements color and texture-based similarity matching and complementary item suggestions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from PIL import Image, ImageDraw
import cv2
import torchvision.transforms as transforms
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
import colorsys
import logging

logger = logging.getLogger(__name__)

class GarmentRecommendationSystem:
    """
    FITMI Garment Recommendation System
    
    Provides color and texture-based recommendations and styling advice
    as described in the paper
    """
    
    def __init__(
        self,
        feature_dim: int = 512,
        color_bins: int = 32,
        texture_model_path: Optional[str] = None,
        device: str = "cuda"
    ):
        self.feature_dim = feature_dim
        self.color_bins = color_bins
        self.device = device
        
        # Feature extraction models
        self.color_extractor = ColorFeatureExtractor(color_bins)
        self.texture_extractor = TextureFeatureExtractor(feature_dim)
        self.style_classifier = StyleClassifier()
        
        # Recommendation databases (would be loaded from actual dataset)
        self.garment_database = {}
        self.style_rules = self._load_style_rules()
        
        # Color harmony rules
        self.color_harmonies = self._init_color_harmonies()
        
        logger.info("Garment recommendation system initialized")
    
    def recommend_similar_items(
        self,
        garment_image: Union[torch.Tensor, Image.Image],
        category: str = "upper",
        top_k: int = 5,
        similarity_threshold: float = 0.7
    ) -> List[Dict]:
        """
        Recommend similar garments based on color and texture similarity
        
        Args:
            garment_image: Input garment image
            category: Garment category
            top_k: Number of recommendations
            similarity_threshold: Minimum similarity threshold
            
        Returns:
            List of similar items with metadata
        """
        # Convert to tensor if needed
        if isinstance(garment_image, Image.Image):
            garment_tensor = self._pil_to_tensor(garment_image)
        else:
            garment_tensor = garment_image
        
        # Extract features
        color_features = self.color_extractor.extract_features(garment_tensor)
        texture_features = self.texture_extractor.extract_features(garment_tensor)
        
        # Combine features
        combined_features = torch.cat([color_features, texture_features], dim=0)
        
        # Find similar items in database
        similar_items = self._find_similar_items(
            combined_features, category, top_k, similarity_threshold
        )
        
        # Add similarity scores and metadata
        recommendations = []
        for item in similar_items:
            item_features = item["features"]
            similarity_score = self._compute_similarity(combined_features, item_features)
            
            # Analyze similarity components
            color_sim = self._compute_color_similarity(color_features, item["color_features"])
            texture_sim = self._compute_texture_similarity(texture_features, item["texture_features"])
            
            recommendations.append({
                "item_id": item["id"],
                "similarity_score": similarity_score,
                "color_similarity": color_sim,
                "texture_similarity": texture_sim,
                "color_match": color_sim > 0.8,
                "texture_match": texture_sim > 0.7,
                "description": item.get("description", ""),
                "category": category,
                "price": item.get("price", 0),
                "brand": item.get("brand", ""),
                "image_url": item.get("image_url", "")
            })
        
        # Sort by similarity score
        recommendations.sort(key=lambda x: x["similarity_score"], reverse=True)
        
        return recommendations[:top_k]
    
    def recommend_complementary_items(
        self,
        garment_image: Union[torch.Tensor, Image.Image],
        category: str = "upper",
        gender: str = "unspecified",
        top_k: int = 3
    ) -> List[Dict]:
        """
        Recommend complementary items based on style rules and color harmony
        
        Args:
            garment_image: Input garment image
            category: Garment category
            gender: User gender for gender-specific recommendations
            top_k: Number of recommendations
            
        Returns:
            List of complementary items
        """
        # Convert to tensor if needed
        if isinstance(garment_image, Image.Image):
            garment_tensor = self._pil_to_tensor(garment_image)
        else:
            garment_tensor = garment_image
        
        # Extract style and color information
        dominant_colors = self._extract_dominant_colors(garment_tensor)
        style_type = self.style_classifier.classify_style(garment_tensor)
        
        # Get complementary categories
        complementary_categories = self._get_complementary_categories(category, gender)
        
        recommendations = []
        
        for comp_category in complementary_categories:
            # Find complementary colors
            comp_colors = self._find_complementary_colors(dominant_colors)
            
            # Get style-appropriate items
            comp_items = self._find_style_matching_items(
                comp_category, style_type, comp_colors, gender
            )
            
            for item in comp_items[:top_k // len(complementary_categories) + 1]:
                compatibility_score = self._compute_style_compatibility(
                    style_type, item["style"], dominant_colors, item["colors"]
                )
                
                recommendations.append({
                    "item_id": item["id"],
                    "category": comp_category,
                    "compatibility_score": compatibility_score,
                    "style_match": style_type == item["style"],
                    "color_harmony": self._check_color_harmony(dominant_colors, item["colors"]),
                    "description": item.get("description", ""),
                    "styling_tip": self._generate_styling_tip(category, comp_category, style_type),
                    "gender_specific": gender != "unspecified",
                    "price": item.get("price", 0),
                    "brand": item.get("brand", ""),
                    "image_url": item.get("image_url", "")
                })
        
        # Sort by compatibility score
        recommendations.sort(key=lambda x: x["compatibility_score"], reverse=True)
        
        return recommendations[:top_k]
    
    def generate_styling_advice(
        self,
        garment_image: Union[torch.Tensor, Image.Image],
        category: str = "upper",
        gender: str = "unspecified",
        user_image: Optional[Union[torch.Tensor, Image.Image]] = None
    ) -> str:
        """
        Generate personalized styling advice
        
        Args:
            garment_image: Input garment image
            category: Garment category
            gender: User gender
            user_image: Optional user image for personalization
            
        Returns:
            Styling advice string
        """
        # Convert to tensor if needed
        if isinstance(garment_image, Image.Image):
            garment_tensor = self._pil_to_tensor(garment_image)
        else:
            garment_tensor = garment_image
        
        # Extract garment characteristics
        dominant_colors = self._extract_dominant_colors(garment_tensor)
        style_type = self.style_classifier.classify_style(garment_tensor)
        fabric_type = self._analyze_fabric_texture(garment_tensor)
        
        # Analyze user characteristics if image provided
        user_analysis = None
        if user_image is not None:
            user_analysis = self._analyze_user_characteristics(user_image)
        
        # Generate advice components
        color_advice = self._generate_color_advice(dominant_colors, category, user_analysis)
        style_advice = self._generate_style_advice(style_type, category, gender)
        occasion_advice = self._generate_occasion_advice(style_type, fabric_type, category)
        fit_advice = self._generate_fit_advice(category, user_analysis)
        
        # Combine advice
        styling_advice = f"""
🎨 **Color & Coordination:**
{color_advice}

👔 **Style Guidelines:**
{style_advice}

🌟 **Occasion Recommendations:**
{occasion_advice}

📏 **Fit & Styling Tips:**
{fit_advice}
        """.strip()
        
        return styling_advice
    
    def _find_similar_items(
        self,
        features: torch.Tensor,
        category: str,
        top_k: int,
        threshold: float
    ) -> List[Dict]:
        """Find similar items in garment database"""
        # Placeholder implementation - in practice, this would query a real database
        similar_items = []
        
        # Mock database items
        for i in range(min(top_k * 2, 10)):  # Generate mock items
            mock_item = {
                "id": f"item_{category}_{i}",
                "features": features + torch.randn_like(features) * 0.1,
                "color_features": features[:self.color_bins],
                "texture_features": features[self.color_bins:],
                "description": f"Similar {category} item {i+1}",
                "price": np.random.randint(50, 200),
                "brand": f"Brand {chr(65 + i % 5)}",
                "image_url": f"http://example.com/item_{i}.jpg"
            }
            similar_items.append(mock_item)
        
        return similar_items
    
    def _extract_dominant_colors(
        self,
        image_tensor: torch.Tensor,
        n_colors: int = 5
    ) -> List[Tuple[float, float, float]]:
        """Extract dominant colors from image"""
        # Convert to numpy
        if image_tensor.dim() == 4:
            image_tensor = image_tensor.squeeze(0)
        
        image_np = image_tensor.permute(1, 2, 0).cpu().numpy()
        image_np = (image_np * 255).astype(np.uint8)
        
        # Reshape for clustering
        pixels = image_np.reshape(-1, 3)
        
        # Use K-means to find dominant colors
        kmeans = KMeans(n_clusters=n_colors, random_state=42, n_init=10)
        kmeans.fit(pixels)
        
        # Get cluster centers (dominant colors)
        colors = kmeans.cluster_centers_ / 255.0
        
        return [tuple(color) for color in colors]
    
    def _find_complementary_colors(
        self,
        colors: List[Tuple[float, float, float]]
    ) -> List[Tuple[float, float, float]]:
        """Find complementary colors using color theory"""
        complementary = []
        
        for r, g, b in colors:
            # Convert to HSV
            h, s, v = colorsys.rgb_to_hsv(r, g, b)
            
            # Generate complementary hue
            comp_h = (h + 0.5) % 1.0
            
            # Generate analogous hues
            analog_h1 = (h + 0.083) % 1.0  # +30 degrees
            analog_h2 = (h - 0.083) % 1.0  # -30 degrees
            
            # Convert back to RGB
            comp_rgb = colorsys.hsv_to_rgb(comp_h, s * 0.8, v)
            analog_rgb1 = colorsys.hsv_to_rgb(analog_h1, s, v * 0.9)
            analog_rgb2 = colorsys.hsv_to_rgb(analog_h2, s, v * 0.9)
            
            complementary.extend([comp_rgb, analog_rgb1, analog_rgb2])
        
        return complementary
    
    def _get_complementary_categories(
        self,
        category: str,
        gender: str
    ) -> List[str]:
        """Get complementary garment categories"""
        complement_map = {
            "upper": ["lower", "shoes", "accessories"],
            "lower": ["upper", "shoes", "accessories"], 
            "dresses": ["shoes", "accessories", "outerwear"]
        }
        
        base_complements = complement_map.get(category, ["accessories"])
        
        # Gender-specific adjustments
        if gender == "male":
            if "accessories" in base_complements:
                base_complements = [c for c in base_complements if c != "accessories"]
                base_complements.extend(["belt", "watch", "tie"])
        elif gender == "female":
            if "accessories" in base_complements:
                base_complements = [c for c in base_complements if c != "accessories"]
                base_complements.extend(["jewelry", "handbag", "scarf"])
        
        return base_complements
    
    def _find_style_matching_items(
        self,
        category: str,
        style_type: str,
        colors: List[Tuple[float, float, float]],
        gender: str
    ) -> List[Dict]:
        """Find items matching style and color criteria"""
        # Mock implementation - would query real database
        items = []
        
        for i in range(5):
            items.append({
                "id": f"{category}_{style_type}_{i}",
                "style": style_type,
                "colors": colors[:2],  # Take first 2 colors
                "description": f"{style_type.title()} {category} in matching tones",
                "price": np.random.randint(40, 150),
                "brand": f"StyleBrand {i+1}",
                "image_url": f"http://example.com/{category}_{i}.jpg"
            })
        
        return items
    
    def _compute_similarity(
        self,
        features1: torch.Tensor,
        features2: torch.Tensor
    ) -> float:
        """Compute cosine similarity between feature vectors"""
        similarity = F.cosine_similarity(features1.unsqueeze(0), features2.unsqueeze(0))
        return similarity.item()
    
    def _compute_color_similarity(
        self,
        color_features1: torch.Tensor,
        color_features2: torch.Tensor
    ) -> float:
        """Compute color similarity"""
        return F.cosine_similarity(color_features1.unsqueeze(0), color_features2.unsqueeze(0)).item()
    
    def _compute_texture_similarity(
        self,
        texture_features1: torch.Tensor,
        texture_features2: torch.Tensor
    ) -> float:
        """Compute texture similarity"""
        return F.cosine_similarity(texture_features1.unsqueeze(0), texture_features2.unsqueeze(0)).item()
    
    def _compute_style_compatibility(
        self,
        style1: str,
        style2: str,
        colors1: List[Tuple[float, float, float]],
        colors2: List[Tuple[float, float, float]]
    ) -> float:
        """Compute style compatibility score"""
        # Style matching score
        style_score = 1.0 if style1 == style2 else 0.7
        
        # Color harmony score
        color_score = 0.8 if self._check_color_harmony(colors1, colors2) else 0.5
        
        # Combined score
        return style_score * 0.6 + color_score * 0.4
    
    def _check_color_harmony(
        self,
        colors1: List[Tuple[float, float, float]],
        colors2: List[Tuple[float, float, float]]
    ) -> bool:
        """Check if colors create harmonious combination"""
        # Simple heuristic - check if any colors are complementary or analogous
        for c1 in colors1:
            for c2 in colors2:
                h1, s1, v1 = colorsys.rgb_to_hsv(*c1)
                h2, s2, v2 = colorsys.rgb_to_hsv(*c2)
                
                hue_diff = abs(h1 - h2)
                hue_diff = min(hue_diff, 1.0 - hue_diff)  # Circular distance
                
                # Check for complementary (opposite) or analogous (nearby) hues
                if 0.4 < hue_diff < 0.6 or hue_diff < 0.15:
                    return True
        
        return False
    
    def _generate_color_advice(
        self,
        colors: List[Tuple[float, float, float]],
        category: str,
        user_analysis: Optional[Dict] = None
    ) -> str:
        """Generate color coordination advice"""
        dominant_color = colors[0] if colors else (0.5, 0.5, 0.5)
        h, s, v = colorsys.rgb_to_hsv(*dominant_color)
        
        # Determine color family
        if h < 0.08 or h > 0.92:
            color_family = "red"
        elif h < 0.17:
            color_family = "orange"
        elif h < 0.33:
            color_family = "yellow"
        elif h < 0.5:
            color_family = "green"
        elif h < 0.67:
            color_family = "blue"
        else:
            color_family = "purple"
        
        advice = f"This {color_family} {category} pairs beautifully with:\n"
        
        # Suggest complementary colors
        if color_family in ["blue", "green"]:
            advice += "• Warm tones like coral, peach, or warm beige\n"
        elif color_family in ["red", "orange"]:
            advice += "• Cool tones like navy, sage green, or soft gray\n"
        elif color_family == "yellow":
            advice += "• Deep blues, rich purples, or classic navy\n"
        else:
            advice += "• Neutral tones like cream, taupe, or soft white\n"
        
        # Add user-specific advice if available
        if user_analysis and "skin_tone" in user_analysis:
            skin_tone = user_analysis["skin_tone"]
            if skin_tone == "warm":
                advice += "• For your warm skin tone: gold accessories and earth tones"
            elif skin_tone == "cool":
                advice += "• For your cool skin tone: silver accessories and jewel tones"
        
        return advice
    
    def _generate_style_advice(self, style_type: str, category: str, gender: str) -> str:
        """Generate style-specific advice"""
        advice_map = {
            "casual": f"This {category} is perfect for relaxed, everyday wear. Layer with denim or khakis for a comfortable look.",
            "formal": f"This {category} elevates any professional outfit. Pair with tailored pieces for a polished appearance.",
            "bohemian": f"This {category} embodies free-spirited style. Mix with flowing fabrics and natural textures.",
            "classic": f"This timeless {category} is a wardrobe staple. Style with other classic pieces for a refined look.",
            "trendy": f"This fashion-forward {category} makes a statement. Keep other pieces simple to let it shine."
        }
        
        base_advice = advice_map.get(style_type, f"This {category} offers versatile styling options.")
        
        # Add gender-specific tips
        if gender == "male":
            base_advice += " Consider the fit through shoulders and length for the most flattering silhouette."
        elif gender == "female":
            base_advice += " Play with proportions and silhouettes to create your desired look."
        
        return base_advice
    
    def _generate_occasion_advice(self, style_type: str, fabric_type: str, category: str) -> str:
        """Generate occasion-specific advice"""
        occasions = {
            "casual": ["weekend outings", "casual dates", "shopping trips"],
            "formal": ["business meetings", "professional events", "formal dinners"],
            "bohemian": ["festivals", "art events", "casual gatherings"],
            "classic": ["work", "networking events", "versatile daily wear"],
            "trendy": ["parties", "social events", "fashion-forward occasions"]
        }
        
        style_occasions = occasions.get(style_type, ["various occasions"])
        
        advice = f"Perfect for: {', '.join(style_occasions[:2])}"
        
        # Add fabric-specific occasions
        if fabric_type == "formal":
            advice += ", and any time you want to dress up"
        elif fabric_type == "casual":
            advice += ", and comfortable everyday activities"
        
        return advice
    
    def _generate_fit_advice(self, category: str, user_analysis: Optional[Dict] = None) -> str:
        """Generate fit and styling tips"""
        fit_tips = {
            "upper": "Ensure proper shoulder fit - this is the foundation of good fit. The hem should hit at the right length for your proportions.",
            "lower": "Focus on waist placement and leg length. The fit through hips and thighs should be comfortable while maintaining your desired silhouette.",
            "dresses": "Pay attention to shoulder line, bust fit, and overall length. The waist placement can dramatically change your silhouette."
        }
        
        base_advice = fit_tips.get(category, "Focus on fit in key areas for the most flattering look.")
        
        if user_analysis:
            body_type = user_analysis.get("body_type")
            if body_type:
                base_advice += f" For your {body_type} body type, this style can be particularly flattering when styled correctly."
        
        return base_advice
    
    def _analyze_user_characteristics(self, user_image: Union[torch.Tensor, Image.Image]) -> Dict:
        """Analyze user characteristics from image"""
        # Placeholder implementation - would use computer vision models
        return {
            "skin_tone": "warm",  # or "cool", "neutral"
            "body_type": "balanced",
            "style_preference": "classic"
        }
    
    def _analyze_fabric_texture(self, garment_tensor: torch.Tensor) -> str:
        """Analyze fabric type from texture"""
        # Placeholder implementation - would use texture analysis
        texture_score = torch.mean(torch.std(garment_tensor, dim=[1, 2]))
        
        if texture_score > 0.3:
            return "textured"
        elif texture_score > 0.15:
            return "casual" 
        else:
            return "formal"
    
    def _generate_styling_tip(self, base_category: str, comp_category: str, style_type: str) -> str:
        """Generate specific styling tip for category combination"""
        tips = {
            ("upper", "lower"): "Tuck or half-tuck for a polished look",
            ("upper", "shoes"): "Match formality levels for cohesive styling",
            ("lower", "shoes"): "Consider proportions - wider legs pair well with structured shoes",
            ("dresses", "accessories"): "Keep jewelry minimal to let the dress be the focus"
        }
        
        key = (base_category, comp_category)
        return tips.get(key, f"Balance proportions between your {base_category} and {comp_category}")
    
    def _load_style_rules(self) -> Dict:
        """Load style matching rules"""
        return {
            "formal": ["business", "evening", "classic"],
            "casual": ["relaxed", "weekend", "comfortable"],
            "bohemian": ["artistic", "free-spirited", "eclectic"],
            "classic": ["timeless", "elegant", "refined"],
            "trendy": ["fashion-forward", "modern", "statement"]
        }
    
    def _init_color_harmonies(self) -> Dict:
        """Initialize color harmony rules"""
        return {
            "complementary": 0.5,  # Opposite on color wheel
            "analogous": 0.083,    # Adjacent colors
            "triadic": 0.33,       # 120 degrees apart
            "split_complementary": [0.42, 0.58]  # Split complement
        }
    
    def _pil_to_tensor(self, image: Image.Image) -> torch.Tensor:
        """Convert PIL image to tensor"""
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        return transform(image)

class ColorFeatureExtractor(nn.Module):
    """Extract color-based features from garment images"""
    
    def __init__(self, bins: int = 32):
        super().__init__()
        self.bins = bins
    
    def extract_features(self, image_tensor: torch.Tensor) -> torch.Tensor:
        """Extract color histogram features"""
        # Convert to HSV for better color representation
        if image_tensor.dim() == 4:
            image_tensor = image_tensor.squeeze(0)
        
        # Simple color histogram (placeholder)
        # In practice, would compute proper HSV histogram
        features = torch.zeros(self.bins)
        
        for i in range(3):  # RGB channels
            channel_hist = torch.histc(
                image_tensor[i].flatten(), 
                bins=self.bins // 3, 
                min=0, 
                max=1
            )
            start_idx = i * (self.bins // 3)
            end_idx = start_idx + (self.bins // 3)
            features[start_idx:end_idx] = channel_hist
        
        return F.normalize(features, p=2, dim=0)

class TextureFeatureExtractor(nn.Module):
    """Extract texture-based features from garment images"""
    
    def __init__(self, feature_dim: int = 512):
        super().__init__()
        self.feature_dim = feature_dim
        
        # Simple CNN for texture features
        self.texture_net = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, feature_dim)
        )
    
    def extract_features(self, image_tensor: torch.Tensor) -> torch.Tensor:
        """Extract texture features using CNN"""
        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)
        
        features = self.texture_net(image_tensor)
        return F.normalize(features.squeeze(0), p=2, dim=0)

class StyleClassifier(nn.Module):
    """Classify garment style (casual, formal, bohemian, etc.)"""
    
    def __init__(self):
        super().__init__()
        self.style_classes = ["casual", "formal", "bohemian", "classic", "trendy"]
    
    def classify_style(self, image_tensor: torch.Tensor) -> str:
        """Classify style from image (placeholder implementation)"""
        # In practice, would use a trained classifier
        # For now, return random style
        import random
        return random.choice(self.style_classes)
