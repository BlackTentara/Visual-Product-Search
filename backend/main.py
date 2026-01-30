"""
FastAPI Backend for Visual Product Search & Price Comparison
Using CLIP + OCR + Web Scraping (Sustainable approach without YOLO training)
"""

import os
import sys
import time
import asyncio
import base64
from io import BytesIO
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
from typing import Dict, List
import logging

# Fix Windows console encoding for Unicode emoji support
os.environ['PYTHONIOENCODING'] = 'utf-8'

# Import our modules
from modules.image_processor import ImageProcessor
from modules.query_builder import QueryBuilder
from modules.similarity_matcher import SimilarityMatcher
from modules.price_comparator import PriceComparator
from scrapers.tokopedia_scraper import TokopediaScraper
from scrapers.lazada_scraper import LazadaScraper

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Visual Product Search API",
    description="Sustainable visual search using CLIP + OCR + Similarity Matching",
    version="2.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances (loaded once at startup)
image_processor = None
query_builder = None
similarity_matcher = None
price_comparator = None

@app.on_event("startup")
async def startup_event():
    """Initialize models on startup"""
    global image_processor, query_builder, similarity_matcher, price_comparator

    logger.info("="*70)
    logger.info("VISUAL PRODUCT SEARCH SYSTEM - SUSTAINABLE APPROACH")
    logger.info("="*70)
    logger.info("Initializing CLIP and OCR models (one-time loading)...")

    try:
        image_processor = ImageProcessor()
        query_builder = QueryBuilder()
        similarity_matcher = SimilarityMatcher(image_processor)
        price_comparator = PriceComparator()

        logger.info("✓ All models loaded successfully!")
        logger.info("="*70)
    except Exception as e:
        logger.error(f"✗ Failed to load models: {e}")
        raise

def image_to_base64(img) -> str:
    """Convert PIL Image to base64 string"""
    buffered = BytesIO()
    img.save(buffered, format="JPEG", quality=85)
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return f"data:image/jpeg;base64,{img_str}"

@app.get("/")
async def root():
    """Health check"""
    return {
        "status": "healthy",
        "system": "Visual Product Search & Price Comparison",
        "approach": "CLIP + OCR + Similarity Matching (Sustainable)",
        "platforms": ["Tokopedia", "Lazada"]
    }

@app.post("/test-clip")
async def test_clip_detection(image: UploadFile = File(...)):
    """
    Test endpoint for CLIP detection and query building
    Returns: OCR texts, CLIP detection, colors, visual features, search query
    """
    try:
        from PIL import Image

        # Save uploaded image
        upload_dir = "uploads"
        os.makedirs(upload_dir, exist_ok=True)
        image_path = os.path.join(upload_dir, f"test_{int(time.time())}_{image.filename}")

        with open(image_path, "wb") as f:
            content = await image.read()
            f.write(content)

        # 1. OCR + CLIP Embedding
        texts, embedding = image_processor.process_image_simple(image_path)

        # 2. CLIP Detection
        clip_detection = image_processor.generate_specific_description(embedding)

        # 3. Colors
        input_img = Image.open(image_path)
        if input_img.mode == 'RGBA':
            background = Image.new('RGB', input_img.size, (255, 255, 255))
            background.paste(input_img, mask=input_img.split()[3])
            input_img = background
        elif input_img.mode != 'RGB':
            input_img = input_img.convert('RGB')

        dominant_colors = similarity_matcher.extract_dominant_color(input_img, num_colors=3)
        color_name = image_processor.detect_color_name(dominant_colors)
        is_color_sensitive = image_processor.is_color_sensitive_item(clip_detection)

        # 4. Visual Features
        visual_features = similarity_matcher.extract_visual_features(input_img)

        # 5. Build Intelligent Query - Pure algorithmic approach
        # Detect brand - Scoring system to find best candidate
        brand = None

        if texts:
            brand_candidates = []

            for i, text in enumerate(texts[:8]):  # Check more candidates
                text_clean = text.strip()

                # Skip if too short/long, but allow special characters (e.g., azarıne with Turkish ı)
                if len(text_clean) < 3 or len(text_clean) > 12:
                    continue

                # Must be mostly alphabetic (at least 80% letters)
                alpha_ratio = sum(c.isalpha() for c in text_clean) / len(text_clean)
                if alpha_ratio < 0.8:
                    continue

                # Calculate score based on multiple factors
                score = 0.0

                # Factor 1: Position (earlier = MUCH higher score - brands appear at top)
                position_score = 1.0 - (i * 0.08)  # Decay slower
                score += position_score * 50  # Increased from 30 to 50 points max

                # Factor 2: Typography
                is_title = text_clean.istitle()
                is_short_caps = text_clean.isupper() and 3 <= len(text_clean) <= 10

                if is_title:
                    score += 40  # Title case strongly suggests brand
                elif is_short_caps:
                    score += 20  # ALL CAPS could be brand or feature
                elif i == 0:
                    # First word gets bonus even if lowercase (OCR errors on brand names)
                    score += 35  # Almost as good as title case

                # Factor 3: Length (brands typically 4-10 chars)
                length = len(text_clean)
                if 4 <= length <= 8:
                    score += 20  # Ideal brand length
                elif length == 3:
                    score += 5   # Too short (SPF, PA, etc.) - lower score
                elif length > 8:
                    score += 10  # Longer names possible but less common

                # Factor 4: Repetition (brands appear multiple times)
                occurrences = sum(1 for t in texts if t.strip().lower() == text_clean.lower())
                if occurrences > 1:
                    score += 15 * min(occurrences - 1, 2)  # Up to 30 points

                brand_candidates.append((score, text_clean, i))

            # Select highest scoring candidate
            if brand_candidates:
                brand_candidates.sort(reverse=True, key=lambda x: x[0])
                brand = brand_candidates[0][1]

        # Extract numeric features (SPF, volume, weight, etc.)
        # Skip texts with special chars like &, %, ( ) - these are ingredients/descriptions
        numeric_features = []
        if texts:
            for text in texts:
                # Skip if contains special characters (ingredient/description indicators)
                if any(char in text for char in ['&', '%', '(', ')', ':', '/', '*']):
                    continue

                # SPF numbers (15-100)
                if text.lower().startswith('spf') and len(text) > 3:
                    numeric_features.append(text.upper())
                elif text.isdigit() and 15 <= int(text) <= 100:
                    # Standalone number in SPF range
                    numeric_features.append(f"SPF{text}")
                # Volume/weight (50ml, 100g, etc.)
                elif any(char.isdigit() for char in text) and any(c in text.lower() for c in ['ml', 'g', 'mg', 'l']):
                    numeric_features.append(text)

        # Check if OCR contains product type (PRIORITY over CLIP)
        # Pass CLIP detection for validation - if OCR matches CLIP, high confidence!
        ocr_product_type = image_processor.find_product_type_in_ocr(texts, clip_detection) if texts else None

        # Build query - OCR product type > CLIP detection
        query_parts = []

        # 1. Brand (from typography/position)
        if brand:
            query_parts.append(brand)

        # 2. Product type (OCR priority, CLIP fallback)
        if ocr_product_type:
            # OCR explicitly mentions product type → Trust OCR!
            query_parts.append(ocr_product_type)
        else:
            # No product type in OCR → Use CLIP
            query_parts.append(clip_detection)

        # 3. Numeric features (SPF, volume, weight)
        query_parts.extend(numeric_features)

        # 4. Color (for color-sensitive items like fashion/clothing)
        # Add color even if brand exists, because "black BOSS t-shirt" is more specific
        product_type = ocr_product_type or clip_detection
        if color_name and is_color_sensitive:
            query_parts.insert(0, color_name)

        # Final fallback if still empty (shouldn't happen with CLIP)
        if len(query_parts) == 0:
            if color_name and is_color_sensitive:
                query_parts.append(color_name)
            if texts:
                query_parts.extend([t for t in texts[:2] if len(t) > 2])

        search_query = ' '.join(query_parts)
        search_query = ' '.join(dict.fromkeys(search_query.split()))

        # Convert numpy types to Python native types
        dominant_colors_list = [[int(c) for c in color] for color in dominant_colors]
        visual_features_dict = {k: float(v) for k, v in visual_features.items()}

        return {
            "ocr_texts": texts,
            "clip_detection": clip_detection,
            "dominant_colors": dominant_colors_list,
            "color_name": color_name,
            "is_color_sensitive": is_color_sensitive,
            "visual_features": visual_features_dict,
            "search_query": search_query
        }

    except Exception as e:
        logger.error(f"Test CLIP error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/test-similarity")
async def test_similarity_matching(
    input_image: UploadFile = File(...),
    product_url: str = "",
    product_image: UploadFile = File(None),
    user_crop: str = Form(None)
):
    """
    Test endpoint for similarity matching breakdown
    Compares input image with either a product URL or uploaded image
    Returns: Stage 1 (CLIP), Stage 2 (Visual+Color), Final Score

    Args:
        input_image: Input image file
        product_url: Optional product image URL
        product_image: Optional product image file
        user_crop: Optional JSON string with user crop coordinates {"x": 0, "y": 0, "width": 100, "height": 100}
    """
    try:
        from PIL import Image
        import requests
        from io import BytesIO
        import json

        # Save input image
        upload_dir = "uploads"
        os.makedirs(upload_dir, exist_ok=True)
        input_path = os.path.join(upload_dir, f"test_input_{int(time.time())}_{input_image.filename}")

        with open(input_path, "wb") as f:
            content = await input_image.read()
            f.write(content)

        # Process input image
        input_img = Image.open(input_path)
        if input_img.mode == 'RGBA':
            background = Image.new('RGB', input_img.size, (255, 255, 255))
            background.paste(input_img, mask=input_img.split()[3])
            input_img = background
        elif input_img.mode != 'RGB':
            input_img = input_img.convert('RGB')

        # Apply user crop first if provided
        if user_crop:
            try:
                crop_coords = json.loads(user_crop)
                x = int(crop_coords.get('x', 0))
                y = int(crop_coords.get('y', 0))
                width = int(crop_coords.get('width', input_img.width))
                height = int(crop_coords.get('height', input_img.height))

                logger.info(f"Test-similarity: ✂️ Applying USER MANUAL CROP: x={x}, y={y}, w={width}, h={height}")
                input_cropped = input_img.crop((x, y, x + width, y + height))
                input_bbox = (x, y, x + width, y + height)
                logger.info(f"      ✓ Using user's manual crop directly (no auto-detection)")
            except Exception as e:
                logger.warning(f"⚠ Failed to apply user crop in test-similarity: {str(e)}, using auto-detection")
                input_cropped, input_bbox = similarity_matcher.get_cropped_object(input_img)
        else:
            # Get cropped input image using automatic detection
            logger.info(f"Test-similarity: 🤖 Using AUTO CROP detection...")
            input_cropped, input_bbox = similarity_matcher.get_cropped_object(input_img)
            logger.info(f"      ✓ Auto-detected object at bbox: {input_bbox}")

        # Extract input features from the cropped image
        texts, input_embedding = image_processor.process_image_simple(input_path)
        input_colors = similarity_matcher.extract_dominant_color(input_cropped, num_colors=3)
        input_visual_features = similarity_matcher.extract_visual_features(input_cropped)

        # Get product image (either from URL or upload)
        if product_image:
            # Upload case
            product_path = os.path.join(upload_dir, f"test_product_{int(time.time())}_{product_image.filename}")
            with open(product_path, "wb") as f:
                content = await product_image.read()
                f.write(content)
            product_img = Image.open(product_path)
        else:
            # URL case
            response = requests.get(product_url, timeout=10)
            product_img = Image.open(BytesIO(response.content))

        if product_img.mode == 'RGBA':
            background = Image.new('RGB', product_img.size, (255, 255, 255))
            background.paste(product_img, mask=product_img.split()[3])
            product_img = background
        elif product_img.mode != 'RGB':
            product_img = product_img.convert('RGB')

        # Extract product features
        product_embedding = similarity_matcher.generate_embedding_from_pil(product_img)

        if product_embedding is None:
            raise ValueError("Failed to generate product image embedding")

        product_colors = similarity_matcher.extract_dominant_color(product_img, num_colors=3)
        product_visual_features = similarity_matcher.extract_visual_features(product_img)

        # Get cropped product image
        product_cropped, product_bbox = similarity_matcher.get_cropped_object(product_img)

        # Calculate NEW Pinterest-inspired similarities
        import numpy as np

        # 1. CLIP Embedding Similarity
        clip_score = similarity_matcher.calculate_similarity(input_embedding, product_embedding)
        if clip_score is None or (isinstance(clip_score, float) and np.isnan(clip_score)):
            logger.error(f"CLIP score is invalid")
            raise ValueError("CLIP similarity calculation failed")

        # 2. ORB Feature Matching
        try:
            feature_score = similarity_matcher.calculate_feature_similarity(input_cropped, product_cropped)
        except Exception as e:
            logger.warning(f"Feature matching failed: {e}")
            feature_score = 0.3

        # 3. Color Histogram Similarity
        try:
            hist_score = similarity_matcher.calculate_histogram_similarity(input_cropped, product_cropped)
        except Exception as e:
            logger.warning(f"Histogram similarity failed: {e}")
            hist_score = 0.5

        # 4. SSIM Structural Similarity
        try:
            ssim_score = similarity_matcher.calculate_ssim_similarity(input_cropped, product_cropped)
        except Exception as e:
            logger.warning(f"SSIM similarity failed: {e}")
            ssim_score = 0.5

        # Pinterest-inspired Final Score (CLIP-dominant, robust to cropping)
        similarity_score = (
            0.70 * clip_score +      # Deep visual features (HIGHEST - robust to variations)
            0.20 * hist_score +      # Color distribution (distinguishes variants)
            0.10 * ssim_score        # Structural backup
            # ORB removed: too sensitive to cropping (39% for identical products!)
        )

        # Detect categories using CLIP
        input_category = image_processor.generate_specific_description(input_embedding)
        product_category = image_processor.generate_specific_description(product_embedding)

        # Convert numpy types to Python native types
        input_colors_list = [[int(c) for c in color] for color in input_colors]
        product_colors_list = [[int(c) for c in color] for color in product_colors]
        input_visual_dict = {k: float(v) for k, v in input_visual_features.items()}
        product_visual_dict = {k: float(v) for k, v in product_visual_features.items()}

        # Convert cropped images to base64
        input_cropped_base64 = image_to_base64(input_cropped)
        product_cropped_base64 = image_to_base64(product_cropped)

        return {
            # New Pinterest-inspired metrics
            "similarity_score": float(similarity_score),
            "clip_score": float(clip_score),
            "feature_score": float(feature_score),
            "hist_score": float(hist_score),
            "ssim_score": float(ssim_score),
            # Category detection
            "input_category": input_category,
            "product_category": product_category,
            # Cropped images
            "input_cropped_image": input_cropped_base64,
            "input_bbox": input_bbox,
            "product_cropped_image": product_cropped_base64,
            "product_bbox": product_bbox,
            # Legacy fields (for backwards compatibility)
            "input_colors": input_colors_list,
            "product_colors": product_colors_list
        }

    except Exception as e:
        logger.error(f"Test similarity error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "models_loaded": {
            "image_processor": image_processor is not None,
            "query_builder": query_builder is not None,
            "similarity_matcher": similarity_matcher is not None,
            "price_comparator": price_comparator is not None
        }
    }

@app.get("/test-spell-check")
async def test_spell_check(query: str = "Wipson"):
    """Test Google JSON API spell check with vocabulary"""
    result = image_processor.google_json_spell_check(query)
    return {
        "original_query": query,
        "corrected_query": result,
        "correction_found": result is not None,
        "vocabulary_size": len(image_processor.COMMON_BRANDS)
    }

@app.post("/search")
async def search_product(
    image: UploadFile = File(...),
    user_crop: str = Form(None),
    is_pre_cropped: str = Form(None)
):
    """
    Main endpoint: Visual product search with price comparison

    Pipeline:
    1. Upload image -> [Optional: Apply user crop] -> OCR text extraction + Image enhancement
    2. Generate CLIP embedding + Category classification
    3. Build category-aware search query from OCR text
    4. Scrape Tokopedia + Lazada (with retry)
    5. Match products using CLIP similarity
    6. Compare prices across platforms
    7. Return ranked results

    Args:
        image: Uploaded image file
        user_crop: Optional JSON string with user crop coordinates {"x": 0, "y": 0, "width": 100, "height": 100}
    """
    start_time = time.time()
    image_path = None

    try:
        logger.info(f"\n{'='*70}")
        logger.info(f"NEW SEARCH REQUEST: {image.filename}")
        logger.info(f"{'='*70}")

        # Save uploaded image temporarily
        upload_dir = "uploads"
        os.makedirs(upload_dir, exist_ok=True)

        image_path = os.path.join(upload_dir, f"temp_{int(time.time())}_{image.filename}")
        with open(image_path, "wb") as f:
            content = await image.read()
            f.write(content)

        stage1_start = time.time()
        logger.info(f"[1/8] Image saved: {image_path}")

        # PHASE 1A: Handle cropping based on mode
        stage2_start = time.time()
        logger.info("[2/8] Detecting object and cropping...")
        from PIL import Image as PILImage
        import json

        input_img_full = PILImage.open(image_path)
        if input_img_full.mode == 'RGBA':
            background = PILImage.new('RGB', input_img_full.size, (255, 255, 255))
            background.paste(input_img_full, mask=input_img_full.split()[3])
            input_img_full = background
        elif input_img_full.mode != 'RGB':
            input_img_full = input_img_full.convert('RGB')

        # Check if image is already cropped by frontend
        if is_pre_cropped == 'true':
            logger.info(f"      ✂️ Image is PRE-CROPPED by frontend (manual crop mode)")
            logger.info(f"      ✓ Using uploaded image directly without any additional cropping")
            input_cropped = input_img_full
            input_bbox = (0, 0, input_img_full.width, input_img_full.height)
        elif user_crop:
            # Legacy: Backend-side crop (shouldn't be used anymore with new frontend)
            try:
                crop_coords = json.loads(user_crop)
                x = int(crop_coords.get('x', 0))
                y = int(crop_coords.get('y', 0))
                width = int(crop_coords.get('width', input_img_full.width))
                height = int(crop_coords.get('height', input_img_full.height))

                logger.info(f"      ✂️ Applying USER MANUAL CROP: x={x}, y={y}, w={width}, h={height}")
                input_cropped = input_img_full.crop((x, y, x + width, y + height))
                input_bbox = (x, y, x + width, y + height)
                logger.info(f"      ✓ Using user's manual crop directly (no auto-detection)")
            except Exception as e:
                logger.warning(f"⚠ Failed to apply user crop: {str(e)}, using auto-detection")
                input_cropped, input_bbox = similarity_matcher.get_cropped_object(input_img_full)
        else:
            # Auto crop mode: detect and crop automatically
            logger.info(f"      🤖 Using AUTO CROP detection...")
            input_cropped, input_bbox = similarity_matcher.get_cropped_object(input_img_full)
            logger.info(f"      ✓ Auto-detected object at bbox: {input_bbox}")

        # Save cropped image for OCR
        cropped_path = os.path.join(upload_dir, f"cropped_{int(time.time())}_{image.filename}")
        input_cropped.save(cropped_path)
        stage2_time = time.time() - stage2_start
        logger.info(f"      Cropped image saved for OCR: {cropped_path} ({stage2_time:.2f}s)")

        # PHASE 1B: Image Processing (OCR on CROPPED image + CLIP on full image)
        stage3_start = time.time()
        logger.info("[3/8] Processing cropped image (OCR + CLIP detection + color extraction)...")
        try:
            # OCR on cropped image (better text detection)
            texts = image_processor.extract_text_from_image(cropped_path)
            logger.info(f"      OCR found {len(texts)} text elements from cropped image: {texts[:3] if texts else 'None'}")

            # CLIP embedding on full image (better category detection)
            embedding = image_processor.generate_clip_embedding(image_path)

        except Exception as e:
            logger.warning(f"⚠ Image processing partial failure: {str(e)}")
            # Fallback: try without enhancement
            texts = []
            embedding = image_processor.generate_clip_embedding(image_path)
            logger.info("      Using fallback: pure visual search (no OCR)")

        # Extract dominant colors and visual features from CROPPED image
        try:
            # Extract colors from cropped image (already have input_cropped from above)
            input_colors = similarity_matcher.extract_dominant_color(input_cropped, num_colors=3, use_saliency=False)
            logger.info(f"      Extracted {len(input_colors)} dominant colors from cropped image: {input_colors}")

            # Extract visual features from cropped image
            input_visual_features = similarity_matcher.extract_visual_features(input_cropped)
            logger.info(f"      Extracted visual features: aspect_ratio={input_visual_features['aspect_ratio']:.2f}, edge_density={input_visual_features['edge_density']:.2f}")
        except Exception as e:
            logger.warning(f"⚠ Feature extraction failed: {str(e)}")
            input_colors = None
            input_visual_features = None

        # PHASE 2: Smart Query Building with CLIP Detection + Color-Aware Search
        logger.info("[3/8] Building search query...")

        # Always use CLIP to detect what the object is
        logger.info("      Detecting object with CLIP...")
        specific_desc = image_processor.generate_specific_description(embedding)
        logger.info(f"      ✓ CLIP detected: '{specific_desc}'")

        # Check if this item is color-sensitive (clothing, accessories, etc.)
        is_color_sensitive = image_processor.is_color_sensitive_item(specific_desc)

        # If color-sensitive, add color keyword to query
        color_keyword = ""
        if is_color_sensitive and input_colors:
            color_name = image_processor.detect_color_name(input_colors)
            if color_name:
                color_keyword = color_name
                logger.info(f"      Color-sensitive item detected, adding color: '{color_name}'")

        # INTELLIGENT QUERY BUILDING: Parse OCR like a human
        def build_intelligent_query(ocr_texts, clip_detection, color_name=None):
            """
            Build query by extracting: Brand + Product Type + Key Features

            Returns:
                tuple: (query_string, detected_brand, detected_category)
            """
            if not ocr_texts:
                parts = []
                if color_name:
                    parts.append(color_name)
                parts.append(clip_detection)
                return ' '.join(parts), None, None

            # Detect brand - Scoring system to find best candidate
            brand = None
            brand_candidates = []

            for i, text in enumerate(ocr_texts[:8]):  # Check more candidates
                text_clean = text.strip()

                # Skip if too short/long, but allow special characters (e.g., azarıne with Turkish ı)
                if len(text_clean) < 3 or len(text_clean) > 12:
                    continue

                # Must be mostly alphabetic (at least 80% letters)
                alpha_ratio = sum(c.isalpha() for c in text_clean) / len(text_clean)
                if alpha_ratio < 0.8:
                    continue

                # Calculate score based on multiple factors
                score = 0.0

                # Factor 1: Position (earlier = MUCH higher score - brands appear at top)
                position_score = 1.0 - (i * 0.08)  # Decay slower
                score += position_score * 50  # Increased from 30 to 50 points max

                # Factor 2: Typography
                is_title = text_clean.istitle()
                is_short_caps = text_clean.isupper() and 3 <= len(text_clean) <= 10

                if is_title:
                    score += 40  # Title case strongly suggests brand
                elif is_short_caps:
                    score += 20  # ALL CAPS could be brand or feature
                elif i == 0:
                    # First word gets bonus even if lowercase (OCR errors on brand names)
                    score += 35  # Almost as good as title case

                # Factor 3: Length (brands typically 4-10 chars)
                length = len(text_clean)
                if 4 <= length <= 8:
                    score += 20  # Ideal brand length
                elif length == 3:
                    score += 5   # Too short (SPF, PA, etc.) - lower score
                elif length > 8:
                    score += 10  # Longer names possible but less common

                # Factor 4: Repetition (brands appear multiple times)
                occurrences = sum(1 for t in ocr_texts if t.strip().lower() == text_clean.lower())
                if occurrences > 1:
                    score += 15 * min(occurrences - 1, 2)  # Up to 30 points

                brand_candidates.append((score, text_clean, i))

            # Select highest scoring candidate
            if brand_candidates:
                brand_candidates.sort(reverse=True, key=lambda x: x[0])
                brand = brand_candidates[0][1]
                logger.info(f"        Detected brand: {brand} (score: {brand_candidates[0][0]:.1f}, candidates: {[(s, t) for s, t, _ in brand_candidates[:3]]})")

                # PRE-SCRAPING CORRECTION: Two-stage approach
                # Stage 1: Vocabulary check → Stage 2: Google API
                # This fixes OCR errors like "Wipson" → "Wilson" BEFORE searching
                corrected_brand = image_processor.google_json_spell_check(brand)
                if corrected_brand:
                    logger.info(f"        🔧 Spell correction: '{brand}' → '{corrected_brand}'")
                    brand = corrected_brand

            # Extract numeric features (SPF, volume, weight, etc.)
            # MUST be single words with units, no multi-word phrases like "2 niwlia"
            numeric_features = []
            for text in ocr_texts:
                text_clean = text.strip()

                # Skip if contains spaces (multi-word = not a feature)
                if ' ' in text_clean:
                    continue

                # Skip if contains special characters (ingredient/description indicators)
                if any(char in text_clean for char in ['&', '%', '(', ')', ':', '/', '*']):
                    continue

                # SPF numbers (15-100) - must be single word like "SPF50"
                if text_clean.lower().startswith('spf') and len(text_clean) > 3:
                    numeric_features.append(text_clean.upper())
                # Volume/weight (50ml, 100g, etc.) - must have digits AND units in ONE word
                elif any(char.isdigit() for char in text_clean) and any(c in text_clean.lower() for c in ['ml', 'g', 'mg', 'l', 'oz']):
                    # Make sure it's actually a unit (not just contains 'g' in word like "lotion")
                    # Check if it ends with a unit
                    if any(text_clean.lower().endswith(unit) for unit in ['ml', 'g', 'mg', 'l', 'oz', 'fl', 'kg']):
                        numeric_features.append(text_clean)

            if numeric_features:
                logger.info(f"        Detected features: {numeric_features}")

            # Check if OCR contains product type (PRIORITY over CLIP)
            # Pass CLIP detection for validation - if OCR matches CLIP, high confidence!
            ocr_product_type = image_processor.find_product_type_in_ocr(ocr_texts, clip_detection)

            # Build query - OCR product type > CLIP detection
            parts = []

            # 1. Brand (from typography/position)
            if brand:
                parts.append(brand)

            # 2. Product type (OCR priority, CLIP fallback)
            if ocr_product_type:
                # OCR explicitly mentions product type → Trust OCR!
                parts.append(ocr_product_type)
                logger.info(f"        Using OCR product type: '{ocr_product_type}' (overriding CLIP: '{clip_detection}')")
            else:
                # No product type in OCR → Use CLIP
                parts.append(clip_detection)
                logger.info(f"        Using CLIP detection: '{clip_detection}' (no OCR product type found)")

            # 3. Numeric features
            parts.extend(numeric_features)

            # 4. Color (for color-sensitive items like fashion/clothing)
            # Add color even if brand exists, because "black BOSS t-shirt" is more specific
            product_type = ocr_product_type or clip_detection
            if color_name and image_processor.is_color_sensitive_item(product_type):
                parts.insert(0, color_name)
                logger.info(f"        Adding color '{color_name}' for color-sensitive item '{product_type}'")

            # Final fallback if still empty (shouldn't happen with CLIP)
            if len(parts) == 0:
                if color_name:
                    parts.append(color_name)
                parts.extend([t for t in ocr_texts[:2] if len(t) > 2])

            # Return query along with detected brand and category for vocabulary tracking
            return ' '.join(parts), brand, ocr_product_type

        search_query, detected_brand, detected_category = build_intelligent_query(texts, specific_desc, color_keyword)

        # Clean up
        search_query = ' '.join(dict.fromkeys(search_query.split()))
        search_query = search_query[:100]

        stage3_time = time.time() - stage3_start
        logger.info(f"      ✓ Final search query: '{search_query}' ({stage3_time:.2f}s)")

        # PHASE 3: Web Scraping with Retry Mechanism
        stage4_start = time.time()
        logger.info("[4/8] Scraping e-commerce platforms (with retry)...")

        all_products = []
        scraping_attempts = {
            'tokopedia': {'success': False, 'products': 0, 'attempts': 0},
            'lazada': {'success': False, 'products': 0, 'attempts': 0}
        }

        # Helper function for retrying scraping
        async def scrape_with_retry(platform_name: str, scraper_class, max_retries: int = 2):
            scraper = None
            for attempt in range(max_retries):
                try:
                    scraping_attempts[platform_name]['attempts'] = attempt + 1
                    logger.info(f"      - {platform_name} scraping (attempt {attempt + 1}/{max_retries})...")

                    scraper = scraper_class(headless=True)
                    if platform_name == 'tokopedia':
                        products = scraper.search_tokopedia(search_query, max_results=20)
                    else:
                        products = scraper.search_lazada(search_query, max_results=20)

                    scraping_attempts[platform_name]['success'] = True
                    scraping_attempts[platform_name]['products'] = len(products)
                    logger.info(f"      ✓ {platform_name}: {len(products)} products")
                    return products

                except Exception as e:
                    logger.warning(f"      ✗ {platform_name} attempt {attempt + 1} failed: {str(e)}")
                    if attempt < max_retries - 1:
                        await asyncio.sleep(2)  # Wait before retry
                finally:
                    if scraper:
                        try:
                            scraper.close()
                        except:
                            pass

            logger.error(f"      ✗ {platform_name} failed after {max_retries} attempts")
            return []

        # Scrape both platforms
        tokopedia_products = await scrape_with_retry('tokopedia', TokopediaScraper, max_retries=2)
        lazada_products = await scrape_with_retry('lazada', LazadaScraper, max_retries=2)

        all_products.extend(tokopedia_products)
        all_products.extend(lazada_products)

        # Handle no products found
        if not all_products:
            suggestions = [
                "Try taking a clearer photo with better lighting",
                "Ensure product label/brand is visible in the image",
                f"Make sure the product is available on Indonesian e-commerce",
                f"Try searching for: {search_query}"
            ]

            return JSONResponse(
                status_code=404,
                content={
                    "found": False,
                    "message": "No products found. Please try the suggestions below.",
                    "suggestions": suggestions,
                    "query": search_query,
                    "detected_object": specific_desc,
                    "extracted_text": texts[:5] if texts else [],
                    "scraping_status": scraping_attempts
                }
            )

        logger.info(f"      Total scraped: {len(all_products)} products")

        # BRAND CORRECTION: Use scraped products to correct OCR brand errors
        if all_products:
            # Extract brands from scraped products
            known_brands = image_processor.extract_brands_from_products(all_products)
            logger.info(f"      Extracted {len(known_brands)} unique brands from products: {known_brands[:10]}")

            # Check if detected brand needs fuzzy correction
            # Get detected brand from texts (first position with high score)
            detected_brand = None
            if texts:
                for text in texts[:3]:  # Check first 3 OCR texts
                    text_clean = text.strip()
                    if len(text_clean) >= 3 and len(text_clean) <= 12:
                        alpha_ratio = sum(c.isalpha() for c in text_clean) / len(text_clean)
                        if alpha_ratio >= 0.8:
                            detected_brand = text_clean
                            break

            if detected_brand and known_brands:
                # Try fuzzy correction
                corrected_brand = image_processor.fuzzy_correct_brand(detected_brand, known_brands, confidence=0.5)

                if corrected_brand != detected_brand:
                    logger.info(f"      🔧 Brand corrected: '{detected_brand}' → '{corrected_brand}'")
                    # Note: We don't re-scrape, just log the correction
                    # The similarity matching will still work with current results

        stage4_time = time.time() - stage4_start

        # PHASE 4: Similarity Matching (HYBRID: CLIP + pHash + SSIM + Histogram)
        stage5_start = time.time()
        logger.info(f"[5/8] Calculating HYBRID similarity scores (CLIP + pHash + SSIM + Histogram)... (Scraping took {stage4_time:.2f}s)")
        try:
            matched_products = await similarity_matcher.match_products(embedding, all_products, input_cropped, input_colors, input_visual_features)
        except Exception as e:
            logger.error(f"✗ Similarity matching failed: {str(e)}")
            raise HTTPException(
                status_code=500,
                detail="Visual similarity matching failed. Please try again."
            )

        stage5_time = time.time() - stage5_start

        # PHASE 5: Smart Ranking with Quality Threshold
        stage6_start = time.time()
        logger.info(f"[6/8] Ranking products by similarity... (Similarity calc took {stage5_time:.2f}s)")

        # Try strict threshold first (high quality results)
        ranked_products = similarity_matcher.rank_products(matched_products, threshold=0.55)
        logger.info(f"      Threshold 0.55: {len(ranked_products)} products")

        # If too few results, gradually lower threshold but stay reasonable
        if len(ranked_products) < 5:
            logger.info("      Too few results, trying 0.45...")
            ranked_products = similarity_matcher.rank_products(matched_products, threshold=0.45)
            logger.info(f"      Threshold 0.45: {len(ranked_products)} products")

        # Only as last resort, go to 0.35 (but warn about quality)
        if len(ranked_products) < 3:
            logger.info("      Still too few, trying 0.35 (lower quality)...")
            ranked_products = similarity_matcher.rank_products(matched_products, threshold=0.35)
            logger.info(f"      Threshold 0.35: {len(ranked_products)} products (may include less relevant items)")

        # Limit to top 15 results to avoid showing too many irrelevant products
        if len(ranked_products) > 15:
            logger.info(f"      Limiting to top 15 most similar products (was {len(ranked_products)})")
            ranked_products = ranked_products[:15]

        if not ranked_products:
            suggestions = [
                "The image might not match any products in the database",
                f"Try searching directly for: {search_query}",
                "Upload a clearer image with visible brand/product name",
                "Make sure the product is popular in Indonesian market"
            ]

            return JSONResponse(
                status_code=404,
                content={
                    "found": False,
                    "message": "No visually similar products found.",
                    "suggestions": suggestions,
                    "query": search_query,
                    "detected_object": specific_desc,
                    "total_scraped": len(all_products),
                    "scraping_status": scraping_attempts
                }
            )

        stage6_time = time.time() - stage6_start
        logger.info(f"      {len(ranked_products)} products matched (before grouping) ({stage6_time:.2f}s)")

        # PHASE 6: Price Comparison & Grouping
        stage7_start = time.time()
        logger.info("[7/8] Comparing prices and grouping similar products...")
        comparison_results = price_comparator.compare_prices(ranked_products)
        final_results = price_comparator.format_results(comparison_results)
        stage7_time = time.time() - stage7_start
        logger.info(f"      {len(comparison_results)} unique products after grouping ({stage7_time:.2f}s)")

        # Clean up temp files
        if image_path:
            try:
                os.remove(image_path)
            except:
                pass

        # Also clean up cropped file
        try:
            if 'cropped_path' in locals():
                os.remove(cropped_path)
        except:
            pass

        # PHASE 7: Prepare response
        stage8_start = time.time()
        logger.info("[8/8] Preparing response...")

        # Convert cropped input image to base64 for display
        input_cropped_base64 = None
        if input_cropped is not None:
            try:
                input_cropped_base64 = image_to_base64(input_cropped)
            except Exception as e:
                logger.warning(f"⚠ Failed to convert cropped image to base64: {str(e)}")

        # Track new vocabulary discovered (for user confirmation)
        new_vocabulary = {
            'brand': None,
            'category': None
        }

        # Check if detected brand is new (not in existing vocabulary)
        if detected_brand and detected_brand.lower() not in [b.lower() for b in image_processor.COMMON_BRANDS]:
            new_vocabulary['brand'] = detected_brand
            logger.info(f"      🆕 New brand detected (pending confirmation): '{detected_brand}'")

        # Check if detected category is new
        if detected_category and detected_category.lower() not in [c.lower() for c in image_processor.product_categories]:
            new_vocabulary['category'] = detected_category
            logger.info(f"      🆕 New category detected (pending confirmation): '{detected_category}'")

        stage8_time = time.time() - stage8_start
        total_time = time.time() - start_time

        # Add comprehensive metadata
        final_results['metadata'] = {
            'query': search_query,
            'detected_object': specific_desc,  # CLIP-detected object
            'detected_brand': detected_brand,
            'detected_category': detected_category,
            'extracted_text': texts[:5] if texts else [],  # First 5 text elements
            'total_scraped': len(all_products),
            'total_matched': len(ranked_products),
            'processing_time': round(total_time, 2),
            'stage_timings': {
                'stage1_upload': round(stage1_start - start_time, 2),
                'stage2_cropping': round(stage2_time, 2),
                'stage3_ocr_clip': round(stage3_time, 2),
                'stage4_scraping': round(stage4_time, 2),
                'stage5_similarity': round(stage5_time, 2),
                'stage6_ranking': round(stage6_time, 2),
                'stage7_price_comparison': round(stage7_time, 2),
                'stage8_response_prep': round(stage8_time, 2)
            },
            'scraping_status': scraping_attempts,
            'input_cropped_image': input_cropped_base64,
            'input_bbox': input_bbox,
            'new_vocabulary': new_vocabulary  # Ask user to confirm these
        }

        logger.info(f"✓ Search completed in {total_time:.2f}s")
        logger.info(f"  Stage timings: Upload={stage1_start - start_time:.2f}s, Crop={stage2_time:.2f}s, OCR/CLIP={stage3_time:.2f}s, Scraping={stage4_time:.2f}s, Similarity={stage5_time:.2f}s, Ranking={stage6_time:.2f}s, Prices={stage7_time:.2f}s, Response={stage8_time:.2f}s")
        logger.info(f"{'='*70}\n")

        return final_results

    except HTTPException:
        # Re-raise HTTP exceptions
        raise

    except Exception as e:
        logger.error(f"✗ Unexpected error: {str(e)}")
        import traceback
        traceback.print_exc()

        # Clean up on error
        if image_path:
            try:
                os.remove(image_path)
            except:
                pass

        # User-friendly error message
        error_message = "Search failed. "
        if "OCR" in str(e) or "text" in str(e).lower():
            error_message += "Try uploading a clearer image with visible text."
        elif "scrape" in str(e).lower() or "selenium" in str(e).lower():
            error_message += "E-commerce scraping temporarily unavailable. Please try again."
        elif "CLIP" in str(e) or "embedding" in str(e).lower():
            error_message += "Image processing failed. Try a different image format."
        else:
            error_message += "Please try again or upload a different image."

        raise HTTPException(
            status_code=500,
            detail=error_message
        )

@app.post("/feedback/vocabulary")
async def save_vocabulary_feedback(
    brand: str = Form(None),
    category: str = Form(None),
    is_correct: bool = Form(...)
):
    """
    Save user feedback on detected vocabulary

    If is_correct=True, saves the brand/category to vocabulary CSV
    If is_correct=False, does nothing (user rejected the detection)
    """
    try:
        if not is_correct:
            logger.info(f"❌ User rejected vocabulary: brand='{brand}', category='{category}'")
            return {
                "status": "rejected",
                "message": "Vocabulary not saved (user rejected)"
            }

        saved_items = []

        # Save brand if provided
        if brand:
            success = image_processor._save_to_vocabulary(brand, 'brand')
            if success:
                saved_items.append(f"brand: '{brand}'")
                logger.info(f"✅ User confirmed new brand: '{brand}' - saved to vocabulary")

        # Save category if provided
        if category:
            success = image_processor._save_to_vocabulary(category, 'category')
            if success:
                saved_items.append(f"category: '{category}'")
                logger.info(f"✅ User confirmed new category: '{category}' - saved to vocabulary")

        if saved_items:
            return {
                "status": "success",
                "message": f"Saved to vocabulary: {', '.join(saved_items)}",
                "saved": saved_items
            }
        else:
            return {
                "status": "no_action",
                "message": "No new vocabulary to save"
            }

    except Exception as e:
        logger.error(f"Error saving vocabulary feedback: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to save vocabulary: {str(e)}"
        )

if __name__ == "__main__":
    print("\n" + "="*70)
    print("VISUAL PRODUCT SEARCH & PRICE COMPARISON SYSTEM")
    print("Sustainable Approach: CLIP + OCR + Similarity Matching")
    print("="*70)
    print("\nStarting FastAPI server on http://localhost:8001")
    print("API Documentation: http://localhost:8001/docs")
    print("="*70 + "\n")

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8001,
        reload=True,
        log_level="info"
    )
