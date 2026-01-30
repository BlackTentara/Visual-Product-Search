"""
Similarity Matching Module
Downloads product images and calculates VGG16 binarized similarity (Pinterest approach)
Enhanced with perceptual hashing and SSIM for better visual matching
"""

import numpy as np
from PIL import Image
import requests
from io import BytesIO
from typing import List, Dict, Tuple
import asyncio
import aiohttp
from concurrent.futures import ThreadPoolExecutor
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import cv2
import imagehash
from skimage.metrics import structural_similarity as ssim

class SimilarityMatcher:
    def __init__(self, image_processor):
        """
        Initialize matcher with image processor and VGG16 model

        Args:
            image_processor: ImageProcessor instance
        """
        self.image_processor = image_processor
        self.executor = ThreadPoolExecutor(max_workers=10)

        # Load VGG16 for feature extraction (Pinterest approach)
        print("Loading VGG16 model for binarized features...")
        self.vgg16 = models.vgg16(pretrained=True)

        # Remove final classification layer to get fc6 features
        # VGG16 architecture: features -> avgpool -> classifier (fc6->fc7->fc8)
        # We want fc6 (4096-dim) before fc7
        self.vgg16.classifier = nn.Sequential(*list(self.vgg16.classifier.children())[:4])  # Up to fc6 + ReLU

        self.vgg16.eval()

        # Move to GPU if available
        if torch.cuda.is_available():
            self.vgg16 = self.vgg16.cuda()
            print("  ✓ VGG16 loaded on GPU")
        else:
            print("  ✓ VGG16 loaded on CPU")

        # VGG16 preprocessing pipeline
        self.vgg_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def detect_salient_object(self, img: Image.Image) -> Tuple[int, int, int, int]:
        """
        Detect the most salient (prominent) object in the image using multiple methods:
        1. GrabCut foreground segmentation (most accurate)
        2. Edge detection fallback
        3. Center-weighted detection fallback

        Args:
            img: PIL Image

        Returns:
            Bounding box (left, top, right, bottom) of salient object
        """
        try:
            # Convert to numpy array
            img_array = np.array(img)
            h, w = img_array.shape[:2]

            # === METHOD 1: Multi-technique Object Detection ===
            try:
                # Convert to grayscale for processing
                if len(img_array.shape) == 3:
                    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
                else:
                    gray = img_array

                # TECHNIQUE 1: Edge-based detection
                blur = cv2.GaussianBlur(gray, (5, 5), 0)
                edges = cv2.Canny(blur, 30, 100)

                # Dilate edges to connect broken parts
                kernel = np.ones((7, 7), np.uint8)
                edges_dilated = cv2.dilate(edges, kernel, iterations=3)

                # TECHNIQUE 2: Variance-based detection (finds textured areas)
                # Calculate local variance to find non-uniform areas
                from scipy.ndimage import generic_filter
                variance = generic_filter(gray, np.var, size=15)
                variance_normalized = ((variance - variance.min()) / (variance.max() - variance.min() + 1e-10) * 255).astype(np.uint8)
                _, variance_binary = cv2.threshold(variance_normalized, 20, 255, cv2.THRESH_BINARY)

                # TECHNIQUE 3: Color-based detection (for products with color)
                if len(img_array.shape) == 3:
                    # Calculate color standard deviation
                    color_std = np.std(img_array, axis=2)
                    color_std_normalized = ((color_std - color_std.min()) / (color_std.max() - color_std.min() + 1e-10) * 255).astype(np.uint8)
                    _, color_binary = cv2.threshold(color_std_normalized, 10, 255, cv2.THRESH_BINARY)
                else:
                    color_binary = np.zeros_like(gray)

                # Combine all techniques with OR operation
                combined = cv2.bitwise_or(edges_dilated, variance_binary)
                combined = cv2.bitwise_or(combined, color_binary)

                # Clean up with morphological operations
                kernel_clean = np.ones((5, 5), np.uint8)
                combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel_clean, iterations=5)
                combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel_clean, iterations=2)

                # Find contours
                contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                if contours:
                    # Get all significant contours and merge them
                    min_area = (w * h) * 0.005  # At least 0.5% of image (more sensitive)
                    valid_contours = [c for c in contours if cv2.contourArea(c) >= min_area]

                    if valid_contours:
                        # Merge all valid contours to get full object bounding box
                        all_points = np.vstack([c.reshape(-1, 2) for c in valid_contours])
                        x, y, w_box, h_box = cv2.boundingRect(all_points)

                        # Add generous padding (10% to ensure we don't cut off parts)
                        padding_x = int(w_box * 0.10)
                        padding_y = int(h_box * 0.10)

                        left = max(0, x - padding_x)
                        top = max(0, y - padding_y)
                        right = min(w, x + w_box + padding_x)
                        bottom = min(h, y + h_box + padding_y)

                        # Calculate area ratio
                        detected_area = (right - left) * (bottom - top)
                        total_area = w * h
                        area_ratio = detected_area / total_area

                        # Accept if it's reasonable
                        if 0.10 <= area_ratio <= 0.95:
                            print(f"  ✓ Multi-technique detection: {left},{top} → {right},{bottom} ({area_ratio:.0%} of image)")
                            return (left, top, right, bottom)
                        else:
                            # Too small or too large, continue to next method
                            print(f"  → Multi-technique area {area_ratio:.0%}, trying edge detection...")

            except Exception as e:
                print(f"  → Multi-technique detection failed: {str(e)}, using fallback...")

            # === METHOD 2: Edge Detection Fallback ===
            # Convert to grayscale
            if len(img_array.shape) == 3:
                gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            else:
                gray = img_array

            # Apply Gaussian blur
            blurred = cv2.GaussianBlur(gray, (3, 3), 0)

            # Edge detection with tighter thresholds
            edges = cv2.Canny(blurred, 50, 150)

            # Morphological operations to connect edges
            kernel = np.ones((5, 5), np.uint8)
            closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=4)
            dilated = cv2.dilate(closed, kernel, iterations=2)

            # Find contours
            contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if contours:
                # Filter contours by area (remove tiny noise)
                min_area = (w * h) * 0.02  # At least 2% of image
                valid_contours = [c for c in contours if cv2.contourArea(c) >= min_area]

                if valid_contours:
                    largest_contour = max(valid_contours, key=cv2.contourArea)
                    x, y, w_box, h_box = cv2.boundingRect(largest_contour)

                    # Add minimal 5% padding
                    padding_x = int(w_box * 0.05)
                    padding_y = int(h_box * 0.05)

                    left = max(0, x - padding_x)
                    top = max(0, y - padding_y)
                    right = min(w, x + w_box + padding_x)
                    bottom = min(h, y + h_box + padding_y)

                    detected_area = (right - left) * (bottom - top)
                    total_area = w * h
                    area_ratio = detected_area / total_area

                    if 0.10 <= area_ratio <= 0.95:
                        print(f"  ✓ Edge detection object: {left},{top} → {right},{bottom} ({area_ratio:.0%} of image)")
                        return (left, top, right, bottom)
                    else:
                        print(f"  → Edge detection area invalid ({area_ratio:.0%}), using fallback...")

            # === METHOD 3: Center-Weighted Fallback ===
            # Assume object is in center 60% of image (tighter than before)
            print(f"  → Using center-weighted fallback (60% of image)")
            margin = 0.20  # 20% margin on each side = 60% center
            left = int(w * margin)
            top = int(h * margin)
            right = int(w * (1 - margin))
            bottom = int(h * (1 - margin))

            return (left, top, right, bottom)

        except Exception as e:
            print(f"  ⚠ All saliency detection failed: {str(e)}, using full image")
            return (0, 0, img.width, img.height)

    def get_cropped_object(self, img: Image.Image) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
        """
        Get the cropped object region from image

        Args:
            img: PIL Image object

        Returns:
            Tuple of (cropped_image, bbox) where bbox is (left, top, right, bottom)
        """
        bbox = self.detect_salient_object(img)
        left, top, right, bottom = bbox
        cropped = img.crop((left, top, right, bottom))
        return cropped, bbox

    def extract_dominant_color(self, img: Image.Image, num_colors: int = 3, use_saliency: bool = True) -> List[tuple]:
        """
        Extract dominant colors from image using k-means clustering

        Args:
            img: PIL Image object
            num_colors: Number of dominant colors to extract
            use_saliency: If True, detect and focus on the main object (recommended)

        Returns:
            List of RGB tuples representing dominant colors
        """
        try:
            # Detect salient object and crop to it
            if use_saliency:
                bbox = self.detect_salient_object(img)
                left, top, right, bottom = bbox
                img = img.crop((left, top, right, bottom))
                print(f"Salient object detected at: ({left}, {top}, {right}, {bottom})")

            # Resize image for faster processing
            img_small = img.resize((150, 150))

            # Convert to numpy array
            pixels = np.array(img_small).reshape(-1, 3)

            # Simple k-means clustering (manual implementation to avoid sklearn dependency)
            from sklearn.cluster import KMeans
            kmeans = KMeans(n_clusters=num_colors, random_state=42, n_init=10)
            kmeans.fit(pixels)

            # Get cluster centers (dominant colors)
            colors = kmeans.cluster_centers_.astype(int)

            return [tuple(color) for color in colors]

        except ImportError:
            # Fallback: use average color if sklearn not available
            pixels = np.array(img.resize((150, 150))).reshape(-1, 3)
            avg_color = tuple(pixels.mean(axis=0).astype(int))
            return [avg_color]

        except Exception as e:
            print(f"Color extraction failed: {str(e)}")
            return [(128, 128, 128)]  # Gray fallback

    def calculate_color_similarity(self, colors1: List[tuple], colors2: List[tuple]) -> float:
        """
        Calculate similarity between two sets of dominant colors
        Uses average similarity of best matches (not max)

        Args:
            colors1: List of RGB tuples from first image
            colors2: List of RGB tuples from second image

        Returns:
            Color similarity score between 0 and 1
        """
        try:
            # For each color in image1, find best match in image2
            similarities = []

            for c1 in colors1:
                best_match = 0.0
                for c2 in colors2:
                    # Calculate Euclidean distance in RGB space
                    distance = np.sqrt(sum((a - b) ** 2 for a, b in zip(c1, c2)))
                    # Normalize to [0, 1] (max distance in RGB is sqrt(255^2 * 3) ≈ 441)
                    similarity = 1.0 - (distance / 441.0)
                    best_match = max(best_match, similarity)
                similarities.append(best_match)

            # Return average of best matches (not max!)
            # This prevents white background from dominating the score
            avg_similarity = np.mean(similarities)

            return float(avg_similarity)

        except Exception as e:
            print(f"Color similarity calculation failed: {str(e)}")
            return 0.5  # Neutral score on error

    def calculate_perceptual_hash_similarity(self, img1: Image.Image, img2: Image.Image) -> float:
        """
        Calculate perceptual hash similarity using multiple hash algorithms
        Perceptual hash detects visually similar images even with minor changes

        Args:
            img1: First PIL Image
            img2: Second PIL Image

        Returns:
            Similarity score between 0 and 1
        """
        try:
            # Use multiple hash types for robustness
            # Average hash: Good for finding similar images
            ahash1 = imagehash.average_hash(img1)
            ahash2 = imagehash.average_hash(img2)

            # Perceptual hash: More robust to transformations
            phash1 = imagehash.phash(img1)
            phash2 = imagehash.phash(img2)

            # Difference hash: Detects gradients
            dhash1 = imagehash.dhash(img1)
            dhash2 = imagehash.dhash(img2)

            # Calculate Hamming distance (lower = more similar)
            # Max distance for 64-bit hash is 64
            ahash_dist = ahash1 - ahash2
            phash_dist = phash1 - phash2
            dhash_dist = dhash1 - dhash2

            # Convert to similarity (0-1 scale)
            ahash_sim = 1.0 - (ahash_dist / 64.0)
            phash_sim = 1.0 - (phash_dist / 64.0)
            dhash_sim = 1.0 - (dhash_dist / 64.0)

            # Weighted average (pHash is most reliable)
            similarity = (0.3 * ahash_sim + 0.5 * phash_sim + 0.2 * dhash_sim)

            return float(max(0.0, min(1.0, similarity)))

        except Exception as e:
            print(f"Perceptual hash calculation failed: {str(e)}")
            return 0.5

    def calculate_ssim_similarity(self, img1: Image.Image, img2: Image.Image) -> float:
        """
        Calculate Structural Similarity Index (SSIM)
        SSIM measures perceived quality and structural similarity

        Args:
            img1: First PIL Image
            img2: Second PIL Image

        Returns:
            SSIM score between 0 and 1
        """
        try:
            # Resize both images to same size for comparison
            size = (224, 224)
            img1_resized = img1.resize(size)
            img2_resized = img2.resize(size)

            # Convert to grayscale numpy arrays
            gray1 = np.array(img1_resized.convert('L'))
            gray2 = np.array(img2_resized.convert('L'))

            # Calculate SSIM
            similarity = ssim(gray1, gray2)

            # SSIM returns value between -1 and 1, normalize to 0-1
            similarity = (similarity + 1.0) / 2.0

            return float(max(0.0, min(1.0, similarity)))

        except Exception as e:
            print(f"SSIM calculation failed: {str(e)}")
            return 0.5

    def calculate_feature_similarity(self, img1: Image.Image, img2: Image.Image) -> float:
        """
        Calculate ORB feature matching similarity
        Detects and matches visual keypoints like logos, text, design elements
        This is CRITICAL for distinguishing similar-looking products

        Args:
            img1: First PIL Image
            img2: Second PIL Image

        Returns:
            Feature matching score between 0 and 1
        """
        try:
            # Convert PIL to OpenCV format
            img1_cv = cv2.cvtColor(np.array(img1.resize((400, 400))), cv2.COLOR_RGB2BGR)
            img2_cv = cv2.cvtColor(np.array(img2.resize((400, 400))), cv2.COLOR_RGB2BGR)

            # Convert to grayscale
            gray1 = cv2.cvtColor(img1_cv, cv2.COLOR_BGR2GRAY)
            gray2 = cv2.cvtColor(img2_cv, cv2.COLOR_BGR2GRAY)

            # Initialize ORB detector
            orb = cv2.ORB_create(nfeatures=500)  # Detect up to 500 keypoints

            # Detect keypoints and descriptors
            kp1, des1 = orb.detectAndCompute(gray1, None)
            kp2, des2 = orb.detectAndCompute(gray2, None)

            print(f"  ORB Detection: Image1={len(kp1) if kp1 else 0} keypoints, Image2={len(kp2) if kp2 else 0} keypoints")

            if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
                # Not enough features detected
                print(f"  ORB: Not enough features detected (need 10+), returning 0.3")
                return 0.3

            # Match descriptors using BFMatcher with Hamming distance
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = bf.match(des1, des2)

            print(f"  ORB: Found {len(matches)} total matches")

            # Sort matches by distance (lower is better)
            matches = sorted(matches, key=lambda x: x.distance)

            # Show distance distribution
            if len(matches) > 0:
                min_dist = matches[0].distance
                max_dist = matches[-1].distance
                avg_dist = sum(m.distance for m in matches) / len(matches)
                print(f"  ORB: Distance range: min={min_dist:.1f}, avg={avg_dist:.1f}, max={max_dist:.1f}")

            # Calculate similarity based on reasonable matching
            # Distance threshold: 30% = balanced (not too strict, not too lenient)
            MAX_DISTANCE = 50  # Maximum possible Hamming distance
            STRICTNESS = 0.30  # 30% threshold - balanced for product matching
            distance_threshold = MAX_DISTANCE * STRICTNESS  # 50 * 0.30 = 15

            good_matches = [m for m in matches if m.distance < distance_threshold]
            print(f"  ORB: {len(good_matches)} good matches with distance < {distance_threshold:.1f}")

            if len(matches) == 0:
                return 0.0

            # Similarity = (good matches / total features) with quality weighting
            match_ratio = len(good_matches) / min(len(kp1), len(kp2))

            # Also consider average distance of good matches
            if len(good_matches) > 0:
                avg_distance = sum(m.distance for m in good_matches) / len(good_matches)
                quality_score = max(0, 1.0 - (avg_distance / distance_threshold))  # Normalize distance
                similarity = (match_ratio * 0.7) + (quality_score * 0.3)
            else:
                similarity = 0.0

            print(f"  ORB: {len(good_matches)} good matches (dist<{distance_threshold:.1f}) out of {min(len(kp1), len(kp2))} features = {similarity:.1%}")

            return float(max(0.0, min(1.0, similarity)))

        except Exception as e:
            print(f"Feature matching failed: {str(e)}")
            return 0.3

    def calculate_histogram_similarity(self, img1: Image.Image, img2: Image.Image) -> float:
        """
        Calculate color similarity by comparing ACTUAL COLORS (hue-based)
        Penalizes different colors: blue vs yellow = LOW score
        Rewards same colors: blue vs blue = HIGH score

        Args:
            img1: First PIL Image
            img2: Second PIL Image

        Returns:
            Color similarity score between 0 and 1
        """
        try:
            # Resize for faster processing
            size = (128, 128)
            img1_resized = img1.resize(size).convert('RGB')
            img2_resized = img2.resize(size).convert('RGB')

            # Convert to numpy arrays and then to HSV color space
            # HSV separates HUE (actual color) from saturation/brightness
            img1_array = np.array(img1_resized)
            img2_array = np.array(img2_resized)

            # Convert RGB to HSV (Hue, Saturation, Value)
            img1_hsv = cv2.cvtColor(img1_array, cv2.COLOR_RGB2HSV)
            img2_hsv = cv2.cvtColor(img2_array, cv2.COLOR_RGB2HSV)

            # Extract dominant hue (actual color) by calculating hue histogram
            # Hue channel (0-179 in OpenCV) represents actual color
            hist1_hue = cv2.calcHist([img1_hsv], [0], None, [180], [0, 180])
            hist2_hue = cv2.calcHist([img2_hsv], [0], None, [180], [0, 180])

            # Normalize
            hist1_hue = cv2.normalize(hist1_hue, hist1_hue).flatten()
            hist2_hue = cv2.normalize(hist2_hue, hist2_hue).flatten()

            # Use CORRELATION for actual color comparison (not Chi-Square!)
            # Correlation: 1.0 = identical, -1.0 = opposite
            # Yellow vs Blue = LOW correlation (different hue positions in histogram)
            # Yellow vs Yellow = HIGH correlation (same hue position)
            hue_correlation = cv2.compareHist(hist1_hue, hist2_hue, cv2.HISTCMP_CORREL)

            # Also compare saturation
            hist1_sat = cv2.calcHist([img1_hsv], [1], None, [32], [0, 256])
            hist2_sat = cv2.calcHist([img2_hsv], [1], None, [32], [0, 256])
            hist1_sat = cv2.normalize(hist1_sat, hist1_sat).flatten()
            hist2_sat = cv2.normalize(hist2_sat, hist2_sat).flatten()
            sat_correlation = cv2.compareHist(hist1_sat, hist2_sat, cv2.HISTCMP_CORREL)

            # Correlation returns -1 to 1, convert to 0-1
            hue_similarity = (hue_correlation + 1.0) / 2.0
            sat_similarity = (sat_correlation + 1.0) / 2.0

            # Weighted combination: Hue is MORE important
            similarity = 0.80 * hue_similarity + 0.20 * sat_similarity

            # Debug logging
            print(f"  Color comparison: Hue corr={hue_correlation:.3f} ({hue_similarity:.1%}), Sat corr={sat_correlation:.3f} ({sat_similarity:.1%}), Final={similarity:.1%}")

            return float(max(0.0, min(1.0, similarity)))

        except Exception as e:
            print(f"Histogram similarity calculation failed: {str(e)}")
            return 0.5

    def extract_visual_features(self, img: Image.Image) -> Dict[str, float]:
        """
        Extract low-level visual features for better matching

        Args:
            img: PIL Image object

        Returns:
            Dictionary of visual features
        """
        try:
            # Convert to numpy array
            img_resized = img.resize((224, 224))
            img_array = np.array(img_resized)

            # Convert to grayscale for edge detection
            if len(img_array.shape) == 3:
                gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            else:
                gray = img_array

            # 1. Edge density (how complex is the image?)
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.sum(edges > 0) / (224 * 224)

            # 2. Aspect ratio
            aspect_ratio = img.width / max(img.height, 1)

            # 3. Texture variance (smoothness vs patterns)
            texture_variance = np.std(gray) / 255.0

            # 4. Brightness
            brightness = np.mean(gray) / 255.0

            # 5. Color diversity (grayscale vs colorful)
            if len(img_array.shape) == 3:
                color_std = np.std(img_array, axis=(0, 1))
                color_diversity = np.mean(color_std) / 255.0
            else:
                color_diversity = 0.0

            return {
                'edge_density': float(edge_density),
                'aspect_ratio': float(aspect_ratio),
                'texture_variance': float(texture_variance),
                'brightness': float(brightness),
                'color_diversity': float(color_diversity)
            }

        except Exception as e:
            print(f"Visual feature extraction failed: {str(e)}")
            return {
                'edge_density': 0.5,
                'aspect_ratio': 1.0,
                'texture_variance': 0.5,
                'brightness': 0.5,
                'color_diversity': 0.5
            }

    def calculate_visual_similarity(self, features1: Dict[str, float], features2: Dict[str, float]) -> float:
        """
        Calculate similarity between visual features

        Args:
            features1: Visual features from first image
            features2: Visual features from second image

        Returns:
            Visual similarity score between 0 and 1
        """
        try:
            # Calculate similarity for each feature
            edge_sim = 1.0 - abs(features1['edge_density'] - features2['edge_density'])

            # Aspect ratio similarity (important for shape matching)
            aspect_diff = abs(features1['aspect_ratio'] - features2['aspect_ratio'])
            aspect_sim = 1.0 / (1.0 + aspect_diff)  # Inverse relationship

            # Texture similarity
            texture_sim = 1.0 - abs(features1['texture_variance'] - features2['texture_variance'])

            # Brightness similarity
            brightness_sim = 1.0 - abs(features1['brightness'] - features2['brightness'])

            # Color diversity similarity
            diversity_sim = 1.0 - abs(features1['color_diversity'] - features2['color_diversity'])

            # Weighted average (aspect ratio and edges are most important)
            visual_similarity = (
                0.35 * aspect_sim +        # Shape is very important
                0.30 * edge_sim +           # Complexity/structure
                0.15 * texture_sim +        # Material/pattern
                0.10 * brightness_sim +     # Overall tone
                0.10 * diversity_sim        # Colorfulness
            )

            return float(visual_similarity)

        except Exception as e:
            print(f"Visual similarity calculation failed: {str(e)}")
            return 0.5

    def extract_vgg16_features(self, img: Image.Image) -> np.ndarray:
        """
        Extract VGG16 fc6 layer features (4096-dim) from image
        Pinterest approach: Use intermediate layers for better visual similarity

        Args:
            img: PIL Image

        Returns:
            4096-dimensional feature vector
        """
        try:
            # Preprocess image
            img_tensor = self.vgg_transform(img).unsqueeze(0)

            if torch.cuda.is_available():
                img_tensor = img_tensor.cuda()

            # Extract fc6 features
            with torch.no_grad():
                features = self.vgg16(img_tensor)

            # Convert to numpy
            features = features.cpu().numpy().flatten()

            return features

        except Exception as e:
            print(f"  ⚠ VGG16 feature extraction failed: {str(e)}")
            return np.zeros(4096)

    def binarize_features(self, features: np.ndarray) -> np.ndarray:
        """
        Binarize features using threshold (Pinterest approach)
        Binary features improve accuracy by 14-34% while reducing memory 16x

        From Pinterest paper (Table 1, Table 2):
        - VGG16 fc6 raw L1: P@1=0.118
        - VGG16 fc6 binary: P@1=0.158 (+34% improvement!)

        Args:
            features: Continuous feature vector (4096-dim)

        Returns:
            Binary feature vector (4096-dim, values 0 or 1)
        """
        # Threshold at 0: features > 0 become 1, others become 0
        # This separates noise from real visual patterns
        binary = (features > 0).astype(np.uint8)
        return binary

    def calculate_hamming_similarity(self, binary1: np.ndarray, binary2: np.ndarray) -> float:
        """
        Calculate similarity using Hamming distance on binary features
        Hamming distance = count of differing bits

        Args:
            binary1: Binary feature vector
            binary2: Binary feature vector

        Returns:
            Similarity score between 0 and 1
        """
        # Count matching bits
        matches = np.sum(binary1 == binary2)
        total_bits = len(binary1)

        # Similarity = fraction of matching bits
        similarity = matches / total_bits

        return float(similarity)

    def calculate_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Calculate cosine similarity between embeddings

        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector

        Returns:
            Similarity score between 0 and 1
        """
        # Cosine similarity
        similarity = np.dot(embedding1, embedding2)
        # Clip to [0, 1] range (should already be due to normalization)
        similarity = max(0.0, min(1.0, similarity))
        return float(similarity)

    def download_image(self, url: str) -> Image.Image:
        """
        Download image from URL or decode base64 data URL with improved error handling

        Args:
            url: Image URL (http/https) or base64 data URL

        Returns:
            PIL Image object or None if failed
        """
        if not url or url == '':
            return None

        try:
            # Handle base64 data URLs (data:image/png;base64,...)
            if url.startswith('data:image'):
                import base64
                import re

                # Extract base64 data
                match = re.match(r'data:image/[^;]+;base64,(.+)', url)
                if match:
                    base64_data = match.group(1)
                    # Limit base64 size to prevent memory issues (max 5MB)
                    if len(base64_data) > 5 * 1024 * 1024:
                        print(f"Base64 image too large (>{len(base64_data)/1024/1024:.1f}MB), skipping")
                        return None

                    image_data = base64.b64decode(base64_data)
                    img = Image.open(BytesIO(image_data))
                else:
                    print(f"Invalid base64 data URL format")
                    return None

            # Handle regular HTTP/HTTPS URLs
            else:
                headers = {
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
                    'Accept': 'image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8',
                    'Accept-Encoding': 'gzip, deflate',
                    'Connection': 'keep-alive'
                }

                # Shorter timeout and handle redirects
                response = requests.get(
                    url,
                    headers=headers,
                    timeout=5,  # Reduced from 10 to 5 seconds
                    allow_redirects=True,
                    stream=True  # Stream to check size first
                )
                response.raise_for_status()

                # Check content size (max 5MB)
                content_length = response.headers.get('content-length')
                if content_length and int(content_length) > 5 * 1024 * 1024:
                    print(f"Image too large ({int(content_length)/1024/1024:.1f}MB), skipping")
                    return None

                # Download image
                img = Image.open(BytesIO(response.content))

            # Validate image
            if img.width < 50 or img.height < 50:
                print(f"Image too small ({img.width}x{img.height}), likely broken")
                return None

            # Convert to RGB
            if img.mode == 'RGBA':
                background = Image.new('RGB', img.size, (255, 255, 255))
                background.paste(img, mask=img.split()[3])
                img = background
            elif img.mode != 'RGB':
                img = img.convert('RGB')

            return img

        except requests.exceptions.Timeout:
            print(f"Image download timeout (>5s)")
            return None
        except requests.exceptions.RequestException as e:
            print(f"Image download failed: {type(e).__name__}")
            return None
        except Exception as e:
            # Only show first 100 chars of URL to avoid cluttering logs
            url_preview = url[:100] + '...' if len(url) > 100 else url
            print(f"Failed to process image from {url_preview}: {type(e).__name__}")
            return None

    def generate_embedding_from_pil(self, img: Image.Image) -> np.ndarray:
        """
        Generate CLIP embedding from PIL Image

        Args:
            img: PIL Image object

        Returns:
            Numpy array embedding
        """
        try:
            # Process with CLIP
            inputs = self.image_processor.clip_processor(images=img, return_tensors="pt")

            if torch.cuda.is_available():
                inputs = {k: v.cuda() for k, v in inputs.items()}

            # Generate embedding
            with torch.no_grad():
                image_features = self.image_processor.clip_model.get_image_features(**inputs)

            # Convert to numpy and normalize
            embedding = image_features.cpu().numpy().flatten()
            embedding = embedding / np.linalg.norm(embedding)

            return embedding

        except Exception as e:
            print(f"Failed to generate embedding: {str(e)}")
            return None

    def process_single_product(self, product: Dict, input_embedding: np.ndarray, input_img: Image.Image = None, input_colors: List[tuple] = None, input_visual_features: Dict[str, float] = None, input_vgg16_binary: np.ndarray = None) -> Dict:
        """
        Process a single product: download image, generate embedding, calculate similarity

        Args:
            product: Product dictionary with image_url
            input_embedding: Input image embedding
            input_img: Input PIL Image for visual comparison (optional)
            input_colors: Dominant colors from input image (optional)
            input_visual_features: Visual features from input image (optional)

        Returns:
            Product with similarity_score added
        """
        try:
            # Download product image
            img = self.download_image(product['image_url'])
            if img is None:
                product['similarity_score'] = 0.0
                return product

            # Generate embedding
            embedding = self.generate_embedding_from_pil(img)
            if embedding is None:
                product['similarity_score'] = 0.0
                return product

            # TWO-STAGE SIMILARITY MATCHING
            # Stage 1: CLIP Category Validation (Gatekeeper)
            # Stage 2: Visual + Color Ranking (Within Same Category)

            # 1. Calculate CLIP similarity (semantic understanding)
            clip_similarity = self.calculate_similarity(input_embedding, embedding)

            # STAGE 1: CLIP GATEKEEPER - Reject if wrong category
            # Threshold: 0.65 means "reasonably similar object type"
            CLIP_THRESHOLD = 0.65

            if clip_similarity < CLIP_THRESHOLD:
                # Different category entirely (laptop vs backpack, laptop vs CPU box)
                # Reject by giving very low score
                product['similarity_score'] = clip_similarity * 0.3  # Max 30% if wrong category
                product['clip_score'] = clip_similarity
                product['visual_score'] = 0.0
                product['color_score'] = 0.0
                product['rejection_reason'] = f'Different category (CLIP: {clip_similarity:.2f} < {CLIP_THRESHOLD})'
                return product

            # STAGE 2: Passed CLIP filter - Now rank by HYBRID visual similarity

            # Get cropped product image for visualization
            product_cropped, product_bbox = self.get_cropped_object(img)
            product['cropped_bbox'] = product_bbox

            # Convert to base64 for frontend display
            from io import BytesIO
            import base64
            buffered = BytesIO()
            # Resize to max 300px for efficiency
            display_size = (300, 300)
            product_cropped.thumbnail(display_size, Image.Resampling.LANCZOS)
            product_cropped.save(buffered, format="JPEG", quality=80)
            product['cropped_image'] = f"data:image/jpeg;base64,{base64.b64encode(buffered.getvalue()).decode()}"

            # 2. Calculate perceptual hash similarity (visual fingerprint)
            if input_img:
                try:
                    phash_similarity = self.calculate_perceptual_hash_similarity(input_img, img)
                except Exception as e:
                    print(f"  ⚠ pHash failed: {str(e)}")
                    phash_similarity = 0.5
            else:
                phash_similarity = 0.5

            # 3. Calculate SSIM (structural similarity)
            if input_img:
                try:
                    ssim_similarity = self.calculate_ssim_similarity(input_img, img)
                except Exception as e:
                    print(f"  ⚠ SSIM failed: {str(e)}")
                    ssim_similarity = 0.5
            else:
                ssim_similarity = 0.5

            # 4. Calculate histogram similarity (color distribution)
            if input_img:
                try:
                    hist_similarity = self.calculate_histogram_similarity(input_img, img)
                except Exception as e:
                    print(f"  ⚠ Histogram failed: {str(e)}")
                    hist_similarity = 0.5
            else:
                hist_similarity = 0.5

            # 5. Calculate ORB feature matching (logo, text, design patterns)
            if input_img:
                try:
                    feature_similarity = self.calculate_feature_similarity(input_img, img)
                except Exception as e:
                    print(f"  ⚠ Feature matching failed: {str(e)}")
                    feature_similarity = 0.3
            else:
                feature_similarity = 0.3

            # PINTEREST APPROACH: VGG16 fc6 Binarized Features
            # From Pinterest Visual Discovery Paper (Table 1, Table 2):
            # - VGG16 fc6 raw L1: P@1=0.118
            # - VGG16 fc6 binary: P@1=0.158 (+34% improvement!)
            # - PASCAL VOC: raw 65.8% → binary 75.2% (+14% improvement!)
            #
            # Extract VGG16 fc6 features and binarize
            vgg16_similarity = 0.5  # Default fallback
            if input_vgg16_binary is not None:
                try:
                    # Extract VGG16 features from product image
                    product_vgg16_features = self.extract_vgg16_features(img)
                    # Binarize
                    product_vgg16_binary = self.binarize_features(product_vgg16_features)
                    # Calculate Hamming similarity
                    vgg16_similarity = self.calculate_hamming_similarity(input_vgg16_binary, product_vgg16_binary)
                except Exception as e:
                    print(f"  ⚠ VGG16 similarity failed: {str(e)}")
                    vgg16_similarity = 0.5

            # HYBRID FORMULA (Pinterest VGG16 + Traditional CV methods)
            # VGG16 binary features are the PRIMARY discriminator (proven +34% accuracy)
            # Color/pHash/SSIM provide complementary visual matching
            final_similarity = (
                0.60 * vgg16_similarity +      # VGG16 binary (BEST! Pinterest proven +34% accuracy)
                0.20 * hist_similarity +       # Color (49-98% range, good variant detection)
                0.10 * phash_similarity +      # pHash (35-70% range, visual fingerprint)
                0.10 * ssim_similarity         # SSIM (60-80% range, structure)
            )

            print(f"  Final: {final_similarity:.1%} = VGG16:{vgg16_similarity:.1%}(60%) Color:{hist_similarity:.1%}(20%) pHash:{phash_similarity:.1%}(10%) SSIM:{ssim_similarity:.1%}(10%)")

            product['similarity_score'] = final_similarity
            product['vgg16_score'] = vgg16_similarity
            product['clip_score'] = clip_similarity
            product['phash_score'] = phash_similarity
            product['ssim_score'] = ssim_similarity
            product['hist_score'] = hist_similarity
            product['feature_score'] = feature_similarity  # ORB feature matching score

            return product

        except Exception as e:
            print(f"Error processing product {product.get('name', 'unknown')}: {str(e)}")
            product['similarity_score'] = 0.0
            return product

    async def match_products(self, input_embedding: np.ndarray, products: List[Dict], input_img: Image.Image = None, input_colors: List[tuple] = None, input_visual_features: Dict[str, float] = None) -> List[Dict]:
        """
        Match input image with scraped products using HYBRID similarity (VGG16 Binary + Color + pHash + SSIM)

        Args:
            input_embedding: CLIP embedding of input image
            products: List of product dictionaries from scrapers
            input_img: Input PIL Image for visual comparison (optional)
            input_colors: Dominant colors from input image (optional)
            input_visual_features: Visual features from input image (optional)

        Returns:
            Products with similarity_score added
        """
        if not products:
            return []

        print(f"Matching {len(products)} products with Pinterest VGG16 binary features...")

        # Extract VGG16 binarized features from input image
        input_vgg16_binary = None
        if input_img:
            try:
                print(f"  🔄 Extracting VGG16 fc6 features from input image...")
                input_vgg16_features = self.extract_vgg16_features(input_img)
                input_vgg16_binary = self.binarize_features(input_vgg16_features)
                print(f"  ✓ Binarized VGG16 features: {np.sum(input_vgg16_binary)}/4096 bits set")
            except Exception as e:
                print(f"  ⚠ VGG16 feature extraction failed: {str(e)}")
                input_vgg16_binary = None

        if input_img:
            print(f"  ✓ Using VGG16 binary features (Pinterest approach)")
            print(f"  ✓ Using perceptual hash, SSIM, and histogram comparison")
        if input_colors:
            print(f"  ✓ Using color-aware matching (input colors: {input_colors[:2]}...)")
        if input_visual_features:
            print(f"  ✓ Using visual features (aspect ratio: {input_visual_features.get('aspect_ratio', 0):.2f})")

        # Process products in parallel
        loop = asyncio.get_event_loop()
        tasks = [
            loop.run_in_executor(
                self.executor,
                self.process_single_product,
                product,
                input_embedding,
                input_img,
                input_colors,
                input_visual_features,
                input_vgg16_binary
            )
            for product in products
        ]

        results = await asyncio.gather(*tasks)
        return results

    def rank_products(self, products: List[Dict], threshold: float = 0.5) -> List[Dict]:
        """
        Filter and sort products by similarity score

        Args:
            products: List of products with similarity_score
            threshold: Minimum similarity score to include

        Returns:
            Filtered and sorted products (highest similarity first)
        """
        # Filter by threshold
        filtered = [p for p in products if p.get('similarity_score', 0) >= threshold]

        # Sort by similarity (descending)
        sorted_products = sorted(
            filtered,
            key=lambda x: x.get('similarity_score', 0),
            reverse=True
        )

        print(f"Ranked {len(sorted_products)} products above threshold {threshold}")
        return sorted_products
