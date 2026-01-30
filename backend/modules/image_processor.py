"""
Image Processing Module
Handles OCR text extraction, CLIP embedding generation, and category classification
"""

import os
import time
import csv
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from typing import List, Tuple, Dict, Optional
import easyocr
from transformers import CLIPProcessor, CLIPModel
import torch
import cv2
from difflib import SequenceMatcher, get_close_matches
import re
import urllib.parse
import requests

class ImageProcessor:
    def __init__(self):
        """Initialize OCR and CLIP models"""
        # Set vocabulary CSV path
        self.vocabulary_csv = "data/vocabulary.csv"
        os.makedirs("data", exist_ok=True)

        # Initialize empty vocabulary lists (will be loaded from CSV)
        self.COMMON_BRANDS = []
        self.product_categories = []

        # Load all vocabulary from CSV
        self._load_vocabulary_from_csv()

        print("Loading EasyOCR model...")
        self.reader = easyocr.Reader(['id', 'en'], gpu=torch.cuda.is_available())

        print("Loading CLIP model...")
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

        if torch.cuda.is_available():
            self.clip_model = self.clip_model.cuda()
            print("Using GPU for CLIP")
        else:
            print("Using CPU for CLIP")

    def _load_vocabulary_from_csv(self):
        """Load all vocabulary (brands and categories) from CSV file"""
        if not os.path.exists(self.vocabulary_csv):
            print(f"  ⚠ WARNING: No vocabulary CSV found at {self.vocabulary_csv}")
            print(f"  → System will not have any brand or category knowledge!")
            return

        try:
            brands_loaded = 0
            categories_loaded = 0

            with open(self.vocabulary_csv, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    word = row.get('word', '').strip()
                    word_type = row.get('type', '').strip().lower()

                    if not word:
                        continue

                    if word_type == 'brand':
                        if word not in self.COMMON_BRANDS:
                            self.COMMON_BRANDS.append(word)
                            brands_loaded += 1
                    elif word_type == 'category':
                        if word not in self.product_categories:
                            self.product_categories.append(word)
                            categories_loaded += 1

            print(f"  ✓ Loaded {brands_loaded} brands from vocabulary CSV")
            print(f"  ✓ Loaded {categories_loaded} categories from vocabulary CSV")
            print(f"  → Total vocabulary: {len(self.COMMON_BRANDS)} brands + {len(self.product_categories)} categories")

        except Exception as e:
            print(f"  ⚠ Failed to load vocabulary CSV: {str(e)}")

    def _save_to_vocabulary(self, word: str, word_type: str = "brand", source: str = "spell_correction"):
        """
        Save a newly discovered word to the vocabulary CSV

        Args:
            word: Word to save (brand name, category, etc.)
            word_type: Type of word ("brand", "category", "product")
            source: Source of discovery (spell_correction, scraping, ocr, etc.)
        """
        if not word or len(word) < 2:
            return

        # Check if already in vocabulary
        if word_type == "brand" and word in self.COMMON_BRANDS:
            return
        if word_type == "category" and word in self.product_categories:
            return

        try:
            # Add to appropriate in-memory list
            if word_type == "brand":
                self.COMMON_BRANDS.append(word)
            elif word_type == "category":
                self.product_categories.append(word)

            # Append to CSV
            with open(self.vocabulary_csv, 'a', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=['word', 'type', 'source', 'timestamp'])

                # Write new entry
                writer.writerow({
                    'word': word,
                    'type': word_type,
                    'source': source,
                    'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
                })

            print(f"  ✓ Saved '{word}' to vocabulary (type: {word_type}, source: {source})")

        except Exception as e:
            print(f"  ⚠ Failed to save to vocabulary CSV: {str(e)}")


    def is_standalone_word(self, ocr_texts: List[str], index: int) -> bool:
        """
        Check if word at index is standalone or part of a marketing phrase

        Marketing phrases have adjacent Title/CAPS words: "Aqua Fresh Essence"
        Standalone words are isolated: "sunscreen"

        Args:
            ocr_texts: List of OCR texts
            index: Index of word to check

        Returns:
            True if standalone, False if part of phrase
        """
        current_word = ocr_texts[index].strip()

        # Check previous word
        if index > 0:
            prev_word = ocr_texts[index - 1].strip()
            # If previous word is Title case or CAPS and alphabetic → Part of phrase
            if prev_word and prev_word[0].isupper() and prev_word.isalpha():
                return False

        # Check next word
        if index < len(ocr_texts) - 1:
            next_word = ocr_texts[index + 1].strip()
            # If next word is Title case or CAPS and alphabetic → Part of phrase
            if next_word and next_word[0].isupper() and next_word.isalpha():
                return False

        return True

    def exact_match_category(self, ocr_text: str) -> Optional[str]:
        """
        Find product category using EXACT matching only (no fuzzy)

        Args:
            ocr_text: Single OCR extracted text

        Returns:
            Matched category or None
        """
        ocr_lower = ocr_text.lower().strip()

        # Skip very short words (likely not product types)
        if len(ocr_lower) < 4:  # Increased from 3 to 4 for more precision
            return None

        # Exact match only
        if ocr_lower in self.product_categories:
            return ocr_lower

        # Also check if category is substring (e.g., "SUNSCREEN LOTION" or "SUNSCREENSeRUM" contains "sunscreen")
        # Sort categories by length (longest first) to match most specific first
        sorted_categories = sorted(self.product_categories, key=len, reverse=True)

        for category in sorted_categories:
            category_lower = category.lower()
            if category_lower in ocr_lower:
                # Make sure it's a substantial word (not just "gel", "oil", etc.)
                if len(category_lower) >= 4:
                    print(f"  ✓ Found category '{category}' in OCR text '{ocr_text}'")
                    return category

        return None

    def find_product_type_in_ocr(self, ocr_texts: List[str], clip_detection: Optional[str] = None) -> Optional[str]:
        """
        Search for product type in OCR texts using exact matching + context awareness
        Priority: OCR product type > CLIP detection

        Strategy:
        1. Exact match only (no fuzzy)
        2. If OCR matches CLIP → High confidence, skip phrase check
        3. Otherwise, skip words that are part of marketing phrases

        Args:
            ocr_texts: List of OCR extracted texts
            clip_detection: CLIP detected product type (for validation)

        Returns:
            Product type if found in OCR, None otherwise
        """
        # PRIORITY: Return FIRST match found (product type is usually at the top)
        # Don't keep searching - first occurrence is most important!
        for i, ocr_text in enumerate(ocr_texts):
            # Exact match category
            matched_category = self.exact_match_category(ocr_text)

            if matched_category:
                # Found a match! Check quality:

                # BEST: If OCR matches CLIP detection → Strong confidence!
                if clip_detection and matched_category.lower() in clip_detection.lower():
                    print(f"✓ Found category '{matched_category}' in OCR text '{ocr_text}'")
                    print(f"✓ OCR product type detected: '{ocr_text}' → '{matched_category}' (matches CLIP: '{clip_detection}')")
                    return matched_category

                # GOOD: Standalone word
                if self.is_standalone_word(ocr_texts, i):
                    print(f"✓ Found category '{matched_category}' in OCR text '{ocr_text}'")
                    print(f"✓ OCR product type detected: '{ocr_text}' → '{matched_category}' (standalone)")
                    return matched_category

                # ACCEPTABLE: Even if part of phrase, it's the FIRST match (likely correct!)
                # Example: "PERFECT UV SUNSCREEN" → sunscreen is valid even if part of phrase
                print(f"✓ Found category '{matched_category}' in OCR text '{ocr_text}'")
                print(f"✓ OCR product type detected (FIRST match): '{ocr_text}' → '{matched_category}' (prioritizing first occurrence)")
                return matched_category

        return None

    def fuzzy_correct_brand(self, ocr_brand: str, known_brands: List[str], confidence: float = 0.0) -> Optional[str]:
        """
        Correct OCR brand name errors using fuzzy matching

        Args:
            ocr_brand: Brand name extracted from OCR (potentially misspelled)
            known_brands: List of known brand names from product database
            confidence: OCR confidence score (0.0-1.0)

        Returns:
            Corrected brand name or original if no good match
        """
        # If OCR confidence is high (> 0.7), trust it
        if confidence > 0.7:
            return ocr_brand

        # Skip very short words (likely not brands)
        if len(ocr_brand) < 3:
            return ocr_brand

        # Use fuzzy matching to find similar brand names
        # cutoff: minimum similarity ratio (0.8 = 80% similar)
        matches = get_close_matches(
            ocr_brand.lower(),
            [b.lower() for b in known_brands],
            n=1,  # Return top 1 match
            cutoff=0.8  # 80% similarity required
        )

        if matches:
            # Find the original case version
            match_lower = matches[0]
            for brand in known_brands:
                if brand.lower() == match_lower:
                    print(f"✓ Fuzzy corrected: '{ocr_brand}' → '{brand}' (similarity: {self._calculate_similarity(ocr_brand, brand):.0%})")
                    return brand

        # No good match found, return original
        return ocr_brand

    def _calculate_similarity(self, str1: str, str2: str) -> float:
        """Calculate similarity ratio between two strings"""
        return SequenceMatcher(None, str1.lower(), str2.lower()).ratio()

    def extract_brands_from_products(self, products: List[Dict]) -> List[str]:
        """
        Extract unique brand names from scraped products

        Args:
            products: List of product dictionaries from scraping

        Returns:
            List of unique brand names
        """
        brands = set()

        for product in products:
            # Extract from title (first word usually brand)
            title = product.get('title', '')
            if title:
                # Split by common separators
                words = title.replace('-', ' ').replace('|', ' ').split()
                if words:
                    first_word = words[0].strip()
                    # If looks like a brand (capitalized, 3+ chars, mostly alpha)
                    if len(first_word) >= 3 and first_word[0].isupper():
                        alpha_ratio = sum(c.isalpha() for c in first_word) / len(first_word)
                        if alpha_ratio >= 0.8:
                            brands.add(first_word)

        return list(brands)

    def google_json_spell_check(self, query: str) -> Optional[str]:
        """
        TWO-STAGE spell correction approach:
        1. Check vocabulary (COMMON_BRANDS) first - instant, free
        2. If no match → Use Google Custom Search JSON API - accurate, builds vocabulary

        Args:
            query: Search query (potentially misspelled)

        Returns:
            Corrected query if spelling error found, else None
        """
        print(f"🔍 Two-stage spell check: '{query}'")

        # === STAGE 1: Vocabulary Check (Instant) ===
        print(f"  [Stage 1] Checking vocabulary ({len(self.COMMON_BRANDS)} brands)...")
        if len(query) >= 3:
            matches = get_close_matches(
                query.lower(),
                [b.lower() for b in self.COMMON_BRANDS],
                n=1,
                cutoff=0.8  # 80% similarity (stricter to avoid false matches like ANESSA → Vans)
            )
            if matches:
                match_lower = matches[0]
                for brand in self.COMMON_BRANDS:
                    if brand.lower() == match_lower:
                        if brand.lower() != query.lower():
                            similarity = SequenceMatcher(None, query.lower(), brand.lower()).ratio()
                            print(f"  ✓ Vocabulary match: '{query}' → '{brand}' ({similarity:.0%} similar)")
                            return brand
                        else:
                            print(f"  ✓ Exact vocabulary match: '{query}' (no correction needed)")
                            return None

        print(f"  ✗ No vocabulary match (similarity < 80%)")

        # === STAGE 2: Google Custom Search JSON API ===
        print(f"  [Stage 2] Querying Google Custom Search JSON API...")

        try:
            api_key = "AIzaSyBApk57rDC4gtYCWVc5od6Lzcl9JiBqSkg"
            cse_id = "6031c482f46a44ba0"
            encoded_query = urllib.parse.quote(query)

            # Use JSON API endpoint
            url = f"https://www.googleapis.com/customsearch/v1?key={api_key}&cx={cse_id}&q={encoded_query}"

            response = requests.get(url, timeout=5)

            if response.status_code == 200:
                data = response.json()

                # Check for spelling correction
                if 'spelling' in data:
                    corrected = data['spelling'].get('correctedQuery', '')
                    if corrected and corrected.lower() != query.lower():
                        print(f"  ✓ Google API correction: '{query}' → '{corrected}'")

                        # Note: Vocabulary will be saved only after user confirmation
                        # (via /feedback/vocabulary endpoint)

                        return corrected

                # If Google accepts it as valid (no correction), save the original query
                print(f"  ✓ No Google API correction (Google accepts '{query}' as valid)")

                # Note: Vocabulary will be saved only after user confirmation
                # (via /feedback/vocabulary endpoint)

            elif response.status_code == 429:
                print(f"  ⚠ API rate limit (100 queries/day free tier)")
            else:
                print(f"  ⚠ API error: {response.status_code}")

            return None

        except Exception as e:
            print(f"  ⚠ Google API exception: {str(e)}")
            return None

    def google_spell_check(self, query: str) -> Optional[str]:
        """
        Use Google search to get spell correction suggestion

        Args:
            query: Search query (potentially misspelled)

        Returns:
            Corrected query if Google suggests, else None
        """
        print(f"🔍 Checking spelling for: '{query}'")

        try:
            # Encode query for URL
            encoded_query = urllib.parse.quote(query)
            url = f"https://www.google.com/search?q={encoded_query}"

            # Make request with complete browser-like headers
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
                'Accept-Language': 'en-US,en;q=0.9',
                'Accept-Encoding': 'gzip, deflate',
                'DNT': '1',
                'Connection': 'keep-alive',
                'Upgrade-Insecure-Requests': '1',
            }

            print(f"  → Requesting: {url}")
            response = requests.get(url, headers=headers, timeout=5)
            print(f"  → Response status: {response.status_code}")
            print(f"  → Response encoding: {response.encoding}")
            print(f"  → Content length: {len(response.content)} bytes")

            if response.status_code == 200:
                # Force UTF-8 encoding
                response.encoding = 'utf-8'
                html = response.text
                print(f"  → Decoded HTML length: {len(html)} chars")

                # Debug: Check if we got actual HTML
                if len(html) < 1000:
                    print(f"  ⚠ Response too short ({len(html)} bytes), might be blocked")
                    return None

                # Pattern 1: "Showing results for <b>corrected</b>"
                match = re.search(r'Showing results for.*?<(?:b|em)>(.*?)</(?:b|em)>', html, re.IGNORECASE)
                if match:
                    corrected = match.group(1)
                    corrected = re.sub(r'<.*?>', '', corrected)
                    corrected = corrected.strip()
                    if corrected.lower() != query.lower():
                        print(f"✓ Google spell check (Pattern 1): '{query}' → '{corrected}'")
                        return corrected

                # Pattern 2: Search in full HTML for fprsl (it's added by JS but might be in data)
                # Look for the spell correction in Google's data structures
                print(f"  → Searching Google's embedded data for spell corrections...")

                # Try to find spell=1 with corrected query in any data structure
                # Format: "spell":1,"oq":"original query","q":"corrected query"
                spell_data = re.search(r'"spell"\s*:\s*1[^}]*"oq"\s*:\s*"([^"]+)"[^}]*"q"\s*:\s*"([^"]+)"', html)
                if spell_data:
                    original = urllib.parse.unquote_plus(spell_data.group(1))
                    corrected = urllib.parse.unquote_plus(spell_data.group(2))
                    print(f"  ✓ Found spell data: oq='{original}', q='{corrected}'")
                    if corrected.lower() != query.lower():
                        print(f"✓ Google spell check (embedded data): '{query}' → '{corrected}'")
                        return corrected

                # Alternative: Look for spell correction in URL data
                # Format: /search?...&spell=1&q=corrected+query
                spell_url = re.search(r'/search\?[^"]*spell=1[^"]*[&?]q=([^&"]+)', html)
                if spell_url:
                    corrected = urllib.parse.unquote_plus(spell_url.group(1))
                    corrected = corrected.replace('+', ' ')
                    print(f"  ✓ Found spell URL: q='{corrected}'")
                    if corrected.lower() != query.lower():
                        print(f"✓ Google spell check (spell URL): '{query}' → '{corrected}'")
                        return corrected

                # Try searching for fprsl in entire HTML (for debugging)
                if 'fprsl' in html:
                    print(f"  ℹ Found 'fprsl' in HTML, extracting context...")
                    idx = html.find('fprsl')
                    context = html[max(0, idx-200):min(len(html), idx+300)]
                    print(f"  → Context: ...{context[:500]}...")
                else:
                    print(f"  ✗ 'fprsl' not found anywhere in HTML (JS-rendered element)")

                # Pattern 3: "Did you mean: <a>corrected</a>" (fallback)
                match = re.search(r'Did you mean:?\s*<a[^>]*>(.*?)</a>', html, re.IGNORECASE)
                if match:
                    corrected = match.group(1)
                    corrected = re.sub(r'<.*?>', '', corrected)
                    corrected = corrected.strip()
                    if corrected.lower() != query.lower():
                        print(f"✓ Google spell check (Did you mean): '{query}' → '{corrected}'")
                        return corrected

                # Pattern 4: Search for spell= parameter in URL redirects
                match = re.search(r'spell=1.*?q=([^&"\']+)', html)
                if match:
                    corrected = urllib.parse.unquote(match.group(1))
                    if corrected.lower() != query.lower():
                        print(f"✓ Google spell check (spell param): '{query}' → '{corrected}'")
                        return corrected

                print(f"  ⚠ No spell correction found in response")

                # Debug: Save HTML to file for analysis
                debug_file = f"google_spell_debug_{int(time.time())}.html"
                try:
                    with open(debug_file, 'w', encoding='utf-8') as f:
                        f.write(html)
                    print(f"  ℹ Saved full HTML to {debug_file} for analysis")
                except:
                    pass

                # Debug: Search for 'wilson' or spell correction indicators
                if 'wilson' in html.lower():
                    print(f"  ℹ Found 'wilson' in HTML!")
                    idx = html.lower().find('wilson')
                    context = html[max(0, idx-150):min(len(html), idx+150)]
                    print(f"  → Context around 'wilson': ...{context[:200]}...")

                # Search for any spell-related data in JS
                spell_indicators = ['spell=1', 'spell":1', '"oq":', 'fprsl']
                for indicator in spell_indicators:
                    if indicator in html:
                        print(f"  ℹ Found '{indicator}' in HTML")
                        idx = html.find(indicator)
                        context = html[max(0, idx-100):min(len(html), idx+200)]
                        print(f"  → Context: ...{context[:300]}...")
            else:
                print(f"  ⚠ Non-200 response: {response.status_code}")

            return None

        except Exception as e:
            print(f"⚠ Google spell check exception: {str(e)}")
            import traceback
            print(traceback.format_exc())
            return None

    def enhance_image_quality(self, image: Image.Image) -> Image.Image:
        """
        Enhance image quality for better OCR and detection
        - Denoise
        - Enhance contrast
        - Sharpen edges
        """
        try:
            # Convert to numpy for OpenCV processing
            img_array = np.array(image)

            # Denoise
            denoised = cv2.fastNlMeansDenoisingColored(img_array, None, 10, 10, 7, 21)

            # Convert back to PIL
            enhanced = Image.fromarray(denoised)

            # Enhance contrast
            enhancer = ImageEnhance.Contrast(enhanced)
            enhanced = enhancer.enhance(1.3)

            # Enhance sharpness
            enhancer = ImageEnhance.Sharpness(enhanced)
            enhanced = enhancer.enhance(1.2)

            # Slightly sharpen with filter
            enhanced = enhanced.filter(ImageFilter.SHARPEN)

            print("✓ Image quality enhanced (denoise + contrast + sharpen)")
            return enhanced

        except Exception as e:
            print(f"⚠ Image enhancement failed, using original: {str(e)}")
            return image

    def preprocess_image(self, image_path: str, enhance: bool = True) -> Image.Image:
        """
        Load and preprocess image with optional quality enhancement

        Args:
            image_path: Path to image file
            enhance: Apply quality enhancement (denoise, contrast, sharpen)

        Returns:
            PIL Image object
        """
        try:
            img = Image.open(image_path)

            # Convert RGBA to RGB if needed
            if img.mode == 'RGBA':
                background = Image.new('RGB', img.size, (255, 255, 255))
                background.paste(img, mask=img.split()[3])
                img = background
            elif img.mode != 'RGB':
                img = img.convert('RGB')

            # Apply quality enhancement if requested
            if enhance:
                img = self.enhance_image_quality(img)

            return img
        except Exception as e:
            raise ValueError(f"Failed to load image: {str(e)}")

    def extract_text_with_confidence(self, image_path: str) -> List[Tuple[str, float]]:
        """
        Extract text from product image using OCR with confidence scores
        Supports rotated and non-horizontal text detection

        Args:
            image_path: Path to image file

        Returns:
            List of tuples (text, confidence)
        """
        try:
            # Read image with EasyOCR with enhanced parameters
            # Note: rotation_info returns tuple, not list, so we use it carefully
            results = self.reader.readtext(
                image_path,
                paragraph=False,     # Detect individual text blocks
                min_size=10,         # Minimum text size to detect
                text_threshold=0.6,  # Text detection threshold
                low_text=0.3,        # Low confidence text threshold
                link_threshold=0.3,  # Link text threshold
                canvas_size=2560,    # Max image size for processing
                mag_ratio=1.5        # Magnification ratio for better detection
            )

            # Check if results is valid
            if not results or isinstance(results, bool):
                print(f"  ⚠ OCR returned invalid results, trying basic mode...")
                results = self.reader.readtext(image_path)

            # Extract text and confidence from results
            # EasyOCR returns list of (bbox, text, confidence)
            text_with_conf = [(text, conf) for (bbox, text, conf) in results if conf > 0.3]

            # COMBINE results from multiple orientations to catch all text
            # This catches both horizontal and vertical text like "CORKCICLE" on tumblers
            print(f"\n{'='*60}")
            print(f"  OCR Multi-Angle Detection Results:")
            print(f"{'='*60}")
            print(f"  → 0° (Original): {len(text_with_conf)} texts")
            if text_with_conf:
                for text, conf in text_with_conf:
                    print(f"      • '{text}' (conf: {conf:.2f})")

            # Load image and try different rotations
            from PIL import Image as PILImage
            img = PILImage.open(image_path)

            # Start with original orientation results
            all_texts = {}  # Dictionary to track unique texts with their best confidence
            for text, conf in text_with_conf:
                text_clean = text.strip().lower()
                if text_clean not in all_texts or conf > all_texts[text_clean][1]:
                    all_texts[text_clean] = (text, conf)

            # Try all other rotations and combine results
            for angle in [90, 180, 270]:
                rotated = img.rotate(angle, expand=True)
                rotated_path = image_path.replace('.', f'_rot{angle}.')
                rotated.save(rotated_path)

                try:
                    rotated_results = self.reader.readtext(rotated_path)
                    rotated_texts = [(text, conf) for (bbox, text, conf) in rotated_results if conf > 0.3]

                    print(f"  → {angle}°: {len(rotated_texts)} texts")
                    if rotated_texts:
                        for text, conf in rotated_texts:
                            print(f"      • '{text}' (conf: {conf:.2f})")

                    # Add new unique texts or update if confidence is higher
                    new_count = 0
                    for text, conf in rotated_texts:
                        text_clean = text.strip().lower()
                        if text_clean not in all_texts:
                            all_texts[text_clean] = (text, conf)
                            new_count += 1
                        elif conf > all_texts[text_clean][1]:
                            all_texts[text_clean] = (text, conf)

                    if new_count > 0:
                        print(f"      ✓ Added {new_count} new unique text(s)")
                except Exception as e:
                    print(f"  ⚠ Rotation {angle}° failed: {str(e)}")
                finally:
                    # Clean up rotated image
                    try:
                        os.remove(rotated_path)
                    except:
                        pass

            # Convert back to list of tuples
            text_with_conf = list(all_texts.values())
            print(f"{'='*60}")
            print(f"  ✓ Combined Result: {len(text_with_conf)} unique texts from all angles")
            print(f"  Raw text list: {[text for text, _ in text_with_conf]}")

            # Filter out low-quality/junk texts
            filtered_texts = []
            junk_texts = []

            for text, conf in text_with_conf:
                text_clean = text.strip()

                # Skip if empty or too short (need at least 3 chars for meaningful words)
                if len(text_clean) < 3:
                    junk_texts.append(f"'{text}' (too short)")
                    continue

                # Skip if it's just numbers (barcodes, design elements, singular numbers like 1,2,3)
                # BUT keep if it has letters + numbers (like "SPF45", "100ml")
                if text_clean.isdigit():
                    # Skip ALL standalone numbers (including singular 1,2,3 and barcodes)
                    junk_texts.append(f"'{text}' (standalone number)")
                    continue

                # Skip if confidence is too low (< 0.3) UNLESS it matches vocabulary
                # Exception: Keep low-confidence text if it matches a known brand or category
                # (OCR confidence can be wrong for actual product names)
                if conf < 0.3:
                    # Check if this text matches any vocabulary word (brands or categories)
                    text_lower = text_clean.lower()
                    matches_vocabulary = False

                    # Check against brands
                    for brand in self.COMMON_BRANDS:
                        if text_lower in brand.lower() or brand.lower() in text_lower:
                            matches_vocabulary = True
                            break

                    # Check against categories if not matched yet
                    if not matches_vocabulary:
                        for category in self.product_categories:
                            if text_lower in category.lower() or category.lower() in text_lower:
                                matches_vocabulary = True
                                break

                    if not matches_vocabulary:
                        junk_texts.append(f"'{text}' (low conf: {conf:.2f}, no vocab match)")
                        continue
                    else:
                        print(f"  ✓ Keeping low-confidence text '{text}' (conf: {conf:.2f}) - matches vocabulary")

                # Skip gibberish: mixture of random caps/lowercase with numbers (like "7VLOL", "auupze")
                # Real words have consistent patterns
                if len(text_clean) >= 3:
                    has_letters = any(c.isalpha() for c in text_clean)
                    has_numbers = any(c.isdigit() for c in text_clean)

                    # If mixed letters and numbers, it should be meaningful (like "SPF45", "100ml")
                    if has_letters and has_numbers:
                        # Check if it's a known pattern
                        lower = text_clean.lower()
                        is_meaningful = any(pattern in lower for pattern in [
                            'spf', 'pa', 'ml', 'mg', 'oz', 'g', 'l', 'kg', 'lb'
                        ])
                        if not is_meaningful:
                            # Random mix like "7VLOL" - likely junk
                            junk_texts.append(f"'{text}' (random mix)")
                            continue

                    # If only letters, check for gibberish patterns
                    if has_letters and not has_numbers:
                        text_lower = text_clean.lower()

                        # Count vowels and consonants
                        vowels = sum(1 for c in text_lower if c in 'aeiouıİ')
                        consonants = sum(1 for c in text_lower if c.isalpha() and c not in 'aeiouıİ')

                        # Rule 1: Too many consonants vs vowels = likely gibberish
                        if consonants > 0 and len(text_clean) > 2 and vowels / len(text_clean) < 0.2:  # Less than 20% vowels
                            junk_texts.append(f"'{text}' (low vowel ratio: {vowels}/{len(text_clean)})")
                            continue

                        # Rule 2: Check for excessive consecutive consonants (like "Nabassnns" has "ssnns")
                        max_consecutive_consonants = 0
                        current_consecutive = 0
                        for c in text_lower:
                            if c.isalpha() and c not in 'aeiouıİ':
                                current_consecutive += 1
                                max_consecutive_consonants = max(max_consecutive_consonants, current_consecutive)
                            else:
                                current_consecutive = 0

                        if max_consecutive_consonants >= 5:  # 5+ consonants in a row = gibberish
                            junk_texts.append(f"'{text}' ({max_consecutive_consonants} consecutive consonants)")
                            continue

                        # Rule 3: Check for repeated characters
                        # Allow common doubles like 'ee', 'oo', 'ss' but not weird ones like 'uu' in middle
                        # or any triple repeats like "eee", "sss"
                        has_bad_repeats = False
                        for i in range(len(text_lower)-2):
                            if text_lower[i].isalpha():
                                # Check for triple repeats (always bad)
                                if text_lower[i] == text_lower[i+1] == text_lower[i+2]:
                                    junk_texts.append(f"'{text}' (triple '{text_lower[i]}{text_lower[i]}{text_lower[i]}')")
                                    has_bad_repeats = True
                                    break
                                # Check for unusual double repeats in middle of word (not at start/end)
                                if i > 0 and i < len(text_lower)-2:
                                    if text_lower[i] == text_lower[i+1]:
                                        # Common doubles that are OK
                                        common_doubles = ['ee', 'oo', 'ss', 'll', 'ff', 'tt', 'pp', 'nn', 'mm', 'rr']
                                        double = text_lower[i:i+2]
                                        if double not in common_doubles and text_lower[i] in 'aeiou':
                                            # Unusual vowel double like 'uu', 'aa' in middle
                                            junk_texts.append(f"'{text}' (unusual double '{double}')")
                                            has_bad_repeats = True
                                            break

                        if has_bad_repeats:
                            continue

                # Passed all filters
                filtered_texts.append((text, conf))

            if junk_texts:
                print(f"  ⚠️ Filtered out {len(junk_texts)} junk texts: {junk_texts[:5]}")

            print(f"  ✓ Filtered Result: {len(filtered_texts)} quality texts")
            print(f"  Before spell check: {[text for text, _ in filtered_texts]}")

            # Apply spell checking to filtered texts
            corrected_texts = []
            for text, conf in filtered_texts:
                # Try fuzzy matching against vocabulary (brands + categories)
                all_known_words = self.COMMON_BRANDS + self.product_categories
                corrected = self.fuzzy_correct_brand(text, all_known_words, conf)
                if corrected and corrected != text:
                    print(f"  🔧 Vocabulary correction: '{text}' → '{corrected}'")
                    corrected_texts.append((corrected, conf))
                else:
                    corrected_texts.append((text, conf))

            print(f"  ✓ After spell check: {[text for text, _ in corrected_texts]}")
            print(f"{'='*60}\n")

            return corrected_texts

        except Exception as e:
            print(f"OCR error: {str(e)}")
            return []

    def extract_text_from_image(self, image_path: str) -> List[str]:
        """
        Extract text from product image using OCR (backward compatibility)

        Args:
            image_path: Path to image file

        Returns:
            List of detected text strings
        """
        text_with_conf = self.extract_text_with_confidence(image_path)
        texts = [text for (text, conf) in text_with_conf]
        print(f"OCR extracted {len(texts)} text elements: {texts}")
        return texts

    def generate_clip_embedding(self, image_path: str) -> np.ndarray:
        """
        Generate CLIP embedding for image

        Args:
            image_path: Path to image file

        Returns:
            Numpy array of shape (512,)
        """
        try:
            # Load and preprocess image
            img = self.preprocess_image(image_path)

            # Process with CLIP
            inputs = self.clip_processor(images=img, return_tensors="pt")

            if torch.cuda.is_available():
                inputs = {k: v.cuda() for k, v in inputs.items()}

            # Generate embedding
            with torch.no_grad():
                image_features = self.clip_model.get_image_features(**inputs)

            # Convert to numpy and normalize
            embedding = image_features.cpu().numpy().flatten()
            embedding = embedding / np.linalg.norm(embedding)

            return embedding

        except Exception as e:
            raise ValueError(f"Failed to generate CLIP embedding: {str(e)}")

    def classify_category(self, embedding: np.ndarray) -> Dict[str, float]:
        """
        Zero-shot product category classification using CLIP

        Args:
            embedding: Image CLIP embedding

        Returns:
            Dict of category scores
        """
        try:
            category_scores = {}

            for category, descriptions in self.categories.items():
                # Create text embeddings for each category description
                text_inputs = self.clip_processor(
                    text=descriptions,
                    return_tensors="pt",
                    padding=True
                )

                if torch.cuda.is_available():
                    text_inputs = {k: v.cuda() for k, v in text_inputs.items()}

                with torch.no_grad():
                    text_features = self.clip_model.get_text_features(**text_inputs)
                    text_embeddings = text_features.cpu().numpy()

                    # Normalize
                    text_embeddings = text_embeddings / np.linalg.norm(text_embeddings, axis=1, keepdims=True)

                    # Calculate similarity with image embedding
                    similarities = np.dot(text_embeddings, embedding)
                    category_scores[category] = float(np.mean(similarities))

            # Get top category
            top_category = max(category_scores, key=category_scores.get)
            print(f"✓ Category classification: {top_category} (score: {category_scores[top_category]:.3f})")

            return category_scores

        except Exception as e:
            print(f"⚠ Category classification failed: {str(e)}")
            return {}

    def detect_color_name(self, dominant_colors: List[tuple]) -> str:
        """
        Detect color name from RGB values

        Args:
            dominant_colors: List of RGB tuples

        Returns:
            Color name (e.g., "blue", "red", "black")
        """
        if not dominant_colors or len(dominant_colors) == 0:
            return ""

        # Use the most dominant color (first in list)
        r, g, b = dominant_colors[0]

        # Color detection logic
        # Black/White/Gray
        if r < 50 and g < 50 and b < 50:
            return "black"
        if r > 200 and g > 200 and b > 200:
            return "white"
        if abs(r - g) < 30 and abs(g - b) < 30 and abs(r - b) < 30:
            return "gray"

        # Primary colors
        if r > g + 30 and r > b + 30:
            if r > 200 and g < 100:
                return "red"
            elif r > 150 and g > 100:
                return "orange"
            else:
                return "pink"
        elif g > r + 30 and g > b + 30:
            return "green"
        elif b > r + 30 and b > g + 30:
            if b > 150 and r < 100 and g < 150:
                return "blue"
            else:
                return "purple"

        # Secondary colors
        if r > 150 and g > 150 and b < 100:
            return "yellow"
        if r > 100 and b > 100 and g < 100:
            return "purple"
        if r > 150 and g < 100 and b > 100:
            return "pink"

        # Browns
        if r > 100 and g > 50 and b < 100 and r > b:
            return "brown"

        return ""  # Unknown color

    def is_color_sensitive_item(self, description: str) -> bool:
        """
        Determine if product category should include color in search query

        Args:
            description: Product description from CLIP

        Returns:
            True if color matters for this item type
        """
        color_sensitive_keywords = [
            # Clothing
            "shirt", "t-shirt", "polo", "blouse", "dress", "skirt", "pants", "jeans",
            "shorts", "hoodie", "jacket", "sweater", "coat", "blazer",

            # Footwear
            "shoes", "sneakers", "sandals", "boots", "slippers", "heels",

            # Accessories
            "bag", "backpack", "handbag", "wallet", "purse", "belt", "scarf",
            "hat", "cap", "beanie", "gloves", "socks",

            # Phone accessories
            "phone case", "phone cover", "case",

            # Home & Decor
            "pillow", "cushion", "blanket", "towel", "curtain", "rug", "carpet",

            # Stationery
            "notebook", "pen", "marker", "folder", "binder"
        ]

        description_lower = description.lower()
        return any(keyword in description_lower for keyword in color_sensitive_keywords)

    def generate_specific_description(self, embedding: np.ndarray) -> str:
        """
        Generate specific product description using CLIP zero-shot
        For images without OCR text, this provides detailed description

        Args:
            embedding: Image CLIP embedding

        Returns:
            Specific product description (e.g., "badminton racket", "basketball shoes")
        """
        try:
            # Comprehensive specific product descriptions
            specific_descriptions = [
                # Sports Equipment - Specific
                "badminton racket", "tennis racket", "basketball", "football", "soccer ball",
                "volleyball", "baseball bat", "golf club", "table tennis paddle", "shuttlecock",
                "yoga mat", "dumbbells", "kettlebell", "resistance band", "exercise ball",

                # Electronics - Specific
                "wireless earbuds", "bluetooth speaker", "gaming mouse", "mechanical keyboard",
                "smartphone", "laptop computer", "tablet device", "smartwatch", "fitness tracker",
                "power bank", "phone charger", "usb cable", "phone case", "screen protector",

                # Fashion - Specific
                "running shoes", "sneakers", "sandals", "boots", "high heels",
                "t-shirt", "polo shirt", "hoodie", "jacket", "jeans", "shorts",
                "backpack", "handbag", "wallet", "belt", "cap", "hat", "sunglasses",

                # Personal Care - Specific
                "facial cleanser", "moisturizer", "sunscreen", "toner", "serum",
                "lipstick", "foundation", "mascara", "eyeshadow palette",
                "shampoo bottle", "conditioner", "hair mask", "perfume bottle",
                "toothpaste", "toothbrush", "soap bar", "body wash", "deodorant",

                # Food & Beverage - Specific
                "instant noodles", "potato chips", "chocolate bar", "cookies", "biscuits",
                "coffee sachet", "tea bags", "bottled water", "soft drink can", "energy drink",
                "milk carton", "yogurt cup", "sauce bottle", "seasoning packet",

                # Home & Kitchen - Specific
                "cooking pan", "frying pan", "spatula", "ladle", "knife set",
                "storage container", "water bottle", "tumbler", "mug", "plate", "bowl",
                "pillow", "blanket", "bed sheet", "towel", "curtain",
                "detergent bottle", "fabric softener", "cleaning spray", "dish soap",

                # Baby & Kids - Specific
                "baby diaper", "baby bottle", "pacifier", "baby wipes",
                "toy car", "doll", "action figure", "stuffed animal", "puzzle",

                # Stationery - Specific
                "ballpoint pen", "pencil", "notebook", "sticky notes", "marker",
                "eraser", "ruler", "scissors", "stapler", "calculator",

                # Health - Specific
                "vitamin bottle", "supplement capsules", "pain relief medicine",
                "thermometer", "blood pressure monitor", "first aid kit",

                # Automotive - Specific
                "car air freshener", "phone holder", "seat cover", "steering wheel cover",

                # Pet Care - Specific
                "dog food", "cat food", "pet toy", "pet collar", "pet bowl"
            ]

            # Calculate similarities
            text_inputs = self.clip_processor(
                text=specific_descriptions,
                return_tensors="pt",
                padding=True,
                truncation=True
            )

            if torch.cuda.is_available():
                text_inputs = {k: v.cuda() for k, v in text_inputs.items()}

            with torch.no_grad():
                text_features = self.clip_model.get_text_features(**text_inputs)
                text_embeddings = text_features.cpu().numpy()

                # Normalize
                text_embeddings = text_embeddings / np.linalg.norm(text_embeddings, axis=1, keepdims=True)

                # Calculate similarity with image embedding
                similarities = np.dot(text_embeddings, embedding)

                # Get top match
                top_idx = np.argmax(similarities)
                top_description = specific_descriptions[top_idx]
                top_score = float(similarities[top_idx])

                print(f"✓ Specific description: '{top_description}' (confidence: {top_score:.3f})")
                return top_description

        except Exception as e:
            print(f"⚠ Specific description generation failed: {str(e)}")
            return ""

    def process_image_simple(self, image_path: str) -> Tuple[List[str], np.ndarray]:
        """
        Simplified image processing: OCR + CLIP embedding only (no category classification)

        Args:
            image_path: Path to image file

        Returns:
            Tuple of (extracted_texts, clip_embedding)
        """
        texts = self.extract_text_from_image(image_path)
        embedding = self.generate_clip_embedding(image_path)

        return texts, embedding

    def process_image(self, image_path: str) -> Tuple[List[str], np.ndarray, Dict[str, float]]:
        """
        Complete image processing: OCR + CLIP embedding + Category classification
        (Kept for backward compatibility, but not used in main flow)

        Args:
            image_path: Path to image file

        Returns:
            Tuple of (extracted_texts, clip_embedding, category_scores)
        """
        texts = self.extract_text_from_image(image_path)
        embedding = self.generate_clip_embedding(image_path)
        categories = self.classify_category(embedding)

        return texts, embedding, categories
