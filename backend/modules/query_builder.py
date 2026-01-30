"""
Query Builder Module
Processes OCR text and generates category-aware search queries
"""

import re
from typing import Dict, List

class QueryBuilder:
    def __init__(self):
        """Initialize with category-specific brand names and keywords"""

        # UNLIMITED Category-specific brands and keywords
        # Covers virtually all consumer product categories
        self.category_config = {
            # Personal Care & Beauty
            'skincare': {
                'brands': ['somethinc', 'skintific', 'avoskin', 'wardah', 'emina', 'cetaphil', 'cerave', 'neutrogena', 'garnier', 'loreal', 'olay'],
                'keywords': ['serum', 'toner', 'moisturizer', 'cream', 'cleanser', 'sunscreen', 'essence', 'gel', 'lotion', 'mask', 'niacinamide', 'vitamin c']
            },
            'makeup': {
                'brands': ['maybelline', 'wardah', 'emina', 'mac', 'nyx', 'pixy', 'revlon', 'loreal'],
                'keywords': ['lipstick', 'foundation', 'eyeshadow', 'mascara', 'blush', 'powder', 'makeup']
            },
            'haircare': {
                'brands': ['pantene', 'dove', 'sunsilk', 'loreal', 'makarizo', 'ellips'],
                'keywords': ['shampoo', 'conditioner', 'hair mask', 'hair serum', 'hair oil']
            },
            'perfume': {
                'brands': ['dior', 'chanel', 'hugo boss', 'calvin klein', 'gucci'],
                'keywords': ['perfume', 'fragrance', 'cologne', 'eau de parfum', 'eau de toilette']
            },
            'personal_hygiene': {
                'brands': ['dove', 'lux', 'lifebuoy', 'colgate', 'pepsodent'],
                'keywords': ['soap', 'body wash', 'deodorant', 'toothpaste', 'dental']
            },

            # Food & Beverages
            'snacks': {
                'brands': ['chitato', 'oreo', 'lay', 'lays', 'pringles', 'taro', 'silverqueen', 'cadbury', 'good time', 'biskuat'],
                'keywords': ['snack', 'keripik', 'chips', 'cookies', 'biskuit', 'coklat', 'chocolate', 'crackers', 'wafer']
            },
            'instant_food': {
                'brands': ['indomie', 'mie sedaap', 'sarimi', 'supermi', 'gaga'],
                'keywords': ['mie instant', 'instant noodles', 'noodles', 'goreng', 'kuah']
            },
            'beverages': {
                'brands': ['aqua', 'le minerale', 'coca cola', 'pepsi', 'fanta', 'sprite'],
                'keywords': ['minuman', 'drink', 'water', 'juice', 'soda', 'soft drink']
            },
            'coffee_tea': {
                'brands': ['kapal api', 'abc', 'nescafe', 'good day', 'teh botol'],
                'keywords': ['coffee', 'kopi', 'tea', 'teh', 'latte', 'cappuccino']
            },

            # Electronics
            'smartphones': {
                'brands': ['samsung', 'xiaomi', 'oppo', 'vivo', 'realme', 'iphone', 'poco'],
                'keywords': ['smartphone', 'phone', 'handphone', 'hp', 'android', 'ios']
            },
            'computers': {
                'brands': ['asus', 'acer', 'lenovo', 'hp', 'dell', 'apple', 'macbook'],
                'keywords': ['laptop', 'computer', 'pc', 'tablet', 'ipad', 'chromebook']
            },
            'audio': {
                'brands': ['sony', 'jbl', 'bose', 'samsung', 'xiaomi', 'anker', 'logitech'],
                'keywords': ['headphone', 'earphone', 'speaker', 'earbuds', 'tws', 'wireless']
            },
            'accessories': {
                'brands': ['anker', 'xiaomi', 'samsung', 'baseus', 'robot'],
                'keywords': ['charger', 'cable', 'case', 'powerbank', 'adapter', 'usb']
            },

            # Fashion
            'clothing': {
                'brands': ['uniqlo', 'h&m', 'zara', 'erigo', 'cotton ink', '3second'],
                'keywords': ['shirt', 'baju', 'kaos', 't-shirt', 'blouse', 'polo']
            },
            'bottoms': {
                'brands': ['levi', 'uniqlo', 'h&m', 'zara'],
                'keywords': ['pants', 'celana', 'jeans', 'shorts', 'skirt', 'rok']
            },
            'footwear': {
                'brands': ['adidas', 'nike', 'puma', 'converse', 'vans', 'new balance'],
                'keywords': ['shoes', 'sepatu', 'sneakers', 'sandals', 'boots', 'running']
            },

            # Home & Living
            'household': {
                'brands': ['attack', 'rinso', 'molto', 'downy', 'sunlight'],
                'keywords': ['detergent', 'cleaning', 'sabun', 'pembersih', 'softener']
            },
            'kitchenware': {
                'brands': ['oxone', 'maxim', 'teflon', 'ikea'],
                'keywords': ['kitchen', 'cookware', 'panci', 'wajan', 'utensils', 'spatula']
            },

            # Health & Wellness
            'medicine': {
                'brands': ['bodrex', 'panadol', 'promag', 'blackmores', 'nature'],
                'keywords': ['medicine', 'obat', 'supplement', 'vitamin', 'tablet', 'capsule']
            },

            # Default fallback
            'general_product': {
                'brands': [],
                'keywords': ['product', 'item', 'barang']
            }
        }

        # Words to remove
        self.stopwords = [
            'original', 'asli', '100%', 'ready', 'stock', 'promo', 'diskon',
            'murah', 'cod', 'official', 'store', 'shop', 'bpom', 'halal',
            'termurah', 'terlaris', 'best', 'seller'
        ]

    def clean_ocr_text(self, raw_texts: List[str]) -> str:
        """
        Clean and normalize OCR output

        Args:
            raw_texts: List of raw text from OCR

        Returns:
            Cleaned concatenated text
        """
        if not raw_texts:
            return ""

        # Join all texts
        text = " ".join(raw_texts)

        # Normalize
        text = text.lower()
        text = re.sub(r'[^\w\s+%-]', ' ', text)  # Keep letters, numbers, spaces, +, %, -
        text = re.sub(r'\s+', ' ', text)  # Multiple spaces to single
        text = text.strip()

        return text

    def extract_keywords(self, text: str, category: str = 'skincare') -> Dict[str, str]:
        """
        Extract brand, product type, and variant from text (category-aware)

        Args:
            text: Cleaned OCR text
            category: Product category for targeted extraction

        Returns:
            Dictionary with brand, product, variant
        """
        result = {
            'brand': '',
            'product': '',
            'variant': ''
        }

        if not text:
            return result

        text_lower = text.lower()
        config = self.category_config.get(category, self.category_config['skincare'])

        # Extract brand (category-specific)
        for brand in config['brands']:
            if brand in text_lower:
                result['brand'] = brand.title()
                break

        # Extract product keywords (category-specific)
        product_parts = []
        for keyword in config['keywords']:
            if keyword in text_lower:
                product_parts.append(keyword)

        result['product'] = ' '.join(product_parts[:3])  # Max 3 keywords

        # Extract variant (ml, gram, size) - category-specific patterns
        liquid_categories = ['skincare', 'beverages', 'haircare', 'perfume', 'personal_hygiene', 'coffee_tea', 'dairy']
        weight_categories = ['snacks', 'instant_food', 'condiments', 'baby_care', 'pet_care']
        electronic_categories = ['smartphones', 'computers', 'audio', 'accessories']

        if category in liquid_categories:
            variant_pattern = r'(\d+\s*(ml|liter|l))'
        elif category in weight_categories:
            variant_pattern = r'(\d+\s*(gram|gr|g|kg))'
        elif category in electronic_categories:
            # Electronics may have size specs (inch, GB, etc)
            variant_pattern = r'(\d+\s*(gb|tb|inch|"|mah))'
        else:
            # Universal pattern for any measurement
            variant_pattern = r'(\d+\s*(ml|gram|gr|g|mg|oz|kg|liter|l|gb|tb|inch|mah|pcs|pack))'

        variant_match = re.search(variant_pattern, text_lower)
        if variant_match:
            result['variant'] = variant_match.group(0)

        return result

    def generate_search_query(self, keywords: Dict[str, str], category: str = 'skincare') -> str:
        """
        Create category-optimized search query for e-commerce

        Args:
            keywords: Dictionary with brand, product, variant
            category: Product category

        Returns:
            Search query string
        """
        query_parts = []

        if keywords['brand']:
            query_parts.append(keywords['brand'])

        if keywords['product']:
            query_parts.append(keywords['product'])

        if keywords['variant']:
            query_parts.append(keywords['variant'])

        # If we have no extracted keywords, return category-generic
        if not query_parts:
            return category if category else "product"

        return ' '.join(query_parts)

    def build_query(self, raw_texts: List[str], category: str = 'skincare') -> Dict[str, str]:
        """
        Complete query building pipeline (category-aware)

        Args:
            raw_texts: List of raw OCR texts
            category: Product category for optimized extraction

        Returns:
            Dictionary with cleaned_text, keywords, search_query, and category
        """
        cleaned = self.clean_ocr_text(raw_texts)
        keywords = self.extract_keywords(cleaned, category)
        query = self.generate_search_query(keywords, category)

        return {
            'cleaned_text': cleaned,
            'keywords': keywords,
            'search_query': query,
            'category': category
        }
