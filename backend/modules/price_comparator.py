"""
Price Comparison Module
Aggregates and compares products from multiple platforms
"""

from typing import List, Dict
import re
from collections import defaultdict

class PriceComparator:
    def __init__(self):
        pass

    def normalize_product_name(self, name: str) -> str:
        """
        Normalize product names for comparison

        Args:
            name: Raw product name

        Returns:
            Normalized name
        """
        # Convert to lowercase
        normalized = name.lower()

        # Remove extra whitespace
        normalized = re.sub(r'\s+', ' ', normalized)

        # Remove common size indicators for grouping
        # (we keep them in original name, but remove for grouping)
        normalized = re.sub(r'\d+\s*(ml|gram|gr|g|mg|oz)', '', normalized)

        # Remove special characters
        normalized = re.sub(r'[^\w\s]', '', normalized)

        # Remove common words
        stopwords = ['original', 'asli', 'new', 'baru', 'official', 'resmi']
        words = normalized.split()
        words = [w for w in words if w not in stopwords]

        return ' '.join(words).strip()

    def group_similar_products(self, products: List[Dict]) -> Dict[str, List[Dict]]:
        """
        Group products that are similar across platforms

        Args:
            products: List of all products

        Returns:
            Dictionary mapping normalized_name to list of products
        """
        groups = defaultdict(list)

        for product in products:
            normalized = self.normalize_product_name(product['name'])
            groups[normalized].append(product)

        return dict(groups)

    def find_best_price(self, products: List[Dict]) -> Dict:
        """
        Find the cheapest option in a group

        Args:
            products: List of similar products

        Returns:
            Best price info dictionary
        """
        if not products:
            return {}

        # Sort by price
        sorted_products = sorted(products, key=lambda x: x['price'])
        cheapest = sorted_products[0]
        most_expensive = sorted_products[-1]

        return {
            'cheapest_platform': cheapest['platform'],
            'cheapest_price': cheapest['price'],
            'cheapest_url': cheapest['product_url'],
            'most_expensive_price': most_expensive['price'],
            'price_difference': most_expensive['price'] - cheapest['price'],
            'savings_percentage': round(
                ((most_expensive['price'] - cheapest['price']) / most_expensive['price'] * 100), 2
            ) if most_expensive['price'] > 0 else 0
        }

    def compare_prices(self, products: List[Dict]) -> List[Dict]:
        """
        Main comparison function: groups products and finds best prices

        Args:
            products: All products from all platforms with similarity scores

        Returns:
            List of product groups with price comparison
        """
        if not products:
            return []

        print(f"Price comparator received {len(products)} products")

        # Group similar products
        groups = self.group_similar_products(products)
        print(f"Grouped into {len(groups)} unique products")

        results = []

        for normalized_name, group_products in groups.items():
            # Get the product with highest similarity in this group
            best_match = max(group_products, key=lambda x: x.get('similarity_score', 0))

            # Find best price
            price_info = self.find_best_price(group_products)

            # Organize by platform
            platforms = {}
            for product in group_products:
                platform_name = product['platform']
                if platform_name not in platforms:
                    platforms[platform_name] = product
                else:
                    # If multiple from same platform, keep cheapest
                    if product['price'] < platforms[platform_name]['price']:
                        platforms[platform_name] = product

            # Mark cheapest and normalize field names for frontend
            platform_list = []
            for platform_name, product in platforms.items():
                product['is_cheapest'] = (product['price'] == price_info['cheapest_price'])

                # Normalize field names for frontend compatibility
                platform_data = {
                    'name': product.get('platform', platform_name),
                    'price': product.get('price', 0),
                    'url': product.get('product_url', ''),  # Rename product_url -> url
                    'shop_name': product.get('shop_name', ''),
                    'rating': product.get('rating', 0.0),
                    'sold': product.get('sold', 0),
                    'image_url': product.get('image_url', ''),
                    'is_cheapest': product.get('is_cheapest', False)
                }
                platform_list.append(platform_data)

            result = {
                'product_name': best_match['name'],
                'similarity_score': best_match['similarity_score'],
                'similarity_breakdown': {
                    'vgg16_score': best_match.get('vgg16_score', 0),  # Pinterest VGG16 binary features
                    'clip_score': best_match.get('clip_score', 0),
                    'histogram_score': best_match.get('hist_score', 0),
                    'ssim_score': best_match.get('ssim_score', 0),
                    'phash_score': best_match.get('phash_score', 0),
                    'feature_score': best_match.get('feature_score', 0)
                },
                'platforms': platform_list,
                'price_comparison': price_info,
                'cropped_image': best_match.get('cropped_image', None)  # Product's cropped image for visual comparison
            }

            results.append(result)

        # Sort by similarity score (highest first)
        results.sort(key=lambda x: x['similarity_score'], reverse=True)

        return results

    def format_results(self, comparison_results: List[Dict]) -> Dict:
        """
        Format results for API response

        Args:
            comparison_results: Results from compare_prices

        Returns:
            Formatted dictionary ready for JSON response
        """
        if not comparison_results:
            return {
                'found': False,
                'message': 'No matching products found',
                'results': []
            }

        return {
            'found': True,
            'total_matches': len(comparison_results),
            'results': comparison_results
        }
