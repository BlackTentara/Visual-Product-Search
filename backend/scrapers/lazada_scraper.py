"""
Lazada Scraper using Selenium
Copied from demo/scraper/fixed_lazada_scraper.py
"""

import time
import random
import logging
import re
from typing import List, Dict, Optional
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.chrome.service import Service

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LazadaScraper:
    def __init__(self, headless: bool = True):
        """Initialize Lazada scraper"""
        self.headless = headless
        self.driver = None
        self.setup_driver()

    def setup_driver(self):
        """Setup Chrome driver with anti-detection"""
        chrome_options = Options()

        if self.headless:
            chrome_options.add_argument('--headless=new')

        # Anti-detection options
        stealth_options = [
            '--disable-blink-features=AutomationControlled',
            '--no-sandbox',
            '--disable-dev-shm-usage',
            '--window-size=1366,768',
            '--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        ]

        for option in stealth_options:
            chrome_options.add_argument(option)

        chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
        chrome_options.add_experimental_option('useAutomationExtension', False)

        service = Service(ChromeDriverManager().install())
        self.driver = webdriver.Chrome(service=service, options=chrome_options)

        self.driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
        logger.info("[LAZADA] Driver ready")

    def search_lazada(self, query: str, max_results: int = 20) -> List[Dict]:
        """
        Scrape Lazada with correct selectors

        Args:
            query: Search query
            max_results: Maximum results

        Returns:
            List of product dictionaries
        """
        logger.info(f"[LAZADA] Scraping: {query}")
        products = []

        try:
            # Navigate to Lazada search with price sorting (lowest first) and minimum price filter
            search_url = f'https://www.lazada.co.id/catalog/?q={query}&price=1000-&sort=priceasc'
            logger.info(f"[LAZADA] URL: {search_url}")
            self.driver.get(search_url)
            time.sleep(5)

            # Wait for products to load
            WebDriverWait(self.driver, 15).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, '[data-qa-locator="product-item"]'))
            )

            # Scroll to load more products
            for _ in range(3):
                self.driver.execute_script("window.scrollBy(0, 500);")
                time.sleep(2)

            # Find all product elements
            product_elements = self.driver.find_elements(By.CSS_SELECTOR, '[data-qa-locator="product-item"]')

            # Extract data from each product (silent mode for speed)
            for element in product_elements[:max_results]:
                try:
                    product = self.extract_product(element)
                    if product:
                        products.append(product)
                except Exception:
                    continue  # Silent fail for speed

            logger.info(f"[LAZADA] Extracted {len(products)} products")

        except Exception as e:
            logger.error(f"[LAZADA] Scraping error: {e}")

        return products

    def extract_product(self, element) -> Optional[Dict]:
        """Extract product details from element"""
        try:
            # Get product name (from title attribute)
            name_element = element.find_element(By.CSS_SELECTOR, '.RfADt a')
            name = name_element.get_attribute('title')

            if not name:
                # Fallback: try text content
                name = name_element.text.strip()

            # Get price
            price_element = element.find_element(By.CSS_SELECTOR, '.aBrP0 .ooOxS')
            price_text = price_element.text.strip()

            # Convert price to integer
            price = self.extract_price(price_text)

            if not name or price <= 0:
                return None

            # Get seller location (optional)
            seller_location = ""
            try:
                location_element = element.find_element(By.CSS_SELECTOR, '.oa6ri')
                seller_location = location_element.get_attribute('title') or location_element.text.strip()
            except:
                pass

            # Get sold count (optional)
            sold = 0
            try:
                sold_element = element.find_element(By.CSS_SELECTOR, '._1cEkb span')
                sold_text = sold_element.text.strip()
                # Extract number from text like "Terjual 100"
                numbers = re.findall(r'\d+', sold_text.replace('.', ''))
                if numbers:
                    sold = int(numbers[0])
            except:
                pass

            # Get rating (optional)
            rating = 0.0
            try:
                rating_element = element.find_element(By.CSS_SELECTOR, '.qzqFw')
                rating_text = rating_element.text.strip()
                rating = float(rating_text) if rating_text else 0.0
            except:
                pass

            # Get image URL
            image_url = ""
            try:
                img_element = element.find_element(By.CSS_SELECTOR, 'img')
                image_url = img_element.get_attribute('src')
            except:
                pass

            # Get product URL
            product_url = ""
            try:
                link_element = element.find_element(By.CSS_SELECTOR, 'a')
                product_url = link_element.get_attribute('href')
            except:
                pass

            return {
                'platform': 'lazada',
                'name': name[:100],
                'price': price,
                'image_url': image_url,
                'product_url': product_url,
                'shop_name': seller_location[:50],
                'rating': rating,
                'sold': sold
            }

        except Exception as e:
            logger.debug(f"[LAZADA] Product extraction error: {e}")
            return None

    def extract_price(self, price_text: str) -> int:
        """Extract numeric price from Indonesian rupiah text"""
        if not price_text:
            return 0

        # Remove Rp, dots, spaces, and other non-numeric characters
        price_clean = re.sub(r'[Rp\.\,\s]', '', price_text)
        price_clean = re.sub(r'[^\d]', '', price_clean)

        try:
            return int(price_clean) if price_clean else 0
        except:
            return 0

    def close(self):
        """Close browser"""
        if self.driver:
            try:
                self.driver.quit()
                logger.info("[LAZADA] Browser closed")
            except:
                pass
