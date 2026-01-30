"""
Tokopedia Scraper using Selenium
Adapted from demo/scraper/advanced_selenium_scraper.py
"""

import time
import random
import logging
from typing import List, Dict, Optional
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options
from selenium.common.exceptions import TimeoutException
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.chrome.service import Service
import re
from urllib.parse import quote_plus

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TokopediaScraper:
    def __init__(self, headless: bool = True):
        """Initialize Tokopedia scraper with Selenium"""
        self.headless = headless
        self.driver = None
        self.setup_driver()

    def setup_driver(self):
        """Setup Chrome driver with anti-detection"""
        chrome_options = Options()

        if self.headless:
            chrome_options.add_argument("--headless")

        # Anti-detection
        chrome_options.add_argument("--no-sandbox")
        chrome_options.add_argument("--disable-dev-shm-usage")
        chrome_options.add_argument("--disable-blink-features=AutomationControlled")
        chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
        chrome_options.add_experimental_option('useAutomationExtension', False)
        chrome_options.add_argument("--window-size=1366,768")

        # Random user agent
        user_agents = [
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36",
        ]
        chrome_options.add_argument(f"--user-agent={random.choice(user_agents)}")

        try:
            service = Service(ChromeDriverManager().install())
            self.driver = webdriver.Chrome(service=service, options=chrome_options)
            self.driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
            logger.info("[TOKOPEDIA] Chrome driver initialized")
        except Exception as e:
            logger.error(f"[TOKOPEDIA] Failed to initialize: {e}")
            raise

    def parse_price(self, price_text: str) -> Optional[int]:
        """Parse Indonesian price format"""
        if not price_text:
            return None
        clean = re.sub(r'[^\d]', '', price_text)
        try:
            price = int(clean)
            if 1000 <= price <= 10000000:
                return price
        except ValueError:
            pass
        return None

    def search_tokopedia(self, query: str, max_results: int = 20) -> List[Dict]:
        """
        Search Tokopedia for products

        Args:
            query: Search query string
            max_results: Maximum results

        Returns:
            List of product dictionaries
        """
        products = []
        url = f'https://www.tokopedia.com/search?st=product&q={quote_plus(query)}&ob=3&pmin=1000&sort=price_asc'

        logger.info(f"[TOKOPEDIA] Searching: {url}")

        try:
            self.driver.get(url)
            time.sleep(random.uniform(5, 8))

            # Wait for products
            try:
                WebDriverWait(self.driver, 20).until(
                    EC.presence_of_element_located((By.CSS_SELECTOR, ".css-5wh65g"))
                )
            except TimeoutException:
                logger.warning("[TOKOPEDIA] Timeout waiting for products")

            # Scroll to load
            for _ in range(5):
                self.driver.execute_script(f"window.scrollBy(0, {random.randint(300, 800)});")
                time.sleep(random.uniform(0.5, 1.5))

            # Find product cards
            product_selectors = [
                ".css-5wh65g",
                ".css-bk6tzz",
                "[data-testid='divProductWrapper']",
            ]

            elements = []
            for selector in product_selectors:
                try:
                    elements = self.driver.find_elements(By.CSS_SELECTOR, selector)
                    if elements:
                        logger.info(f"[TOKOPEDIA] Found {len(elements)} products with {selector}")
                        break
                except:
                    continue

            # Extract products
            for element in elements[:max_results]:
                try:
                    product = self.extract_product(element)
                    if product:
                        products.append(product)
                except Exception as e:
                    logger.debug(f"[TOKOPEDIA] Extraction error: {e}")
                    continue

            logger.info(f"[TOKOPEDIA] Extracted {len(products)} products")

        except Exception as e:
            logger.error(f"[TOKOPEDIA] Scraping error: {e}")

        return products

    def extract_product(self, element) -> Optional[Dict]:
        """Extract product from element"""
        try:
            all_text = element.text
            if not all_text or len(all_text) < 10:
                return None

            lines = all_text.split('\n')

            # Find price
            price = None
            for line in lines:
                if 'Rp' in line:
                    price = self.parse_price(line)
                    if price:
                        break

            if not price:
                return None

            # Find name
            name = None
            for line in lines:
                clean = line.strip()
                if (len(clean) > 10 and 'Rp' not in clean and '⭐' not in clean and
                    'terjual' not in clean.lower()):
                    name = clean
                    break

            if not name:
                name = lines[0].strip() if lines else "Unknown Product"

            # Find seller
            seller = None
            for line in reversed(lines):
                clean = line.strip()
                if (3 < len(clean) < 30 and 'Rp' not in clean and '⭐' not in clean):
                    seller = clean
                    break

            # Get URL
            product_url = ""
            try:
                link = element.find_element(By.CSS_SELECTOR, "a")
                product_url = link.get_attribute("href") or ""
            except:
                pass

            # Get image
            image_url = ""
            try:
                img = element.find_element(By.CSS_SELECTOR, "img")
                image_url = img.get_attribute("src") or ""
            except:
                pass

            return {
                'platform': 'tokopedia',
                'name': name[:100],
                'price': price,
                'image_url': image_url,
                'product_url': product_url,
                'shop_name': seller[:50] if seller else '',
                'rating': 0.0,
                'sold': 0
            }

        except Exception as e:
            logger.debug(f"[TOKOPEDIA] Product extraction error: {e}")
            return None

    def close(self):
        """Close browser"""
        if self.driver:
            try:
                self.driver.quit()
                logger.info("[TOKOPEDIA] Browser closed")
            except:
                pass
