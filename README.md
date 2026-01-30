# Visual Product Search & Price Comparison System (SUSTAINABLE)

## 🎯 PROJECT OVERVIEW

**Sustainable Alternative to YOLO Training**

This system uses **pre-trained models (CLIP + OCR)** instead of training custom YOLO models, making it:
- ✅ **Sustainable** - Uses OpenAI's CLIP (maintained by community)
- ✅ **No Dataset Required** - No need to collect and label thousands of images
- ✅ **Generalizable** - Works for ANY product category
- ✅ **Research Ready** - Perfect for thesis demonstration

### Why This Approach is Better

❌ **Old Approach (YOLO):**
- Requires 1000+ labeled images per product
- Needs expensive GPU for training
- Limited to specific products (Oreo, Indomie, Chitato)
- Not sustainable (who will maintain the dataset?)

✅ **New Approach (CLIP + OCR):**
- Uses pre-trained CLIP model (no training needed)
- Works for skincare, snacks, electronics, ANY product
- OCR extracts text from packaging
- Visual similarity matching finds exact products
- Sustainable and scalable

---

## 🏗️ SYSTEM ARCHITECTURE

```
User uploads product image
          ↓
┌─────────────────────────────┐
│  PHASE 1: Image Analysis    │
│  - OCR Text Extraction       │
│  - CLIP Visual Embedding     │
└─────────────────────────────┘
          ↓
┌─────────────────────────────┐
│  PHASE 2: Query Generation  │
│  - Extract brand, keywords  │
│  - Build search query        │
└─────────────────────────────┘
          ↓
┌─────────────────────────────┐
│  PHASE 3: Web Scraping      │
│  - Tokopedia (Selenium)      │
│  - Lazada (Selenium)         │
└─────────────────────────────┘
          ↓
┌─────────────────────────────┐
│  PHASE 4: Similarity Match  │
│  - Download product images   │
│  - Generate CLIP embeddings  │
│  - Calculate cosine similarity│
└─────────────────────────────┘
          ↓
┌─────────────────────────────┐
│  PHASE 5: Price Comparison  │
│  - Group similar products    │
│  - Find best prices          │
│  - Return ranked results     │
└─────────────────────────────┘
```

---

## 📋 TECH STACK

### Backend (Python FastAPI)
- **CLIP**: `openai/clip-vit-base-patch32` (Visual similarity)
- **OCR**: `easyocr` (Indonesian + English)
- **Scraping**: `Selenium` + `webdriver-manager`
- **API**: `FastAPI` + `uvicorn`

### Key Libraries
```
transformers  # HuggingFace CLIP
torch         # PyTorch for CLIP
easyocr       # OCR text extraction
selenium      # Web scraping
fastapi       # API framework
```

---

## 🚀 QUICK START

### 1. Setup Backend

```bash
cd demo2/backend

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Run server
python main.py
```

Backend will start on: `http://localhost:8001`

API Docs: `http://localhost:8001/docs`

### 2. Test API

```bash
# Health check
curl http://localhost:8001/health

# Upload image for search
curl -X POST http://localhost:8001/search \
  -F "image=@path/to/product.jpg"
```

---

## 📁 PROJECT STRUCTURE

```
demo2/
├── backend/
│   ├── main.py                 # FastAPI application
│   ├── requirements.txt        # Python dependencies
│   │
│   ├── modules/                # Core modules
│   │   ├── image_processor.py  # OCR + CLIP embedding
│   │   ├── query_builder.py    # Search query generation
│   │   ├── similarity_matcher.py  # CLIP similarity matching
│   │   └── price_comparator.py    # Price comparison logic
│   │
│   ├── scrapers/               # Web scrapers
│   │   ├── tokopedia_scraper.py  # Tokopedia (Selenium)
│   │   └── lazada_scraper.py     # Lazada (Selenium)
│   │
│   └── uploads/                # Temporary image storage
│
├── frontend/                   # Next.js UI (optional)
│   └── ...
│
└── README.md                   # This file
```

---

## 🔬 HOW IT WORKS

### Example: User uploads Somethinc Niacinamide Serum image

**Step 1: OCR Extraction**
```
Extracted text: ["SOMETHINC", "NIACINAMIDE", "10%", "SERUM", "20ML"]
```

**Step 2: Query Building**
```json
{
  "brand": "Somethinc",
  "product": "niacinamide serum",
  "variant": "20ml",
  "search_query": "Somethinc niacinamide serum 20ml"
}
```

**Step 3: Web Scraping**
```
Tokopedia: 15 products found
Lazada:    12 products found
Total:     27 products
```

**Step 4: CLIP Similarity Matching**
```
Input image CLIP embedding: [512-dim vector]
Product images downloaded and encoded
Cosine similarity scores calculated
Threshold: 0.5

Matched: 8 products (similarity > 0.5)
```

**Step 5: Price Comparison**
```json
{
  "results": [
    {
      "product_name": "SOMETHINC Niacinamide Serum 20ml",
      "similarity_score": 0.92,
      "platforms": [
        {
          "name": "tokopedia",
          "price": 89000,
          "is_cheapest": false
        },
        {
          "name": "lazada",
          "price": 85000,
          "is_cheapest": true
        }
      ],
      "savings": 4000,
      "savings_percentage": 4.5
    }
  ]
}
```

---

## 🎓 RESEARCH CONTRIBUTION

### Why This is Thesis-Worthy

1. **Novel Application**: Applying CLIP to Indonesian e-commerce
2. **Sustainable ML**: No training required, uses transfer learning
3. **User-Centric**: Reduces cognitive load (visual vs text search)
4. **Multi-Platform**: Automated price comparison
5. **Real-World Impact**: Helps consumers save money

### NASA-TLX Evaluation (Thesis Metric)

**Control Group**: Manual text search
- User types product name manually
- Searches each platform separately
- Compares prices manually

**Treatment Group**: Visual search system
- User uploads product photo
- System automatically searches all platforms
- Returns ranked results

**Hypothesis**: Visual search reduces cognitive load (mental demand, effort, frustration)

---

## 🛠️ DEVELOPMENT

### Adding New E-commerce Platform

1. Create scraper in `backend/scrapers/`:
```python
class NewPlatformScraper:
    def search(self, query: str) -> List[Dict]:
        # Implement scraping logic
        return products
```

2. Add to `main.py`:
```python
new_scraper = NewPlatformScraper()
new_products = new_scraper.search(query)
all_products.extend(new_products)
```

### Adjusting Similarity Threshold

In `main.py`, line ~190:
```python
ranked_products = similarity_matcher.rank_products(
    matched_products,
    threshold=0.5  # Adjust this (0.0 - 1.0)
)
```

Lower threshold = more results, less precise
Higher threshold = fewer results, more precise

---

## 📊 TESTING

### Test with Different Product Categories

```bash
# Skincare
curl -X POST http://localhost:8001/search -F "image=@somethinc_serum.jpg"

# Snacks
curl -X POST http://localhost:8001/search -F "image=@oreo.jpg"

# Electronics
curl -X POST http://localhost:8001/search -F "image=@phone.jpg"
```

### Expected Response Format

```json
{
  "found": true,
  "total_matches": 5,
  "results": [
    {
      "product_name": "...",
      "similarity_score": 0.85,
      "platforms": [...],
      "price_comparison": {...}
    }
  ],
  "metadata": {
    "query": "somethinc niacinamide serum",
    "extracted_text": ["SOMETHINC", ...],
    "total_scraped": 27,
    "processing_time": 12.5
  }
}
```

---

## ⚠️ TROUBLESHOOTING

### Models Not Loading
```bash
# Download models manually
python -c "from transformers import CLIPModel; CLIPModel.from_pretrained('openai/clip-vit-base-patch32')"
```

### ChromeDriver Issues
```bash
# webdriver-manager handles this automatically
# But if issues persist:
pip install --upgrade webdriver-manager
```

### Slow Processing
- First run downloads CLIP model (~350MB)
- Subsequent runs are faster (model cached)
- Web scraping takes 5-15 seconds per platform

---

## 📝 API ENDPOINTS

### `GET /`
Health check

### `GET /health`
Detailed health status

### `POST /search`
Main visual search endpoint

**Request:**
```
POST /search
Content-Type: multipart/form-data

image: <file>
```

**Response:**
```json
{
  "found": true,
  "results": [...],
  "metadata": {...}
}
```

---

## 🎯 NEXT STEPS

1. ✅ Backend complete
2. ⬜ Frontend UI (optional - can use Postman/curl)
3. ⬜ Deploy backend (Railway/Fly.io)
4. ⬜ User study for NASA-TLX evaluation
5. ⬜ Write thesis documentation

---

## 📚 REFERENCES

- CLIP Paper: https://arxiv.org/abs/2103.00020
- HuggingFace CLIP: https://huggingface.co/docs/transformers/model_doc/clip
- EasyOCR: https://github.com/JaidedAI/EasyOCR
- FastAPI: https://fastapi.tiangolo.com/

---

## 👨‍💻 FOR CLAUDE CODE

This system demonstrates a **sustainable alternative** to YOLO training:

**Key Advantages:**
1. No dataset collection needed
2. Works for ANY product (not limited to specific items)
3. Uses industry-standard models (CLIP)
4. Suitable for thesis defense
5. Can be maintained by future students

**Implementation Notes:**
- All modules are modular and well-documented
- Scrapers use proven Selenium approach from demo/
- CLIP similarity is the core innovation
- Price comparison adds practical value

**Ready for Thesis Presentation** ✅
