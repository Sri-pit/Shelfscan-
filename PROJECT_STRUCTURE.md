# Advanced Book Recognition System
## Production-Ready AI Computer Vision Project

### Project Structure
```
book_recognition_system/
├── backend/
│   ├── __init__.py
│   ├── api.py                      # FastAPI endpoints
│   ├── config.py                   # Configuration settings
│   └── services/
│       ├── __init__.py
│       ├── book_detector.py        # YOLOv8 book detection
│       ├── image_processor.py      # Advanced preprocessing
│       ├── ocr_service.py          # Multi-OCR engine
│       ├── text_matcher.py         # NLP matching & ranking
│       └── google_books_api.py     # Book information fetcher
├── frontend/
│   ├── __init__.py
│   └── streamlit_app.py            # Streamlit UI
├── models/
│   ├── yolov8/
│   │   └── best.pt                 # Trained YOLOv8 model
│   └── README.md                   # Model download instructions
├── data/
│   ├── uploads/                    # Uploaded images
│   ├── covers/                     # Downloaded book covers
│   └── temp/                       # Temporary processing files
├── utils/
│   ├── __init__.py
│   ├── image_utils.py              # Image manipulation utilities
│   └── logger.py                   # Logging configuration
├── requirements.txt
├── README.md
├── .env.example
└── run.sh                          # Quick start script
```

### Features
1. **Dual Input Mode**: Upload Image or Live Camera
2. **Advanced Book Detection**: YOLOv8 object detection
3. **Multi-Stage OCR**: EasyOCR + PaddleOCR ensemble
4. **Intelligent Text Matching**: Fuzzy matching with ranking
5. **Google Books Integration**: Automated metadata fetching
6. **Professional UI**: Clean Streamlit interface
7. **Image Enhancement**: Perspective correction, deblurring, adaptive thresholding
8. **Real-time Processing**: Async operations for speed

### Technology Stack
- **Backend**: FastAPI (Python 3.9+)
- **Frontend**: Streamlit
- **CV Models**: YOLOv8, EasyOCR, PaddleOCR
- **Image Processing**: OpenCV, scikit-image
- **NLP**: RapidFuzz, Levenshtein
- **API**: Google Books API
