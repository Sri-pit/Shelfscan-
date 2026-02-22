"""
Configuration module for ULTIMATE Book Recognition System
COMPLETE EDITION - Open Library API, Visual Matching, Multi-Modal Intelligence
"""

import os
from pathlib import Path
from typing import Dict, Any

# Base paths
BASE_DIR = Path(__file__).parent.parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

# Data directories
UPLOAD_DIR = DATA_DIR / "uploads"
COVERS_DIR = DATA_DIR / "covers"
TEMP_DIR = DATA_DIR / "temp"
CACHE_DIR = DATA_DIR / "cache"
LIBRARY_DB = DATA_DIR / "library.db"

# Create directories if they don't exist
for directory in [UPLOAD_DIR, COVERS_DIR, TEMP_DIR, MODELS_DIR, CACHE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Model paths
YOLO_MODEL_PATH = MODELS_DIR / "yolov8" / "best.pt"
YOLO_DEFAULT_MODEL = "yolov8x.pt"  # Extra Large model

# YOLOv8 Configuration - ENHANCED for BOOK-ONLY detection
YOLO_CONFIG = {
    "conf_threshold": 0.30,      # Lower to catch more books
    "iou_threshold": 0.50,       # Better for overlapping spines
    "max_detections": 50,        # Support large bookshelves
    "img_size": 1280,
    "device": "cuda",
    "half": True,                # FP16
    "classes_filter": [73],      # YOLO class 73 = 'book' (filter out non-books!)
    "agnostic_nms": False,
}

# Book Detection Intelligence - NEW
BOOK_DETECTION = {
    "min_confidence": 0.30,      # Minimum detection confidence
    "min_area": 500,             # Minimum book area (pixels²)
    "max_area": 500000,          # Maximum book area (avoid walls)
    "min_aspect_ratio": 0.1,     # Thinnest spine
    "max_aspect_ratio": 10.0,    # Widest book
    "reject_patterns": [         # Text patterns to reject
        "exit", "enter", "push", "pull", "open", "close",
        "laptop", "screen", "monitor", "keyboard",
        "sign", "poster", "board", "wall"
    ],
}

# OCR Configuration - UPGRADED
OCR_CONFIG = {
    "use_gpu": True,
    "enable_rotation_detection": True,  # NEW: Auto-detect spine orientation
    "multi_rotation_ocr": True,         # NEW: Try 0°, 90°, 180°, 270°
    "min_text_confidence": 0.5,         # Reject low-confidence OCR
    "max_processing_time": 30,          # Timeout per book (seconds)
    
    # TrOCR Configuration
    "trocr": {
        "model_name": "microsoft/trocr-large-printed",
        "device": "cuda",
        "use_fp16": True,
        "batch_size": 4,
    },
    
    # EasyOCR Configuration
    "easyocr": {
        "languages": ["en"],
        "gpu": True,
        "model_storage_directory": str(MODELS_DIR / "easyocr"),
        "download_enabled": True,
        "detector": True,
        "recognizer": True,
        "verbose": False,
    },
    
    # Tesseract Configuration
    "tesseract": {
        "config": "--psm 6 --oem 3",
        "spine_config": "--psm 4 --oem 3",  # NEW: Single column mode for spines
    }
}

# Visual Similarity Configuration - NEW (POWERFUL!)
VISUAL_MATCHING = {
    "enabled": True,
    "model_type": "clip",        # Options: "clip", "dinov2", "resnet"
    "model_name": "openai/clip-vit-base-patch32",
    "device": "cuda",
    "similarity_threshold": 0.75,
    "use_for_verification": True,
    "cache_embeddings": True,
}

# Text Matching Configuration - ENHANCED
TEXT_MATCHING = {
    "similarity_threshold": 0.55,  # Lowered for fuzzy matching
    "max_candidates": 10,
    "min_word_length": 2,
    "fuzzy_match_cutoff": 60,      # More lenient
    
    # Fuzzy Reconstruction - NEW
    "fuzzy_reconstruction": {
        "enabled": True,
        "max_edit_distance": 3,
        "common_ocr_errors": {      # Auto-correct common errors
            "0": "O", "1": "I", "5": "S", "8": "B",
            "rn": "m", "vv": "w", "ii": "u"
        }
    },
    
    # Author Extraction - NEW
    "author_extraction": {
        "enabled": True,
        "common_patterns": [
            r"by\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)",
            r"author[:\s]+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)",
        ]
    },
    
    # Series Detection - NEW
    "series_detection": {
        "enabled": True,
        "patterns": [
            r"Vol\.?\s*([IVX]+|\d+)",
            r"Volume\s+(\d+)",
            r"Book\s+(\d+)",
            r"#(\d+)",
        ]
    },
    
    # Sentence Transformers
    "sentence_transformer": {
        "model_name": "all-MiniLM-L6-v2",
        "device": "cuda",
        "semantic_threshold": 0.65,
    },
}

# Open Library API Configuration - NEW (Replacing Google Books!)
OPEN_LIBRARY_API = {
    "base_url": "https://openlibrary.org",
    "search_endpoint": "/search.json",
    "books_endpoint": "/api/books",
    "works_endpoint": "/works",
    "authors_endpoint": "/authors",
    "covers_endpoint": "https://covers.openlibrary.org/b",
    
    "max_results": 10,
    "timeout": 15,
    "retry_attempts": 3,
    "retry_delay": 2,
    
    # Search parameters
    "search_fields": ["title", "author", "isbn", "subject"],
    "sort_by": "rating",  # Options: rating, editions, old, new
    
    # Metadata to fetch
    "fetch_metadata": [
        "title", "subtitle", "authors", "publish_date", 
        "publishers", "isbn_13", "isbn_10", "number_of_pages",
        "subjects", "description", "covers", "works", "key"
    ],
}

# Confidence Voting System - NEW
CONFIDENCE_SYSTEM = {
    "enabled": True,
    "min_overall_confidence": 0.60,
    "weights": {
        "ocr_quality": 0.25,           # How clean is the OCR text?
        "visual_similarity": 0.35,     # Does the image match known covers?
        "text_match": 0.25,            # Does title/author match?
        "api_confidence": 0.15,        # API result ranking
    },
    "require_agreement": True,         # All signals must somewhat agree
    "show_top_n_matches": 5,          # Show top 5 for user selection
}

# Multi-Frame Camera Intelligence - NEW
CAMERA_INTELLIGENCE = {
    "enabled": True,
    "stabilization_frames": 5,        # Detect consistently across N frames
    "merge_results": True,            # Combine OCR from multiple frames
    "progressive_refinement": True,   # Improve over time
    "min_confidence_to_search": 0.70, # Don't search until confident
}

# User Interaction Modes - NEW
USER_MODES = {
    "library_scan": {
        "enabled": True,
        "bulk_processing": True,
        "export_formats": ["csv", "json", "excel"],
        "auto_catalog": True,
    },
    "single_book": {
        "enabled": True,
        "fast_mode": True,
        "skip_visual_matching": False,
    },
    "manual_correction": {
        "enabled": True,
        "learning_enabled": True,      # Store corrections for future
        "correction_threshold": 0.50,  # Show correction UI if confidence < 0.5
    },
}

# Local Knowledge Base - NEW
LOCAL_CACHE = {
    "enabled": True,
    "database_path": str(LIBRARY_DB),
    "cache_embeddings": True,
    "cache_ocr_results": True,
    "cache_api_results": True,
    "cache_duration_days": 90,
    "enable_offline_mode": True,
}

# Advanced Features - NEW
ADVANCED_FEATURES = {
    # Language Detection
    "language_detection": {
        "enabled": True,
        "supported_languages": ["en", "es", "fr", "de", "it", "pt"],
    },
    
    # ISBN Barcode Detection
    "barcode_detection": {
        "enabled": True,
        "fallback_priority": "high",   # Use as primary if detected
    },
    
    # Book Condition Analysis
    "condition_analysis": {
        "enabled": False,              # Optional feature
        "detect_damage": True,
        "detect_wear": True,
    },
    
    # Shelf Analysis
    "shelf_analysis": {
        "enabled": True,
        "detect_reading_order": True,
        "detect_gaps": True,
        "genre_clustering": True,
    },
}

# Image Processing Configuration
IMAGE_PROCESSING = {
    "max_upload_size": 20 * 1024 * 1024,  # 20MB
    "allowed_extensions": [".jpg", ".jpeg", ".png", ".bmp", ".webp"],
    "resize_width": 1920,
    "resize_height": 1080,
    "quality": 95,
    
    # Preprocessing variants
    "create_variants": True,
    "variants": ["original", "enhanced", "binary", "rotated"],
}

# Camera Configuration
CAMERA_CONFIG = {
    "default_device": 0,
    "frame_width": 1920,
    "frame_height": 1080,
    "fps": 30,
    "capture_quality": 95,
    "auto_focus": True,
    "stabilization": True,
}

# Security & Filtering - NEW
SECURITY = {
    "strict_book_filtering": True,    # Only process detected books
    "reject_background_text": True,   # Ignore text outside book regions
    "min_match_confidence": 0.40,     # Don't show results below this
    "require_api_match": False,       # Allow offline cached results
    "max_books_per_image": 100,      # Prevent DoS
}

# Performance Tuning
PERFORMANCE = {
    "batch_processing": True,
    "parallel_ocr": True,
    "gpu_memory_fraction": 0.8,       # Use 80% of GPU memory
    "enable_caching": True,
    "cache_size_mb": 1000,
}

# API Configuration
API_CONFIG = {
    "host": "0.0.0.0",
    "port": 8000,
    "reload": True,
    "log_level": "info",
}

# Streamlit Configuration
STREAMLIT_CONFIG = {
    "page_title": "🚀 Ultimate Book Recognition System",
    "page_icon": "📚",
    "layout": "wide",
    "initial_sidebar_state": "expanded",
}

# Logging Configuration
LOGGING_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "default": {
            "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            "datefmt": "%Y-%m-%d %H:%M:%S",
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "default",
            "level": "INFO",
        },
        "file": {
            "class": "logging.FileHandler",
            "filename": str(BASE_DIR / "app.log"),
            "formatter": "default",
            "level": "DEBUG",
        },
    },
    "root": {
        "level": "INFO",
        "handlers": ["console", "file"],
    },
}

# Export all configurations
__all__ = [
    "BASE_DIR", "MODELS_DIR", "DATA_DIR", "UPLOAD_DIR", "COVERS_DIR", 
    "TEMP_DIR", "CACHE_DIR", "LIBRARY_DB",
    "YOLO_MODEL_PATH", "YOLO_DEFAULT_MODEL", "YOLO_CONFIG",
    "BOOK_DETECTION", "OCR_CONFIG", "VISUAL_MATCHING", "TEXT_MATCHING",
    "OPEN_LIBRARY_API", "CONFIDENCE_SYSTEM", "CAMERA_INTELLIGENCE",
    "USER_MODES", "LOCAL_CACHE", "ADVANCED_FEATURES", "IMAGE_PROCESSING",
    "CAMERA_CONFIG", "SECURITY", "PERFORMANCE", "API_CONFIG",
    "STREAMLIT_CONFIG", "LOGGING_CONFIG",
]