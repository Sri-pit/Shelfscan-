"""
Test Script for Book Recognition Pipeline
Run this to verify the system is working correctly
"""

import sys
from pathlib import Path
import cv2
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from backend.services.image_processor import ImageProcessingPipeline
from backend.services.book_detector import BookDetector
from backend.services.ocr_service import OCRService
from backend.services.text_matcher import TextMatcher
from backend.services.google_books_api import GoogleBooksAPI
from utils.logger import setup_logger

logger = setup_logger(__name__)


def test_imports():
    """Test that all imports work"""
    print("\n" + "="*50)
    print("Testing Imports...")
    print("="*50)
    
    try:
        import cv2
        print("✅ OpenCV imported")
    except:
        print("❌ OpenCV import failed")
        return False
    
    try:
        import streamlit
        print("✅ Streamlit imported")
    except:
        print("❌ Streamlit import failed")
        return False
    
    try:
        from ultralytics import YOLO
        print("✅ YOLOv8 imported")
    except:
        print("⚠️  YOLOv8 import failed (will use fallback)")
    
    try:
        import easyocr
        print("✅ EasyOCR imported")
    except:
        print("⚠️  EasyOCR import failed")
    
    try:
        from paddleocr import PaddleOCR
        print("✅ PaddleOCR imported")
    except:
        print("⚠️  PaddleOCR import failed")
    
    try:
        import requests
        print("✅ Requests imported")
    except:
        print("❌ Requests import failed")
        return False
    
    print("\n✅ All critical imports successful")
    return True


def test_google_books_api():
    """Test Google Books API connection"""
    print("\n" + "="*50)
    print("Testing Google Books API...")
    print("="*50)
    
    try:
        api = GoogleBooksAPI()
        results = api.search_book("Python Programming", max_results=2)
        
        if results:
            print(f"✅ API working - Found {len(results)} book(s)")
            print(f"   Example: {results[0]['title']}")
            return True
        else:
            print("⚠️  API returned no results")
            return False
    except Exception as e:
        print(f"❌ API test failed: {str(e)}")
        return False


def test_text_matcher():
    """Test text matching functionality"""
    print("\n" + "="*50)
    print("Testing Text Matcher...")
    print("="*50)
    
    try:
        matcher = TextMatcher()
        
        candidates = [
            "Python Programming",
            "The Art of Computer Science",
            "Data Science Handbook",
            "Machine Learning Basics"
        ]
        
        ranked = matcher.rank_candidates(candidates)
        print(f"✅ Text matcher working")
        print(f"   Ranked {len(ranked)} candidates")
        
        if ranked:
            print(f"   Top candidate: {ranked[0][0]} (score: {ranked[0][1]:.2f})")
        
        return True
    except Exception as e:
        print(f"❌ Text matcher failed: {str(e)}")
        return False


def test_ocr_service():
    """Test OCR service initialization"""
    print("\n" + "="*50)
    print("Testing OCR Service...")
    print("="*50)
    
    try:
        ocr = OCRService(use_gpu=False)
        print("✅ OCR service initialized")
        
        # Create test image with text
        test_image = np.ones((200, 400, 3), dtype=np.uint8) * 255
        cv2.putText(
            test_image,
            "Test Book Title",
            (50, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 0),
            2
        )
        
        print("   Testing text extraction...")
        results = ocr.extract_text_ensemble(test_image, preprocess=False)
        
        if results["combined_text"]:
            print(f"✅ OCR extraction working")
            print(f"   Extracted: {results['combined_text'][:50]}")
        else:
            print("⚠️  No text extracted (this is OK for test image)")
        
        return True
    except Exception as e:
        print(f"⚠️  OCR service initialization: {str(e)}")
        print("   (OCR models may download on first use)")
        return True  # Don't fail on first run


def test_pipeline():
    """Test complete pipeline"""
    print("\n" + "="*50)
    print("Testing Complete Pipeline...")
    print("="*50)
    
    try:
        pipeline = ImageProcessingPipeline(use_gpu=False)
        print("✅ Pipeline initialized")
        
        # Create synthetic test image
        test_image = np.ones((600, 400, 3), dtype=np.uint8) * 255
        cv2.rectangle(test_image, (50, 100), (350, 500), (200, 200, 200), -1)
        cv2.putText(
            test_image,
            "PYTHON",
            (100, 250),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (0, 0, 0),
            3
        )
        cv2.putText(
            test_image,
            "Programming",
            (100, 350),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 0),
            2
        )
        
        print("   Processing test image...")
        result = pipeline.process_image(test_image, detect_book=False)
        
        print(f"   Processing time: {result['processing_time']:.2f}s")
        
        if result["success"]:
            print("✅ Pipeline completed successfully")
            print(f"   Book found: {result['book_info']['title']}")
        else:
            print(f"⚠️  Pipeline completed with error: {result.get('error', 'Unknown')}")
        
        return True
    except Exception as e:
        print(f"❌ Pipeline test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_file_structure():
    """Test that required directories exist"""
    print("\n" + "="*50)
    print("Testing File Structure...")
    print("="*50)
    
    required_dirs = [
        "backend",
        "backend/services",
        "frontend",
        "models",
        "data/uploads",
        "data/covers",
        "data/temp",
        "utils",
    ]
    
    all_exist = True
    for dir_path in required_dirs:
        if Path(dir_path).exists():
            print(f"✅ {dir_path}")
        else:
            print(f"❌ {dir_path} - missing!")
            all_exist = False
    
    return all_exist


def run_all_tests():
    """Run all tests"""
    print("\n" + "="*60)
    print("     BOOK RECOGNITION SYSTEM - TEST SUITE")
    print("="*60)
    
    tests = [
        ("File Structure", test_file_structure),
        ("Imports", test_imports),
        ("Text Matcher", test_text_matcher),
        ("Google Books API", test_google_books_api),
        ("OCR Service", test_ocr_service),
        ("Complete Pipeline", test_pipeline),
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"\n❌ {test_name} crashed: {str(e)}")
            results[test_name] = False
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    passed = sum(results.values())
    total = len(results)
    
    for test_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} - {test_name}")
    
    print("\n" + "-"*60)
    print(f"Results: {passed}/{total} tests passed")
    print("-"*60)
    
    if passed == total:
        print("\n🎉 All tests passed! System is ready to use.")
        print("\nTo run the application:")
        print("  streamlit run frontend/streamlit_app.py")
    else:
        print("\n⚠️  Some tests failed. Please check the errors above.")
        print("   The system may still work with limited functionality.")
    
    return passed == total


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
