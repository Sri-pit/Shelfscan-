"""
Enhanced OCR Service with SPINE TEXT SUPPORT
Multi-rotation OCR for vertical book spines
"""

import numpy as np
import cv2
from typing import Dict, List, Optional, Tuple
import torch
from PIL import Image
import os

from backend.config import OCR_CONFIG
from utils.logger import setup_logger

logger = setup_logger(__name__)

# Try importing TrOCR
try:
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    TROCR_AVAILABLE = True
except ImportError:
    TROCR_AVAILABLE = False
    logger.warning("TrOCR not available")

# Try importing EasyOCR
try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False
    logger.warning("EasyOCR not available")

# Try importing Tesseract
TESSERACT_AVAILABLE = False
try:
    import pytesseract
    
    tesseract_paths = [
        r'C:\Program Files\Tesseract-OCR\tesseract.exe',
        r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe',
        '/usr/bin/tesseract',
        '/usr/local/bin/tesseract',
    ]
    
    for path in tesseract_paths:
        if os.path.exists(path):
            pytesseract.pytesseract.tesseract_cmd = path
            TESSERACT_AVAILABLE = True
            logger.info(f"Found Tesseract at: {path}")
            break
    
    if not TESSERACT_AVAILABLE:
        try:
            pytesseract.get_tesseract_version()
            TESSERACT_AVAILABLE = True
            logger.info("Tesseract found in system PATH")
        except:
            logger.warning("Tesseract not found")
            
except ImportError:
    logger.warning("Tesseract not available")


class EnhancedOCRService:
    """
    Multi-engine OCR with spine text support
    NEW: Multi-rotation OCR for vertical text
    """
    
    def __init__(self, use_gpu: bool = None):
        """Initialize OCR engines"""
        self.use_gpu = use_gpu if use_gpu is not None else OCR_CONFIG.get("use_gpu", True)
        self.device = "cuda" if self.use_gpu and torch.cuda.is_available() else "cpu"
        
        logger.info(f"Initializing Enhanced OCR Service on {self.device}")
        
        self.trocr_processor = None
        self.trocr_model = None
        self.easyocr_reader = None
        
        self._initialize_trocr()
        self._initialize_easyocr()
        
        engines = []
        if self.trocr_model is not None:
            engines.append("TrOCR")
        if self.easyocr_reader is not None:
            engines.append("EasyOCR")
        if TESSERACT_AVAILABLE:
            engines.append("Tesseract")
        logger.info(f"Available OCR engines: {', '.join(engines)}")
        
    def _initialize_trocr(self):
        """Initialize TrOCR"""
        if not TROCR_AVAILABLE:
            return
        try:
            config = OCR_CONFIG["trocr"]
            self.trocr_processor = TrOCRProcessor.from_pretrained(config["model_name"])
            self.trocr_model = VisionEncoderDecoderModel.from_pretrained(config["model_name"])
            self.trocr_model.to(self.device)
            if config.get("use_fp16") and self.device == "cuda":
                self.trocr_model.half()
            self.trocr_model.eval()
            logger.info("TrOCR initialized")
        except Exception as e:
            logger.error(f"TrOCR init failed: {str(e)}")
            self.trocr_model = None
    
    def _initialize_easyocr(self):
        """Initialize EasyOCR"""
        if not EASYOCR_AVAILABLE:
            return
        try:
            config = OCR_CONFIG["easyocr"]
            self.easyocr_reader = easyocr.Reader(
                config["languages"],
                gpu=self.use_gpu,
                model_storage_directory=config["model_storage_directory"],
                download_enabled=config["download_enabled"],
                detector=config["detector"],
                recognizer=config["recognizer"],
                verbose=config["verbose"]
            )
            logger.info("EasyOCR initialized")
        except Exception as e:
            logger.error(f"EasyOCR init failed: {str(e)}")
            self.easyocr_reader = None
    
    def extract_text_trocr(self, image: np.ndarray) -> str:
        """Extract text using TrOCR"""
        if self.trocr_model is None:
            return ""
        try:
            if len(image.shape) == 2:
                pil_image = Image.fromarray(image).convert("RGB")
            else:
                pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            
            pixel_values = self.trocr_processor(pil_image, return_tensors="pt").pixel_values
            pixel_values = pixel_values.to(self.device)
            
            if OCR_CONFIG["trocr"].get("use_fp16") and self.device == "cuda":
                pixel_values = pixel_values.half()
            
            with torch.no_grad():
                generated_ids = self.trocr_model.generate(pixel_values)
            
            text = self.trocr_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            return text.strip()
        except Exception as e:
            logger.error(f"TrOCR failed: {str(e)}")
            return ""
    
    def extract_text_easyocr(self, image: np.ndarray) -> str:
        """Extract text using EasyOCR"""
        if self.easyocr_reader is None:
            return ""
        try:
            results = self.easyocr_reader.readtext(image)
            text = " ".join([result[1] for result in results])
            return text.strip()
        except Exception as e:
            logger.error(f"EasyOCR failed: {str(e)}")
            return ""
    
    def extract_text_tesseract(self, image: np.ndarray, psm: int = 6) -> str:
        """
        Extract text using Tesseract
        
        Args:
            image: Input image
            psm: Page segmentation mode (6=uniform block, 11=sparse text, 4=single column)
        """
        if not TESSERACT_AVAILABLE:
            return ""
        try:
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image
            
            clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(4, 4))
            enhanced = clahe.apply(gray)
            _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            if np.mean(binary) > 127:
                binary = cv2.bitwise_not(binary)
            
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
            processed = cv2.dilate(binary, kernel, iterations=1)
            
            config = f'--psm {psm} --oem 3'
            text = pytesseract.image_to_string(processed, config=config)
            
            return text.strip()
        except Exception as e:
            logger.error(f"Tesseract failed: {str(e)}")
            return ""
    
    def ocr_with_rotation(self, image: np.ndarray) -> Tuple[str, int]:
        """
        NEW: Try OCR at multiple rotations and pick best result
        Essential for spine text reading
        
        Args:
            image: Input image
            
        Returns:
            Tuple of (best_text, rotation_angle)
        """
        from utils.image_utils import ImageProcessor
        
        logger.info("Starting multi-rotation OCR...")
        
        # Create rotation variants
        rotation_variants = ImageProcessor.create_rotation_variants(image)
        
        best_text = ""
        best_angle = 0
        best_score = 0
        
        for rotated_img, angle in rotation_variants:
            logger.debug(f"Trying OCR at {angle}° rotation...")
            
            # Try all OCR engines at this rotation
            results = {}
            
            if self.trocr_model is not None:
                results["trocr"] = self.extract_text_trocr(rotated_img)
            
            if self.easyocr_reader is not None:
                results["easyocr"] = self.extract_text_easyocr(rotated_img)
            
            if TESSERACT_AVAILABLE:
                # Try both PSM 6 (block) and PSM 4 (single column for spines)
                results["tesseract_psm6"] = self.extract_text_tesseract(rotated_img, psm=6)
                results["tesseract_psm4"] = self.extract_text_tesseract(rotated_img, psm=4)
            
            # Combine results for this rotation
            combined_text = self._combine_ocr_results(results)
            
            # Score this result
            score = self._score_ocr_result(combined_text)
            
            logger.debug(f"Rotation {angle}°: score={score:.2f}, text_len={len(combined_text)}, preview='{combined_text[:50]}'")
            
            if score > best_score:
                best_score = score
                best_text = combined_text
                best_angle = angle
        
        logger.info(f"Best result at {best_angle}° rotation (score: {best_score:.2f})")
        
        return best_text, best_angle
    
    def _score_ocr_result(self, text: str) -> float:
        """
        Score OCR result quality
        Higher score = better result
        
        Args:
            text: Extracted text
            
        Returns:
            Quality score (0-100)
        """
        if not text:
            return 0.0
        
        score = 0.0
        
        # Length score (prefer longer text, but not too long)
        length = len(text.strip())
        if 10 <= length <= 100:
            score += 30
        elif 5 <= length < 10:
            score += 15
        elif length > 100:
            score += 20
        
        # Alphabetic ratio (prefer mostly letters)
        alpha_ratio = sum(c.isalpha() for c in text) / len(text)
        score += alpha_ratio * 30
        
        # Word count (prefer multiple words)
        words = text.split()
        word_count = len(words)
        if 2 <= word_count <= 10:
            score += 20
        elif word_count == 1:
            score += 5
        
        # Penalize excessive garbage characters
        garbage_chars = sum(1 for c in text if not c.isalnum() and not c.isspace())
        garbage_ratio = garbage_chars / len(text) if text else 0
        score -= garbage_ratio * 20
        
        # Bonus for uppercase words (common in book titles)
        uppercase_words = sum(1 for word in words if word.isupper() and len(word) > 2)
        score += min(uppercase_words * 5, 20)
        
        return max(0, min(100, score))
    
    def _combine_ocr_results(self, results: Dict[str, str]) -> str:
        """Intelligently combine results from multiple OCR engines"""
        texts = [text for text in results.values() if text and len(text) > 3]
        
        if not texts:
            return ""
        
        # Use longest result if one is significantly longer
        longest = max(texts, key=len)
        if len(longest) > max(len(t) for t in texts if t != longest) * 1.5:
            return longest
        
        # Otherwise combine unique words
        all_words = []
        for text in texts:
            all_words.extend(text.split())
        
        seen = set()
        unique_words = []
        for word in all_words:
            word_clean = word.strip().lower()
            if word_clean and word_clean not in seen and len(word_clean) > 1:
                seen.add(word_clean)
                unique_words.append(word)
        
        return " ".join(unique_words)
    
    def extract_text(self, image: np.ndarray) -> Dict[str, str]:
        """Extract text using all available engines"""
        results = {}
        
        if self.trocr_model is not None:
            results["trocr"] = self.extract_text_trocr(image)
        
        if self.easyocr_reader is not None:
            results["easyocr"] = self.extract_text_easyocr(image)
        
        if TESSERACT_AVAILABLE:
            results["tesseract"] = self.extract_text_tesseract(image)
        
        return results
    
    def ensemble_ocr(self, image: np.ndarray, try_rotations: bool = True) -> str:
        """
        Combine results from all OCR engines
        ENHANCED: Now tries multiple rotations for spine text
        
        Args:
            image: Input image
            try_rotations: If True, tries multiple orientations (for spines)
            
        Returns:
            Best combined text
        """
        if try_rotations:
            # Auto-detect if this might be a spine
            height, width = image.shape[:2]
            aspect_ratio = height / width if width > 0 else 1
            is_likely_spine = aspect_ratio > 1.5 or aspect_ratio < 0.67
            
            if is_likely_spine:
                logger.info("Detected potential spine - using multi-rotation OCR")
                best_text, best_angle = self.ocr_with_rotation(image)
                
                if best_text and len(best_text) > 5:
                    logger.info(f"Multi-rotation OCR succeeded at {best_angle}°")
                    return best_text
                else:
                    logger.warning("Multi-rotation OCR failed, falling back to standard")
        
        # Standard single-orientation OCR
        results = self.extract_text(image)
        
        if not results:
            return ""
        
        # Use longest result
        texts = [text for text in results.values() if text and len(text) > 10]
        if texts:
            return max(texts, key=len)
        
        # Combine short results
        all_words = []
        for text in results.values():
            if text:
                all_words.extend(text.split())
        
        if all_words:
            seen = set()
            unique_words = []
            for word in all_words:
                word_clean = word.strip().lower()
                if word_clean and word_clean not in seen and len(word_clean) > 2:
                    seen.add(word_clean)
                    unique_words.append(word)
            return " ".join(unique_words)
        
        return " ".join([text for text in results.values() if text])


__all__ = ["EnhancedOCRService"]
