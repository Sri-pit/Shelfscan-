"""
ULTIMATE Image Processing Pipeline
Integrates: YOLOv8, Multi-OCR, Visual Matching, Confidence Voting, Local Cache, Open Library
THE COMPLETE SYSTEM!
"""

import cv2
import numpy as np
from typing import Dict, Any, Optional, List
import time
import hashlib
from pathlib import Path

from backend.config import YOLO_CONFIG, OCR_CONFIG, SECURITY
from backend.services.book_detector import BookDetector
from backend.services.ocr_service import EnhancedOCRService
from backend.services.text_matcher import EnhancedTextMatcher
from backend.services.open_library_api import OpenLibraryAPI
from backend.services.visual_matcher import VisualMatcher
from backend.services.confidence_voter import ConfidenceVoter
from backend.services.local_cache import LocalCache
from utils.image_utils import ImageProcessor
from utils.logger import setup_logger

logger = setup_logger(__name__)


class UltimateImagePipeline:
    """
    ULTIMATE Book Recognition Pipeline
    
    Features:
    ✅ Multi-book detection
    ✅ Book-only filtering (no laptops/signs)
    ✅ Spine rotation OCR
    ✅ Visual similarity matching (CLIP)
    ✅ Confidence voting system
    ✅ Open Library API
    ✅ Local cache/offline mode
    ✅ User corrections learning
    """
    
    def __init__(self, use_gpu: bool = True):
        """Initialize the ULTIMATE pipeline"""
        
        logger.info("=" * 70)
        logger.info("🚀 INITIALIZING ULTIMATE BOOK RECOGNITION SYSTEM")
        logger.info("=" * 70)
        
        self.use_gpu = use_gpu
        
        # Initialize core services
        logger.info("📚 Loading Book Detector...")
        self.book_detector = BookDetector(use_gpu=use_gpu)
        
        logger.info("🔍 Loading Enhanced OCR Service...")
        self.ocr_service = EnhancedOCRService(use_gpu=use_gpu)
        
        logger.info("📝 Loading Text Matcher...")
        self.text_matcher = EnhancedTextMatcher()
        
        logger.info("🌐 Loading Open Library API...")
        self.open_library = OpenLibraryAPI()
        
        # Initialize advanced services
        logger.info("🎨 Loading Visual Matcher (CLIP)...")
        self.visual_matcher = VisualMatcher()
        
        logger.info("🎯 Loading Confidence Voter...")
        self.confidence_voter = ConfidenceVoter()
        
        logger.info("💾 Loading Local Cache...")
        self.local_cache = LocalCache()
        
        # Settings
        self.strict_filtering = SECURITY["strict_book_filtering"]
        self.reject_background = SECURITY["reject_background_text"]
        
        logger.info("=" * 70)
        logger.info("✅ ULTIMATE SYSTEM READY!")
        logger.info("=" * 70)
    
    def _compute_image_hash(self, image: np.ndarray) -> str:
        """Compute hash for image caching"""
        image_bytes = cv2.imencode('.jpg', image)[1].tobytes()
        return hashlib.md5(image_bytes).hexdigest()
    
    def process_single_book(
        self,
        book_image: np.ndarray,
        book_id: int,
        bbox: List[float] = None,
        use_cache: bool = True
    ) -> Dict[str, Any]:
        """
        Process a single book with FULL intelligence
        
        Args:
            book_image: Cropped book region
            book_id: Book number/ID
            bbox: Bounding box coordinates
            use_cache: Whether to use cached results
            
        Returns:
            Complete processing results
        """
        logger.info(f"📖 Processing Book #{book_id}...")
        
        try:
            # Check cache first
            image_hash = self._compute_image_hash(book_image)
            
            if use_cache:
                cached_ocr = self.local_cache.get_cached_ocr(image_hash)
                if cached_ocr:
                    logger.info(f"Book #{book_id}: Using cached OCR")
                    ocr_text = cached_ocr
                else:
                    # Preprocess for OCR (auto-detects spine orientation)
                    processed_image = ImageProcessor.preprocess_for_ocr(book_image, is_spine=False)
                    
                    # Extract text with multi-rotation OCR
                    ocr_text = self.ocr_service.ensemble_ocr(processed_image, try_rotations=True)
                    
                    # Cache result
                    self.local_cache.cache_ocr_result(image_hash, ocr_text, "ensemble")
            else:
                processed_image = ImageProcessor.preprocess_for_ocr(book_image)
                ocr_text = self.ocr_service.ensemble_ocr(processed_image, try_rotations=True)
            
            # Check for non-book text
            if self.reject_background and not self.book_detector.filter_non_book_text(ocr_text):
                logger.warning(f"Book #{book_id}: Rejected non-book text")
                return {
                    "book_id": book_id,
                    "success": False,
                    "error": "Non-book text detected",
                    "bbox": bbox,
                    "ocr_text": ocr_text
                }
            
            if not ocr_text or len(ocr_text) < 3:
                logger.warning(f"Book #{book_id}: No text extracted")
                return {
                    "book_id": book_id,
                    "success": False,
                    "error": "No text extracted",
                    "bbox": bbox,
                    "ocr_text": ocr_text
                }
            
            logger.info(f"Book #{book_id}: OCR extracted: '{ocr_text[:50]}...'")
            
            # Extract visual embedding
            visual_embedding = self.visual_matcher.extract_image_embedding(book_image)
            
            # Search local cache first
            cached_books = self.local_cache.search_cached_books(ocr_text, limit=3)
            
            if cached_books:
                logger.info(f"Book #{book_id}: Found {len(cached_books)} cached matches")
                
                # Verify with visual matching
                for cached_book in cached_books:
                    if self.visual_matcher.verify_book_match(
                        book_image,
                        cached_book["title"],
                        threshold=0.65
                    ):
                        logger.info(f"Book #{book_id}: ✅ Verified cached match")
                        return {
                            "book_id": book_id,
                            "success": True,
                            "book_info": cached_book,
                            "bbox": bbox,
                            "ocr_text": ocr_text,
                            "source": "cache",
                            "confidence": 0.95
                        }
            
            # Extract title candidates
            title_candidates = self.text_matcher.extract_title_from_text(ocr_text)
            title_candidates = self.text_matcher.merge_similar_candidates(title_candidates)
            
            if not title_candidates:
                # Try visual matching without text
                logger.warning(f"Book #{book_id}: No text candidates, trying visual-only match")
                # This would require a visual database - skip for now
                return {
                    "book_id": book_id,
                    "success": False,
                    "error": "No title candidates found",
                    "bbox": bbox,
                    "ocr_text": ocr_text
                }
            
            logger.info(f"Book #{book_id}: Found {len(title_candidates)} title candidates")
            
            # Try visual matching with candidates
            visual_match = self.visual_matcher.match_image_to_text(book_image, title_candidates)
            
            if visual_match:
                best_candidate, visual_score = visual_match
                logger.info(f"Book #{book_id}: Visual match suggests '{best_candidate}' (score: {visual_score:.3f})")
                # Prioritize this candidate
                title_candidates = [best_candidate] + [c for c in title_candidates if c != best_candidate]
            
            # Generate search queries
            search_queries = self.text_matcher.generate_search_queries(
                title_candidates,
                max_queries=5
            )
            
            if not search_queries:
                logger.warning(f"Book #{book_id}: No search queries generated")
                return {
                    "book_id": book_id,
                    "success": False,
                    "error": "Could not generate search queries",
                    "bbox": bbox,
                    "ocr_text": ocr_text,
                    "candidates": title_candidates
                }
            
            logger.info(f"Book #{book_id}: Generated {len(search_queries)} search queries")
            
            # Search Open Library API
            book_info = self.open_library.search_and_match(
                search_queries,
                title_candidates
            )
            
            if not book_info:
                logger.warning(f"Book #{book_id}: No API match found")
                return {
                    "book_id": book_id,
                    "success": False,
                    "error": "No matching book found in Open Library",
                    "bbox": bbox,
                    "ocr_text": ocr_text,
                    "candidates": title_candidates,
                    "queries": search_queries
                }
            
            # Confidence voting
            visual_sim = None
            if visual_match and visual_match[0] == book_info["title"]:
                visual_sim = visual_match[1]
            elif visual_match:
                # Verify the API result
                visual_sim = 0.0
                if self.visual_matcher.enabled:
                    emb1 = self.visual_matcher.extract_text_embedding(book_info["title"])
                    if emb1 is not None and visual_embedding is not None:
                        visual_sim = self.visual_matcher.calculate_similarity(visual_embedding, emb1)
            
            overall_conf, signals, should_show = self.confidence_voter.vote(
                ocr_text=ocr_text,
                matched_title=book_info["title"],
                visual_similarity=visual_sim,
                result_rank=1,
                total_results=1,
                has_rating=book_info.get("average_rating") is not None,
                rating=book_info.get("average_rating", 0.0)
            )
            
            if not should_show:
                logger.warning(f"Book #{book_id}: Confidence too low ({overall_conf:.2f})")
                return {
                    "book_id": book_id,
                    "success": False,
                    "error": f"Low confidence match ({overall_conf:.1%})",
                    "bbox": bbox,
                    "ocr_text": ocr_text,
                    "candidates": title_candidates,
                    "queries": search_queries,
                    "book_info": book_info,
                    "confidence": overall_conf,
                    "signals": signals
                }
            
            # Add to cache
            book_id_cache = self.local_cache.add_book(book_info)
            
            logger.info(f"Book #{book_id}: ✅ Matched '{book_info['title']}' (confidence: {overall_conf:.1%})")
            
            return {
                "book_id": book_id,
                "success": True,
                "book_info": book_info,
                "bbox": bbox,
                "ocr_text": ocr_text,
                "candidates": title_candidates,
                "queries": search_queries,
                "confidence": overall_conf,
                "confidence_signals": signals,
                "visual_similarity": visual_sim,
                "source": "api"
            }
            
        except Exception as e:
            logger.error(f"Book #{book_id}: Error - {str(e)}", exc_info=True)
            return {
                "book_id": book_id,
                "success": False,
                "error": str(e),
                "bbox": bbox
            }
    
    def process_image(
        self,
        image: np.ndarray,
        multi_book: bool = False,
        use_cache: bool = True
    ) -> Dict[str, Any]:
        """
        Process image through ULTIMATE pipeline
        
        Args:
            image: Input image
            multi_book: Detect multiple books
            use_cache: Use local cache
            
        Returns:
            Complete results
        """
        start_time = time.time()
        
        try:
            # Detect books
            logger.info("🔍 Step 1: Detecting books...")
            detection_result = self.book_detector.detect(image)
            
            if not detection_result["success"] or not detection_result["detections"]:
                logger.warning("❌ No books detected")
                return {
                    "success": False,
                    "error": "No books detected in image",
                    "detection": detection_result,
                    "processing_time": time.time() - start_time,
                    "multi_book": multi_book
                }
            
            detections = detection_result["detections"]
            num_books = len(detections)
            logger.info(f"✅ Detected {num_books} book(s)")
            
            # Single book mode
            if not multi_book:
                logger.info("📖 Single book mode")
                book_region = detections[0]
                x1, y1, x2, y2 = map(int, book_region["bbox"])
                book_image = image[y1:y2, x1:x2]
                
                result = self.process_single_book(book_image, 1, book_region["bbox"], use_cache)
                
                if result["success"]:
                    return {
                        "success": True,
                        "book_info": result["book_info"],
                        "detection": {"confidence": book_region["confidence"]},
                        "ocr_text": result["ocr_text"],
                        "candidates": result.get("candidates", []),
                        "queries": result.get("queries", []),
                        "confidence": result.get("confidence", 0.0),
                        "signals": result.get("confidence_signals", []),
                        "processing_time": time.time() - start_time,
                        "multi_book": False
                    }
                else:
                    return {
                        "success": False,
                        "error": result.get("error", "Processing failed"),
                        "ocr_text": result.get("ocr_text", ""),
                        "processing_time": time.time() - start_time,
                        "multi_book": False
                    }
            
            # Multi-book mode
            logger.info(f"📚 Multi-book mode: processing {num_books} books")
            
            all_results = []
            successful_books = 0
            
            for idx, detection in enumerate(detections, 1):
                x1, y1, x2, y2 = map(int, detection["bbox"])
                
                if x2 <= x1 or y2 <= y1:
                    continue
                
                book_image = image[y1:y2, x1:x2]
                if book_image.size == 0:
                    continue
                
                result = self.process_single_book(book_image, idx, detection["bbox"], use_cache)
                all_results.append(result)
                
                if result["success"]:
                    successful_books += 1
            
            # Create annotated image
            annotated_image = self._draw_all_bounding_boxes(image.copy(), all_results)
            
            logger.info(f"✅ Complete: {successful_books}/{num_books} books matched")
            
            return {
                "success": successful_books > 0,
                "multi_book": True,
                "total_books": num_books,
                "successful_books": successful_books,
                "books": all_results,
                "annotated_image": annotated_image,
                "detection": detection_result,
                "processing_time": time.time() - start_time
            }
            
        except Exception as e:
            logger.error(f"Pipeline error: {str(e)}", exc_info=True)
            return {
                "success": False,
                "error": str(e),
                "processing_time": time.time() - start_time,
                "multi_book": multi_book
            }
    
    def _draw_all_bounding_boxes(
        self,
        image: np.ndarray,
        results: List[Dict[str, Any]]
    ) -> np.ndarray:
        """Draw bounding boxes with confidence colors"""
        
        for result in results:
            bbox = result.get("bbox")
            if not bbox:
                continue
            
            book_id = result["book_id"]
            success = result["success"]
            confidence = result.get("confidence", 0.0)
            
            # Color based on confidence
            if success:
                if confidence >= 0.8:
                    color = (0, 255, 0)  # Green - high confidence
                elif confidence >= 0.6:
                    color = (0, 255, 255)  # Yellow - medium
                else:
                    color = (0, 165, 255)  # Orange - low
            else:
                color = (0, 0, 255)  # Red - failed
            
            # Get label
            if success and "book_info" in result:
                title = result["book_info"].get("title", "Unknown")
                if len(title) > 30:
                    title = title[:27] + "..."
                conf_pct = int(confidence * 100)
                label = f"#{book_id}: {title} ({conf_pct}%)"
            else:
                error = result.get("error", "No match")
                label = f"#{book_id}: {error}"
            
            # Draw
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
            
            # Label background
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th), _ = cv2.getTextSize(label, font, 0.6, 2)
            cv2.rectangle(image, (x1, y1 - th - 10), (x1 + tw + 10, y1), color, -1)
            cv2.putText(image, label, (x1 + 5, y1 - 5), font, 0.6, (255, 255, 255), 2)
            
            # Number circle
            cv2.circle(image, (x1 + 30, y1 + 30), 25, color, -1)
            cv2.putText(image, str(book_id), (x1 + 15, y1 + 40), font, 0.8, (255, 255, 255), 2)
        
        return image
    
    def get_cache_statistics(self) -> Dict[str, Any]:
        """Get local cache statistics"""
        return self.local_cache.get_statistics()


# Backward compatibility alias
ImageProcessingPipeline = UltimateImagePipeline

__all__ = ["UltimateImagePipeline", "ImageProcessingPipeline"]