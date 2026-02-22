"""
ULTIMATE YOLOv8 Book Detector Service
ENHANCED: Strict book-only detection, rejects non-book objects
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from pathlib import Path
import torch

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("Warning: Ultralytics YOLO not available. Install with: pip install ultralytics")

from backend.config import YOLO_CONFIG, BOOK_DETECTION, SECURITY, YOLO_MODEL_PATH, YOLO_DEFAULT_MODEL
from utils.logger import setup_logger
from utils.image_utils import ImageProcessor

logger = setup_logger(__name__)


class BookDetector:
    """
    ULTIMATE Book Detector with strict filtering
    Features:
    - Book-only detection (YOLO class 73)
    - Rejects laptops, signs, posters
    - Size and aspect ratio filtering
    - Confidence-based rejection
    """
    
    def __init__(self, model_path: Optional[str] = None, use_gpu: bool = True):
        """
        Initialize YOLOv8 book detector
        
        Args:
            model_path: Path to custom trained model
            use_gpu: Whether to use GPU acceleration
        """
        self.model = None
        self.device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
        
        if not YOLO_AVAILABLE:
            logger.error("YOLO not available. Please install ultralytics package.")
            return
        
        # Determine which model to load
        if model_path and Path(model_path).exists():
            self.model_path = model_path
            logger.info(f"Loading custom YOLOv8 model from {model_path}")
        elif YOLO_MODEL_PATH.exists():
            self.model_path = str(YOLO_MODEL_PATH)
            logger.info(f"Loading trained model from {YOLO_MODEL_PATH}")
        else:
            self.model_path = YOLO_DEFAULT_MODEL
            logger.info(f"Loading pretrained YOLOv8 model: {YOLO_DEFAULT_MODEL}")
        
        try:
            self.model = YOLO(self.model_path)
            self.model.to(self.device)
            logger.info(f"✅ YOLOv8 loaded on {self.device}")
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {str(e)}")
            raise
        
        # Load config
        self.conf_threshold = YOLO_CONFIG["conf_threshold"]
        self.iou_threshold = YOLO_CONFIG["iou_threshold"]
        self.img_size = YOLO_CONFIG["img_size"]
        self.max_detections = YOLO_CONFIG["max_detections"]
        
        # Book-specific filtering
        self.min_confidence = BOOK_DETECTION["min_confidence"]
        self.min_area = BOOK_DETECTION["min_area"]
        self.max_area = BOOK_DETECTION["max_area"]
        self.min_aspect_ratio = BOOK_DETECTION["min_aspect_ratio"]
        self.max_aspect_ratio = BOOK_DETECTION["max_aspect_ratio"]
        self.reject_patterns = BOOK_DETECTION["reject_patterns"]
        
        # Security settings
        self.strict_filtering = SECURITY["strict_book_filtering"]
        self.max_books_per_image = SECURITY["max_books_per_image"]
        
        logger.info(f"Book detector initialized with strict filtering: {self.strict_filtering}")
    
    def detect(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Detect books in image (main interface method for pipeline)
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Dictionary with detection results:
            {
                "success": bool,
                "detections": List[Dict],
                "visualization": Optional[np.ndarray],
                "num_detections": int
            }
        """
        try:
            detections, vis_image = self.detect_books(image, visualize=True)
            
            return {
                "success": len(detections) > 0,
                "detections": detections,
                "visualization": vis_image,
                "num_detections": len(detections)
            }
        except Exception as e:
            logger.error(f"Error in detect(): {str(e)}")
            return {
                "success": False,
                "detections": [],
                "visualization": None,
                "num_detections": 0,
                "error": str(e)
            }
    
    def detect_books(
        self,
        image: np.ndarray,
        conf_threshold: Optional[float] = None,
        visualize: bool = False
    ) -> Tuple[List[Dict], Optional[np.ndarray]]:
        """
        Detect books in image using YOLOv8 with STRICT FILTERING
        
        Args:
            image: Input image (BGR format)
            conf_threshold: Confidence threshold (overrides default)
            visualize: Whether to return visualization image
            
        Returns:
            Tuple of (detections list, visualization image or None)
            Each detection is a dict with: bbox, confidence, class_name
        """
        if self.model is None:
            logger.error("YOLO model not initialized")
            return [], None
        
        conf = conf_threshold or self.conf_threshold
        
        try:
            # Run inference
            logger.debug(f"Running YOLO inference on image {image.shape}")
            results = self.model.predict(
                image,
                conf=conf,
                iou=self.iou_threshold,
                imgsz=self.img_size,
                device=self.device,
                verbose=False,
                classes=[73] if self.strict_filtering else None,  # YOLO class 73 = book
                max_det=self.max_books_per_image
            )
            
            detections = []
            vis_image = image.copy() if visualize else None
            
            # Process results
            for result in results:
                boxes = result.boxes
                
                for i in range(len(boxes)):
                    # Get box coordinates
                    box = boxes.xyxy[i].cpu().numpy()
                    conf_score = float(boxes.conf[i].cpu().numpy())
                    class_id = int(boxes.cls[i].cpu().numpy())
                    class_name = self.model.names[class_id]
                    
                    # Apply strict filtering
                    if not self._is_valid_book_detection(
                        box, 
                        conf_score, 
                        class_name, 
                        image.shape
                    ):
                        logger.debug(f"Rejected detection: {class_name} (conf={conf_score:.2f})")
                        continue
                    
                    detection = {
                        "bbox": box.tolist(),  # [x1, y1, x2, y2]
                        "confidence": conf_score,
                        "class_id": class_id,
                        "class_name": class_name,
                    }
                    
                    detections.append(detection)
                    
                    # Draw on visualization
                    if visualize:
                        x1, y1, x2, y2 = map(int, box)
                        label = f"Book: {conf_score:.2f}"
                        vis_image = ImageProcessor.draw_bounding_box(
                            vis_image,
                            (x1, y1, x2, y2),
                            label,
                            color=(0, 255, 0),
                            thickness=3
                        )
            
            logger.info(f"✅ Detected {len(detections)} valid book(s)")
            return detections, vis_image
            
        except Exception as e:
            logger.error(f"Error during book detection: {str(e)}")
            return [], None
    
    def _is_valid_book_detection(
        self,
        bbox: np.ndarray,
        confidence: float,
        class_name: str,
        image_shape: Tuple[int, int, int]
    ) -> bool:
        """
        Apply strict filtering to ensure only books are detected
        
        Args:
            bbox: Bounding box [x1, y1, x2, y2]
            confidence: Detection confidence
            class_name: Detected class name
            image_shape: Image shape (height, width, channels)
            
        Returns:
            True if valid book detection, False otherwise
        """
        # Check confidence
        if confidence < self.min_confidence:
            logger.debug(f"Rejected: Low confidence ({confidence:.2f})")
            return False
        
        # Check class name (must be 'book')
        if self.strict_filtering and class_name.lower() != 'book':
            logger.debug(f"Rejected: Not a book (class={class_name})")
            return False
        
        # Calculate area
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        area = width * height
        
        # Check area bounds
        if area < self.min_area:
            logger.debug(f"Rejected: Too small (area={area:.0f})")
            return False
        
        if area > self.max_area:
            logger.debug(f"Rejected: Too large (area={area:.0f})")
            return False
        
        # Check aspect ratio
        aspect_ratio = height / width if width > 0 else 0
        
        if aspect_ratio < self.min_aspect_ratio:
            logger.debug(f"Rejected: Too wide (aspect={aspect_ratio:.2f})")
            return False
        
        if aspect_ratio > self.max_aspect_ratio:
            logger.debug(f"Rejected: Too tall (aspect={aspect_ratio:.2f})")
            return False
        
        # Check if detection is at image boundary (might be cut off)
        img_height, img_width = image_shape[:2]
        margin = 5  # pixels
        
        at_boundary = (
            x1 < margin or 
            y1 < margin or 
            x2 > img_width - margin or 
            y2 > img_height - margin
        )
        
        if at_boundary:
            # Lower confidence for boundary detections
            if confidence < self.min_confidence + 0.1:
                logger.debug("Rejected: At image boundary with low confidence")
                return False
        
        return True
    
    def filter_non_book_text(self, ocr_text: str) -> bool:
        """
        Check if OCR text contains non-book patterns
        
        Args:
            ocr_text: Extracted text from detection
            
        Returns:
            True if text seems book-related, False if suspicious
        """
        if not ocr_text or len(ocr_text) < 3:
            return False
        
        text_lower = ocr_text.lower()
        
        # Check for reject patterns
        for pattern in self.reject_patterns:
            if pattern in text_lower:
                logger.warning(f"Rejected: Contains non-book text '{pattern}'")
                return False
        
        return True
    
    def crop_detected_books(
        self,
        image: np.ndarray,
        detections: List[Dict],
        padding: int = 10
    ) -> List[Tuple[np.ndarray, Dict]]:
        """
        Crop detected book regions from image
        
        Args:
            image: Input image
            detections: List of detection dictionaries
            padding: Padding around detected region
            
        Returns:
            List of tuples (cropped_image, detection_info)
        """
        cropped_books = []
        height, width = image.shape[:2]
        
        for detection in detections:
            try:
                x1, y1, x2, y2 = map(int, detection["bbox"])
                
                # Add padding with boundary check
                x1 = max(0, x1 - padding)
                y1 = max(0, y1 - padding)
                x2 = min(width, x2 + padding)
                y2 = min(height, y2 + padding)
                
                # Crop region
                cropped = image[y1:y2, x1:x2].copy()
                
                if cropped.size > 0:
                    cropped_books.append((cropped, detection))
                    logger.debug(f"Cropped book region: {x1},{y1} to {x2},{y2}")
                
            except Exception as e:
                logger.error(f"Error cropping book region: {str(e)}")
                continue
        
        return cropped_books
    
    def detect_and_crop(
        self,
        image: np.ndarray,
        conf_threshold: Optional[float] = None,
        padding: int = 10
    ) -> Tuple[List[Tuple[np.ndarray, Dict]], Optional[np.ndarray]]:
        """
        Detect books and crop them in one operation
        
        Args:
            image: Input image
            conf_threshold: Confidence threshold
            padding: Padding for cropping
            
        Returns:
            Tuple of (cropped_books list, visualization image)
        """
        detections, vis_image = self.detect_books(image, conf_threshold, visualize=True)
        
        if not detections:
            logger.warning("No valid books detected in image")
            return [], vis_image
        
        cropped_books = self.crop_detected_books(image, detections, padding)
        
        return cropped_books, vis_image
    
    def get_best_detection(
        self,
        image: np.ndarray,
        conf_threshold: Optional[float] = None
    ) -> Optional[Tuple[np.ndarray, Dict]]:
        """
        Get the book detection with highest confidence
        
        Args:
            image: Input image
            conf_threshold: Confidence threshold
            
        Returns:
            Tuple of (cropped_image, detection_info) or None
        """
        detections, _ = self.detect_books(image, conf_threshold, visualize=False)
        
        if not detections:
            return None
        
        # Sort by confidence
        best_detection = max(detections, key=lambda x: x["confidence"])
        
        # Crop the best detection
        cropped_books = self.crop_detected_books(image, [best_detection])
        
        if cropped_books:
            return cropped_books[0]
        
        return None


class FallbackBookDetector:
    """
    Fallback book detector using traditional CV when YOLO is not available
    ENHANCED: Also includes strict filtering
    """
    
    @staticmethod
    def detect_books_traditional(
        image: np.ndarray,
        visualize: bool = False
    ) -> Tuple[List[Dict], Optional[np.ndarray]]:
        """
        Detect books using edge detection and contours
        
        Args:
            image: Input image
            visualize: Whether to return visualization
            
        Returns:
            Tuple of (detections, visualization image)
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detections = []
        vis_image = image.copy() if visualize else None
        
        # Filter contours by area and aspect ratio
        height, width = image.shape[:2]
        min_area = BOOK_DETECTION["min_area"]
        max_area = BOOK_DETECTION["max_area"]
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            if area < min_area or area > max_area:
                continue
            
            # Get bounding box
            x, y, w, h = cv2.boundingRect(contour)
            
            # Check aspect ratio
            aspect_ratio = h / w if w > 0 else 0
            
            if BOOK_DETECTION["min_aspect_ratio"] < aspect_ratio < BOOK_DETECTION["max_aspect_ratio"]:
                detection = {
                    "bbox": [x, y, x + w, y + h],
                    "confidence": 0.5,  # Fixed confidence for traditional
                    "class_name": "book",
                    "class_id": 0,
                }
                
                detections.append(detection)
                
                if visualize:
                    vis_image = ImageProcessor.draw_bounding_box(
                        vis_image,
                        detection["bbox"],
                        "Book (CV)",
                        color=(255, 0, 0),
                        thickness=2
                    )
        
        logger.info(f"Traditional CV found {len(detections)} potential books")
        return detections, vis_image


__all__ = ["BookDetector", "FallbackBookDetector"]