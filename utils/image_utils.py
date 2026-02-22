"""
Image Utilities for Book Recognition System
SPINE READING EDITION - Detects and rotates vertical text
FIXED: Safe imports for imutils, skimage, scipy
"""

import cv2
import numpy as np
from typing import Tuple, Optional, List
from PIL import Image

# ── Safe optional imports ──
try:
    import imutils
    IMUTILS_AVAILABLE = True
except ImportError:
    IMUTILS_AVAILABLE = False

try:
    from skimage import exposure
    SKIMAGE_AVAILABLE = True
except ImportError:
    SKIMAGE_AVAILABLE = False
    exposure = None

try:
    from scipy import ndimage
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    ndimage = None

from utils.logger import setup_logger

logger = setup_logger(__name__)


class ImageProcessor:
    """Advanced image processing with spine text support"""

    @staticmethod
    def load_image(image_path: str) -> Optional[np.ndarray]:
        """Load image from file path"""
        try:
            image = cv2.imread(image_path)
            if image is None:
                logger.error(f"Failed to load image: {image_path}")
                return None
            return image
        except Exception as e:
            logger.error(f"Error loading image: {str(e)}")
            return None

    @staticmethod
    def pil_to_cv2(pil_image: Image.Image) -> np.ndarray:
        """Convert PIL Image to OpenCV format"""
        return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    @staticmethod
    def cv2_to_pil(cv2_image: np.ndarray) -> Image.Image:
        """Convert OpenCV image to PIL format"""
        return Image.fromarray(cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB))

    @staticmethod
    def resize_image(image: np.ndarray, max_width: int = 1280, max_height: int = 960) -> np.ndarray:
        """Resize image while maintaining aspect ratio"""
        height, width = image.shape[:2]

        if width <= max_width and height <= max_height:
            return image

        scale_w = max_width / width
        scale_h = max_height / height
        scale = min(scale_w, scale_h)

        new_width = int(width * scale)
        new_height = int(height * scale)

        resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
        logger.debug(f"Resized image from {width}x{height} to {new_width}x{new_height}")

        return resized

    @staticmethod
    def denoise_image(image: np.ndarray, method: str = "bilateral") -> np.ndarray:
        """Apply denoising to image"""
        if method == "bilateral":
            denoised = cv2.bilateralFilter(image, 9, 75, 75)
        elif method == "gaussian":
            denoised = cv2.GaussianBlur(image, (5, 5), 0)
        elif method == "nlm":
            denoised = cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
        else:
            logger.warning(f"Unknown denoising method: {method}, using bilateral")
            denoised = cv2.bilateralFilter(image, 9, 75, 75)

        return denoised

    @staticmethod
    def detect_text_orientation(image: np.ndarray) -> int:
        """
        Detect if text is vertical (spine) and return optimal rotation angle

        Args:
            image: Input image

        Returns:
            Rotation angle (0, 90, 180, or 270 degrees)
        """
        try:
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image

            height, width = gray.shape
            aspect_ratio = height / width if width > 0 else 1

            if aspect_ratio > 2.5:
                logger.debug(f"Tall spine detected (aspect ratio: {aspect_ratio:.2f})")
                return 90
            elif aspect_ratio < 0.4:
                logger.debug(f"Wide spine detected (aspect ratio: {aspect_ratio:.2f})")
                return 0

            edges = cv2.Canny(gray, 50, 150)
            lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=50,
                                    minLineLength=30, maxLineGap=10)

            if lines is not None:
                vertical_count = 0
                horizontal_count = 0

                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    if x2 != x1:
                        angle = abs(np.arctan((y2 - y1) / (x2 - x1)) * 180 / np.pi)
                    else:
                        angle = 90

                    if angle > 80:
                        vertical_count += 1
                    elif angle < 10:
                        horizontal_count += 1

                if vertical_count > horizontal_count * 1.5:
                    logger.debug(f"Vertical text detected ({vertical_count} vertical vs {horizontal_count} horizontal lines)")
                    return 90

            return 0

        except Exception as e:
            logger.error(f"Text orientation detection failed: {str(e)}")
            return 0

    @staticmethod
    def rotate_image(image: np.ndarray, angle: int) -> np.ndarray:
        """
        Rotate image by specified angle

        Args:
            image: Input image
            angle: Rotation angle (0, 90, 180, 270)

        Returns:
            Rotated image
        """
        if angle == 0:
            return image
        elif angle == 90:
            return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        elif angle == 180:
            return cv2.rotate(image, cv2.ROTATE_180)
        elif angle == 270:
            return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        else:
            logger.warning(f"Invalid angle {angle}, using 0")
            return image

    @staticmethod
    def create_rotation_variants(image: np.ndarray) -> List[Tuple[np.ndarray, int]]:
        """
        Create rotated versions of image for multi-orientation OCR

        Args:
            image: Input image

        Returns:
            List of (rotated_image, angle) tuples
        """
        variants = [
            (image, 0),
            (cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE), 90),
            (cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE), 270),
            (cv2.rotate(image, cv2.ROTATE_180), 180),
        ]
        logger.debug(f"Created {len(variants)} rotation variants")
        return variants

    @staticmethod
    def preprocess_for_spine(image: np.ndarray) -> np.ndarray:
        """
        Special preprocessing for book spines
        Handles thin vertical text, shadows between books
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        clahe = cv2.createCLAHE(clipLimit=6.0, tileGridSize=(3, 3))
        enhanced = clahe.apply(gray)

        kernel = np.array([[-1, -1, -1],
                           [-1,  9, -1],
                           [-1, -1, -1]])
        sharpened = cv2.filter2D(enhanced, -1, kernel)

        _, binary = cv2.threshold(sharpened, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        if np.mean(binary) > 127:
            binary = cv2.bitwise_not(binary)

        kernel_denoise = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 2))
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_denoise)

        return cv2.cvtColor(cleaned, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def enhance_contrast(image: np.ndarray, method: str = "clahe") -> np.ndarray:
        """Enhance image contrast"""
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
        else:
            l = image.copy()
            a, b = None, None

        if method == "clahe":
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l_enhanced = clahe.apply(l)
        elif method == "histogram":
            l_enhanced = cv2.equalizeHist(l)
        elif method == "gamma" and SKIMAGE_AVAILABLE and exposure is not None:
            # skimage gamma — safe to use if available
            l_enhanced = (exposure.adjust_gamma(l.astype(np.float32) / 255.0, gamma=1.2) * 255).astype(np.uint8)
        else:
            # Fallback: pure OpenCV gamma correction
            gamma = 1.2
            inv_gamma = 1.0 / gamma
            table = np.array([((i / 255.0) ** inv_gamma) * 255
                               for i in range(256)]).astype(np.uint8)
            l_enhanced = cv2.LUT(l, table)

        if len(image.shape) == 3 and a is not None:
            lab_enhanced = cv2.merge([l_enhanced, a, b])
            return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
        else:
            return l_enhanced

    @staticmethod
    def sharpen_image(image: np.ndarray) -> np.ndarray:
        """Sharpen image using unsharp masking"""
        gaussian = cv2.GaussianBlur(image, (0, 0), 2.0)
        return cv2.addWeighted(image, 1.5, gaussian, -0.5, 0)

    @staticmethod
    def correct_skew(image: np.ndarray) -> np.ndarray:
        """Detect and correct skew in image"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        coords = np.column_stack(np.where(binary > 0))

        if len(coords) == 0:
            return image

        angle = cv2.minAreaRect(coords)[-1]

        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle

        if abs(angle) > 0.5:
            (h, w) = image.shape[:2]
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(image, M, (w, h),
                                     flags=cv2.INTER_CUBIC,
                                     borderMode=cv2.BORDER_REPLICATE)
            logger.debug(f"Corrected skew angle: {angle:.2f} degrees")
            return rotated

        return image

    @staticmethod
    def normalize_illumination(image: np.ndarray) -> np.ndarray:
        """Normalize illumination across the image"""
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l_normalized = clahe.apply(l)
        lab_normalized = cv2.merge([l_normalized, a, b])
        return cv2.cvtColor(lab_normalized, cv2.COLOR_LAB2BGR)

    @staticmethod
    def preprocess_for_ocr(image: np.ndarray, is_spine: bool = False) -> np.ndarray:
        """
        Complete preprocessing pipeline for OCR
        Detects and handles spine text automatically
        """
        logger.info("Starting OCR preprocessing pipeline")

        if not is_spine:
            height, width = image.shape[:2]
            aspect_ratio = height / width if width > 0 else 1
            is_spine = aspect_ratio > 2.0 or aspect_ratio < 0.5

        if is_spine:
            logger.info("Detected spine - using spine-specific preprocessing")
            rotation_angle = ImageProcessor.detect_text_orientation(image)
            if rotation_angle != 0:
                logger.info(f"Rotating image by {rotation_angle} degrees for OCR")
                image = ImageProcessor.rotate_image(image, rotation_angle)
            processed = ImageProcessor.resize_image(image)
            processed = ImageProcessor.preprocess_for_spine(processed)
        else:
            logger.info("Using standard preprocessing")
            processed = ImageProcessor.resize_image(image)
            processed = ImageProcessor.denoise_image(processed, method="bilateral")
            processed = ImageProcessor.normalize_illumination(processed)
            processed = ImageProcessor.enhance_contrast(processed, method="clahe")
            processed = ImageProcessor.sharpen_image(processed)
            processed = ImageProcessor.correct_skew(processed)

        logger.info("OCR preprocessing completed")
        return processed

    @staticmethod
    def draw_bounding_box(
        image: np.ndarray,
        bbox: Tuple[int, int, int, int],
        label: str = "",
        color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2
    ) -> np.ndarray:
        """Draw bounding box on image"""
        x1, y1, x2, y2 = map(int, bbox)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

        if label:
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(image, (x1, y1 - 20), (x1 + w, y1), color, -1)
            cv2.putText(image, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        return image


__all__ = ["ImageProcessor"]