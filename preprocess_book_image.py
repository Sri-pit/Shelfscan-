"""
Quick Image Preprocessor for Book Recognition
Fixes common OCR issues with bright/colorful book covers
"""

import cv2
import numpy as np
from PIL import Image
import sys

def preprocess_book_image(input_path, output_path):
    """
    Preprocess book cover image for better OCR
    
    Fixes:
    - Bright colorful backgrounds
    - Low contrast text
    - Color interference
    """
    
    # Load image
    img = cv2.imread(input_path)
    
    if img is None:
        print(f"❌ Could not load image: {input_path}")
        return False
    
    print(f"📸 Original image size: {img.shape[1]}x{img.shape[0]}")
    
    # Step 1: Resize if too large
    height, width = img.shape[:2]
    max_size = 1920
    
    if width > max_size or height > max_size:
        scale = max_size / max(width, height)
        new_width = int(width * scale)
        new_height = int(height * scale)
        img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_AREA)
        print(f"✅ Resized to: {new_width}x{new_height}")
    
    # Step 2: Convert to grayscale (removes color interference)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    print("✅ Converted to grayscale")
    
    # Step 3: Enhance contrast using CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    print("✅ Enhanced contrast")
    
    # Step 4: Denoise
    denoised = cv2.fastNlMeansDenoising(enhanced, None, 10, 7, 21)
    print("✅ Removed noise")
    
    # Step 5: Sharpen text
    kernel = np.array([[-1,-1,-1],
                       [-1, 9,-1],
                       [-1,-1,-1]])
    sharpened = cv2.filter2D(denoised, -1, kernel)
    print("✅ Sharpened text")
    
    # Step 6: Adaptive threshold for text extraction
    binary = cv2.adaptiveThreshold(
        sharpened,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2
    )
    print("✅ Applied adaptive threshold")
    
    # Step 7: Convert back to BGR for saving
    final = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    
    # Save processed image
    cv2.imwrite(output_path, final)
    print(f"✅ Saved processed image to: {output_path}")
    
    return True


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python preprocess_book_image.py <input_image> [output_image]")
        print("\nExample:")
        print("  python preprocess_book_image.py robin_sharma.jpg robin_sharma_processed.jpg")
        sys.exit(1)
    
    input_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "processed_" + input_path.split('\\')[-1]
    
    print("\n🔧 Preprocessing Book Image for Better OCR")
    print("="*50)
    
    success = preprocess_book_image(input_path, output_path)
    
    if success:
        print("\n" + "="*50)
        print("✅ SUCCESS!")
        print(f"📁 Processed image saved to: {output_path}")
        print("\nNow upload this processed image to your app!")
    else:
        print("\n❌ FAILED!")