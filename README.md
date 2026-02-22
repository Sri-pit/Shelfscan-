# 📚 Advanced Book Recognition System

A production-ready AI-powered book recognition system using computer vision and deep learning.

## 🎯 Features

- **Dual Input Mode**: Upload images or use live webcam
- **Advanced Book Detection**: YOLOv8-based object detection
- **Multi-Engine OCR**: EasyOCR + PaddleOCR + Tesseract ensemble
- **Intelligent Text Matching**: Fuzzy matching with ranking algorithms
- **Google Books Integration**: Automated metadata fetching and cover download
- **Professional UI**: Clean Streamlit interface
- **Advanced Image Processing**: Perspective correction, deblurring, adaptive thresholding

## 🏗️ Architecture

```
┌─────────────────┐
│   Input Image   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  YOLOv8 Book    │
│    Detection    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Preprocessing  │
│  (Enhancement)  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Multi-Engine   │
│      OCR        │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Text Matching │
│   & Ranking     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Google Books   │
│      API        │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Book Info +    │
│  Cover Image    │
└─────────────────┘
```

## 🛠️ Technology Stack

- **Backend**: Python 3.9+, FastAPI
- **Frontend**: Streamlit
- **Computer Vision**: YOLOv8, OpenCV, scikit-image
- **OCR**: EasyOCR, PaddleOCR, Tesseract
- **NLP**: RapidFuzz, Levenshtein
- **API**: Google Books API

## 📋 Prerequisites

- Python 3.9 or higher
- VS Code (recommended)
- Webcam (for camera mode)
- Internet connection (for Google Books API)

### Optional
- CUDA-compatible GPU (for faster processing)
- Tesseract OCR installed on system

## 🚀 Installation

### 1. Clone or Download the Project

```bash
cd book_recognition_system
```

### 2. Create Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Note**: Installation may take 5-10 minutes due to large deep learning libraries.

### 4. Install Tesseract OCR (Optional but Recommended)

**Windows:**
1. Download installer from: https://github.com/UB-Mannheim/tesseract/wiki
2. Install to default location
3. Add to PATH: `C:\Program Files\Tesseract-OCR`

**Linux:**
```bash
sudo apt-get update
sudo apt-get install tesseract-ocr
```

**Mac:**
```bash
brew install tesseract
```

### 5. Download YOLOv8 Model

The application will automatically download the YOLOv8 nano model on first run.

For a **custom-trained model** (if available):
1. Place your trained `best.pt` file in `models/yolov8/`
2. The system will automatically use it

## 📁 Project Structure

```
book_recognition_system/
├── backend/
│   ├── config.py                    # Configuration settings
│   ├── services/
│   │   ├── book_detector.py         # YOLOv8 detection
│   │   ├── ocr_service.py           # Multi-OCR engine
│   │   ├── text_matcher.py          # Fuzzy matching
│   │   ├── google_books_api.py      # API integration
│   │   └── image_processor.py       # Main pipeline
├── frontend/
│   └── streamlit_app.py             # Streamlit UI
├── models/
│   └── yolov8/                      # YOLOv8 models
├── data/
│   ├── uploads/                     # Uploaded images
│   ├── covers/                      # Downloaded covers
│   └── temp/                        # Temp files
├── utils/
│   ├── image_utils.py               # Image processing
│   └── logger.py                    # Logging utilities
├── requirements.txt
└── README.md
```

## 🎮 Usage

### Method 1: Direct Streamlit Run (Recommended)

```bash
# Make sure virtual environment is activated
streamlit run frontend/streamlit_app.py
```

The application will open in your browser at `http://localhost:8501`

### Method 2: Using Python Directly

```bash
python -m streamlit run frontend/streamlit_app.py
```

### Using the Application

1. **Home Screen**: Choose between Upload or Camera mode
2. **Upload Mode**: 
   - Click "Upload Image"
   - Select a book image (JPG, PNG, BMP)
   - Click "Recognize Book"
3. **Camera Mode**:
   - Click "Use Camera"
   - Allow camera permissions
   - Position book in frame
   - Click "Capture Image"
   - Click "Recognize Book"

## 🧪 Testing

### Test with Sample Images

Place test images in `data/uploads/` and run:

```python
from backend.services.image_processor import ImageProcessingPipeline

# Initialize pipeline
pipeline = ImageProcessingPipeline()

# Process image
result = pipeline.process_image_from_path("data/uploads/test_book.jpg")

# Print results
if result["success"]:
    print(f"Book: {result['book_info']['title']}")
    print(f"Authors: {', '.join(result['book_info']['authors'])}")
else:
    print(f"Error: {result['error']}")
```

## ⚙️ Configuration

Edit `backend/config.py` to customize:

- **YOLOv8 Settings**: Confidence threshold, IoU, image size
- **OCR Settings**: Languages, GPU usage, detection parameters
- **Text Matching**: Similarity thresholds, max candidates
- **API Settings**: Timeout, retry attempts, max results
- **Image Processing**: Resize limits, filter parameters

## 🐛 Troubleshooting

### Common Issues

**1. "YOLO model not found"**
- Solution: The model will auto-download on first run. Wait for initialization.

**2. "EasyOCR/PaddleOCR initialization failed"**
- Solution: Models download on first use. Ensure stable internet connection.
- Try running separately: `python -c "import easyocr; easyocr.Reader(['en'])"`

**3. "No text extracted from image"**
- Solution: Ensure image has clear, readable text
- Try better lighting and focus
- Use higher resolution images

**4. "Camera not accessible"**
- Solution: Check browser permissions
- Try different browser (Chrome recommended)
- Ensure no other application is using the camera

**5. "Google Books API error"**
- Solution: Check internet connection
- API may be rate-limited; wait and retry

### Performance Tips

- **GPU Acceleration**: Set `use_gpu=True` in initialization (requires CUDA)
- **Image Quality**: Use well-lit, focused images (1280x960 minimum)
- **Book Position**: Ensure book fills most of the frame
- **Text Clarity**: Make sure text is horizontal and readable

## 📊 Performance Metrics

Typical processing times (CPU):
- **Book Detection**: 0.5-1.0 seconds
- **OCR Processing**: 2-4 seconds
- **API Search**: 1-2 seconds
- **Total**: 4-7 seconds per image

With GPU:
- **Total**: 2-3 seconds per image

## 🔧 Development

### VS Code Setup

1. Open project in VS Code
2. Install Python extension
3. Select virtual environment as interpreter
4. Install recommended extensions:
   - Python
   - Pylance
   - Jupyter (optional)

### Code Structure

- **Services**: Modular services in `backend/services/`
- **Configuration**: Centralized in `backend/config.py`
- **Logging**: Consistent logging via `utils/logger.py`
- **Image Processing**: Utilities in `utils/image_utils.py`

## 📝 Logging

Logs are saved to `app.log` in the project root.

View logs:
```bash
tail -f app.log
```

## 🚀 Advanced Features

### Batch Processing

```python
from backend.services.image_processor import ImageProcessingPipeline

pipeline = ImageProcessingPipeline()

image_paths = [
    "data/uploads/book1.jpg",
    "data/uploads/book2.jpg",
    "data/uploads/book3.jpg",
]

results = pipeline.batch_process_images(image_paths)

for result in results:
    if result["success"]:
        print(f"✓ {result['book_info']['title']}")
    else:
        print(f"✗ {result['image_path']}: {result['error']}")
```

### Custom Model Training

To train YOLOv8 on your own book dataset:

```python
from ultralytics import YOLO

# Load a pretrained model
model = YOLO('yolov8n.pt')

# Train
results = model.train(
    data='book_dataset.yaml',
    epochs=100,
    imgsz=640,
    batch=16
)

# Save
model.save('models/yolov8/best.pt')
```

## 📚 API Reference

### ImageProcessingPipeline

Main class for book recognition.

**Methods:**
- `process_image(image, detect_book=True, preprocess=True)`: Process a single image
- `process_image_from_path(image_path, **kwargs)`: Process from file path
- `batch_process_images(image_paths, **kwargs)`: Process multiple images

**Returns:**
Dictionary with:
- `success`: Boolean
- `book_info`: Dictionary with title, authors, description, etc.
- `cover_image_path`: Path to downloaded cover
- `ocr_results`: OCR extraction results
- `processing_time`: Time taken in seconds

## 🤝 Contributing

This is a final year AI project. For improvements:
1. Check existing code structure
2. Follow established patterns
3. Add comprehensive logging
4. Test thoroughly
5. Update documentation

## 📄 License

Academic project for educational purposes.

## 👥 Credits

- **YOLOv8**: Ultralytics
- **EasyOCR**: JaidedAI
- **PaddleOCR**: PaddlePaddle
- **Google Books API**: Google
- **Streamlit**: Streamlit Inc.

## 📞 Support

For issues:
1. Check `app.log` for detailed errors
2. Verify all dependencies are installed
3. Ensure models are downloaded
4. Check internet connection for API calls

---

**Version**: 1.0.0  
**Last Updated**: February 2026  
**Status**: Production Ready ✅


## Model Weights

Download YOLOv8 weights manually from:
https://github.com/ultralytics/assets/releases/

Place them inside:
models/yolov8/
