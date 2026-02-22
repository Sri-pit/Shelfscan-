# User Guide - Advanced Book Recognition System

## Table of Contents
1. [Getting Started](#getting-started)
2. [Using Upload Mode](#using-upload-mode)
3. [Using Camera Mode](#using-camera-mode)
4. [Understanding Results](#understanding-results)
5. [Tips for Best Results](#tips-for-best-results)
6. [Troubleshooting](#troubleshooting)
7. [Advanced Usage](#advanced-usage)

---

## Getting Started

### First Time Launch

1. **Open Terminal/Command Prompt**
   - Windows: Press `Win + R`, type `cmd`, press Enter
   - Mac: Press `Cmd + Space`, type `terminal`, press Enter
   - Linux: Press `Ctrl + Alt + T`

2. **Navigate to Project**
   ```bash
   cd path/to/book_recognition_system
   ```

3. **Run the Application**
   
   **Windows:**
   ```bash
   run.bat
   ```
   
   **Linux/Mac:**
   ```bash
   chmod +x run.sh
   ./run.sh
   ```
   
   **Or directly:**
   ```bash
   streamlit run frontend/streamlit_app.py
   ```

4. **Wait for Initialization**
   - First run downloads AI models (2-5 minutes)
   - Browser opens automatically at `http://localhost:8501`
   - If not, manually open the URL

### Home Screen

The home screen shows two main options:

```
┌─────────────────────────────────────┐
│  Advanced Book Recognition System   │
│  Powered by AI                      │
├─────────────────────────────────────┤
│                                     │
│  [📤 Upload Image]  [📷 Camera]    │
│                                     │
│  Features:                          │
│  • YOLOv8 Detection                │
│  • Multi-Engine OCR                │
│  • Smart Matching                  │
└─────────────────────────────────────┘
```

---

## Using Upload Mode

### Step 1: Select Upload Mode

1. Click **"📁 Select Upload Mode"** button
2. You'll see the upload interface

### Step 2: Upload Image

1. Click **"Browse files"** or drag & drop
2. Select book image:
   - Formats: JPG, PNG, BMP
   - Size: Up to 10MB
   - Quality: Higher is better

### Step 3: Preview

- Uploaded image displays on the left
- Check if book is clearly visible
- Re-upload if needed

### Step 4: Recognize

1. Click **"🔍 Recognize Book"**
2. Watch progress:
   ```
   🔄 Processing image...
   ▓▓▓▓░░░░░░ 20% - Detecting book region...
   ▓▓▓▓▓░░░░░ 50% - Extracting text...
   ▓▓▓▓▓▓▓▓░░ 80% - Matching with database...
   ▓▓▓▓▓▓▓▓▓▓ 100% - Complete!
   ```

### Step 5: View Results

Results appear below with:
- Book cover image
- Title and authors
- Publication info
- Description
- Ratings & reviews
- Links to more info

---

## Using Camera Mode

### Step 1: Select Camera Mode

1. Click **"📸 Select Camera Mode"**
2. Browser asks for camera permission
3. Click **"Allow"**

### Step 2: Position Book

Best practices:
```
┌─────────────────┐
│                 │
│   [  BOOK  ]   │  ← Fill 60-80% of frame
│                 │
│    Good light   │  ← Avoid shadows
│    Hold steady  │  ← Minimize blur
└─────────────────┘
```

**Tips:**
- Hold book straight, not tilted
- Ensure text is horizontal
- Good lighting (natural light best)
- Avoid glare and reflections
- Keep camera steady

### Step 3: Capture Image

1. Position book in frame
2. Click **"Take Photo"** or press Space
3. Image appears on left side

### Step 4: Recognize

1. Review captured image
2. Re-capture if blurry/dark
3. Click **"🔍 Recognize Book"**
4. Wait for processing

---

## Understanding Results

### Success Screen

```
✅ Book successfully recognized!
⏱️ Processing completed in 4.2 seconds

┌──────────────────────────────────────┐
│ 📖 Book Information                  │
├──────────────────────────────────────┤
│ [Cover]  Title: Python Programming   │
│          Authors: John Doe           │
│          Publisher: Tech Press       │
│          Published: 2023             │
│          ISBN: 978-1234567890        │
│          Pages: 450                  │
│          ⭐ Rating: 4.5/5.0 (234)    │
│          Categories: Programming     │
│                                      │
│ Description:                         │
│ A comprehensive guide to Python...   │
│                                      │
│ 🔗 [Preview] [More Info]            │
└──────────────────────────────────────┘
```

### Expandable Sections

Click to expand:

**🔍 Detection Results**
- Shows if book was detected
- Confidence score
- Bounding box coordinates

**📝 OCR Extracted Text**
- Raw text from image
- Shows which OCR engines worked
- Number of text regions found

**🎯 Title Candidates**
- Potential book titles extracted
- Ranked by confidence
- Top 10 candidates shown

**🔎 Search Queries**
- Queries sent to Google Books
- Shows matching strategy

**🖼️ Detection Visualization**
- Visual overlay showing detection
- OCR text regions highlighted
- Color-coded by engine

---

## Tips for Best Results

### Image Quality

**✅ Good Images:**
- Well-lit, natural light
- Sharp focus, no blur
- Text clearly readable
- Book fills frame
- Minimal background clutter

**❌ Poor Images:**
- Dark, shadowy
- Blurry, out of focus
- Text at odd angles
- Book too small in frame
- Busy background

### Book Positioning

**Front Cover (Best):**
```
┌─────────────┐
│    TITLE    │  ← Clear, large text
│             │
│   [Image]   │
│             │
│   Author    │
└─────────────┘
```

**Spine (Good):**
```
│ T │
│ I │  ← Rotate camera or
│ T │     rotate text in post
│ L │
│ E │
```

**Back Cover (OK):**
- Usually has title
- May have ISBN barcode
- Description can help

### Lighting

**Best:** Diffused natural light
**Good:** Indoor lighting, no glare
**Avoid:** 
- Direct sunlight (causes glare)
- Flash (creates hot spots)
- Shadows across text

### Distance

**Optimal:** Book fills 60-80% of frame
**Too close:** Text cut off
**Too far:** Text too small to read

---

## Troubleshooting

### "No text could be extracted"

**Causes:**
- Image too blurry
- Text too small
- Poor lighting
- Book at wrong angle

**Solutions:**
1. Take clearer photo
2. Move closer to book
3. Improve lighting
4. Straighten book orientation

### "No book region detected"

**Note:** System still works without detection

**To improve:**
- Reduce background clutter
- Make book larger in frame
- Ensure book edges are visible

### "Could not find matching book"

**Causes:**
- Rare/obscure book
- OCR misread title
- Not in Google Books database

**Solutions:**
1. Try different image
2. Check extracted text (expand OCR section)
3. Manually search with correct title

### Slow Processing

**Normal times:**
- CPU: 4-7 seconds
- First run: 10-15 seconds (model loading)

**If too slow (>15 seconds):**
- Close other programs
- Use smaller images
- Check internet connection

### Camera Issues

**Camera not working:**
1. Check browser permissions
2. Close other apps using camera
3. Try different browser (Chrome best)
4. Restart browser

**Permission denied:**
1. Click padlock in address bar
2. Change camera to "Allow"
3. Reload page

---

## Advanced Usage

### Batch Processing

Process multiple books programmatically:

```python
from backend.services.image_processor import ImageProcessingPipeline

pipeline = ImageProcessingPipeline()

images = ["book1.jpg", "book2.jpg", "book3.jpg"]
results = pipeline.batch_process_images(images)

for result in results:
    if result["success"]:
        print(f"✓ {result['book_info']['title']}")
```

### Custom Configuration

Edit `backend/config.py`:

```python
# Adjust OCR languages
OCR_CONFIG = {
    "easyocr": {
        "languages": ["en", "es"],  # Add Spanish
    }
}

# Change detection threshold
YOLO_CONFIG = {
    "conf_threshold": 0.3,  # Lower = more detections
}

# Adjust text matching
TEXT_MATCHING = {
    "similarity_threshold": 0.5,  # Lower = more matches
}
```

### Export Results

Results include:
- Book metadata (JSON)
- Downloaded cover image
- Processing logs

Save programmatically:

```python
import json

# After processing
result = pipeline.process_image(image)

# Save metadata
with open("book_info.json", "w") as f:
    json.dump(result["book_info"], f, indent=2)

# Cover already saved to data/covers/
```

### Integration

Use as a service:

```python
# Your application
from backend.services.image_processor import ImageProcessingPipeline

class BookScanner:
    def __init__(self):
        self.pipeline = ImageProcessingPipeline()
    
    def scan_book(self, image_path):
        result = self.pipeline.process_image_from_path(image_path)
        return result["book_info"] if result["success"] else None
```

---

## Keyboard Shortcuts

In camera mode:
- **Space**: Capture photo
- **Esc**: Cancel capture

In browser:
- **F5**: Refresh page
- **Ctrl + R**: Reload app
- **Ctrl + Shift + R**: Hard reload

---

## Performance Optimization

### Speed Tips

1. **Use GPU** (if available):
   ```python
   pipeline = ImageProcessingPipeline(use_gpu=True)
   ```

2. **Resize large images**:
   - Max recommended: 1920x1080
   - System auto-resizes to 1280x960

3. **Close unused browser tabs**

4. **Use wired internet** for API calls

### Quality Tips

1. **Higher resolution** = better OCR
2. **Good lighting** = better detection
3. **Clear text** = better matching
4. **Stable camera** = sharper image

---

## FAQ

**Q: What books can it recognize?**
A: Any book in Google Books database (millions of titles)

**Q: Does it work offline?**
A: No, requires internet for Google Books API

**Q: Can it read handwritten titles?**
A: No, works best with printed text

**Q: What languages are supported?**
A: Default is English, can be configured for others

**Q: Is my data saved?**
A: Images and covers saved locally only

**Q: Can I use it commercially?**
A: Check licenses for each component (educational use OK)

**Q: How accurate is it?**
A: 80-95% for clear images, depends on image quality

---

## Getting Help

1. **Check logs**: `app.log` in project folder
2. **Review errors**: Expand error sections in UI
3. **Test system**: Run `python test_system.py`
4. **Read docs**: `README.md`, `SETUP_VSCODE.md`

---

## Quick Reference Card

```
┌────────────────────────────────────────┐
│ QUICK REFERENCE                        │
├────────────────────────────────────────┤
│ Start App:                             │
│   streamlit run frontend/streamlit_app.py │
│                                        │
│ Test System:                           │
│   python test_system.py               │
│                                        │
│ View Logs:                             │
│   tail -f app.log                     │
│                                        │
│ Best Image:                            │
│   • 1280x960 or higher                │
│   • Well-lit, focused                 │
│   • Book fills 70% of frame           │
│   • Text horizontal                   │
│                                        │
│ Typical Time:                          │
│   • 4-7 seconds per book              │
│   • First run: +5 mins (models)       │
└────────────────────────────────────────┘
```

---

**Happy Book Scanning! 📚**
