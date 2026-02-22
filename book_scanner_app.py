"""
BookLens: A Computer Vision Pipeline for Automated Library Cataloging
PyQt5 GUI with Camera Auto-Detection + Image Upload modes
Fully integrates with existing backend services
Run with: python booklens_app.py
"""

# ── STEP 1: DLL paths must be set before anything else ──
import os, sys
from pathlib import Path

_venv = Path(sys.executable).parent.parent
for _dll_dir in [
    _venv / "Lib/site-packages/torch/lib",
    _venv / "Lib/site-packages/torch/bin",
]:
    if _dll_dir.exists():
        os.add_dll_directory(str(_dll_dir))
        if str(_dll_dir) not in os.environ.get("PATH", ""):
            os.environ["PATH"] = str(_dll_dir) + os.pathsep + os.environ.get("PATH", "")

# ── STEP 2: Pre-import torch in MAIN THREAD before any QThread starts ──
print("Pre-loading torch in main thread...")
try:
    import torch
    print(f"  torch OK — CUDA: {torch.cuda.is_available()}")
    import torchvision
    print(f"  torchvision OK")
except Exception as _torch_err:
    print(f"  torch pre-load WARNING: {_torch_err}")

import cv2
import numpy as np
import threading
import time
import queue
from pathlib import Path
from typing import Optional, List, Dict, Any

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFrame, QStackedWidget, QScrollArea,
    QFileDialog, QProgressBar, QSplitter, QTextEdit, QGridLayout,
    QGroupBox, QMessageBox, QStatusBar, QSizePolicy
)
from PyQt5.QtCore import (
    Qt, QTimer, QThread, pyqtSignal, QSize, QPropertyAnimation,
    QEasingCurve, QRect, QPointF
)
from PyQt5.QtGui import (
    QPixmap, QImage, QFont, QColor, QPalette, QIcon,
    QPainter, QLinearGradient, QBrush, QFontDatabase, QPen
)


# ─────────────────────────────────────────────
#  GRID BACKGROUND WIDGET
#  Renders the light-grey / white tile grid
#  identical to the reference image uploaded
# ─────────────────────────────────────────────
class GridBackground(QWidget):
    """
    Paints a white background with a fine grey grid of squares,
    matching the reference screenshot: near-white cells separated
    by 1 px light-grey lines.
    """
    def __init__(self, parent=None, cell_size: int = 32):
        super().__init__(parent)
        self.cell_size = cell_size
        # Put this widget behind everything else
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAutoFillBackground(False)
        self.lower()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, False)

        # White base fill
        painter.fillRect(self.rect(), QColor("#f8f9fb"))

        pen = QPen(QColor("#dde1e8"))   # subtle grey grid lines
        pen.setWidth(1)
        painter.setPen(pen)

        w = self.width()
        h = self.height()

        # Vertical lines
        x = 0
        while x <= w:
            painter.drawLine(x, 0, x, h)
            x += self.cell_size

        # Horizontal lines
        y = 0
        while y <= h:
            painter.drawLine(0, y, w, y)
            y += self.cell_size

        painter.end()


# ─────────────────────────────────────────────
#  STYLE SHEET  (Light grey/white grid theme)
# ─────────────────────────────────────────────
LIGHT_STYLE = """
QMainWindow, QWidget {
    background-color: transparent;
    color: #1a2235;
    font-family: 'Consolas', 'Courier New', monospace;
}

/* Keep scroll areas / frames white so they sit on top of the grid */
QScrollArea, QSplitter {
    background: transparent;
    border: none;
}

/* ── HOME SCREEN ── */
#HomeWidget {
    background-color: transparent;
}

/* Mode selection buttons */
#ModeBtn {
    background: rgba(255, 255, 255, 0.88);
    border: 1px solid #c8d2e0;
    border-radius: 16px;
    color: #2a3a55;
    font-size: 15px;
    padding: 30px 20px;
    min-width: 260px;
    min-height: 200px;
    text-align: center;
}
#ModeBtn:hover {
    background: rgba(255, 255, 255, 0.97);
    border: 1.5px solid #3a7bd5;
    color: #1a2a45;
}
#ModeBtn:pressed {
    background: #eaf1ff;
    border: 2px solid #3a7bd5;
}

/* ── BACK / SECONDARY BUTTONS ── */
#BackBtn {
    background: rgba(255, 255, 255, 0.75);
    border: 1px solid #c0cad8;
    border-radius: 8px;
    color: #5070a0;
    font-size: 13px;
    padding: 6px 18px;
    min-width: 80px;
}
#BackBtn:hover {
    border-color: #3a7bd5;
    color: #3a7bd5;
    background: #eef4ff;
}

/* Camera feed frame */
#CameraFrame {
    background: #ffffff;
    border: 1.5px solid #c8d2e0;
    border-radius: 12px;
}

/* Detection status badge */
#StatusBadge {
    background: rgba(255,255,255,0.85);
    border: 1px solid #c8d2e0;
    border-radius: 8px;
    color: #5070a0;
    font-size: 12px;
    padding: 6px 14px;
}

/* Confidence bar */
QProgressBar {
    background: #e8edf5;
    border: 1px solid #d0d8e8;
    border-radius: 5px;
    height: 10px;
    text-align: center;
    color: transparent;
}
QProgressBar::chunk {
    border-radius: 5px;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #3a7bd5, stop:0.6 #2ab8e0, stop:1 #20dbb8);
}

/* Result panel */
#ResultPanel {
    background: rgba(255, 255, 255, 0.92);
    border: 1px solid #d0d8e8;
    border-radius: 12px;
    padding: 16px;
}

#BookTitle {
    color: #1a2235;
    font-size: 17px;
    font-weight: bold;
    font-family: 'Georgia', serif;
}
#BookAuthor {
    color: #4a6090;
    font-size: 13px;
    font-family: 'Consolas', monospace;
}
#BookMeta {
    color: #7080a0;
    font-size: 12px;
}

/* Upload button */
#UploadBtn {
    background: rgba(255, 255, 255, 0.8);
    border: 2px dashed #b0c0d8;
    border-radius: 12px;
    color: #6080b0;
    font-size: 14px;
    padding: 20px;
    min-height: 100px;
}
#UploadBtn:hover {
    border-color: #3a7bd5;
    color: #3a7bd5;
    background: #eef4ff;
}

/* Scan/Process button */
#ActionBtn {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #2563c4, stop:1 #3a9bd5);
    border: none;
    border-radius: 10px;
    color: #ffffff;
    font-size: 14px;
    font-weight: bold;
    padding: 12px 30px;
    min-height: 44px;
    letter-spacing: 1px;
}
#ActionBtn:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #1a50b0, stop:1 #2580c0);
}
#ActionBtn:disabled {
    background: #d0d8e8;
    color: #90a0b8;
}

/* Log panel */
#LogPanel {
    background: rgba(255, 255, 255, 0.90);
    border: 1px solid #d0d8e8;
    border-radius: 8px;
    color: #4060a0;
    font-family: 'Consolas', monospace;
    font-size: 11px;
    padding: 8px;
}

/* Scrollbars */
QScrollBar:vertical {
    background: #edf0f5;
    width: 8px;
    border-radius: 4px;
}
QScrollBar::handle:vertical {
    background: #b8c8d8;
    border-radius: 4px;
}
QScrollBar::handle:vertical:hover {
    background: #88a8c8;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: none; }

/* Dividers */
QFrame[frameShape="4"] { color: #d0d8e8; }
QFrame[frameShape="5"] { color: #d0d8e8; }

/* Thumbnails in multi-book mode */
#ThumbCard {
    background: rgba(255, 255, 255, 0.90);
    border: 1px solid #d0d8e8;
    border-radius: 10px;
    padding: 10px;
}
#ThumbCard:hover {
    border-color: #3a7bd5;
}

/* Status bar */
QStatusBar {
    background: rgba(255,255,255,0.85);
    color: #5070a0;
    font-family: 'Consolas';
    font-size: 11px;
    border-top: 1px solid #d8e0ec;
}

/* Text edit log */
QTextEdit {
    background: rgba(255,255,255,0.90);
    color: #3a5080;
    border: 1px solid #d0d8e8;
    border-radius: 8px;
    font-family: 'Consolas', monospace;
    font-size: 11px;
    padding: 8px;
    selection-background-color: #b8d0f0;
}
"""


# ─────────────────────────────────────────────
#  BACKEND LOADER  (lazy, graceful fallback)
# ─────────────────────────────────────────────
class BackendServices:
    """Lazily loads all backend services with graceful fallback"""
    
    _instance = None
    
    def __init__(self):
        self.book_detector = None
        self.ocr_service = None
        self.api_service = None
        self.visual_matcher = None
        self.confidence_voter = None
        self.ready = False
        self._load_errors = []
    
    @classmethod
    def get(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    def load_all(self, progress_cb=None):
        """Load all services sequentially"""
        print("\n" + "="*60)
        print("  BOOKLENS: CV PIPELINE FOR AUTOMATED LIBRARY CATALOGING")
        print("="*60)
        steps = [
            ("BookDetector", self._load_detector),
            ("OCR Service", self._load_ocr),
            ("OpenLibrary API", self._load_api),
            ("Visual Matcher", self._load_visual),
            ("Confidence Voter", self._load_voter),
        ]
        for i, (name, fn) in enumerate(steps):
            print(f"\n[{i+1}/{len(steps)}] Loading {name}...")
            if progress_cb:
                progress_cb(name, int((i / len(steps)) * 100))
            fn()
            if self._load_errors and self._load_errors[-1].startswith(name.split()[0]):
                print(f"  FAILED: {self._load_errors[-1]}")
            else:
                print(f"  OK: {name} loaded successfully")
        self.ready = True
        print("\n" + "="*60)
        print(f"  DONE — Errors: {len(self._load_errors)}")
        if self._load_errors:
            for e in self._load_errors:
                print(f"  ! {e}")
        print("="*60 + "\n")
        if progress_cb:
            progress_cb("Ready", 100)
    
    def _load_detector(self):
        try:
            import traceback as _tb
            _venv = Path(sys.executable).parent.parent
            for _dll_dir in [
                _venv / "Lib/site-packages/torch/lib",
                _venv / "Lib/site-packages/torch/bin",
            ]:
                if _dll_dir.exists():
                    try:
                        os.add_dll_directory(str(_dll_dir))
                        print(f"  [DLL] Added: {_dll_dir}")
                    except Exception as dll_e:
                        print(f"  [DLL] Failed to add {_dll_dir}: {dll_e}")
                    if str(_dll_dir) not in os.environ.get("PATH", ""):
                        os.environ["PATH"] = str(_dll_dir) + os.pathsep + os.environ.get("PATH", "")
                else:
                    print(f"  [DLL] NOT FOUND: {_dll_dir}")

            project_root = Path(__file__).parent
            if str(project_root) not in sys.path:
                sys.path.insert(0, str(project_root))
            print(f"  [YOLO] Importing BookDetector...")
            from backend.services.book_detector import BookDetector
            self.book_detector = BookDetector()
            print(f"  [YOLO] BookDetector ready on: {self.book_detector.device}")
        except Exception as e:
            import traceback
            print(f"\n  [YOLO] FULL ERROR:")
            traceback.print_exc()
            self._load_errors.append(f"BookDetector: {e}")
    
    def _load_ocr(self):
        try:
            _venv = Path(sys.executable).parent.parent
            for _dll_dir in [
                _venv / "Lib/site-packages/torch/lib",
                _venv / "Lib/site-packages/torch/bin",
            ]:
                if _dll_dir.exists():
                    try:
                        os.add_dll_directory(str(_dll_dir))
                    except Exception:
                        pass
                    if str(_dll_dir) not in os.environ.get("PATH", ""):
                        os.environ["PATH"] = str(_dll_dir) + os.pathsep + os.environ.get("PATH", "")
            print(f"  [OCR] Importing EnhancedOCRService...")
            from backend.services.ocr_service import EnhancedOCRService
            self.ocr_service = EnhancedOCRService()
            print(f"  [OCR] EnhancedOCRService ready")
        except Exception as e:
            import traceback
            print(f"\n  [OCR] FULL ERROR:")
            traceback.print_exc()
            self._load_errors.append(f"OCRService: {e}")
    
    def _load_api(self):
        try:
            print(f"  [API] Importing OpenLibraryAPI...")
            from backend.services.open_library_api import OpenLibraryAPI
            self.api_service = OpenLibraryAPI()
            print(f"  [API] OpenLibraryAPI ready")
        except Exception as e:
            import traceback
            print(f"\n  [API] FULL ERROR:")
            traceback.print_exc()
            self._load_errors.append(f"OpenLibraryAPI: {e}")
    
    def _load_visual(self):
        try:
            _venv = Path(sys.executable).parent.parent
            for _dll_dir in [
                _venv / "Lib/site-packages/torch/lib",
                _venv / "Lib/site-packages/torch/bin",
            ]:
                if _dll_dir.exists():
                    try:
                        os.add_dll_directory(str(_dll_dir))
                    except Exception:
                        pass
                    if str(_dll_dir) not in os.environ.get("PATH", ""):
                        os.environ["PATH"] = str(_dll_dir) + os.pathsep + os.environ.get("PATH", "")
            print(f"  [CLIP] Importing VisualMatcher...")
            from backend.services.visual_matcher import VisualMatcher
            self.visual_matcher = VisualMatcher()
            print(f"  [CLIP] VisualMatcher ready")
        except Exception as e:
            import traceback
            print(f"\n  [CLIP] FULL ERROR:")
            traceback.print_exc()
            self._load_errors.append(f"VisualMatcher: {e}")
    
    def _load_voter(self):
        try:
            print(f"  [VOTE] Importing ConfidenceVoter...")
            from backend.services.confidence_voter import ConfidenceVoter
            self.confidence_voter = ConfidenceVoter()
            print(f"  [VOTE] ConfidenceVoter ready")
        except Exception as e:
            import traceback
            print(f"\n  [VOTE] FULL ERROR:")
            traceback.print_exc()
            self._load_errors.append(f"ConfidenceVoter: {e}")
    
    def process_book_image(self, image: np.ndarray) -> Dict[str, Any]:
        """Full pipeline: detect → OCR → API lookup → confidence vote"""
        result = {
            "success": False,
            "title": "Unknown",
            "authors": [],
            "publisher": "",
            "published_date": "",
            "isbn": "",
            "rating": None,
            "cover_url": None,
            "cover_path": None,
            "confidence": 0.0,
            "ocr_text": "",
            "bbox": None,
            "vis_image": None,
            "log": []
        }
        
        log = result["log"]
        
        if self.book_detector:
            try:
                det = self.book_detector.detect(image)
                log.append(f"[YOLO] {det['num_detections']} book(s) detected")
                result["vis_image"] = det.get("visualization")
                if det["detections"]:
                    best = max(det["detections"], key=lambda x: x["confidence"])
                    result["bbox"] = best["bbox"]
                    x1, y1, x2, y2 = map(int, best["bbox"])
                    book_crop = image[y1:y2, x1:x2]
                    log.append(f"[YOLO] Best confidence: {best['confidence']:.2f}")
                else:
                    book_crop = image
                    log.append("[YOLO] No detection — using full image")
            except Exception as e:
                book_crop = image
                log.append(f"[YOLO] Error: {e}")
        else:
            book_crop = image
            log.append("[YOLO] Not available — using full image")
        
        ocr_text = ""
        if self.ocr_service:
            try:
                ocr_text = self.ocr_service.ensemble_ocr(book_crop, try_rotations=True)
                log.append(f"[OCR] Extracted: '{ocr_text[:60]}{'...' if len(ocr_text) > 60 else ''}'")
                result["ocr_text"] = ocr_text
            except Exception as e:
                log.append(f"[OCR] Error: {e}")
        else:
            log.append("[OCR] Not available")
        
        visual_sim = None
        if self.visual_matcher and ocr_text:
            try:
                match = self.visual_matcher.match_image_to_text(book_crop, [ocr_text])
                if match:
                    visual_sim = match[1]
                    log.append(f"[CLIP] Visual similarity: {visual_sim:.2f}")
            except Exception as e:
                log.append(f"[CLIP] Error: {e}")
        
        if self.api_service and ocr_text:
            try:
                words = ocr_text.split()
                queries = [ocr_text]
                if len(words) > 3:
                    queries.append(" ".join(words[:4]))
                if len(words) > 1:
                    queries.append(" ".join(words[:2]))
                
                book_info = self.api_service.search_and_match(queries, [ocr_text])
                
                if book_info:
                    result.update({
                        "title": book_info.get("title", "Unknown"),
                        "authors": book_info.get("authors", []),
                        "publisher": book_info.get("publisher", ""),
                        "published_date": book_info.get("published_date", ""),
                        "isbn": book_info.get("isbn_13") or book_info.get("isbn_10", ""),
                        "rating": book_info.get("average_rating"),
                        "cover_url": book_info.get("cover_url"),
                        "cover_path": book_info.get("cover_image_path"),
                    })
                    log.append(f"[API] Found: '{book_info.get('title')}'")
                    
                    if self.confidence_voter:
                        try:
                            conf, signals, should_show = self.confidence_voter.vote(
                                ocr_text=ocr_text,
                                matched_title=book_info.get("title", ""),
                                visual_similarity=visual_sim,
                            )
                            result["confidence"] = conf
                            result["success"] = should_show
                            log.append(f"[VOTE] Confidence: {conf:.2f} | Show: {should_show}")
                        except Exception as e:
                            result["confidence"] = 0.7
                            result["success"] = True
                            log.append(f"[VOTE] Error (using default): {e}")
                    else:
                        result["confidence"] = 0.7
                        result["success"] = True
                else:
                    log.append("[API] No match found")
            except Exception as e:
                log.append(f"[API] Error: {e}")
        
        return result


# ─────────────────────────────────────────────
#  WORKER THREADS
# ─────────────────────────────────────────────
class ServiceLoader(QThread):
    progress = pyqtSignal(str, int)
    finished = pyqtSignal()
    
    def run(self):
        svc = BackendServices.get()
        svc.load_all(progress_cb=lambda name, pct: self.progress.emit(name, pct))
        self.finished.emit()


class CameraWorker(QThread):
    frame_ready = pyqtSignal(np.ndarray, list)
    book_locked = pyqtSignal(np.ndarray, list)
    error = pyqtSignal(str)
    
    LOCK_FRAMES = 6
    HIGH_CONF = 0.72
    
    def __init__(self, camera_id: int = 0):
        super().__init__()
        self.camera_id = camera_id
        self._running = False
        self._stable_count = 0
        self._last_detections = []
        self._locked = False
    
    def run(self):
        self._running = True
        cap = cv2.VideoCapture(self.camera_id)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        if not cap.isOpened():
            self.error.emit("Cannot open camera. Check connection.")
            return
        
        svc = BackendServices.get()
        
        while self._running:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue
            
            vis_frame = frame.copy()
            detections = []
            
            if svc.book_detector:
                try:
                    det = svc.book_detector.detect_books(
                        frame, conf_threshold=self.HIGH_CONF, visualize=True
                    )
                    detections = det[0]
                    if det[1] is not None:
                        vis_frame = det[1]
                    vis_frame = self._draw_hud(vis_frame, detections)
                    if detections:
                        self._stable_count += 1
                        if self._stable_count >= self.LOCK_FRAMES and not self._locked:
                            self._locked = True
                            self.book_locked.emit(frame.copy(), detections)
                    else:
                        self._stable_count = 0
                        self._locked = False
                except Exception as e:
                    vis_frame = self._draw_hud(vis_frame, [])
            else:
                vis_frame = self._draw_hud(vis_frame, [])
            
            self.frame_ready.emit(vis_frame, detections)
            time.sleep(0.033)
        
        cap.release()
    
    def _draw_hud(self, frame: np.ndarray, detections: list) -> np.ndarray:
        h, w = frame.shape[:2]
        overlay = frame.copy()
        bracket_len = 40
        thickness = 2
        # Use blue tones that suit light theme
        color_active = (50, 120, 210) if detections else (140, 160, 190)
        color_locked = (30, 180, 100) if self._locked else color_active
        
        cv2.line(overlay, (20, 20), (20 + bracket_len, 20), color_locked, thickness)
        cv2.line(overlay, (20, 20), (20, 20 + bracket_len), color_locked, thickness)
        cv2.line(overlay, (w-20, 20), (w-20-bracket_len, 20), color_locked, thickness)
        cv2.line(overlay, (w-20, 20), (w-20, 20+bracket_len), color_locked, thickness)
        cv2.line(overlay, (20, h-20), (20+bracket_len, h-20), color_locked, thickness)
        cv2.line(overlay, (20, h-20), (20, h-20-bracket_len), color_locked, thickness)
        cv2.line(overlay, (w-20, h-20), (w-20-bracket_len, h-20), color_locked, thickness)
        cv2.line(overlay, (w-20, h-20), (w-20, h-20-bracket_len), color_locked, thickness)
        
        if self._locked:
            status = f"LOCKED  [{self._stable_count} frames]"
            text_color = (30, 160, 90)
        elif detections:
            status = f"DETECTING  [{self._stable_count}/{self.LOCK_FRAMES}]"
            text_color = (50, 120, 210)
        else:
            status = "SCANNING..."
            text_color = (120, 140, 170)
        
        cv2.putText(overlay, status, (25, h-25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, text_color, 1, cv2.LINE_AA)
        if detections:
            cv2.putText(overlay, f"{len(detections)} BOOK(S)", (w-120, h-25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 120, 210), 1, cv2.LINE_AA)
        return overlay
    
    def reset_lock(self):
        self._stable_count = 0
        self._locked = False
    
    def stop(self):
        self._running = False
        self.wait()


class ProcessWorker(QThread):
    result_ready = pyqtSignal(dict)
    log_update = pyqtSignal(str)
    
    def __init__(self, image: np.ndarray):
        super().__init__()
        self.image = image
    
    def run(self):
        self.log_update.emit("Starting full recognition pipeline...")
        svc = BackendServices.get()
        result = svc.process_book_image(self.image)
        for line in result.get("log", []):
            self.log_update.emit(line)
        self.result_ready.emit(result)


class MultiBookWorker(QThread):
    book_done = pyqtSignal(int, dict)
    all_done = pyqtSignal()
    log_update = pyqtSignal(str)
    
    def __init__(self, images: List[np.ndarray]):
        super().__init__()
        self.images = images
    
    def run(self):
        svc = BackendServices.get()
        for i, img in enumerate(self.images):
            self.log_update.emit(f"Processing image {i+1}/{len(self.images)}...")
            result = svc.process_book_image(img)
            self.book_done.emit(i, result)
        self.all_done.emit()


# ─────────────────────────────────────────────
#  RESULT CARD WIDGET
# ─────────────────────────────────────────────
class ResultCard(QFrame):
    def __init__(self, result: Dict, parent=None):
        super().__init__(parent)
        self.setObjectName("ResultPanel")
        self.setMinimumHeight(160)
        self._build(result)
    
    def _build(self, r: Dict):
        layout = QHBoxLayout(self)
        layout.setSpacing(16)
        
        cover_lbl = QLabel()
        cover_lbl.setFixedSize(80, 110)
        cover_lbl.setAlignment(Qt.AlignCenter)
        cover_lbl.setStyleSheet("""
            background: #f0f4f9;
            border: 1px solid #d0d8e8;
            border-radius: 6px;
            color: #90a0b8;
            font-size: 10px;
        """)
        cover_lbl.setText("📚\nNo Cover")
        
        if r.get("cover_path") and Path(r["cover_path"]).exists():
            self._load_cover(cover_lbl, r["cover_path"])
        elif r.get("cover_url"):
            self._load_cover_url(cover_lbl, r["cover_url"])
        
        layout.addWidget(cover_lbl)
        
        info_layout = QVBoxLayout()
        info_layout.setSpacing(4)
        
        title = QLabel(r.get("title", "Unknown Title"))
        title.setObjectName("BookTitle")
        title.setWordWrap(True)
        info_layout.addWidget(title)
        
        authors = ", ".join(r.get("authors", []) or ["Unknown Author"])
        author_lbl = QLabel(f"✍  {authors}")
        author_lbl.setObjectName("BookAuthor")
        info_layout.addWidget(author_lbl)
        
        meta_parts = []
        if r.get("publisher"):
            meta_parts.append(r["publisher"])
        if r.get("published_date"):
            meta_parts.append(r["published_date"])
        if r.get("isbn"):
            meta_parts.append(f"ISBN: {r['isbn']}")
        if r.get("rating"):
            meta_parts.append(f"⭐ {r['rating']:.1f}")
        
        if meta_parts:
            meta_lbl = QLabel("  ·  ".join(meta_parts))
            meta_lbl.setObjectName("BookMeta")
            info_layout.addWidget(meta_lbl)
        
        conf_row = QHBoxLayout()
        conf_lbl = QLabel("Confidence")
        conf_lbl.setObjectName("BookMeta")
        conf_lbl.setFixedWidth(72)
        conf_bar = QProgressBar()
        conf_bar.setMaximum(100)
        conf_bar.setValue(int(r.get("confidence", 0) * 100))
        conf_bar.setFixedHeight(8)
        conf_row.addWidget(conf_lbl)
        conf_row.addWidget(conf_bar)
        info_layout.addLayout(conf_row)
        
        if r.get("ocr_text"):
            ocr_lbl = QLabel(f'OCR: "{r["ocr_text"][:80]}{"..." if len(r.get("ocr_text","")) > 80 else ""}"')
            ocr_lbl.setObjectName("BookMeta")
            ocr_lbl.setWordWrap(True)
            info_layout.addWidget(ocr_lbl)
        
        info_layout.addStretch()
        layout.addLayout(info_layout, stretch=1)
    
    def _load_cover(self, label: QLabel, path: str):
        pix = QPixmap(path)
        if not pix.isNull():
            label.setPixmap(pix.scaled(80, 110, Qt.KeepAspectRatio, Qt.SmoothTransformation))
    
    def _load_cover_url(self, label: QLabel, url: str):
        def _fetch():
            try:
                import requests
                resp = requests.get(url, timeout=5)
                if resp.status_code == 200:
                    data = np.frombuffer(resp.content, dtype=np.uint8)
                    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
                    if img is not None:
                        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        h, w = img_rgb.shape[:2]
                        qimg = QImage(img_rgb.data, w, h, 3*w, QImage.Format_RGB888)
                        pix = QPixmap.fromImage(qimg)
                        label.setPixmap(pix.scaled(80, 110, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            except Exception:
                pass
        threading.Thread(target=_fetch, daemon=True).start()


# ─────────────────────────────────────────────
#  SPLASH / LOADING SCREEN
# ─────────────────────────────────────────────
class SplashScreen(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(540, 320)
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self._build()
    
    def _build(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(30, 30, 30, 30)
        
        frame = QFrame()
        frame.setStyleSheet("""
            QFrame {
                background: #f8f9fb;
                border: 1.5px solid #c8d2e0;
                border-radius: 16px;
            }
        """)
        inner = QVBoxLayout(frame)
        inner.setSpacing(14)
        inner.setContentsMargins(30, 30, 30, 30)
        
        title = QLabel("📚  BookLens")
        title.setStyleSheet("color:#2563c4; font-size:20px; font-weight:bold; font-family:'Consolas'; background:transparent;")
        title.setAlignment(Qt.AlignCenter)
        inner.addWidget(title)

        subtitle = QLabel("Computer Vision Pipeline for Automated Library Cataloging")
        subtitle.setStyleSheet("color:#5070a0; font-size:11px; font-family:'Consolas'; letter-spacing:1px; background:transparent;")
        subtitle.setAlignment(Qt.AlignCenter)
        inner.addWidget(subtitle)
        
        self.status_lbl = QLabel("Initializing...")
        self.status_lbl.setStyleSheet("color:#6080b0; font-size:12px; font-family:'Consolas'; background:transparent;")
        self.status_lbl.setAlignment(Qt.AlignCenter)
        inner.addWidget(self.status_lbl)
        
        self.progress = QProgressBar()
        self.progress.setMaximum(100)
        self.progress.setValue(0)
        self.progress.setFixedHeight(8)
        inner.addWidget(self.progress)
        
        sub = QLabel("Loading AI models · YOLO · OCR · CLIP · Open Library")
        sub.setStyleSheet("color:#a0b0c8; font-size:10px; font-family:'Consolas'; background:transparent;")
        sub.setAlignment(Qt.AlignCenter)
        inner.addWidget(sub)
        
        layout.addWidget(frame)
    
    def update_progress(self, name: str, pct: int):
        self.status_lbl.setText(f"Loading: {name}")
        self.progress.setValue(pct)


# ─────────────────────────────────────────────
#  HOME SCREEN  (with built-in grid background)
# ─────────────────────────────────────────────
class HomeScreen(QWidget):
    camera_clicked = pyqtSignal()
    upload_clicked = pyqtSignal()
    
    def __init__(self):
        super().__init__()
        self.setObjectName("HomeWidget")
        # Grid painted directly in paintEvent
        self._build()
    
    def paintEvent(self, event):
        """Paint the grid directly onto the home widget."""
        painter = QPainter(self)
        # White/light-grey base
        painter.fillRect(self.rect(), QColor("#f8f9fb"))
        # Grid lines
        pen = QPen(QColor("#dde1e8"))
        pen.setWidth(1)
        painter.setPen(pen)
        cell = 32
        w, h = self.width(), self.height()
        x = 0
        while x <= w:
            painter.drawLine(x, 0, x, h)
            x += cell
        y = 0
        while y <= h:
            painter.drawLine(0, y, w, y)
            y += cell
        painter.end()
    
    def _build(self):
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignCenter)
        layout.setSpacing(20)
        
        # Logo / emoji
        title_emoji = QLabel("📚")
        title_emoji.setStyleSheet("font-size: 52px; background: transparent;")
        title_emoji.setAlignment(Qt.AlignCenter)
        layout.addWidget(title_emoji)
        
        h1 = QLabel("BookLens")
        h1.setStyleSheet("""
            color: #1a2a45;
            font-size: 32px;
            font-weight: bold;
            font-family: 'Consolas', monospace;
            letter-spacing: 4px;
            background: transparent;
        """)
        h1.setAlignment(Qt.AlignCenter)
        layout.addWidget(h1)

        h2 = QLabel("Computer Vision Pipeline for Automated Library Cataloging")
        h2.setStyleSheet("""
            color: #5070a0;
            font-size: 13px;
            font-family: 'Consolas', monospace;
            letter-spacing: 1px;
            background: transparent;
        """)
        h2.setAlignment(Qt.AlignCenter)
        layout.addWidget(h2)
        
        sub = QLabel("YOLOv8  ·  TrOCR  ·  EasyOCR  ·  CLIP  ·  Open Library API")
        sub.setStyleSheet("color: #90a8c8; font-size: 11px; font-family: 'Consolas'; letter-spacing: 2px; background: transparent;")
        sub.setAlignment(Qt.AlignCenter)
        layout.addWidget(sub)
        
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet("color: #d0d8e8; margin: 10px 80px; background: transparent;")
        layout.addWidget(line)
        
        layout.addSpacing(10)
        
        btn_row = QHBoxLayout()
        btn_row.setSpacing(24)
        btn_row.setAlignment(Qt.AlignCenter)
        
        cam_btn = QPushButton()
        cam_btn.setObjectName("ModeBtn")
        cam_btn.setText(
            "🎥\n\nCAMERA MODE\n\n"
            "Auto-detects books in real-time\n"
            "High-accuracy locking\n"
            "Bounding box overlay"
        )
        cam_btn.setMinimumSize(270, 220)
        cam_btn.clicked.connect(self.camera_clicked)
        btn_row.addWidget(cam_btn)
        
        upload_btn = QPushButton()
        upload_btn.setObjectName("ModeBtn")
        upload_btn.setText(
            "🖼️\n\nIMAGE UPLOAD\n\n"
            "Single or multi-book images\n"
            "Library shelf / spine photos\n"
            "Batch processing support"
        )
        upload_btn.setMinimumSize(270, 220)
        upload_btn.clicked.connect(self.upload_clicked)
        btn_row.addWidget(upload_btn)
        
        layout.addLayout(btn_row)
        layout.addStretch()


# ─────────────────────────────────────────────
#  CAMERA SCREEN  (with grid background)
# ─────────────────────────────────────────────
class CameraScreen(QWidget):
    back_clicked = pyqtSignal()
    
    def __init__(self):
        super().__init__()
        self.worker: Optional[CameraWorker] = None
        self.proc_worker: Optional[ProcessWorker] = None
        self._processing = False
        self._build()
    
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#f8f9fb"))
        pen = QPen(QColor("#dde1e8"))
        pen.setWidth(1)
        painter.setPen(pen)
        cell = 32
        w, h = self.width(), self.height()
        x = 0
        while x <= w:
            painter.drawLine(x, 0, x, h)
            x += cell
        y = 0
        while y <= h:
            painter.drawLine(0, y, w, y)
            y += cell
        painter.end()
    
    def _build(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(16, 12, 16, 12)
        
        top = QHBoxLayout()
        back = QPushButton("← Back")
        back.setObjectName("BackBtn")
        back.clicked.connect(self._on_back)
        top.addWidget(back)
        
        hdr = QLabel("🎥  BookLens  —  Camera Cataloging Mode")
        hdr.setStyleSheet("color:#4a6090; font-size:13px; font-family:'Consolas'; background:transparent;")
        top.addWidget(hdr, stretch=1)
        
        self.status_badge = QLabel("⬤  Scanning...")
        self.status_badge.setObjectName("StatusBadge")
        top.addWidget(self.status_badge)
        
        layout.addLayout(top)
        
        splitter = QSplitter(Qt.Horizontal)
        
        cam_widget = QWidget()
        cam_widget.setStyleSheet("background: transparent;")
        cam_layout = QVBoxLayout(cam_widget)
        cam_layout.setContentsMargins(0, 0, 0, 0)
        cam_layout.setSpacing(8)
        
        self.cam_label = QLabel()
        self.cam_label.setObjectName("CameraFrame")
        self.cam_label.setMinimumSize(640, 420)
        self.cam_label.setAlignment(Qt.AlignCenter)
        self.cam_label.setText("📷\n\nCamera starting...")
        self.cam_label.setStyleSheet("""
            background: #ffffff;
            border: 1.5px solid #c8d2e0;
            border-radius: 12px;
            color: #90a0b8;
            font-size: 14px;
            font-family: 'Consolas';
        """)
        cam_layout.addWidget(self.cam_label)
        
        btn_row = QHBoxLayout()
        self.scan_btn = QPushButton("🔍  CATALOG CURRENT FRAME")
        self.scan_btn.setObjectName("ActionBtn")
        self.scan_btn.clicked.connect(self._manual_scan)
        self.reset_btn = QPushButton("↺  Reset Lock")
        self.reset_btn.setObjectName("BackBtn")
        self.reset_btn.clicked.connect(self._reset_lock)
        btn_row.addWidget(self.scan_btn)
        btn_row.addWidget(self.reset_btn)
        cam_layout.addLayout(btn_row)
        
        splitter.addWidget(cam_widget)
        
        results_widget = QWidget()
        results_widget.setStyleSheet("background: transparent;")
        results_layout = QVBoxLayout(results_widget)
        results_layout.setContentsMargins(8, 0, 0, 0)
        results_layout.setSpacing(8)
        
        results_hdr = QLabel("Catalog Results")
        results_hdr.setStyleSheet("color:#7090b8; font-size:11px; font-family:'Consolas'; letter-spacing:2px; background:transparent;")
        results_layout.addWidget(results_hdr)
        
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea{background:transparent; border:none;}")
        self.results_container = QWidget()
        self.results_container.setStyleSheet("background:transparent;")
        self.results_inner = QVBoxLayout(self.results_container)
        self.results_inner.setSpacing(8)
        self.results_inner.addStretch()
        scroll.setWidget(self.results_container)
        results_layout.addWidget(scroll, stretch=1)
        
        log_hdr = QLabel("Pipeline Log")
        log_hdr.setStyleSheet("color:#7090b8; font-size:11px; font-family:'Consolas'; letter-spacing:2px; background:transparent;")
        results_layout.addWidget(log_hdr)
        
        self.log_box = QTextEdit()
        self.log_box.setObjectName("LogPanel")
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(120)
        results_layout.addWidget(self.log_box)
        
        splitter.addWidget(results_widget)
        splitter.setSizes([680, 400])
        
        layout.addWidget(splitter)
        
        self._latest_frame: Optional[np.ndarray] = None
    
    def start_camera(self):
        self.worker = CameraWorker(camera_id=0)
        self.worker.frame_ready.connect(self._on_frame)
        self.worker.book_locked.connect(self._on_book_locked)
        self.worker.error.connect(self._on_cam_error)
        self.worker.start()
        self._log("Camera started. Waiting for book detection...")
    
    def stop_camera(self):
        if self.worker:
            self.worker.stop()
            self.worker = None
        if self.proc_worker:
            self.proc_worker.terminate()
            self.proc_worker = None
    
    def _on_frame(self, frame: np.ndarray, detections: list):
        self._latest_frame = frame
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, w, h, 3*w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(
            self.cam_label.width(), self.cam_label.height(),
            Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.cam_label.setPixmap(pix)
        
        if detections:
            self.status_badge.setText(f"⬤  {len(detections)} Book(s) Detected")
            self.status_badge.setStyleSheet("color:#2563c4; font-size:12px; padding:6px 14px; background:#eef4ff; border:1px solid #3a7bd5; border-radius:8px;")
        else:
            self.status_badge.setText("⬤  Scanning...")
            self.status_badge.setStyleSheet("color:#8090b0; font-size:12px; padding:6px 14px; background:rgba(255,255,255,0.85); border:1px solid #c8d2e0; border-radius:8px;")
    
    def _on_book_locked(self, frame: np.ndarray, detections: list):
        if self._processing:
            return
        svc = BackendServices.get()
        if not svc.ready or (svc.book_detector is None and svc.ocr_service is None):
            return
        self.status_badge.setText("⬤  LOCKED — Cataloging...")
        self.status_badge.setStyleSheet("color:#1a8a50; font-size:12px; padding:6px 14px; background:#eafff4; border:1px solid #2ab870; border-radius:8px;")
        self._process_frame(frame)
    
    def _manual_scan(self):
        if self._latest_frame is not None and not self._processing:
            self._process_frame(self._latest_frame.copy())
    
    def _process_frame(self, frame: np.ndarray):
        self._processing = True
        self.scan_btn.setEnabled(False)
        self._log("Auto-lock triggered. Running full cataloging pipeline...")
        self.proc_worker = ProcessWorker(frame)
        self.proc_worker.result_ready.connect(self._on_result)
        self.proc_worker.log_update.connect(self._log)
        self.proc_worker.finished.connect(lambda: setattr(self, '_processing', False))
        self.proc_worker.finished.connect(lambda: self.scan_btn.setEnabled(True))
        self.proc_worker.start()
    
    def _on_result(self, result: Dict):
        card = ResultCard(result)
        self.results_inner.insertWidget(self.results_inner.count() - 1, card)
        if self.worker:
            self.worker.reset_lock()
    
    def _reset_lock(self):
        if self.worker:
            self.worker.reset_lock()
        self.status_badge.setText("⬤  Scanning...")
        self._log("Lock reset — scanning resumed.")
    
    def _on_cam_error(self, msg: str):
        self.cam_label.setText(f"⚠️  Camera Error\n\n{msg}")
        self._log(f"ERROR: {msg}")
    
    def _log(self, msg: str):
        self.log_box.append(f"› {msg}")
        self.log_box.verticalScrollBar().setValue(
            self.log_box.verticalScrollBar().maximum()
        )
    
    def _on_back(self):
        self.stop_camera()
        self.back_clicked.emit()


# ─────────────────────────────────────────────
#  UPLOAD SCREEN  (with grid background)
# ─────────────────────────────────────────────
class UploadScreen(QWidget):
    back_clicked = pyqtSignal()
    
    def __init__(self):
        super().__init__()
        self._images: List[np.ndarray] = []
        self._image_paths: List[str] = []
        self._worker: Optional[MultiBookWorker] = None
        self._build()
    
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#f8f9fb"))
        pen = QPen(QColor("#dde1e8"))
        pen.setWidth(1)
        painter.setPen(pen)
        cell = 32
        w, h = self.width(), self.height()
        x = 0
        while x <= w:
            painter.drawLine(x, 0, x, h)
            x += cell
        y = 0
        while y <= h:
            painter.drawLine(0, y, w, y)
            y += cell
        painter.end()
    
    def _build(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(16, 12, 16, 12)
        
        top = QHBoxLayout()
        back = QPushButton("← Back")
        back.setObjectName("BackBtn")
        back.clicked.connect(self._on_back)
        top.addWidget(back)
        
        hdr = QLabel("🖼️  BookLens  —  Image Upload & Batch Cataloging")
        hdr.setStyleSheet("color:#4a6090; font-size:13px; font-family:'Consolas'; background:transparent;")
        top.addWidget(hdr, stretch=1)
        
        self.count_lbl = QLabel("No images")
        self.count_lbl.setObjectName("StatusBadge")
        top.addWidget(self.count_lbl)
        
        layout.addLayout(top)
        
        splitter = QSplitter(Qt.Horizontal)
        
        left = QWidget()
        left.setStyleSheet("background: transparent;")
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(10)
        
        upload_btn = QPushButton()
        upload_btn.setObjectName("UploadBtn")
        upload_btn.setText("➕  Click to Upload Book Images\n\nJPG · PNG · BMP · WEBP\nSingle book, library shelf, or spine photos")
        upload_btn.setMinimumHeight(110)
        upload_btn.clicked.connect(self._open_files)
        left_layout.addWidget(upload_btn)
        
        clear_btn = QPushButton("✕  Clear All Images")
        clear_btn.setObjectName("BackBtn")
        clear_btn.clicked.connect(self._clear_images)
        left_layout.addWidget(clear_btn)
        
        thumb_lbl = QLabel("Queued Images")
        thumb_lbl.setStyleSheet("color:#7090b8; font-size:11px; font-family:'Consolas'; letter-spacing:2px; background:transparent;")
        left_layout.addWidget(thumb_lbl)
        
        thumb_scroll = QScrollArea()
        thumb_scroll.setWidgetResizable(True)
        thumb_scroll.setStyleSheet("QScrollArea{background:transparent; border:none;}")
        self.thumb_container = QWidget()
        self.thumb_container.setStyleSheet("background:transparent;")
        self.thumb_layout = QGridLayout(self.thumb_container)
        self.thumb_layout.setSpacing(8)
        thumb_scroll.setWidget(self.thumb_container)
        left_layout.addWidget(thumb_scroll, stretch=1)
        
        self.process_btn = QPushButton("▶  CATALOG ALL BOOKS")
        self.process_btn.setObjectName("ActionBtn")
        self.process_btn.setEnabled(False)
        self.process_btn.clicked.connect(self._start_processing)
        left_layout.addWidget(self.process_btn)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximum(100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedHeight(8)
        self.progress_bar.setVisible(False)
        left_layout.addWidget(self.progress_bar)
        
        splitter.addWidget(left)
        
        right = QWidget()
        right.setStyleSheet("background: transparent;")
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(8, 0, 0, 0)
        right_layout.setSpacing(8)
        
        results_lbl = QLabel("Catalog Results")
        results_lbl.setStyleSheet("color:#7090b8; font-size:11px; font-family:'Consolas'; letter-spacing:2px; background:transparent;")
        right_layout.addWidget(results_lbl)
        
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea{background:transparent; border:none;}")
        self.results_container = QWidget()
        self.results_container.setStyleSheet("background:transparent;")
        self.results_inner = QVBoxLayout(self.results_container)
        self.results_inner.setSpacing(8)
        self.results_inner.addStretch()
        scroll.setWidget(self.results_container)
        right_layout.addWidget(scroll, stretch=1)
        
        log_lbl = QLabel("Pipeline Log")
        log_lbl.setStyleSheet("color:#7090b8; font-size:11px; font-family:'Consolas'; letter-spacing:2px; background:transparent;")
        right_layout.addWidget(log_lbl)
        
        self.log_box = QTextEdit()
        self.log_box.setObjectName("LogPanel")
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(130)
        right_layout.addWidget(self.log_box)
        
        splitter.addWidget(right)
        splitter.setSizes([460, 620])
        
        layout.addWidget(splitter)
    
    def _open_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select Book Images", "",
            "Images (*.jpg *.jpeg *.png *.bmp *.webp *.tiff)"
        )
        for path in paths:
            if path not in self._image_paths:
                img = cv2.imread(path)
                if img is not None:
                    self._images.append(img)
                    self._image_paths.append(path)
                    self._add_thumbnail(img, path)
        
        self._update_count()
        self.process_btn.setEnabled(len(self._images) > 0)
        self._log(f"Loaded {len(paths)} image(s). Total: {len(self._images)}")
    
    def _add_thumbnail(self, img: np.ndarray, path: str):
        row = (len(self._images) - 1) // 3
        col = (len(self._images) - 1) % 3
        
        card = QFrame()
        card.setObjectName("ThumbCard")
        card.setFixedSize(110, 130)
        card_layout = QVBoxLayout(card)
        card_layout.setSpacing(4)
        card_layout.setContentsMargins(4, 4, 4, 4)
        
        thumb_lbl = QLabel()
        thumb_lbl.setAlignment(Qt.AlignCenter)
        thumb_lbl.setFixedHeight(88)
        h, w = img.shape[:2]
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        qimg = QImage(img_rgb.data, w, h, 3*w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(100, 88, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        thumb_lbl.setPixmap(pix)
        card_layout.addWidget(thumb_lbl)
        
        name_lbl = QLabel(Path(path).name[:14] + ("..." if len(Path(path).name) > 14 else ""))
        name_lbl.setStyleSheet("color:#7090b0; font-size:9px; font-family:'Consolas'; background:transparent;")
        name_lbl.setAlignment(Qt.AlignCenter)
        card_layout.addWidget(name_lbl)
        
        self.thumb_layout.addWidget(card, row, col)
    
    def _clear_images(self):
        self._images.clear()
        self._image_paths.clear()
        while self.thumb_layout.count():
            item = self.thumb_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._update_count()
        self.process_btn.setEnabled(False)
        self._log("Cleared all images.")
    
    def _update_count(self):
        n = len(self._images)
        self.count_lbl.setText(f"{n} image{'s' if n != 1 else ''}" if n else "No images")
    
    def _start_processing(self):
        if not self._images:
            return
        self.process_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self._log(f"Starting cataloging pipeline for {len(self._images)} image(s)...")
        
        while self.results_inner.count() > 1:
            item = self.results_inner.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        
        self._worker = MultiBookWorker(self._images)
        self._worker.book_done.connect(self._on_book_done)
        self._worker.all_done.connect(self._on_all_done)
        self._worker.log_update.connect(self._log)
        self._worker.start()
    
    def _on_book_done(self, idx: int, result: Dict):
        card = ResultCard(result)
        self.results_inner.insertWidget(self.results_inner.count() - 1, card)
        pct = int(((idx + 1) / len(self._images)) * 100)
        self.progress_bar.setValue(pct)
    
    def _on_all_done(self):
        self.process_btn.setEnabled(True)
        self.progress_bar.setValue(100)
        self._log(f"✅ Cataloging complete — {len(self._images)} image(s) processed!")
    
    def _log(self, msg: str):
        self.log_box.append(f"› {msg}")
        self.log_box.verticalScrollBar().setValue(
            self.log_box.verticalScrollBar().maximum()
        )
    
    def _on_back(self):
        if self._worker and self._worker.isRunning():
            self._worker.terminate()
        self.back_clicked.emit()


# ─────────────────────────────────────────────
#  MAIN WINDOW
# ─────────────────────────────────────────────
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("📚 BookLens — Automated Library Cataloging")
        self.setMinimumSize(1100, 700)
        self.resize(1280, 780)
        self.setStyleSheet(LIGHT_STYLE)
        
        self.stack = QStackedWidget()
        self.stack.setStyleSheet("background: transparent;")
        self.setCentralWidget(self.stack)
        
        self.home = HomeScreen()
        self.camera = CameraScreen()
        self.upload = UploadScreen()
        
        self.stack.addWidget(self.home)
        self.stack.addWidget(self.camera)
        self.stack.addWidget(self.upload)
        
        self.home.camera_clicked.connect(self._goto_camera)
        self.home.upload_clicked.connect(self._goto_upload)
        self.camera.back_clicked.connect(self._goto_home)
        self.upload.back_clicked.connect(self._goto_home)
        
        self.status_bar = self.statusBar()
        self.status_bar.showMessage("BookLens — Loading AI services...")
        
        self._start_service_loading()
    
    def _start_service_loading(self):
        self.loader = ServiceLoader()
        self.loader.progress.connect(self._on_load_progress)
        self.loader.finished.connect(self._on_services_ready)
        self.loader.start()
    
    def _on_load_progress(self, name: str, pct: int):
        self.status_bar.showMessage(f"BookLens — Loading: {name}  [{pct}%]")
    
    def _on_services_ready(self):
        svc = BackendServices.get()
        errors = svc._load_errors
        if errors:
            self.status_bar.showMessage(
                f"⚠ BookLens ready (with warnings: {len(errors)} service(s) failed) — "
                + " | ".join(errors[:2])
            )
        else:
            self.status_bar.showMessage("✅ BookLens — All AI services loaded · Ready to catalog")
    
    def _goto_camera(self):
        self.stack.setCurrentIndex(1)
        self.camera.start_camera()
    
    def _goto_upload(self):
        self.stack.setCurrentIndex(2)
    
    def _goto_home(self):
        self.stack.setCurrentIndex(0)
    
    def closeEvent(self, event):
        self.camera.stop_camera()
        event.accept()


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────
def main():
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    
    app = QApplication(sys.argv)
    app.setApplicationName("BookLens — Automated Library Cataloging")
    
    # Light palette to match the grid theme
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(248, 249, 251))
    palette.setColor(QPalette.WindowText, QColor(26, 34, 53))
    palette.setColor(QPalette.Base, QColor(255, 255, 255))
    palette.setColor(QPalette.AlternateBase, QColor(240, 244, 250))
    palette.setColor(QPalette.Text, QColor(30, 42, 68))
    palette.setColor(QPalette.Button, QColor(238, 242, 250))
    palette.setColor(QPalette.ButtonText, QColor(26, 42, 70))
    palette.setColor(QPalette.Highlight, QColor(37, 99, 196))
    palette.setColor(QPalette.HighlightedText, QColor(255, 255, 255))
    palette.setColor(QPalette.Mid, QColor(200, 210, 228))
    palette.setColor(QPalette.Dark, QColor(160, 178, 204))
    app.setPalette(palette)
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
