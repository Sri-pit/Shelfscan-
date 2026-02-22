"""
🚀 ULTIMATE Book Recognition System - Streamlit Frontend
ALL MODES: Library Scan, Single Book, Upload, Camera, Manual Correction
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import time
from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.services.image_processor import UltimateImagePipeline
from backend.config import STREAMLIT_CONFIG
from utils.logger import setup_logger

logger = setup_logger(__name__)

# Page config
st.set_page_config(
    page_title=STREAMLIT_CONFIG["page_title"],
    page_icon=STREAMLIT_CONFIG["page_icon"],
    layout=STREAMLIT_CONFIG["layout"],
    initial_sidebar_state=STREAMLIT_CONFIG["initial_sidebar_state"],
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #1F77B4, #FF7F0E);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .feature-box {
        padding: 1rem;
        border-radius: 10px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        margin: 0.5rem 0;
        text-align: center;
    }
    .confidence-high { color: #28a745; font-weight: bold; }
    .confidence-medium { color: #ffc107; font-weight: bold; }
    .confidence-low { color: #dc3545; font-weight: bold; }
    .book-card {
        padding: 1rem;
        border-radius: 8px;
        background-color: #f8f9fa;
        border-left: 4px solid #1F77B4;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Session state
if "mode" not in st.session_state:
    st.session_state.mode = None
if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
if "result" not in st.session_state:
    st.session_state.result = None
if "multi_book_mode" not in st.session_state:
    st.session_state.multi_book_mode = False


@st.cache_resource
def initialize_pipeline():
    """Initialize pipeline (cached)"""
    logger.info("Initializing ULTIMATE pipeline...")
    try:
        pipeline = UltimateImagePipeline(use_gpu=False)
        return pipeline, None
    except Exception as e:
        logger.error(f"Init failed: {str(e)}")
        return None, str(e)


def display_home_screen():
    """Home screen with mode selection"""
    
    st.markdown('<div class="main-header">🚀 ULTIMATE Book Recognition</div>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">Powered by AI: YOLOv8 • CLIP • TrOCR • Open Library</p>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Feature showcase
    cols = st.columns(4)
    with cols[0]:
        st.markdown('<div class="feature-box">📚<br>Multi-Book<br>Detection</div>', unsafe_allow_html=True)
    with cols[1]:
        st.markdown('<div class="feature-box">🎨<br>Visual<br>Matching</div>', unsafe_allow_html=True)
    with cols[2]:
        st.markdown('<div class="feature-box">🔄<br>Spine<br>Rotation</div>', unsafe_allow_html=True)
    with cols[3]:
        st.markdown('<div class="feature-box">💾<br>Offline<br>Cache</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("### Choose Your Mode")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 📚 Library Scan Mode")
        st.write("Detect ALL books in a bookshelf image")
        if st.button("🔍 Start Library Scan", key="lib_btn", use_container_width=True, type="primary"):
            st.session_state.mode = "library"
            st.session_state.multi_book_mode = True
            st.rerun()
        
        st.markdown("#### 📖 Single Book Mode")
        st.write("Quick recognition of one book")
        if st.button("⚡ Single Book", key="single_btn", use_container_width=True):
            st.session_state.mode = "single"
            st.session_state.multi_book_mode = False
            st.rerun()
    
    with col2:
        st.markdown("#### 📤 Upload Image")
        st.write("Upload photo from your device")
        if st.button("📁 Upload Mode", key="upload_btn", use_container_width=True):
            st.session_state.mode = "upload"
            st.rerun()
        
        st.markdown("#### 📷 Live Camera")
        st.write("Use webcam for real-time scanning")
        if st.button("📸 Camera Mode", key="camera_btn", use_container_width=True):
            st.session_state.mode = "camera"
            st.rerun()


def display_library_scan_mode():
    """Library scan mode - bulk detection"""
    
    st.markdown("# 📚 Library Scan Mode")
    
    col1, col2 = st.columns([1, 4])
    with col1:
        if st.button("← Back"):
            st.session_state.mode = None
            st.session_state.result = None
            st.rerun()
    
    st.info("📸 Upload a photo of your bookshelf to detect ALL books at once!")
    
    uploaded_file = st.file_uploader(
        "Upload bookshelf image",
        type=["jpg", "jpeg", "png"],
        key="library_upload"
    )
    
    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption="Your Bookshelf", use_container_width=True)
        
        if st.button("🔍 Scan All Books", key="scan_all", use_container_width=True, type="primary"):
            process_image(image, multi_book=True)
        
        if st.session_state.result:
            display_multi_book_results(st.session_state.result)


def display_single_book_mode():
    """Single book mode - fast recognition"""
    
    st.markdown("# 📖 Single Book Mode")
    
    if st.button("← Back"):
        st.session_state.mode = None
        st.session_state.result = None
        st.rerun()
    
    st.info("⚡ Fast recognition of ONE book (cover or spine)")
    
    uploaded_file = st.file_uploader(
        "Upload book image",
        type=["jpg", "jpeg", "png"],
        key="single_upload"
    )
    
    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption="Book Image", width=400)
        
        if st.button("⚡ Recognize Book", use_container_width=True, type="primary"):
            process_image(image, multi_book=False)
        
        if st.session_state.result:
            display_single_book_result(st.session_state.result)


def display_upload_mode():
    """Upload mode - flexible"""
    
    st.markdown("# 📤 Upload Image Mode")
    
    col1, col2 = st.columns([1, 3])
    with col1:
        if st.button("← Back"):
            st.session_state.mode = None
            st.rerun()
    with col2:
        st.session_state.multi_book_mode = st.checkbox(
            "Multi-Book Mode",
            value=st.session_state.multi_book_mode
        )
    
    uploaded_file = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"])
    
    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, width=600)
        
        if st.button("🔍 Recognize", use_container_width=True, type="primary"):
            process_image(image, st.session_state.multi_book_mode)
        
        if st.session_state.result:
            if st.session_state.result.get("multi_book"):
                display_multi_book_results(st.session_state.result)
            else:
                display_single_book_result(st.session_state.result)


def display_camera_mode():
    """Camera mode"""
    
    st.markdown("# 📷 Camera Mode")
    
    col1, col2 = st.columns([1, 3])
    with col1:
        if st.button("← Back"):
            st.session_state.mode = None
            st.rerun()
    with col2:
        st.session_state.multi_book_mode = st.checkbox(
            "Multi-Book Mode",
            value=st.session_state.multi_book_mode
        )
    
    camera_image = st.camera_input("Show book(s) to camera")
    
    if camera_image:
        image = Image.open(camera_image)
        
        if st.button("🔍 Recognize", use_container_width=True, type="primary"):
            process_image(image, st.session_state.multi_book_mode)
        
        if st.session_state.result:
            if st.session_state.result.get("multi_book"):
                display_multi_book_results(st.session_state.result)
            else:
                display_single_book_result(st.session_state.result)


def process_image(pil_image: Image.Image, multi_book: bool = False):
    """Process image through pipeline"""
    
    if st.session_state.pipeline is None:
        st.error("❌ Pipeline not initialized")
        return
    
    # Convert to OpenCV
    image_np = np.array(pil_image)
    if len(image_np.shape) == 2:
        image_cv = cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)
    elif image_np.shape[2] == 3:
        image_cv = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    else:
        image_cv = cv2.cvtColor(image_np, cv2.COLOR_RGBA2BGR)
    
    # Process
    with st.spinner("🔄 Processing..."):
        progress = st.progress(0)
        status = st.empty()
        
        status.text("🔍 Detecting books...")
        progress.progress(25)
        time.sleep(0.3)
        
        status.text("📝 Extracting text...")
        progress.progress(50)
        
        result = st.session_state.pipeline.process_image(image_cv, multi_book=multi_book)
        
        status.text("🌐 Searching database...")
        progress.progress(75)
        time.sleep(0.3)
        
        progress.progress(100)
        status.text("✅ Complete!")
        time.sleep(0.5)
        progress.empty()
        status.empty()
    
    st.session_state.result = result


def display_confidence_badge(confidence: float) -> str:
    """Get confidence badge HTML"""
    if confidence >= 0.8:
        return f'<span class="confidence-high">⭐ {confidence:.0%} High</span>'
    elif confidence >= 0.6:
        return f'<span class="confidence-medium">⚠️ {confidence:.0%} Medium</span>'
    else:
        return f'<span class="confidence-low">❌ {confidence:.0%} Low</span>'


def display_single_book_result(result: dict):
    """Display single book result"""
    
    st.markdown("---")
    st.markdown("## 📊 Recognition Results")
    
    st.info(f"⏱️ Processing time: **{result['processing_time']:.2f}s**")
    
    if result["success"]:
        book_info = result["book_info"]
        confidence = result.get("confidence", 0.0)
        
        st.success("✅ Book recognized!")
        st.markdown(display_confidence_badge(confidence), unsafe_allow_html=True)
        
        # Display book
        col1, col2 = st.columns([1, 2])
        
        with col1:
            if book_info.get("thumbnail_url"):
                st.image(book_info["thumbnail_url"], width=200)
        
        with col2:
            st.markdown(f"### {book_info['title']}")
            if book_info.get("subtitle"):
                st.markdown(f"*{book_info['subtitle']}*")
            if book_info.get("authors"):
                st.write(f"**By:** {', '.join(book_info['authors'])}")
            if book_info.get("published_date"):
                st.write(f"**Published:** {book_info['published_date']}")
            if book_info.get("average_rating"):
                st.write(f"⭐ **Rating:** {book_info['average_rating']}/5.0")
        
        # Confidence signals
        if "signals" in result:
            with st.expander("📊 Confidence Breakdown"):
                for signal in result["signals"]:
                    st.write(f"**{signal.name}:** {signal.score:.1%}")
                    st.progress(signal.score)
        
        # More details
        with st.expander("📖 More Information"):
            if book_info.get("subjects"):
                st.write(f"**Subjects:** {', '.join(book_info['subjects'][:5])}")
            if book_info.get("page_count"):
                st.write(f"**Pages:** {book_info['page_count']}")
            if book_info.get("publisher"):
                st.write(f"**Publisher:** {book_info['publisher']}")
            if book_info.get("info_link"):
                st.markdown(f"[📚 View on Open Library]({book_info['info_link']})")
    else:
        st.error(f"❌ Recognition failed: {result.get('error', 'Unknown error')}")
        
        # Show debug info
        with st.expander("🔍 Debug Information"):
            if result.get("ocr_text"):
                st.write("**OCR Text:**")
                st.text(result["ocr_text"])
            if result.get("candidates"):
                st.write("**Title Candidates:**")
                for cand in result["candidates"]:
                    st.write(f"- {cand}")


def display_multi_book_results(result: dict):
    """Display multi-book results"""
    
    st.markdown("---")
    st.markdown("## 📚 Library Scan Results")
    
    total = result.get("total_books", 0)
    success = result.get("successful_books", 0)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Books Detected", total)
    with col2:
        st.metric("Successfully Matched", success)
    with col3:
        st.metric("Success Rate", f"{(success/total*100):.0f}%" if total > 0 else "0%")
    
    # Annotated image
    if "annotated_image" in result:
        st.markdown("### 🎯 Detected Books")
        annotated_rgb = cv2.cvtColor(result["annotated_image"], cv2.COLOR_BGR2RGB)
        st.image(annotated_rgb, use_container_width=True)
    
    # Individual books
    st.markdown("### 📖 Individual Results")
    
    books = result.get("books", [])
    
    # Export option
    if success > 0:
        if st.button("📥 Export to CSV"):
            export_data = []
            for book in books:
                if book["success"]:
                    info = book["book_info"]
                    export_data.append({
                        "ID": book["book_id"],
                        "Title": info.get("title", ""),
                        "Author": ", ".join(info.get("authors", [])),
                        "Publisher": info.get("publisher", ""),
                        "Year": info.get("published_date", ""),
                        "ISBN": info.get("isbn_13", ""),
                        "Confidence": f"{book.get('confidence', 0):.0%}"
                    })
            
            df = pd.DataFrame(export_data)
            csv = df.to_csv(index=False)
            st.download_button(
                "📥 Download CSV",
                csv,
                "library_scan.csv",
                "text/csv"
            )
    
    # Display each book
    for book in books:
        with st.expander(f"📚 Book #{book['book_id']}" + (" ✅" if book["success"] else " ❌"), expanded=book["success"]):
            if book["success"]:
                info = book["book_info"]
                conf = book.get("confidence", 0.0)
                
                col1, col2 = st.columns([1, 3])
                with col1:
                    if info.get("thumbnail_url"):
                        st.image(info["thumbnail_url"], width=120)
                
                with col2:
                    st.markdown(f"**{info['title']}**")
                    if info.get("authors"):
                        st.write(f"*by {', '.join(info['authors'])}*")
                    st.markdown(display_confidence_badge(conf), unsafe_allow_html=True)
            else:
                st.error(f"Error: {book.get('error', 'Unknown')}")
                if book.get("ocr_text"):
                    st.text(f"OCR: {book['ocr_text'][:100]}")


def display_sidebar():
    """Sidebar with info and stats"""
    
    with st.sidebar:
        st.markdown("## 🚀 ULTIMATE System")
        
        # Initialize pipeline
        if st.session_state.pipeline is None:
            with st.spinner("Loading AI models..."):
                pipeline, error = initialize_pipeline()
                if pipeline:
                    st.session_state.pipeline = pipeline
                    st.success("✅ System Ready")
                else:
                    st.error(f"❌ Init failed: {error}")
        else:
            st.success("✅ System Active")
        
        st.markdown("---")
        
        # Mode indicator
        if st.session_state.mode:
            mode_names = {
                "library": "📚 Library Scan",
                "single": "📖 Single Book",
                "upload": "📤 Upload",
                "camera": "📷 Camera"
            }
            st.info(f"**Mode:** {mode_names.get(st.session_state.mode, 'Unknown')}")
        
        st.markdown("---")
        
        # Features
        st.markdown("### ✨ Features")
        st.write("✅ Multi-book detection")
        st.write("✅ Visual similarity (CLIP)")
        st.write("✅ Spine rotation OCR")
        st.write("✅ Confidence voting")
        st.write("✅ Open Library API")
        st.write("✅ Local cache/offline")
        
        st.markdown("---")
        
        # Stats
        if st.session_state.pipeline:
            with st.expander("📊 Cache Statistics"):
                try:
                    stats = st.session_state.pipeline.get_cache_statistics()
                    st.write(f"**Cached Books:** {stats.get('total_books', 0)}")
                    st.write(f"**OCR Cache:** {stats.get('ocr_cache_size', 0)}")
                    st.write(f"**Corrections:** {stats.get('corrections_count', 0)}")
                except:
                    st.write("No statistics available")


def main():
    """Main app"""
    
    display_sidebar()
    
    if st.session_state.mode is None:
        display_home_screen()
    elif st.session_state.mode == "library":
        display_library_scan_mode()
    elif st.session_state.mode == "single":
        display_single_book_mode()
    elif st.session_state.mode == "upload":
        display_upload_mode()
    elif st.session_state.mode == "camera":
        display_camera_mode()


if __name__ == "__main__":
    main()