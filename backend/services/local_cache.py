"""
Local Knowledge Base - Personal Library Database
Enables: Offline mode, faster recognition, learning from corrections
"""

import sqlite3
import json
import numpy as np
from typing import Dict, List, Optional, Any
from pathlib import Path
from datetime import datetime, timedelta

from backend.config import LOCAL_CACHE, LIBRARY_DB
from utils.logger import setup_logger

logger = setup_logger(__name__)


class LocalCache:
    """
    Local knowledge base for book recognition
    
    Features:
    - Store recognized books
    - Cache OCR results
    - Cache API results
    - Cache visual embeddings
    - Enable offline mode
    - Learn from user corrections
    - Personal library tracking
    """
    
    def __init__(self):
        """Initialize local cache database"""
        
        self.enabled = LOCAL_CACHE["enabled"]
        
        if not self.enabled:
            logger.info("Local cache disabled")
            return
        
        self.db_path = LOCAL_CACHE["database_path"]
        self.cache_embeddings = LOCAL_CACHE["cache_embeddings"]
        self.cache_ocr = LOCAL_CACHE["cache_ocr_results"]
        self.cache_api = LOCAL_CACHE["cache_api_results"]
        self.cache_days = LOCAL_CACHE["cache_duration_days"]
        self.offline_mode = LOCAL_CACHE["enable_offline_mode"]
        
        # Initialize database
        self._init_database()
        
        logger.info(f"✅ Local cache initialized at {self.db_path}")
    
    def _init_database(self):
        """Create database tables if they don't exist"""
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Books table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS books (
                book_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                subtitle TEXT,
                authors TEXT,
                publisher TEXT,
                published_date TEXT,
                isbn_13 TEXT,
                isbn_10 TEXT,
                page_count INTEGER,
                subjects TEXT,
                description TEXT,
                thumbnail_url TEXT,
                average_rating REAL,
                ratings_count INTEGER,
                metadata JSON,
                first_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                times_seen INTEGER DEFAULT 1
            )
        ''')
        
        # OCR cache table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS ocr_cache (
                image_hash TEXT PRIMARY KEY,
                ocr_text TEXT,
                extraction_method TEXT,
                confidence REAL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # API cache table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS api_cache (
                query_hash TEXT PRIMARY KEY,
                response JSON,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Embeddings table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS embeddings (
                book_id TEXT PRIMARY KEY,
                embedding BLOB,
                embedding_type TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (book_id) REFERENCES books(book_id)
            )
        ''')
        
        # User corrections table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS corrections (
                correction_id INTEGER PRIMARY KEY AUTOINCREMENT,
                original_text TEXT,
                corrected_title TEXT,
                book_id TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # User library table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS user_library (
                book_id TEXT PRIMARY KEY,
                added_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                notes TEXT,
                shelf TEXT,
                tags TEXT,
                FOREIGN KEY (book_id) REFERENCES books(book_id)
            )
        ''')
        
        conn.commit()
        conn.close()
        
        logger.debug("Database tables initialized")
    
    def add_book(self, book_info: Dict[str, Any]) -> str:
        """
        Add or update book in cache
        
        Args:
            book_info: Book information dictionary
            
        Returns:
            Book ID
        """
        if not self.enabled:
            return ""
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Generate book ID (use ISBN if available, otherwise hash of title+author)
        book_id = (
            book_info.get("isbn_13") or 
            book_info.get("isbn_10") or
            f"{book_info.get('title', '')}_{book_info.get('authors', [''])[0]}"
        )
        
        # Check if exists
        cursor.execute("SELECT times_seen FROM books WHERE book_id = ?", (book_id,))
        existing = cursor.fetchone()
        
        if existing:
            # Update existing
            cursor.execute('''
                UPDATE books 
                SET last_seen = CURRENT_TIMESTAMP,
                    times_seen = times_seen + 1
                WHERE book_id = ?
            ''', (book_id,))
            logger.debug(f"Updated book cache: {book_id}")
        else:
            # Insert new
            cursor.execute('''
                INSERT INTO books (
                    book_id, title, subtitle, authors, publisher, 
                    published_date, isbn_13, isbn_10, page_count, 
                    subjects, description, thumbnail_url, 
                    average_rating, ratings_count, metadata
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                book_id,
                book_info.get("title"),
                book_info.get("subtitle"),
                json.dumps(book_info.get("authors", [])),
                book_info.get("publisher"),
                book_info.get("published_date"),
                book_info.get("isbn_13"),
                book_info.get("isbn_10"),
                book_info.get("page_count"),
                json.dumps(book_info.get("subjects", [])),
                book_info.get("description"),
                book_info.get("thumbnail_url"),
                book_info.get("average_rating"),
                book_info.get("ratings_count"),
                json.dumps(book_info)
            ))
            logger.info(f"✅ Cached new book: {book_info.get('title')}")
        
        conn.commit()
        conn.close()
        
        return book_id
    
    def get_book(self, book_id: str) -> Optional[Dict[str, Any]]:
        """
        Get book from cache
        
        Args:
            book_id: Book identifier
            
        Returns:
            Book information or None
        """
        if not self.enabled:
            return None
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT metadata FROM books WHERE book_id = ?", (book_id,))
        result = cursor.fetchone()
        
        conn.close()
        
        if result:
            return json.loads(result[0])
        
        return None
    
    def search_cached_books(
        self,
        query: str,
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Search cached books by title/author
        
        Args:
            query: Search query
            limit: Max results
            
        Returns:
            List of matching books
        """
        if not self.enabled:
            return []
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        query_lower = f"%{query.lower()}%"
        
        cursor.execute('''
            SELECT metadata FROM books
            WHERE LOWER(title) LIKE ? OR LOWER(authors) LIKE ?
            ORDER BY times_seen DESC, last_seen DESC
            LIMIT ?
        ''', (query_lower, query_lower, limit))
        
        results = cursor.fetchall()
        conn.close()
        
        books = [json.loads(row[0]) for row in results]
        
        if books:
            logger.info(f"Found {len(books)} cached books for '{query}'")
        
        return books
    
    def cache_ocr_result(
        self,
        image_hash: str,
        ocr_text: str,
        method: str = "ensemble",
        confidence: float = 0.0
    ):
        """
        Cache OCR result for an image
        
        Args:
            image_hash: Hash of the image
            ocr_text: Extracted text
            method: OCR method used
            confidence: OCR confidence
        """
        if not self.enabled or not self.cache_ocr:
            return
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT OR REPLACE INTO ocr_cache (image_hash, ocr_text, extraction_method, confidence)
            VALUES (?, ?, ?, ?)
        ''', (image_hash, ocr_text, method, confidence))
        
        conn.commit()
        conn.close()
    
    def get_cached_ocr(self, image_hash: str) -> Optional[str]:
        """
        Get cached OCR result
        
        Args:
            image_hash: Hash of the image
            
        Returns:
            Cached OCR text or None
        """
        if not self.enabled or not self.cache_ocr:
            return None
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT ocr_text FROM ocr_cache WHERE image_hash = ?", (image_hash,))
        result = cursor.fetchone()
        
        conn.close()
        
        if result:
            logger.debug("Using cached OCR result")
            return result[0]
        
        return None
    
    def add_user_correction(
        self,
        original_text: str,
        corrected_title: str,
        book_id: str
    ):
        """
        Store user correction for learning
        
        Args:
            original_text: Original OCR text
            corrected_title: User's correction
            book_id: Correct book ID
        """
        if not self.enabled:
            return
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO corrections (original_text, corrected_title, book_id)
            VALUES (?, ?, ?)
        ''', (original_text, corrected_title, book_id))
        
        conn.commit()
        conn.close()
        
        logger.info(f"✅ Stored correction: '{original_text}' → '{corrected_title}'")
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get cache statistics
        
        Returns:
            Statistics dictionary
        """
        if not self.enabled:
            return {}
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        stats = {}
        
        # Total books
        cursor.execute("SELECT COUNT(*) FROM books")
        stats["total_books"] = cursor.fetchone()[0]
        
        # Most seen books
        cursor.execute('''
            SELECT title, times_seen FROM books
            ORDER BY times_seen DESC LIMIT 5
        ''')
        stats["most_seen"] = cursor.fetchall()
        
        # Recent books
        cursor.execute('''
            SELECT title, last_seen FROM books
            ORDER BY last_seen DESC LIMIT 5
        ''')
        stats["recent"] = cursor.fetchall()
        
        # Cache sizes
        cursor.execute("SELECT COUNT(*) FROM ocr_cache")
        stats["ocr_cache_size"] = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM corrections")
        stats["corrections_count"] = cursor.fetchone()[0]
        
        conn.close()
        
        return stats
    
    def cleanup_old_cache(self):
        """Remove cache entries older than configured duration"""
        if not self.enabled:
            return
        
        cutoff_date = datetime.now() - timedelta(days=self.cache_days)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Clean OCR cache
        cursor.execute("DELETE FROM ocr_cache WHERE timestamp < ?", (cutoff_date,))
        ocr_deleted = cursor.rowcount
        
        # Clean API cache
        cursor.execute("DELETE FROM api_cache WHERE timestamp < ?", (cutoff_date,))
        api_deleted = cursor.rowcount
        
        conn.commit()
        conn.close()
        
        if ocr_deleted or api_deleted:
            logger.info(f"Cleaned cache: {ocr_deleted} OCR, {api_deleted} API entries")


__all__ = ["LocalCache"]