"""
Open Library API Service - BULLETPROOF VERSION
FIXED: All max() and empty list errors
"""

import requests
import time
from typing import Dict, List, Optional, Any
from urllib.parse import urlencode

from backend.config import OPEN_LIBRARY_API, COVERS_DIR
from utils.logger import setup_logger

logger = setup_logger(__name__)


class OpenLibraryAPI:
    """Interface to Open Library API"""
    
    def __init__(self):
        """Initialize Open Library API client"""
        self.base_url = OPEN_LIBRARY_API["base_url"]
        self.search_url = self.base_url + OPEN_LIBRARY_API["search_endpoint"]
        self.books_url = self.base_url + OPEN_LIBRARY_API["books_endpoint"]
        self.covers_base = OPEN_LIBRARY_API["covers_endpoint"]
        
        self.timeout = OPEN_LIBRARY_API["timeout"]
        self.max_results = OPEN_LIBRARY_API["max_results"]
        self.retry_attempts = OPEN_LIBRARY_API["retry_attempts"]
        self.retry_delay = OPEN_LIBRARY_API["retry_delay"]
        
        logger.info("Open Library API initialized")
    
    def search_books(
        self,
        title: Optional[str] = None,
        author: Optional[str] = None,
        isbn: Optional[str] = None,
        subject: Optional[str] = None,
        limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Search for books in Open Library"""
        query_parts = []
        if title:
            query_parts.append(f"title:{title}")
        if author:
            query_parts.append(f"author:{author}")
        if isbn:
            query_parts.append(f"isbn:{isbn}")
        if subject:
            query_parts.append(f"subject:{subject}")
        
        if not query_parts:
            logger.warning("No search parameters")
            return []
        
        query = " ".join(query_parts)
        params = {
            "q": query,
            "limit": limit or self.max_results,
            "fields": ",".join([
                "key", "title", "subtitle", "author_name", "author_key",
                "first_publish_year", "publisher", "isbn", "number_of_pages_median",
                "subject", "cover_i", "edition_count", "ratings_average",
                "ratings_count", "has_fulltext"
            ])
        }
        
        logger.info(f"Searching: '{query}'")
        
        for attempt in range(self.retry_attempts):
            try:
                response = requests.get(self.search_url, params=params, timeout=self.timeout)
                response.raise_for_status()
                
                data = response.json()
                docs = data.get("docs", [])
                
                logger.info(f"Found {len(docs)} results")
                return docs
                
            except requests.RequestException as e:
                logger.warning(f"Attempt {attempt + 1} failed: {str(e)}")
                if attempt < self.retry_attempts - 1:
                    time.sleep(self.retry_delay)
                else:
                    logger.error(f"All attempts failed")
                    return []
        
        return []
    
    def search_and_match(
        self,
        queries: List[str],
        candidates: List[str]
    ) -> Optional[Dict[str, Any]]:
        """
        Search for best matching book - BULLETPROOF VERSION
        FIXED: Handles empty results safely
        """
        if not queries:
            logger.warning("No queries provided")
            return None
        
        if not candidates:
            logger.warning("No candidates provided")
            candidates = [""]  # Empty fallback
        
        all_results = []
        
        for query in queries:
            logger.info(f"Trying query: '{query}'")
            results = self.search_books(title=query, limit=5)
            
            if results:
                all_results.extend(results)
                if len(all_results) >= 3:
                    break
        
        if not all_results:
            logger.warning("No results from any query")
            return None
        
        # Score results
        scored_results = []
        for result in all_results:
            score = self._score_result(result, candidates)
            scored_results.append((result, score))
        
        # SAFETY CHECK
        if not scored_results:
            logger.error("No scored results")
            return None
        
        scored_results.sort(key=lambda x: x[1], reverse=True)
        
        best_result, best_score = scored_results[0]
        
        logger.info(f"Best match: '{best_result.get('title', 'Unknown')}' (score: {best_score:.2f})")
        
        if best_score < 0.3:
            logger.warning("Score too low")
            return None
        
        book_info = self._format_book_info(best_result)
        
        if book_info.get("cover_id"):
            cover_path = self._download_cover(book_info["cover_id"])
            if cover_path:
                book_info["cover_image_path"] = str(cover_path)
        
        return book_info
    
    def _score_result(
        self,
        result: Dict[str, Any],
        candidates: List[str]
    ) -> float:
        """
        Score result - BULLETPROOF VERSION
        FIXED: Handles empty sets safely
        """
        score = 0.0
        
        result_title = result.get("title", "").lower()
        result_author = " ".join(result.get("author_name", [])).lower()
        
        # SAFETY CHECK
        if not result_title:
            return 0.0
        
        for candidate in candidates:
            if not candidate:
                continue
            
            candidate_lower = candidate.lower()
            
            if candidate_lower == result_title:
                score += 1.0
                break
            
            if candidate_lower in result_title or result_title in candidate_lower:
                score += 0.7
                break
            
            # Word overlap - SAFE VERSION
            cand_words = set(candidate_lower.split())
            title_words = set(result_title.split())
            
            # SAFETY CHECK: Avoid empty sets
            if cand_words and title_words:
                overlap = len(cand_words & title_words)
                if overlap > 0:
                    # SAFE max() - can't be empty now
                    max_len = max(len(cand_words), len(title_words))
                    if max_len > 0:
                        score += (overlap / max_len) * 0.5
        
        if result_author:
            score += 0.1
        
        if result.get("ratings_average"):
            score += 0.1
        
        rating = result.get("ratings_average", 0)
        if rating > 4.0:
            score += 0.1
        
        editions = result.get("edition_count", 0)
        if editions > 10:
            score += 0.1
        
        return min(score, 1.0)
    
    def _format_book_info(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Convert to standardized format"""
        isbns = result.get("isbn", [])
        isbn_13 = None
        isbn_10 = None
        
        for isbn in isbns:
            if len(isbn) == 13:
                isbn_13 = isbn
            elif len(isbn) == 10:
                isbn_10 = isbn
        
        book_info = {
            "title": result.get("title", "Unknown"),
            "subtitle": result.get("subtitle"),
            "authors": result.get("author_name", []),
            "author_keys": result.get("author_key", []),
            "publisher": result.get("publisher", [None])[0] if result.get("publisher") else None,
            "published_date": str(result.get("first_publish_year", "")),
            "isbn_13": isbn_13,
            "isbn_10": isbn_10,
            "page_count": result.get("number_of_pages_median"),
            "subjects": result.get("subject", [])[:10],
            "cover_id": result.get("cover_i"),
            "edition_count": result.get("edition_count"),
            "average_rating": result.get("ratings_average"),
            "ratings_count": result.get("ratings_count"),
            "key": result.get("key"),
            "has_fulltext": result.get("has_fulltext", False),
        }
        
        if book_info["key"]:
            book_info["info_link"] = f"{self.base_url}{book_info['key']}"
            book_info["preview_link"] = f"{self.base_url}{book_info['key']}"
        
        if book_info["cover_id"]:
            book_info["thumbnail_url"] = f"{self.covers_base}/id/{book_info['cover_id']}-M.jpg"
            book_info["cover_url"] = f"{self.covers_base}/id/{book_info['cover_id']}-L.jpg"
        
        return book_info
    
    def _download_cover(self, cover_id: int) -> Optional[str]:
        """Download cover image"""
        try:
            cover_url = f"{self.covers_base}/id/{cover_id}-L.jpg"
            response = requests.get(cover_url, timeout=10)
            response.raise_for_status()
            
            cover_path = COVERS_DIR / f"cover_{cover_id}.jpg"
            with open(cover_path, "wb") as f:
                f.write(response.content)
            
            logger.info(f"Downloaded cover: {cover_path}")
            return str(cover_path)
        except Exception as e:
            logger.error(f"Cover download failed: {str(e)}")
            return None


__all__ = ["OpenLibraryAPI"]