"""
Enhanced Text Matching Service - FIXED VERSION
HOTFIX: Added safety checks for empty lists to prevent "max() iterable argument is empty" errors
"""

from typing import List, Dict, Tuple, Optional
import re
from difflib import SequenceMatcher
from rapidfuzz import fuzz, process
import torch
import numpy as np

from backend.config import TEXT_MATCHING
from utils.logger import setup_logger

logger = setup_logger(__name__)

# Try importing Sentence Transformers
try:
    from sentence_transformers import SentenceTransformer, util
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logger.warning("Sentence Transformers not available")

# Try importing BM25
try:
    from rank_bm25 import BM25Okapi
    BM25_AVAILABLE = True
except ImportError:
    BM25_AVAILABLE = False
    logger.warning("BM25 not available")


class EnhancedTextMatcher:
    """Advanced text matching with semantic understanding"""
    
    def __init__(
        self,
        similarity_threshold: float = None,
        max_candidates: int = None
    ):
        """Initialize enhanced text matcher"""
        self.similarity_threshold = similarity_threshold or TEXT_MATCHING["similarity_threshold"]
        self.max_candidates = max_candidates or TEXT_MATCHING["max_candidates"]
        self.min_word_length = TEXT_MATCHING["min_word_length"]
        self.fuzzy_cutoff = TEXT_MATCHING["fuzzy_match_cutoff"]
        
        self.sentence_model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._initialize_sentence_transformer()
        
        logger.info(f"Enhanced Text Matcher initialized on {self.device}")
    
    def _initialize_sentence_transformer(self):
        """Initialize Sentence Transformer model"""
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            logger.warning("Sentence Transformers not available - using fuzzy matching only")
            return
        
        try:
            config = TEXT_MATCHING["sentence_transformer"]
            logger.info(f"Loading Sentence Transformer: {config['model_name']}")
            
            self.sentence_model = SentenceTransformer(config["model_name"])
            self.sentence_model.to(self.device)
            
            logger.info("Sentence Transformer loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load Sentence Transformer: {str(e)}")
            self.sentence_model = None
    
    def semantic_similarity(self, text1: str, text2: str) -> float:
        """Calculate semantic similarity"""
        if self.sentence_model is None or not text1 or not text2:
            return 0.0
        
        try:
            embeddings = self.sentence_model.encode([text1, text2], convert_to_tensor=True)
            similarity = util.pytorch_cos_sim(embeddings[0], embeddings[1]).item()
            return float(similarity)
        except Exception as e:
            logger.error(f"Semantic similarity failed: {str(e)}")
            return 0.0
    
    def fuzzy_similarity(self, text1: str, text2: str) -> float:
        """Calculate fuzzy similarity"""
        if not text1 or not text2:
            return 0.0
        
        t1 = self._normalize_text(text1)
        t2 = self._normalize_text(text2)
        
        ratio = fuzz.ratio(t1, t2) / 100.0
        partial_ratio = fuzz.partial_ratio(t1, t2) / 100.0
        token_sort_ratio = fuzz.token_sort_ratio(t1, t2) / 100.0
        token_set_ratio = fuzz.token_set_ratio(t1, t2) / 100.0
        
        similarity = (ratio * 0.25 + partial_ratio * 0.25 + 
                     token_sort_ratio * 0.25 + token_set_ratio * 0.25)
        
        return similarity
    
    def calculate_similarity(self, text1: str, text2: str) -> float:
        """Calculate combined similarity"""
        semantic_score = 0.0
        if self.sentence_model is not None:
            semantic_score = self.semantic_similarity(text1, text2)
        
        fuzzy_score = self.fuzzy_similarity(text1, text2)
        
        if self.sentence_model is not None:
            combined = semantic_score * 0.7 + fuzzy_score * 0.3
        else:
            combined = fuzzy_score
        
        return combined
    
    def rank_candidates_bm25(self, query: str, candidates: List[str]) -> List[Tuple[str, float]]:
        """Rank candidates using BM25"""
        if not BM25_AVAILABLE or not candidates:
            return [(c, 1.0) for c in candidates]
        
        try:
            tokenized_candidates = [c.lower().split() for c in candidates]
            tokenized_query = query.lower().split()
            bm25 = BM25Okapi(tokenized_candidates)
            scores = bm25.get_scores(tokenized_query)
            ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
            
            if ranked:
                max_score = max(score for _, score in ranked)
                if max_score > 0:
                    ranked = [(c, s/max_score) for c, s in ranked]
            
            return ranked
        except Exception as e:
            logger.error(f"BM25 ranking failed: {str(e)}")
            return [(c, 1.0) for c in candidates]
    
    def rank_candidates(
        self,
        candidates: List[str],
        reference: Optional[str] = None
    ) -> List[Tuple[str, float]]:
        """
        Rank text candidates - FIXED VERSION
        SAFETY: Returns empty list if no candidates
        """
        if not candidates:
            logger.warning("No candidates to rank")
            return []
        
        scored_candidates = []
        
        for candidate in candidates:
            score = self._calculate_candidate_score(candidate, reference)
            scored_candidates.append((candidate, score))
        
        # SAFETY CHECK
        if not scored_candidates:
            return []
        
        scored_candidates.sort(key=lambda x: x[1], reverse=True)
        
        filtered = [
            (cand, score) for cand, score in scored_candidates
            if score >= self.similarity_threshold
        ]
        
        return filtered[:self.max_candidates] if filtered else scored_candidates[:self.max_candidates]
    
    def _calculate_candidate_score(
        self,
        candidate: str,
        reference: Optional[str] = None
    ) -> float:
        """Calculate comprehensive score - ALLOWS ALL CAPS"""
        if not candidate:
            return 0.0
            
        score = 0.0
        weights = {
            "length": 0.15,
            "word_count": 0.20,
            "capitalization": 0.15,
            "alphanumeric": 0.15,
            "similarity": 0.35,
        }
        
        # Length score
        length = len(candidate)
        if 10 <= length <= 80:
            score += weights["length"]
        elif 5 <= length < 10 or 80 < length <= 100:
            score += weights["length"] * 0.5
        
        # Word count score
        words = candidate.split()
        word_count = len(words)
        if 2 <= word_count <= 6:
            score += weights["word_count"]
        elif word_count == 1 or word_count == 7:
            score += weights["word_count"] * 0.5
        
        # Capitalization - ACCEPT ALL CAPS
        if self._is_title_case(candidate) or candidate.isupper():
            score += weights["capitalization"]
        elif candidate and candidate[0].isupper():
            score += weights["capitalization"] * 0.5
        
        # Alphanumeric ratio
        alpha_ratio = sum(c.isalpha() for c in candidate) / len(candidate) if candidate else 0
        if alpha_ratio >= 0.7:
            score += weights["alphanumeric"]
        elif alpha_ratio >= 0.5:
            score += weights["alphanumeric"] * 0.5
        
        # Similarity to reference
        if reference:
            similarity = self.calculate_similarity(candidate, reference)
            score += weights["similarity"] * similarity
        else:
            score += weights["similarity"] * 0.5
        
        return score
    
    @staticmethod
    def _is_title_case(text: str) -> bool:
        """Check if text is in title case"""
        words = text.split()
        if not words:
            return False
        
        small_words = {'a', 'an', 'the', 'and', 'but', 'or', 'for', 'nor', 'on', 'at', 'to', 'by', 'in', 'of'}
        
        for i, word in enumerate(words):
            if not word:
                continue
            
            if i == 0 or i == len(words) - 1:
                if not word[0].isupper():
                    return False
            elif word.lower() in small_words:
                continue
            elif not word[0].isupper():
                return False
        
        return True
    
    @staticmethod
    def _normalize_text(text: str) -> str:
        """Normalize text"""
        text = text.lower()
        text = re.sub(r'[^\w\s]', '', text)
        text = " ".join(text.split())
        return text
    
    def find_best_match(
        self,
        query: str,
        candidates: List[str],
        threshold: Optional[float] = None
    ) -> Optional[Tuple[str, float]]:
        """Find best matching candidate - FIXED"""
        if not candidates:
            return None
        
        threshold = threshold or self.similarity_threshold
        
        similarities = []
        for candidate in candidates:
            score = self.calculate_similarity(query, candidate)
            similarities.append((candidate, score))
        
        if not similarities:
            return None
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        if similarities and similarities[0][1] >= threshold:
            return similarities[0]
        
        return None
    
    def extract_title_from_text(self, text: str) -> List[str]:
        """Extract potential book titles - IMPROVED"""
        if not text:
            return []
        
        potential_titles = []
        cleaned_text = self._clean_ocr_text(text)
        
        # All-caps sequences
        caps_sequences = re.findall(r'\b[A-Z][A-Z\s]{5,100}\b', text)
        for seq in caps_sequences:
            seq = seq.strip()
            if len(seq) >= 8 and len(seq.split()) >= 2:
                potential_titles.append(seq)
        
        # Title patterns
        title_patterns = re.findall(r'\b[A-Z][a-zA-Z\s]{5,100}(?:\s+[A-Z][a-zA-Z]+){1,5}\b', text)
        for pattern in title_patterns:
            pattern = pattern.strip()
            if len(pattern) >= 8:
                potential_titles.append(pattern)
        
        # Lines
        lines = text.split('\n')
        for line in lines:
            line = line.strip()
            
            if len(line) < 5 or len(line) > 150:
                continue
            
            alpha_count = sum(c.isalpha() for c in line)
            if alpha_count < len(line) * 0.5:
                continue
            
            if any(garbage in line.lower() for garbage in ['ou00', 'ner', 'lilil']):
                continue
            
            potential_titles.append(line)
        
        # Capitalized sequences
        words = text.split()
        current_seq = []
        
        for word in words:
            word = re.sub(r'[^\w\s]', '', word)
            
            if word and (word.isupper() or (word and word[0].isupper())) and len(word) >= 2:
                current_seq.append(word)
            else:
                if len(current_seq) >= 2:
                    seq_text = ' '.join(current_seq)
                    if len(seq_text) >= 8:
                        potential_titles.append(seq_text)
                current_seq = []
        
        if len(current_seq) >= 2:
            seq_text = ' '.join(current_seq)
            if len(seq_text) >= 8:
                potential_titles.append(seq_text)
        
        # Deduplicate
        unique_titles = []
        seen_normalized = set()
        
        for title in potential_titles:
            normalized = self._normalize_text(title)
            if normalized and normalized not in seen_normalized:
                seen_normalized.add(normalized)
                unique_titles.append(title)
        
        logger.info(f"Extracted {len(unique_titles)} title candidates")
        return unique_titles
    
    def _clean_ocr_text(self, text: str) -> str:
        """Clean OCR errors"""
        text = re.sub(r'ou\d+', '', text)
        text = re.sub(r'[li]{2,}', '', text)
        text = re.sub(r'\b(ner|der|ter|ber)\b', '', text, flags=re.IGNORECASE)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def merge_similar_candidates(
        self,
        candidates: List[str],
        similarity_threshold: float = 0.80
    ) -> List[str]:
        """Merge similar candidates - IMPROVED"""
        if not candidates:
            logger.warning("No candidates to merge")
            return []
        
        # Filter garbage
        filtered = []
        for cand in candidates:
            if len(cand) < 5:
                continue
            
            alpha_ratio = sum(c.isalpha() for c in cand) / len(cand) if cand else 0
            if alpha_ratio < 0.5:
                continue
            
            if len(cand.split()) == 1 and len(cand) < 8:
                continue
            
            filtered.append(cand)
        
        if not filtered:
            logger.warning("All candidates filtered out, returning originals")
            return candidates[:5]
        
        unique_candidates = []
        
        for candidate in filtered:
            is_duplicate = False
            
            for unique in unique_candidates:
                similarity = self.fuzzy_similarity(candidate, unique)
                
                if similarity >= similarity_threshold:
                    is_duplicate = True
                    if len(candidate) > len(unique):
                        unique_candidates.remove(unique)
                        unique_candidates.append(candidate)
                    break
            
            if not is_duplicate:
                unique_candidates.append(candidate)
        
        logger.info(f"Merged {len(candidates)} to {len(unique_candidates)} unique candidates")
        return unique_candidates
    
    def generate_search_queries(
        self,
        candidates: List[str],
        max_queries: int = 5
    ) -> List[str]:
        """
        Generate search queries - FIXED VERSION
        SAFETY: Handles empty candidates properly
        """
        if not candidates:
            logger.warning("No candidates for query generation")
            return []
        
        # Rank candidates
        ranked = self.rank_candidates(candidates)
        
        # SAFETY CHECK
        if not ranked:
            logger.warning("Ranking returned no candidates, using originals")
            top_candidates = candidates[:max_queries * 2]
        else:
            top_candidates = [cand for cand, score in ranked[:max_queries * 2]]
        
        # SAFETY CHECK
        if not top_candidates:
            logger.error("No top candidates available")
            return []
        
        queries = []
        
        for candidate in top_candidates:
            queries.append(candidate)
            
            main_title = re.split(r'[:\-–—]', candidate)[0].strip()
            if main_title != candidate and len(main_title) >= 5:
                queries.append(main_title)
            
            cap_words = ' '.join([w for w in candidate.split() if w and w[0].isupper()])
            if cap_words and len(cap_words) >= 8 and cap_words not in queries:
                queries.append(cap_words)
        
        # Deduplicate
        unique_queries = []
        seen = set()
        
        for query in queries:
            query_norm = self._normalize_text(query)
            if query_norm not in seen and len(query) >= 5:
                seen.add(query_norm)
                unique_queries.append(query)
        
        # SAFETY CHECK
        if not unique_queries:
            logger.warning("No unique queries generated, using first candidate")
            if candidates:
                return [candidates[0]]
            return []
        
        unique_queries.sort(key=lambda x: (len(x.split()), len(x)), reverse=True)
        final_queries = unique_queries[:max_queries]
        
        logger.info(f"Generated {len(final_queries)} search queries")
        for i, q in enumerate(final_queries, 1):
            logger.info(f"  Query {i}: '{q}'")
        
        return final_queries


__all__ = ["EnhancedTextMatcher"]