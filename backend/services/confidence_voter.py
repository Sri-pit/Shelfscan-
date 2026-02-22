"""
Confidence Voting System
Multi-signal verification to prevent garbage results
ENSURES: All signals must agree before showing results
"""

import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass

from backend.config import CONFIDENCE_SYSTEM
from utils.logger import setup_logger

logger = setup_logger(__name__)


@dataclass
class ConfidenceSignal:
    """Individual confidence signal"""
    name: str
    score: float  # 0-1
    weight: float  # 0-1
    details: str


class ConfidenceVoter:
    """
    Multi-signal confidence voting system
    
    Prevents garbage results by requiring agreement from:
    1. OCR quality (clean text extraction)
    2. Visual similarity (image matches title)
    3. Text matching (fuzzy title match)
    4. API confidence (ranking in search results)
    
    ONLY shows results when ALL signals somewhat agree!
    """
    
    def __init__(self):
        """Initialize confidence voter"""
        
        self.enabled = CONFIDENCE_SYSTEM["enabled"]
        self.min_confidence = CONFIDENCE_SYSTEM["min_overall_confidence"]
        self.require_agreement = CONFIDENCE_SYSTEM["require_agreement"]
        self.show_top_n = CONFIDENCE_SYSTEM["show_top_n_matches"]
        
        # Signal weights
        self.weights = CONFIDENCE_SYSTEM["weights"]
        
        logger.info(f"Confidence Voter initialized (min_confidence={self.min_confidence})")
    
    def calculate_ocr_quality(self, ocr_text: str) -> float:
        """
        Score OCR text quality
        
        Args:
            ocr_text: Extracted OCR text
            
        Returns:
            Quality score (0-1)
        """
        if not ocr_text:
            return 0.0
        
        score = 0.0
        
        # Length score
        length = len(ocr_text.strip())
        if 10 <= length <= 100:
            score += 0.3
        elif 5 <= length < 10:
            score += 0.15
        elif length > 100:
            score += 0.2
        
        # Alphabetic ratio
        alpha_ratio = sum(c.isalpha() for c in ocr_text) / len(ocr_text)
        score += alpha_ratio * 0.3
        
        # Word count
        words = ocr_text.split()
        word_count = len(words)
        if 2 <= word_count <= 10:
            score += 0.2
        elif word_count == 1:
            score += 0.05
        
        # Penalize garbage characters
        garbage_chars = sum(1 for c in ocr_text if not c.isalnum() and not c.isspace())
        garbage_ratio = garbage_chars / len(ocr_text) if ocr_text else 0
        score -= garbage_ratio * 0.2
        
        # Bonus for capitalization (book titles)
        if any(word[0].isupper() for word in words if word):
            score += 0.2
        
        return max(0.0, min(1.0, score))
    
    def calculate_text_match_score(
        self,
        ocr_text: str,
        matched_title: str
    ) -> float:
        """
        Score how well OCR matches the found title
        
        Args:
            ocr_text: Extracted OCR text
            matched_title: Title from API
            
        Returns:
            Match score (0-1)
        """
        if not ocr_text or not matched_title:
            return 0.0
        
        ocr_lower = ocr_text.lower()
        title_lower = matched_title.lower()
        
        # Exact match
        if ocr_lower == title_lower:
            return 1.0
        
        # Substring match
        if ocr_lower in title_lower or title_lower in ocr_lower:
            return 0.8
        
        # Word overlap
        ocr_words = set(ocr_lower.split())
        title_words = set(title_lower.split())
        
        if not ocr_words or not title_words:
            return 0.0
        
        overlap = len(ocr_words & title_words)
        union = len(ocr_words | title_words)
        
        jaccard = overlap / union if union > 0 else 0
        
        return jaccard * 0.7
    
    def calculate_api_confidence(
        self,
        result_rank: int,
        total_results: int,
        has_rating: bool = False,
        rating: float = 0.0
    ) -> float:
        """
        Score API result confidence
        
        Args:
            result_rank: Position in search results (1-based)
            total_results: Total number of results
            has_rating: Whether book has ratings
            rating: Average rating
            
        Returns:
            API confidence score (0-1)
        """
        if total_results == 0:
            return 0.0
        
        # Rank score (first result = best)
        rank_score = 1.0 - ((result_rank - 1) / max(total_results, 1))
        rank_score = rank_score * 0.6
        
        # Rating bonus
        rating_score = 0.0
        if has_rating:
            rating_score = 0.2
            if rating >= 4.0:
                rating_score += 0.2
        
        return rank_score + rating_score
    
    def vote(
        self,
        ocr_text: str,
        matched_title: str,
        visual_similarity: Optional[float] = None,
        result_rank: int = 1,
        total_results: int = 1,
        has_rating: bool = False,
        rating: float = 0.0
    ) -> Tuple[float, List[ConfidenceSignal], bool]:
        """
        Calculate overall confidence with multi-signal voting
        
        Args:
            ocr_text: Extracted OCR text
            matched_title: Matched book title
            visual_similarity: Visual match score (optional)
            result_rank: API result ranking
            total_results: Total API results
            has_rating: Book has ratings
            rating: Average rating
            
        Returns:
            Tuple of (overall_confidence, signals, should_show)
        """
        signals = []
        
        # Signal 1: OCR Quality
        ocr_quality = self.calculate_ocr_quality(ocr_text)
        signals.append(ConfidenceSignal(
            name="OCR Quality",
            score=ocr_quality,
            weight=self.weights["ocr_quality"],
            details=f"Text: '{ocr_text[:50]}...'" if len(ocr_text) > 50 else f"Text: '{ocr_text}'"
        ))
        
        # Signal 2: Visual Similarity
        if visual_similarity is not None:
            signals.append(ConfidenceSignal(
                name="Visual Similarity",
                score=visual_similarity,
                weight=self.weights["visual_similarity"],
                details=f"CLIP match: {visual_similarity:.2f}"
            ))
        else:
            # If no visual matching, redistribute weight
            visual_weight = self.weights["visual_similarity"]
            self.weights["text_match"] += visual_weight / 2
            self.weights["ocr_quality"] += visual_weight / 2
        
        # Signal 3: Text Match
        text_match = self.calculate_text_match_score(ocr_text, matched_title)
        signals.append(ConfidenceSignal(
            name="Text Match",
            score=text_match,
            weight=self.weights["text_match"],
            details=f"'{matched_title}' vs OCR"
        ))
        
        # Signal 4: API Confidence
        api_conf = self.calculate_api_confidence(
            result_rank, total_results, has_rating, rating
        )
        signals.append(ConfidenceSignal(
            name="API Confidence",
            score=api_conf,
            weight=self.weights["api_confidence"],
            details=f"Rank {result_rank}/{total_results}"
        ))
        
        # Calculate weighted average
        total_weight = sum(s.weight for s in signals)
        overall_confidence = sum(s.score * s.weight for s in signals) / total_weight
        
        # Check for agreement (no signal can be too low)
        agreement = True
        if self.require_agreement:
            min_acceptable = 0.3  # Each signal must be at least 0.3
            for signal in signals:
                if signal.score < min_acceptable:
                    logger.warning(f"Signal '{signal.name}' too low: {signal.score:.2f}")
                    agreement = False
        
        # Should we show this result?
        should_show = (
            overall_confidence >= self.min_confidence and
            (agreement or not self.require_agreement)
        )
        
        # Log voting results
        logger.info("=" * 60)
        logger.info("CONFIDENCE VOTING:")
        for signal in signals:
            logger.info(f"  {signal.name}: {signal.score:.3f} (weight: {signal.weight:.2f})")
        logger.info(f"  Overall: {overall_confidence:.3f}")
        logger.info(f"  Agreement: {'✅ YES' if agreement else '❌ NO'}")
        logger.info(f"  Show Result: {'✅ YES' if should_show else '❌ NO'}")
        logger.info("=" * 60)
        
        return overall_confidence, signals, should_show
    
    def rank_candidates(
        self,
        candidates: List[Dict[str, Any]],
        ocr_text: str,
        query_image: Optional[Any] = None
    ) -> List[Tuple[Dict, float, bool]]:
        """
        Rank and filter multiple candidates
        
        Args:
            candidates: List of candidate books
            ocr_text: Extracted OCR text
            query_image: Original book image (for visual matching)
            
        Returns:
            List of (candidate, confidence, should_show) tuples, sorted by confidence
        """
        ranked = []
        
        for i, candidate in enumerate(candidates):
            # Get visual similarity if available
            visual_sim = candidate.get("visual_similarity")
            
            # Calculate confidence
            overall_conf, signals, should_show = self.vote(
                ocr_text=ocr_text,
                matched_title=candidate.get("title", ""),
                visual_similarity=visual_sim,
                result_rank=i + 1,
                total_results=len(candidates),
                has_rating=candidate.get("average_rating") is not None,
                rating=candidate.get("average_rating", 0.0)
            )
            
            # Store results
            candidate["confidence"] = overall_conf
            candidate["confidence_signals"] = signals
            candidate["should_show"] = should_show
            
            ranked.append((candidate, overall_conf, should_show))
        
        # Sort by confidence
        ranked.sort(key=lambda x: x[1], reverse=True)
        
        # Limit to top N
        return ranked[:self.show_top_n]
    
    def format_confidence_display(
        self,
        confidence: float,
        signals: List[ConfidenceSignal]
    ) -> str:
        """
        Format confidence information for display
        
        Args:
            confidence: Overall confidence
            signals: List of confidence signals
            
        Returns:
            Formatted string for display
        """
        lines = [
            f"Overall Confidence: {confidence:.1%}",
            "",
            "Signal Breakdown:"
        ]
        
        for signal in signals:
            bar_length = int(signal.score * 20)
            bar = "█" * bar_length + "░" * (20 - bar_length)
            lines.append(f"  {signal.name:20s} {bar} {signal.score:.1%}")
        
        return "\n".join(lines)


__all__ = ["ConfidenceVoter", "ConfidenceSignal"]