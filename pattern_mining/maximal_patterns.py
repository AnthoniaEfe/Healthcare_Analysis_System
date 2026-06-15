"""
Maximal frequent pattern mining.

A pattern X is *maximal* if X is frequent and no super-pattern of X
is frequent.  Maximal patterns form the most compact representation
(but may lose some sub-pattern information).
"""

import logging
from typing import Dict, List

from pattern_mining.fp_growth import FPGrowthMiner

logger = logging.getLogger(__name__)


class MaximalPatternMiner:
    """
    Derives maximal frequent patterns from the frequent itemset collection.

    A pattern is maximal iff it has no frequent proper superset.
    """

    def __init__(self, frequent_patterns: Dict[frozenset, int]) -> None:
        """
        Args:
            frequent_patterns: Output of FPGrowthMiner.mine().
        """
        self.frequent_patterns = frequent_patterns
        self.maximal_patterns: Dict[frozenset, int] = {}

    def mine(self) -> Dict[frozenset, int]:
        """
        Identify maximal frequent patterns.

        Algorithm:
            For each frequent pattern P:
                P is maximal iff no super-pattern Q ⊃ P is frequent
                (regardless of support).

        Returns:
            Dictionary mapping maximal pattern → support count.
        """
        self.maximal_patterns = {}
        all_patterns = list(self.frequent_patterns.keys())

        for pattern, support in self.frequent_patterns.items():
            is_maximal = True
            for other in all_patterns:
                if other != pattern and other > pattern:  # proper superset
                    is_maximal = False
                    break

            if is_maximal:
                self.maximal_patterns[pattern] = support

        logger.info(
            "Found %d maximal patterns out of %d frequent patterns",
            len(self.maximal_patterns),
            len(self.frequent_patterns),
        )
        return self.maximal_patterns

    @staticmethod
    def save_patterns(
        patterns: Dict[frozenset, int],
        output_path,
    ) -> None:
        """Persist maximal patterns to CSV."""
        FPGrowthMiner.save_patterns(patterns, output_path)

    @staticmethod
    def format_output(patterns: Dict[frozenset, int]) -> List[str]:
        """Format as 'support [items]' lines."""
        return FPGrowthMiner.format_pattern_output(patterns)
