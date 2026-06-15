"""
Closed frequent pattern mining.

A pattern X is *closed* if there is no super-pattern Y ⊃ X with the
same support as X.  Closed patterns provide a compact, lossless
representation of the frequent pattern space.
"""

import logging
from typing import Dict, List, Set, Tuple

from pattern_mining.fp_growth import FPGrowthMiner

logger = logging.getLogger(__name__)


class ClosedPatternMiner:
    """
    Derives closed frequent patterns from the complete set of
    frequent itemsets produced by FP-Growth.
    """

    def __init__(self, frequent_patterns: Dict[frozenset, int]) -> None:
        """
        Args:
            frequent_patterns: Output of FPGrowthMiner.mine().
        """
        self.frequent_patterns = frequent_patterns
        self.closed_patterns: Dict[frozenset, int] = {}

    def mine(self) -> Dict[frozenset, int]:
        """
        Identify closed frequent patterns.

        Algorithm:
            For each frequent pattern P with support S:
                P is closed iff no super-pattern Q ⊃ P exists with support S.

        Returns:
            Dictionary mapping closed pattern → support count.
        """
        self.closed_patterns = {}

        # Group patterns by support for efficient lookup
        support_groups: Dict[int, List[frozenset]] = {}
        for pattern, support in self.frequent_patterns.items():
            support_groups.setdefault(support, []).append(pattern)

        for pattern, support in self.frequent_patterns.items():
            is_closed = True

            # Check all patterns with the same support
            same_support_patterns = support_groups.get(support, [])
            for other in same_support_patterns:
                if other != pattern and other > pattern:  # proper superset
                    is_closed = False
                    break

            if is_closed:
                self.closed_patterns[pattern] = support

        logger.info(
            "Found %d closed patterns out of %d frequent patterns",
            len(self.closed_patterns),
            len(self.frequent_patterns),
        )
        return self.closed_patterns

    @staticmethod
    def save_patterns(
        patterns: Dict[frozenset, int],
        output_path,
    ) -> None:
        """Persist closed patterns to CSV."""
        FPGrowthMiner.save_patterns(patterns, output_path)

    @staticmethod
    def format_output(patterns: Dict[frozenset, int]) -> List[str]:
        """Format as 'support [items]' lines."""
        return FPGrowthMiner.format_pattern_output(patterns)
