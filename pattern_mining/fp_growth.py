"""
FP-Growth algorithm implementation from scratch.

Implements the complete FP-Growth pipeline:
    1. First scan  → build header table with support counts
    2. Second scan → insert transactions into FP-Tree
    3. Recursive mining → conditional pattern bases → conditional FP-Trees
    4. Frequent itemset generation with configurable minimum support

No external mining libraries are used (mlxtend, pyfpgrowth, etc.).
"""

import csv
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# FP-Tree node
# ---------------------------------------------------------------------------
class FPNode:
    """
    Node in the FP-Tree.

    Attributes:
        item:      Symptom token stored at this node (None for root).
        count:     Support count accumulated at this node.
        parent:    Parent node reference.
        children:  Mapping item → child FPNode.
        node_link: Link to next node with the same item (header table chain).
    """

    __slots__ = ("item", "count", "parent", "children", "node_link")

    def __init__(self, item: Optional[str] = None, count: int = 0) -> None:
        self.item = item
        self.count = count
        self.parent: Optional["FPNode"] = None
        self.children: Dict[str, "FPNode"] = {}
        self.node_link: Optional["FPNode"] = None


# ---------------------------------------------------------------------------
# FP-Tree
# ---------------------------------------------------------------------------
class FPTree:
    """
    Frequent Pattern Tree.

    Maintains the compact prefix-tree representation of transactions
    and a header table for efficient conditional pattern base extraction.
    """

    def __init__(self, transactions: List[List[str]], min_support: int) -> None:
        """
        Build an FP-Tree from a list of transactions.

        Args:
            transactions: List of itemsets (each itemset is a sorted list).
            min_support:  Minimum absolute support count threshold.
        """
        self.min_support = min_support
        self.root = FPNode(item=None, count=0)
        self.header_table: Dict[str, Tuple[int, Optional[FPNode]]] = {}

        # --- First scan: count item frequencies ---
        item_counts: Dict[str, int] = defaultdict(int)
        for transaction in transactions:
            for item in transaction:
                item_counts[item] += 1

        # Filter infrequent items and sort by frequency (desc), then alpha
        self.frequent_items: Dict[str, int] = {
            item: count
            for item, count in item_counts.items()
            if count >= min_support
        }

        # Header table: item → (total_support, first_node_in_chain)
        for item in sorted(
            self.frequent_items,
            key=lambda x: (-self.frequent_items[x], x),
        ):
            self.header_table[item] = (self.frequent_items[item], None)

        # --- Second scan: insert frequent items into FP-Tree ---
        for transaction in transactions:
            # Keep only frequent items, sorted by global frequency order
            filtered = sorted(
                [i for i in transaction if i in self.frequent_items],
                key=lambda x: (-self.frequent_items[x], x),
            )
            if filtered:
                self._insert(filtered)

    def _insert(self, items: List[str]) -> None:
        """
        Insert a filtered transaction into the FP-Tree.

        Traverses existing paths where possible; creates new branches
        for unseen suffixes.  Updates header table node links.
        """
        current = self.root
        for item in items:
            if item in current.children:
                current.children[item].count += 1
            else:
                new_node = FPNode(item=item, count=1)
                new_node.parent = current
                current.children[item] = new_node
                # Update header table node link chain
                support, head = self.header_table[item]
                if head is None:
                    self.header_table[item] = (support, new_node)
                else:
                    node = head
                    while node.node_link is not None:
                        node = node.node_link
                    node.node_link = new_node
            current = current.children[item]

    def is_empty(self) -> bool:
        """Return True if no frequent items exist."""
        return len(self.header_table) == 0

    def get_prefix_paths(self, item: str) -> List[Tuple[List[str], int]]:
        """
        Extract conditional pattern base for a given item.

        Follows the node-link chain in the header table, collecting
        prefix paths from each occurrence back to the root.

        Returns:
            List of (prefix_path, count) tuples.
        """
        paths: List[Tuple[List[str], int]] = []
        node = self.header_table.get(item, (0, None))[1]

        while node is not None:
            path: List[str] = []
            parent = node.parent
            while parent is not None and parent.item is not None:
                path.append(parent.item)
                parent = parent.parent
            if path:
                paths.append((list(reversed(path)), node.count))
            node = node.node_link

        return paths

    def get_single_path_items(self) -> Optional[List[str]]:
        """
        Check if the FP-Tree is a single path (no branching).

        If so, return items in path order; otherwise return None.
        Used for efficient enumeration of all combinations.
        """
        items: List[str] = []
        node = self.root
        while len(node.children) == 1:
            child_item = next(iter(node.children))
            items.append(child_item)
            node = node.children[child_item]
        if len(node.children) == 0:
            return items
        return None


# ---------------------------------------------------------------------------
# FP-Growth miner
# ---------------------------------------------------------------------------
class FPGrowthMiner:
    """
    Mines frequent itemsets using the FP-Growth algorithm.

    Usage:
        miner = FPGrowthMiner(min_support=50)
        patterns = miner.mine(transactions)
        miner.save_patterns(patterns, output_path)
    """

    def __init__(self, min_support: int) -> None:
        """
        Args:
            min_support: Minimum absolute support count (not fraction).
        """
        self.min_support = min_support
        self.frequent_patterns: Dict[frozenset, int] = {}

    def mine(self, transactions: List[List[str]]) -> Dict[frozenset, int]:
        """
        Run FP-Growth on the given transaction database.

        Args:
            transactions: List of itemsets.

        Returns:
            Dictionary mapping frozenset(itemset) → support count.
        """
        self.frequent_patterns = {}
        tree = FPTree(transactions, self.min_support)

        if tree.is_empty():
            logger.warning("No frequent items found at min_support=%d", self.min_support)
            return {}

        # Process items in reverse frequency order (least frequent first)
        items_sorted = sorted(
            tree.header_table.keys(),
            key=lambda x: (tree.header_table[x][0], x),
        )

        for item in items_sorted:
            # Generate pattern {item} with its header-table support
            support = tree.header_table[item][0]
            new_pattern = frozenset([item])
            self._add_pattern(new_pattern, support)

            # Build conditional pattern base
            prefix_paths = tree.get_prefix_paths(item)
            if prefix_paths:
                # Build conditional transactions from prefix paths
                conditional_transactions: List[List[str]] = []
                for path, count in prefix_paths:
                    for _ in range(count):
                        conditional_transactions.append(path)

                # Build conditional FP-Tree and mine recursively
                conditional_tree = FPTree(conditional_transactions, self.min_support)
                if not conditional_tree.is_empty():
                    self._mine_tree(
                        conditional_tree,
                        prefix=frozenset([item]),
                    )

        logger.info(
            "FP-Growth found %d frequent patterns (min_support=%d)",
            len(self.frequent_patterns),
            self.min_support,
        )
        return self.frequent_patterns

    def _add_pattern(self, pattern: frozenset, support: int) -> None:
        """Record a frequent pattern, keeping the highest support if duplicate."""
        if pattern not in self.frequent_patterns:
            self.frequent_patterns[pattern] = support

    def _mine_tree(
        self,
        tree: FPTree,
        prefix: frozenset,
    ) -> None:
        """
        Recursively mine a (conditional) FP-Tree.

        Args:
            tree:   FP-Tree (possibly conditional) to mine.
            prefix: Items already in the current pattern prefix.
        """
        # Optimization: single-path tree → enumerate all subsets
        single_path = tree.get_single_path_items()
        if single_path is not None:
            self._mine_single_path(single_path, prefix, tree)
            return

        items_sorted = sorted(
            tree.header_table.keys(),
            key=lambda x: (tree.header_table[x][0], x),
        )

        for item in items_sorted:
            support = tree.header_table[item][0]
            new_pattern = prefix | frozenset([item])
            self._add_pattern(new_pattern, support)

            prefix_paths = tree.get_prefix_paths(item)
            if prefix_paths:
                conditional_transactions: List[List[str]] = []
                for path, count in prefix_paths:
                    for _ in range(count):
                        conditional_transactions.append(path)

                conditional_tree = FPTree(conditional_transactions, self.min_support)
                if not conditional_tree.is_empty():
                    self._mine_tree(conditional_tree, prefix=new_pattern)

    def _mine_single_path(
        self,
        items: List[str],
        prefix: frozenset,
        tree: FPTree,
    ) -> None:
        """
        Efficiently enumerate all subsets when the FP-Tree is a single path.

        For a path [a, b, c], generates all combinations of prefix ∪ subset.
        """
        from itertools import combinations

        for r in range(1, len(items) + 1):
            for combo in combinations(items, r):
                new_pattern = prefix | frozenset(combo)
                # Support = min support of items in the combination within prefix
                supports = [tree.header_table[i][0] for i in combo]
                self._add_pattern(new_pattern, min(supports))

    # ------------------------------------------------------------------
    # Output helpers
    # ------------------------------------------------------------------
    @staticmethod
    def sort_patterns(
        patterns: Dict[frozenset, int]
    ) -> List[Tuple[int, List[str]]]:
        """
        Sort patterns by support descending, then alphabetically.

        Returns:
            List of (support, sorted_item_list) tuples.
        """
        sorted_patterns = sorted(
            patterns.items(),
            key=lambda x: (-x[1], sorted(x[0])),
        )
        return [(support, sorted(list(items))) for items, support in sorted_patterns]

    @staticmethod
    def save_patterns(
        patterns: Dict[frozenset, int],
        output_path: Path,
    ) -> None:
        """
        Save frequent patterns to CSV.

        Format: support, pattern (space-separated items)
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        sorted_list = FPGrowthMiner.sort_patterns(patterns)
        with open(output_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["support", "pattern"])
            for support, items in sorted_list:
                writer.writerow([support, " ".join(items)])

        logger.info("Saved %d patterns to %s", len(sorted_list), output_path)

    @staticmethod
    def format_pattern_output(patterns: Dict[frozenset, int]) -> List[str]:
        """
        Format patterns as 'support [item1 item2 ...]' strings.
        """
        lines = []
        for support, items in FPGrowthMiner.sort_patterns(patterns):
            lines.append(f"{support} [{ ' '.join(items)}]")
        return lines
