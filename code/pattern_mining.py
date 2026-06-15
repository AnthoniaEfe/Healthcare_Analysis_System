#!/usr/bin/env python3
"""
Part 1 – Pattern Mining (Course Submission Entry Point)

Reads a transaction dataset from stdin, mines frequent / closed / maximal
patterns, and prints results in the required course format.

Input format:
    Line 1: minimum support (integer, absolute count)
    Lines 2+: one transaction per line, items space-separated

Output format:
    Frequent patterns (support desc, alphabetical tie-break)
    [blank line]
    Closed frequent patterns
    [blank line]
    Maximal frequent patterns

Usage:
    python pattern_mining.py < input.txt
    python pattern_mining.py < ../code/sample_inputs/pattern_sample1.txt
"""

import sys
from pathlib import Path

# Allow imports from project root when run from code/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from pattern_mining.closed_patterns import ClosedPatternMiner
from pattern_mining.fp_growth import FPGrowthMiner
from pattern_mining.maximal_patterns import MaximalPatternMiner


def read_input(lines: list) -> tuple:
    """Parse stdin lines into min_support and transaction list."""
    if not lines:
        raise ValueError("Empty input.")

    min_support = int(lines[0].strip())
    transactions = []

    for line in lines[1:]:
        line = line.strip()
        if not line:
            continue
        items = line.split()
        if items:
            transactions.append(items)

    return min_support, transactions


def format_section(patterns: dict) -> list:
    """Format patterns as 'Support [item1 item2 ...]' lines."""
    return FPGrowthMiner.format_pattern_output(patterns)


def run_pattern_mining(min_support: int, transactions: list) -> str:
    """Execute all three mining stages and return formatted output."""
    miner = FPGrowthMiner(min_support=min_support)
    frequent = miner.mine(transactions)

    closed = ClosedPatternMiner(frequent).mine()
    maximal = MaximalPatternMiner(frequent).mine()

    sections = [
        "\n".join(format_section(frequent)),
        "\n".join(format_section(closed)),
        "\n".join(format_section(maximal)),
    ]
    return "\n\n".join(sections)


def main() -> None:
    raw = sys.stdin.read().splitlines()
    min_support, transactions = read_input(raw)
    output = run_pattern_mining(min_support, transactions)
    print(output)


if __name__ == "__main__":
    main()
