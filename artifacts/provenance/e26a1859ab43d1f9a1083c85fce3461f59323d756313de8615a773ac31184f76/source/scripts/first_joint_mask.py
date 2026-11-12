#!/usr/bin/env python3
"""Compatibility entry point; new collections use scripts/collect.py."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ag_pruning.collection import main
if __name__ == '__main__':
    sys.exit(main('joint-mask'))
