#!/usr/bin/env python3
"""Offline precompute entry point (run this before rank.py).

Encodes the JD + candidate experience text into cached vectors. This step may
use network/GPU and exceed 5 minutes (it is NOT the timed ranking step).

Usage (single line):
  python precompute.py --candidates dataset/candidates.jsonl --artifacts artifacts --backend auto --save-matrix
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from redrob_ranker.precompute import main

if __name__ == "__main__":
    main()
