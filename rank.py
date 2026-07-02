#!/usr/bin/env python3
"""Reproduce entry point (Stage-3): python rank.py --candidates ... --out ...

Thin wrapper so the single reproduce command in submission_metadata.yaml works
from the repo root. Assumes precomputed artifacts exist in ./artifacts
(run precompute.py first; that step may use network/GPU, this step must not).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from redrob_ranker.rank import main

if __name__ == "__main__":
    main()
