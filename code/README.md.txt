# BDH-Driven Narrative Consistency Checker (Track B)

## Overview
This submission solves the KDSH 2026 Challenge (Track B) using the **Baby Dragon Hatchling (BDH)** architecture. We implement a custom pipeline that leverages **Latent State Priming** to determine if a backstory is consistent with a novel.

## Setup & Execution
1. Install dependencies: `pip install torch numpy pandas tiktoken`
2. Place `train.csv`, `test.csv`, and raw books in `data/`.
3. Run `python prepare_data.py` to tokenize novels.
4. Run `python solve_hackathon.py` to generate `results.csv`.