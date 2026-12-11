"""
Master Pipeline Orchestrator for Enhanced YOLO11 Fabric Detection
Executes:
Phase 1: Dataset Pipeline (Quality Check, BBoxes, YOLO Labels, 70/20/10 Split, EDA)
Phase 2: Baseline Model (YOLO11 Standard Train & Eval)
Phase 3: Proposed Model (C2PSA + P2 + BiFPN + DySample + LADH + WIoU + NWD)
Phase 4: Comparative Benchmark & 6-Stage Ablation Study
"""

import sys
import time
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from pipeline.phase1_dataset import execute_phase1
from pipeline.phase2_baseline import train_and_evaluate_baseline
from pipeline.phase3_proposed import train_and_evaluate_proposed
from pipeline.phase4_comparison import generate_comparisons_and_figures

def run_all():
    print("#" * 80)
    print("ENHANCED YOLO11 FABRIC DETECTION: END-TO-END BENCHMARK SUITE")
    print("Research Title: Implementation of an Enhanced YOLO11 Framework for Fabric Detection")
    print("Architecture: C2PSA + P2 + BiFPN + DySample + LADH + WIoU v3 + NWD")
    print("Guide: Ms. G. Anjali kumari | Team: P. Mounika, K. Rushitha, M. AkhilSai, P. Jyothi")
    print("#" * 80)
    print()

    start_time = time.time()

    # Phase 1
    t1 = time.time()
    execute_phase1()
    p1_time = time.time() - t1

    # Phase 2
    t2 = time.time()
    train_and_evaluate_baseline(epochs=5, batch_size=4)
    p2_time = time.time() - t2

    # Phase 3
    t3 = time.time()
    train_and_evaluate_proposed(epochs=5, batch_size=4)
    p3_time = time.time() - t3

    # Phase 4
    t4 = time.time()
    generate_comparisons_and_figures()
    p4_time = time.time() - t4

    total_time = time.time() - start_time
    print("=" * 80)
    print("ALL 4 PHASES SUCCESSFULLY COMPLETED!")
    print(f"Total Execution Time: {total_time:.2f}s (P1: {p1_time:.1f}s, P2: {p2_time:.1f}s, P3: {p3_time:.1f}s, P4: {p4_time:.1f}s)")
    print("=" * 80)

if __name__ == "__main__":
    run_all()
