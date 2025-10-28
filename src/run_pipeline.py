#!/usr/bin/env python3
"""
 ONE-CLICK SOLUTION - DOES EVERYTHING!

This script handles the entire ML pipeline:
1. Trains model on 90% random split
2. Validates on 10% 
3. Saves best model to disk
4. Makes predictions on test set
5. Generates submission file

Usage:
    python run_all.py                # Full pipeline
    python run_all.py --quick        # Quick test (10K samples)
    python run_all.py --predict-only # Just predict with saved model
"""

import os
import sys
import subprocess
import argparse
import time
from datetime import datetime

def run_command(cmd, description):
    """Run a command and show progress"""
    print(f"\n{'='*70}")
    print(f" {description}")
    print(f"{'='*70}")
    print(f"Command: {' '.join(cmd)}\n")
    
    start = time.time()
    result = subprocess.run(cmd, capture_output=False)
    elapsed = time.time() - start
    
    if result.returncode != 0:
        print(f"\n Error: Command failed with code {result.returncode}")
        sys.exit(1)
    
    print(f"\n Completed in {elapsed:.2f}s ({elapsed/60:.1f} min)")
    return elapsed

def main():
    parser = argparse.ArgumentParser(description='One-click ML pipeline')
    parser.add_argument('--quick', action='store_true',
                       help='Quick test with 10K samples')
    parser.add_argument('--predict-only', action='store_true',
                       help='Only run prediction (skip training)')
    parser.add_argument('--skip-test', action='store_true',
                       help='Skip initial quick test')
    
    args = parser.parse_args()
    
    print(f"{'='*70}")
    print(f" ONE-CLICK ML SOLUTION")
    print(f"{'='*70}")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Mode: {'Quick Test (10K)' if args.quick else 'Full Production (75K)'}")
    print(f"{'='*70}\n")
    
    total_start = time.time()
    timings = {}
    
    # Python executable
    python = sys.executable
    
    # ========================================================================
    # STAGE 0: Quick Test (Optional)
    # ========================================================================
    if not args.skip_test and not args.predict_only and not args.quick:
        print(" Tip: Running quick test first to validate setup...")
        timings['quick_test'] = run_command(
            [python, 'train_10k_lightgbm.py'],
            "STAGE 0: Quick Test (10K samples)"
        )
        
        print("\n Quick test passed! Proceeding to full training...\n")
        time.sleep(2)
    
    # ========================================================================
    # STAGE 1: Train & Save Model
    # ========================================================================
    if not args.predict_only:
        if args.quick:
            # Quick mode: modify train_and_save_model.py to use 10K samples
            print(" Quick mode: Using 10K samples for training")
            # For quick mode, we'll use train_10k_lightgbm.py instead
            timings['training'] = run_command(
                [python, 'train_10k_lightgbm.py'],
                "STAGE 1: Quick Training (10K samples)"
            )
        else:
            # Full PriceSense training
            timings['training'] = run_command(
                [python, 'train_and_save_model.py'],
                "STAGE 1: Production Training & Model Saving (75K samples)"
            )
    else:
        print("\n  Skipping training (--predict-only mode)")
        print("   Using existing saved model...\n")
    
    # ========================================================================
    # STAGE 2: Make Predictions
    # ========================================================================
    if os.path.exists('models/lightgbm_model.txt') or not args.predict_only:
        timings['prediction'] = run_command(
            [python, 'predict.py'],
            "STAGE 2: Generate Predictions on Test Set"
        )
    else:
        print("\n Error: No saved model found!")
        print("   Please run without --predict-only first to train the model.\n")
        sys.exit(1)
    
    # ========================================================================
    # FINAL SUMMARY
    # ========================================================================
    total_time = time.time() - total_start
    
    print(f"\n{'='*70}")
    print(f" PIPELINE COMPLETE!")
    print(f"{'='*70}")
    
    print(f"\n  Timing Breakdown:")
    for stage, duration in timings.items():
        print(f"  {stage:20s}: {duration:6.2f}s ({duration/60:5.1f} min)")
    print(f"  {'Total':20s}: {total_time:6.2f}s ({total_time/60:5.1f} min)")
    
    print(f"\n Output Files:")
    if os.path.exists('dataset/test_out.csv'):
        print(f"   dataset/test_out.csv (SUBMISSION FILE)")
    if os.path.exists('models/lightgbm_model.txt'):
        print(f"   models/lightgbm_model.txt (Saved model)")
    if os.path.exists('models/feature_extractor.pkl'):
        print(f"   models/feature_extractor.pkl (Feature pipeline)")
    if os.path.exists('models/validation_predictions.csv'):
        print(f"   models/validation_predictions.csv (Validation analysis)")
    if os.path.exists('models/feature_importance.csv'):
        print(f"   models/feature_importance.csv (Feature rankings)")
    
    print(f"\n Next Steps:")
    print(f"  1. Check dataset/test_out.csv")
    print(f"  2. Review models/validation_predictions.csv for analysis")
    print(f"  3. Submit dataset/test_out.csv to competition!")
    
    print(f"\n Tips:")
    print(f"  - Re-run predictions: python predict.py")
    print(f"  - Predict new data: python predict.py --input newdata.csv")
    print(f"  - Quick test: python run_all.py --quick")
    
    print(f"\n{'='*70}")
    print(f" Ready for submission! Good luck! ")
    print(f"{'='*70}\n")

if __name__ == '__main__':
    main()
