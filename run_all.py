#!/usr/bin/env python3
# ============================================================
# run_all.py — Run the complete pipeline in sequence
# ============================================================
import subprocess, sys, os, time

os.chdir(os.path.dirname(os.path.abspath(__file__)))

steps = [
    ("Data Pipeline + Feature Engineering", "src/01_data_pipeline.py"),
    ("Exploratory Data Analysis",           "src/02_eda.py"),
    ("Churn Prediction Models",             "src/03_churn_model.py"),
    ("Segmentation + Retention Engine",     "src/04_segmentation.py"),
    ("Executive Report",                    "src/05_report.py"),
]

print("=" * 60)
print("  AIRLINE LOYALTY ANALYTICS — FULL PIPELINE")
print("=" * 60)

for name, script in steps:
    print(f"\n▶  Running: {name}")
    print(f"   Script:  {script}")
    t0 = time.time()
    result = subprocess.run([sys.executable, script], capture_output=True, text=True)
    elapsed = time.time() - t0
    if result.returncode == 0:
        print(f"   [ok] Done in {elapsed:.1f}s")
        # Print last 3 lines of output
        lines = [l for l in result.stdout.strip().split("\n") if l.strip()]
        for l in lines[-3:]: print(f"      {l}")
    else:
        print(f"   ❌ FAILED after {elapsed:.1f}s")
        print(result.stderr[-500:])
        sys.exit(1)

print("\n" + "="*60)
print("  ALL STEPS COMPLETE")
print("="*60)
print("\nOutputs:")
print("  data/processed/master_final.csv     ← enriched customer data")
print("  outputs/charts/                     ← all 10 charts")
print("  outputs/model_comparison.csv        ← model results")
print("  outputs/segment_summary.csv         ← segment profiles")
print("  outputs/top20_retention_actions.csv ← top priority customers")
print("  outputs/reports/Executive_Report.txt← full report")
print("  models/                             ← saved ML models")
print("\nTo launch dashboard:")
print("  cd dashboard && streamlit run app.py")
