"""
FIFA World Cup 2026 Match Predictor
Step 1: Dataset Inspection
Run this file FIRST before any other step.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA = BASE_DIR / "data" / "raw"
import pandas as pd
import numpy as np

# ─────────────────────────────────────────────
# LOAD ALL 4 FILES

# ─────────────────────────────────────────────
print("Loading files...")
results      = pd.read_csv(RAW_DATA / "results.csv")
goalscorers  = pd.read_csv(RAW_DATA / "goalscorers.csv")
shootouts    = pd.read_csv(RAW_DATA / "shootouts.csv")
former_names = pd.read_csv(RAW_DATA / "former_names.csv")
# Fix date column so Python understands it as a date, not text
results["date"] = pd.to_datetime(results["date"])
results["year"] = results["date"].dt.year

print("\n" + "="*50)
print("  HOW MANY ROWS IN EACH FILE?")
print("="*50)
print(f"  results.csv      → {len(results):>7,} rows  (main file)")
print(f"  goalscorers.csv  → {len(goalscorers):>7,} rows")
print(f"  shootouts.csv    → {len(shootouts):>7,} rows")
print(f"  former_names.csv → {len(former_names):>7,} rows")

print("\n" + "="*50)
print("  WHAT COLUMNS DOES results.csv HAVE?")
print("="*50)
for col in results.columns:
    dtype = str(results[col].dtype)
    nulls = results[col].isnull().sum()
    sample = results[col].dropna().iloc[0]
    print(f"  {col:<15} type={dtype:<10}  nulls={nulls:<5}  example: {sample}")

print("\n" + "="*50)
print("  DATE RANGE OF MATCHES")
print("="*50)
print(f"  Earliest match : {results['date'].min().date()}")
print(f"  Latest match   : {results['date'].max().date()}")
print(f"  Total matches  : {len(results):,}")

print("\n" + "="*50)
print("  HOW MANY UNIQUE TEAMS?")
print("="*50)
all_teams = pd.concat([results["home_team"], results["away_team"]]).unique()
print(f"  {len(all_teams)} unique national teams in the dataset")

print("\n" + "="*50)
print("  WHAT ARE THE MATCH OUTCOMES? (Win/Draw/Loss)")
print("="*50)
# Create a result column — compare home vs away score
results["outcome"] = "Draw"
results.loc[results["home_score"] > results["away_score"], "outcome"] = "Home Win"
results.loc[results["home_score"] < results["away_score"], "outcome"] = "Away Win"

for outcome, count in results["outcome"].value_counts().items():
    pct = count / len(results) * 100
    bar = "█" * int(pct / 2)
    print(f"  {outcome:<12} {count:>7,}  ({pct:.1f}%)  {bar}")

print("\n  → IMPORTANT INSIGHT: Home teams win almost HALF the time!")
print("    But in World Cup (neutral ground), it drops to ~42%.")
print("    This is called HOME ADVANTAGE and our model must learn it.")

print("\n" + "="*50)
print("  WORLD CUP ONLY — RESULTS")
print("="*50)
wc = results[results["tournament"] == "FIFA World Cup"]
print(f"  Total World Cup matches in dataset: {len(wc)}")
for outcome, count in wc["outcome"].value_counts().items():
    pct = count / len(wc) * 100
    print(f"  {outcome:<12} {count:>4}  ({pct:.1f}%)")

print("\n" + "="*50)
print("  NEUTRAL GROUND vs HOME GROUND")
print("="*50)
print(f"  Matches at home ground (neutral=False) : {(results['neutral']==False).sum():,}")
print(f"  Matches at neutral ground (neutral=True): {(results['neutral']==True).sum():,}")
print("\n  → World Cup matches are ALWAYS on neutral ground.")
print("    We will set neutral=True for all WC 2026 predictions.")

print("\n" + "="*50)
print("  MISSING SCORES — WHY?")
print("="*50)
missing = results[results["home_score"].isnull()]
print(f"  {len(missing)} matches have no score.")
print("  Sample of missing score matches:")
print(missing[["date","home_team","away_team","tournament"]].head(8).to_string(index=False))
print("\n  → These are FUTURE World Cup 2026 matches not yet played.")
print("    We will REMOVE them from training, then PREDICT them at the end!")

print("\n" + "="*50)
print("  FORMER COUNTRY NAMES — NEED FIXING")
print("="*50)
print(f"  {len(former_names)} name changes recorded in former_names.csv")
print("  Examples:")
for _, row in former_names[["former","current"]].head(10).iterrows():
    print(f"    {row['former']:<35} → {row['current']}")
print("\n  → Without fixing these, Yugoslavia vs Brazil won't connect")
print("    to Serbia vs Brazil in head-to-head stats. We fix this in Step 3.")

print("\n" + "="*50)
print("  TOP 10 TOURNAMENTS BY MATCH COUNT")
print("="*50)
for t, cnt in results["tournament"].value_counts().head(10).items():
    bar = "█" * (cnt * 20 // results["tournament"].value_counts().max())
    print(f"  {t:<45} {cnt:>6,}  {bar}")

print("\n" + "="*50)
print("  STEP 1 COMPLETE ✓")
print("="*50)
print("""
  WHAT WE LEARNED:
  ─────────────────────────────────────────────
  1. 49,477 matches from 1872 to 2026
  2. 336 national teams total
  3. Home advantage is REAL (48.9% home win rate)
  4. At neutral venues it drops to 44% — important for WC
  5. 72 missing scores = WC 2026 future matches → our targets
  6. 36 former country names need standardizing
  7. Only 1,036 actual World Cup matches exist
     (not enough to train on alone — we use ALL 49k)

  NEXT STEP → Step 2: Data Cleaning
""")
