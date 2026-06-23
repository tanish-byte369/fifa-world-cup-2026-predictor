"""
FIFA World Cup 2026 Match Predictor
Step 2: Data Cleaning
Run AFTER step1_inspect.py
"""

import pandas as pd
import numpy as np

print("="*55)
print("  Step 2: Data Cleaning")
print("="*55)

# LOAD THE RAW DATA
print("\n Loading raw data...")

results = pd.read_csv("data/raw/results.csv")
results["date"] = pd.to_datetime(results["date"])

print(f"  Raw rows loaded: {len(results):,}")

# ─────────────────────────────────────────────────────────
# STEP A: Separate future matches (WC 2026 not played yet)
# ─────────────────────────────────────────────────────────
# These 72 rows have no score because the match hasn't happened
# We SAVE them — these are what we will PREDICT at the end!
print("\n[Step A] Separating future World Cup 2026 matches...")

future_matches = results[results["home_score"].isnull()].copy()
df = results[results["home_score"].notna()].copy()

print(f"  Future matches (no score yet): {len(future_matches)}")
print(f"  Historical matches (has score): {len(df):,}")
print(f"  First WC 2026 match: {future_matches.iloc[0]['home_team']} vs {future_matches.iloc[0]['away_team']}")

# ─────────────────────────────────────────────────────────
# STEP B: Remove duplicate rows
# ─────────────────────────────────────────────────────────
# A duplicate = same date, same home team, same away team
# This means the same match was recorded TWICE by mistake
print("\n[Step B] Removing duplicate rows...")

before = len(df)
df = df.drop_duplicates(subset=["date", "home_team", "away_team"], keep="first")
after = len(df)

print(f"  Duplicates removed: {before - after}")
print(f"  Rows remaining: {len(df):,}")

# ─────────────────────────────────────────────────────────
# STEP C: Fix data types
# ─────────────────────────────────────────────────────────
# Scores were stored as 2.0, 1.0 (floats) because of the null values
# Now that nulls are gone, convert to whole numbers (integers)
print("\n[Step C] Fixing data types...")

df["home_score"] = df["home_score"].astype(int)
df["away_score"] = df["away_score"].astype(int)
df["year"] = df["date"].dt.year

print(f"  home_score type: {df['home_score'].dtype}")
print(f"  away_score type: {df['away_score'].dtype}")
print(f"  Sample: {df['home_score'].iloc[0]} - {df['away_score'].iloc[0]}  (no more .0)")

# ─────────────────────────────────────────────────────────
# STEP D: Add the 'result' column
# ─────────────────────────────────────────────────────────
# This is our TARGET — what the model will learn to predict
# 3 possible outcomes: Home Win, Draw, Away Win
print("\n[Step D] Adding result column (our prediction target)...")

df["result"] = "Draw"
df.loc[df["home_score"] > df["away_score"], "result"] = "Home Win"
df.loc[df["home_score"] < df["away_score"], "result"] = "Away Win"

print("  Result distribution:")
for outcome, count in df["result"].value_counts().items():
    pct = count / len(df) * 100
    bar = "█" * int(pct / 2)
    print(f"    {outcome:<12} {count:>7,}  ({pct:.1f}%)  {bar}")

# ─────────────────────────────────────────────────────────
# STEP E: Add tournament type and weight
# ─────────────────────────────────────────────────────────
# Not all matches are equally important
# A World Cup match matters more than a friendly
# We give each match a 'weight' to reflect this
print("\n[Step E] Adding tournament type and importance weight...")

def classify_tournament(t):
    t = t.lower()
    if "world cup" in t and "qualif" not in t:  return "World Cup"
    if "qualif" in t:                            return "Qualifier"
    if "friendly" in t:                          return "Friendly"
    if any(x in t for x in ["euro", "copa", "africa", "asian cup",
                              "gold cup", "nations league", "olympic"]):
        return "Continental"
    return "Other"

# Weight = how much we trust this match reflects real team strength
# World Cup = most important (4)
# Continental = very important (3)
# Qualifier = important (2)
# Friendly = least important (1) — teams rest players, experiment
weight_map = {
    "World Cup":   4,
    "Continental": 3,
    "Qualifier":   2,
    "Other":       1,
    "Friendly":    1,
}

df["tournament_type"]   = df["tournament"].apply(classify_tournament)
df["tournament_weight"] = df["tournament_type"].map(weight_map)

print("  Tournament types:")
for tt, count in df["tournament_type"].value_counts().items():
    weight = weight_map[tt]
    print(f"    {tt:<15} {count:>7,} matches  (weight={weight}  {'★'*weight})")

# ─────────────────────────────────────────────────────────
# STEP F: Sort by date (VERY IMPORTANT for later)
# ─────────────────────────────────────────────────────────
# We must always sort by date so that when we compute form/stats
# we never accidentally use a future match
print("\n[Step F] Sorting by date (oldest to newest)...")

df = df.sort_values("date").reset_index(drop=True)
print(f"  First match: {df.iloc[0]['date'].date()}  {df.iloc[0]['home_team']} vs {df.iloc[0]['away_team']}")
print(f"  Last match:  {df.iloc[-1]['date'].date()}  {df.iloc[-1]['home_team']} vs {df.iloc[-1]['away_team']}")

# ─────────────────────────────────────────────────────────
# SAVE CLEAN FILES
# ─────────────────────────────────────────────────────────
print("\n Saving clean files...")

df.to_csv("results_clean.csv", index=False)
future_matches.to_csv("wc2026_matches.csv", index=False)

print(f"  results_clean.csv  → {len(df):,} rows  (use this for all future steps)")
print(f"  wc2026_matches.csv → {len(future_matches)} rows  (predict these at the end)")

# ─────────────────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  STEP 2 COMPLETE ✓")
print("="*55)
print(f"""
  WHAT WE DID:
  ──────────────────────────────────────────────────
  A. Separated 72 WC 2026 future matches → saved
  B. Removed 2 duplicate rows
  C. Fixed scores from 2.0 → 2 (whole numbers)
  D. Added 'result' column (Home Win/Draw/Away Win)
     → This is what our model will PREDICT
  E. Added tournament_type and tournament_weight
     → World Cup matches get 4x more importance
  F. Sorted everything oldest → newest by date

  FILES CREATED:
  ──────────────────────────────────────────────────
  results_clean.csv   ← use this from now on
  wc2026_matches.csv  ← predict these at the end

  NEXT STEP → Step 3: Team Name Standardization
  (Fix Yugoslavia → Serbia, etc.)
""")
