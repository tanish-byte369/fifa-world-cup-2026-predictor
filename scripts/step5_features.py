"""
FIFA World Cup 2026 Match Predictor
Step 5: Feature Engineering
Run AFTER step4_eda.py
This step takes ~2 minutes to run — it processes 49,403 matches!
"""

import pandas as pd
import numpy as np
import time

print("="*55)
print("  Step 5: Feature Engineering")
print("="*55)
print("\n  This step may take ~2 minutes. Please wait...")

# ─────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────
df = pd.read_csv("results_clean.csv")
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)
print(f"\n  Loaded: {len(df):,} matches")

# ─────────────────────────────────────────────────────────
# WHAT IS FEATURE ENGINEERING?
# ─────────────────────────────────────────────────────────
# The model cannot learn from raw text like "Brazil vs Argentina"
# It needs NUMBERS that describe the match.
#
# We create 18 numbers (features) for every match:
#   - How good is the home team right now? (form, goals, win rate)
#   - How good is the away team right now? (same)
#   - What is their head-to-head history?
#   - What type of match is this? (neutral? World Cup?)
#
# KEY RULE: Only use matches BEFORE the target match date!
# This prevents data leakage (cheating with future info).

# ─────────────────────────────────────────────────────────
# STEP A: Build Team Stats Cache (fast lookup)
# ─────────────────────────────────────────────────────────
# Instead of scanning all 49k rows for each match,
# we pre-compute each team's match history once.
print("\n[Step A] Pre-computing team stats cache...")
start = time.time()

all_teams = pd.concat([df["home_team"], df["away_team"]]).unique()
team_cache = {}

for team in all_teams:
    mask = (df["home_team"] == team) | (df["away_team"] == team)
    tm   = df[mask].copy()

    # Was this team home or away? Use that to get scored/conceded
    tm["scored"]   = np.where(tm["home_team"] == team, tm["home_score"], tm["away_score"])
    tm["conceded"] = np.where(tm["home_team"] == team, tm["away_score"], tm["home_score"])
    tm["win"]      = (
        ((tm["home_team"] == team) & (tm["result"] == "Home Win")) |
        ((tm["away_team"] == team) & (tm["result"] == "Away Win"))
    )
    tm["draw"] = tm["result"] == "Draw"
    tm["pts"]  = np.where(tm["win"], 3, np.where(tm["draw"], 1, 0))

    team_cache[team] = tm[["date", "scored", "conceded", "win", "pts"]].reset_index(drop=True)

print(f"  Cache built for {len(all_teams)} teams in {time.time()-start:.2f}s")

# ─────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────

def get_team_features(team, before_date, prefix):
    """
    Get 6 features for a team using only matches BEFORE before_date.
    - form       = points earned in last 5 matches (0.0 to 1.0)
    - goals_scored   = avg goals scored in last 10
    - goals_conceded = avg goals conceded in last 10
    - goal_diff  = scored - conceded in last 10
    - win_rate   = fraction of wins in last 20
    - matches_played = total matches ever (experience)
    """
    tm   = team_cache.get(team)
    past = tm[tm["date"] < before_date] if tm is not None else pd.DataFrame()

    if len(past) < 2:
        # Not enough history — use neutral defaults
        return {
            f"{prefix}_form":           0.33,
            f"{prefix}_goals_scored":   1.0,
            f"{prefix}_goals_conceded": 1.0,
            f"{prefix}_goal_diff":      0.0,
            f"{prefix}_win_rate":       0.33,
            f"{prefix}_matches_played": 0,
        }

    last5  = past.tail(5)
    last10 = past.tail(10)
    last20 = past.tail(20)

    form   = last5["pts"].sum()  / (len(last5)  * 3)
    gs     = last10["scored"].mean()
    gc     = last10["conceded"].mean()
    wr     = last20["win"].mean()

    return {
        f"{prefix}_form":           round(float(form), 4),
        f"{prefix}_goals_scored":   round(float(gs), 4),
        f"{prefix}_goals_conceded": round(float(gc), 4),
        f"{prefix}_goal_diff":      round(float(gs - gc), 4),
        f"{prefix}_win_rate":       round(float(wr), 4),
        f"{prefix}_matches_played": len(past),
    }


def get_h2h_features(home_team, away_team, before_date):
    """
    Get 4 features from head-to-head history (last 10 meetings).
    - h2h_home_wins = fraction of last 10 H2H that home team won
    - h2h_away_wins = fraction that away team won
    - h2h_draws     = fraction that were draws
    - h2h_total     = how many H2H meetings exist (experience)
    """
    past = df[df["date"] < before_date]
    h2h  = past[
        ((past["home_team"] == home_team) & (past["away_team"] == away_team)) |
        ((past["home_team"] == away_team) & (past["away_team"] == home_team))
    ].tail(10)

    n = len(h2h)
    if n == 0:
        return {"h2h_home_wins": 0.33, "h2h_away_wins": 0.33,
                "h2h_draws": 0.33, "h2h_total": 0}

    hw = int(
        ((h2h["home_team"] == home_team) & (h2h["result"] == "Home Win")).sum() +
        ((h2h["away_team"] == home_team) & (h2h["result"] == "Away Win")).sum()
    )
    dr = int((h2h["result"] == "Draw").sum())
    aw = n - hw - dr

    return {
        "h2h_home_wins": round(hw / n, 4),
        "h2h_away_wins": round(aw / n, 4),
        "h2h_draws":     round(dr / n, 4),
        "h2h_total":     n,
    }


# ─────────────────────────────────────────────────────────
# STEP B: Build features for ALL training matches
# ─────────────────────────────────────────────────────────
print("\n[Step B] Building features for all 49,403 training matches...")
print("  (This loops through every match — takes ~2 minutes)\n")

feature_rows = []
start = time.time()
total = len(df)

for i, row in df.iterrows():
    # Progress update every 5000 rows
    if i % 5000 == 0:
        pct = i / total * 100
        elapsed = time.time() - start
        eta = (elapsed / (i+1)) * (total - i) / 60 if i > 0 else 0
        print(f"  Progress: {i:>6,}/{total:,}  ({pct:.0f}%)  ETA: {eta:.1f} mins")

    home_feats = get_team_features(row["home_team"], row["date"], "home")
    away_feats = get_team_features(row["away_team"], row["date"], "away")
    h2h_feats  = get_h2h_features(row["home_team"], row["away_team"], row["date"])

    feature_rows.append({
        "date":             row["date"],
        "home_team":        row["home_team"],
        "away_team":        row["away_team"],
        **home_feats,
        **away_feats,
        **h2h_feats,
        "is_neutral":       int(row["neutral"]),
        "tournament_weight": row["tournament_weight"],
        "result":           row["result"],          # TARGET (what model predicts)
    })

features_df = pd.DataFrame(feature_rows)
print(f"\n  Done! Built {len(features_df):,} rows in {(time.time()-start)/60:.1f} minutes")

# ─────────────────────────────────────────────────────────
# STEP C: Remove early rows with no history
# ─────────────────────────────────────────────────────────
# First ~20 matches of any team have no form/stats (cold start)
# These rows have zeroes everywhere — not useful for training
print("\n[Step C] Removing cold-start rows (teams with <5 matches history)...")
before = len(features_df)
features_df = features_df[
    (features_df["home_matches_played"] >= 5) &
    (features_df["away_matches_played"] >= 5)
]
print(f"  Removed {before - len(features_df):,} cold-start rows")
print(f"  Remaining: {len(features_df):,} rows")

# ─────────────────────────────────────────────────────────
# STEP D: Also build features for WC 2026 matches
# ─────────────────────────────────────────────────────────
print("\n[Step D] Building features for 72 WC 2026 matches...")
future = pd.read_csv("wc2026_matches.csv")
future["date"] = pd.to_datetime(future["date"])

wc_feature_rows = []
for _, row in future.iterrows():
    home_feats = get_team_features(row["home_team"], row["date"], "home")
    away_feats = get_team_features(row["away_team"], row["date"], "away")
    h2h_feats  = get_h2h_features(row["home_team"], row["away_team"], row["date"])
    wc_feature_rows.append({
        "date":             row["date"],
        "home_team":        row["home_team"],
        "away_team":        row["away_team"],
        **home_feats,
        **away_feats,
        **h2h_feats,
        "is_neutral":       1,           # WC is always neutral
        "tournament_weight": 4,          # WC = highest weight
    })

wc_features = pd.DataFrame(wc_feature_rows)
print(f"  Built {len(wc_features)} WC 2026 feature rows")

# ─────────────────────────────────────────────────────────
# SAVE FILES
# ─────────────────────────────────────────────────────────
print("\n  Saving files...")
features_df.to_csv("features.csv", index=False)
wc_features.to_csv("features_wc2026.csv", index=False)
print(f"  features.csv       → {len(features_df):,} rows, {features_df.shape[1]} columns")
print(f"  features_wc2026.csv → {len(wc_features)} rows, {wc_features.shape[1]} columns")

# ─────────────────────────────────────────────────────────
# SHOW SAMPLE OUTPUT
# ─────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  SAMPLE: Brazil vs Argentina feature row")
print("="*55)
sample = features_df[
    (features_df["home_team"]=="Brazil") &
    (features_df["away_team"]=="Argentina")
].tail(1)
if len(sample) > 0:
    row = sample.iloc[0]
    print(f"\n  Match: {row['home_team']} vs {row['away_team']}  ({row['date'].date()})")
    print(f"  Result: {row['result']}")
    print(f"\n  HOME (Brazil):")
    print(f"    Form (last 5):      {row['home_form']:.3f}  (0=all losses, 1=all wins)")
    print(f"    Goals scored avg:   {row['home_goals_scored']:.2f}")
    print(f"    Goals conceded avg: {row['home_goals_conceded']:.2f}")
    print(f"    Goal difference:    {row['home_goal_diff']:+.2f}")
    print(f"    Win rate (last 20): {row['home_win_rate']:.1%}")
    print(f"\n  AWAY (Argentina):")
    print(f"    Form (last 5):      {row['away_form']:.3f}")
    print(f"    Goals scored avg:   {row['away_goals_scored']:.2f}")
    print(f"    Goals conceded avg: {row['away_goals_conceded']:.2f}")
    print(f"    Goal difference:    {row['away_goal_diff']:+.2f}")
    print(f"    Win rate (last 20): {row['away_win_rate']:.1%}")
    print(f"\n  H2H (last 10 meetings):")
    print(f"    Brazil wins:    {row['h2h_home_wins']:.0%}")
    print(f"    Draws:          {row['h2h_draws']:.0%}")
    print(f"    Argentina wins: {row['h2h_away_wins']:.0%}")
    print(f"\n  Context:")
    print(f"    Neutral venue:      {bool(row['is_neutral'])}")
    print(f"    Tournament weight:  {row['tournament_weight']}")

# ─────────────────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  STEP 5 COMPLETE ✓")
print("="*55)
print(f"""
  18 FEATURES BUILT:
  ──────────────────────────────────────────────────
  Home Team (6):  form, goals_scored, goals_conceded,
                  goal_diff, win_rate, matches_played
  Away Team (6):  same 6 for away team
  H2H (4):        home_wins, away_wins, draws, total
  Context (2):    is_neutral, tournament_weight

  FILES CREATED:
  ──────────────────────────────────────────────────
  features.csv        ← {len(features_df):,} rows  (training data, ML-ready)
  features_wc2026.csv ← 72 rows   (predict at the end!)

  NEXT STEP → Step 6: Train/Test Split + Baseline Model
  (Finally we feed these features into a real ML model!)
""")
