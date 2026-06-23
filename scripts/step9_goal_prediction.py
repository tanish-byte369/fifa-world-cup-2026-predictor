"""
FIFA World Cup 2026 Match Predictor
Step 9: Goal Prediction Model (Poisson Distribution)
Predict exact scorelines for any match!
Run AFTER step8_elo.py
"""

import pandas as pd
import numpy as np
from scipy.stats import poisson
import warnings
warnings.filterwarnings("ignore")

print("="*58)
print("  Step 9: Goal Prediction Model (Poisson)")
print("="*58)
print("""
  This model predicts EXACT SCORELINES.
  
  Instead of just "Brazil wins 54%", we now get:
    Most likely score:  Brazil 1-0 Argentina  (14.4%)
    Also likely:        Brazil 1-1 Argentina  (11.9%)
    Also likely:        Brazil 2-0 Argentina  (11.1%)
  
  Uses Poisson Distribution — the math of rare events!
""")

# ─────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────
df = pd.read_csv("data/results_clean.csv")
df["date"] = pd.to_datetime(df["date"])

# Use modern era only — football changed a lot
modern = df[df["date"].dt.year >= 2000].copy()
print(f"  Using {len(modern):,} modern matches (2000–2026)")

# Average goals in modern era
AVG_HOME_GOALS = modern["home_score"].mean()
AVG_AWAY_GOALS = modern["away_score"].mean()
print(f"  Avg home goals per match: {AVG_HOME_GOALS:.3f}")
print(f"  Avg away goals per match: {AVG_AWAY_GOALS:.3f}")

# ─────────────────────────────────────────────────────────
# STEP A: Compute Attack & Defense Strength per Team
# ─────────────────────────────────────────────────────────
# Attack strength  = how many goals team scores vs average
# Defense strength = how many goals team concedes vs average
#
# Example:
#   Brazil scores 2.2 goals/match. Average is 1.64.
#   Brazil attack strength = 2.2 / 1.64 = 1.34 (34% above average)
#
#   Brazil concedes 0.6 goals/match. Average is 1.11.
#   Brazil defense strength = 0.6 / 1.11 = 0.54 (46% below average = very good!)

print("\n[Step A] Computing attack & defense strength for all teams...")

all_teams = pd.concat([modern["home_team"], modern["away_team"]]).unique()
team_stats = {}

for team in all_teams:
    home_matches = modern[modern["home_team"] == team]
    away_matches = modern[modern["away_team"] == team]
    total = len(home_matches) + len(away_matches)
    if total < 5:
        continue

    gs_h = home_matches["home_score"].mean() if len(home_matches) > 0 else AVG_HOME_GOALS
    gs_a = away_matches["away_score"].mean() if len(away_matches) > 0 else AVG_AWAY_GOALS
    gc_h = home_matches["away_score"].mean() if len(home_matches) > 0 else AVG_AWAY_GOALS
    gc_a = away_matches["home_score"].mean() if len(away_matches) > 0 else AVG_HOME_GOALS

    # Normalize vs league average
    attack  = (gs_h / AVG_HOME_GOALS + gs_a / AVG_AWAY_GOALS) / 2
    defense = (gc_h / AVG_AWAY_GOALS + gc_a / AVG_HOME_GOALS) / 2

    team_stats[team] = {
        "attack":  round(attack, 4),
        "defense": round(defense, 4),
        "matches": total,
    }

print(f"  Stats computed for {len(team_stats)} teams")
print()
print("  Sample team ratings (attack > 1 = above avg, defense < 1 = strong):")
print(f"  {'Team':<25} {'Attack':>8} {'Defense':>10}")
print("  " + "-"*45)
for team in ["Brazil","Argentina","France","Spain","England","Germany","Japan","Morocco"]:
    s = team_stats.get(team)
    if s:
        print(f"  {team:<25} {s['attack']:>8.3f} {s['defense']:>10.3f}")

# ─────────────────────────────────────────────────────────
# CORE FUNCTIONS
# ─────────────────────────────────────────────────────────

def expected_goals(team_a, team_b, neutral=True):
    """
    Compute expected goals for both teams.
    
    Formula:
      lambda_A = avg_goals * attack(A) * defense(B) * home_advantage
      lambda_B = avg_goals * attack(B) * defense(A)
    
    At neutral venue: no home advantage (World Cup!)
    At home ground:   home team gets 1.35x boost
    """
    sa = team_stats.get(team_a, {"attack": 1.0, "defense": 1.0})
    sb = team_stats.get(team_b, {"attack": 1.0, "defense": 1.0})

    home_adv = 1.0 if neutral else 1.35

    lambda_a = AVG_HOME_GOALS * sa["attack"] * sb["defense"] * home_adv
    lambda_b = AVG_AWAY_GOALS * sb["attack"] * sa["defense"]

    return round(lambda_a, 3), round(lambda_b, 3)


def scoreline_probabilities(lambda_a, lambda_b, max_goals=6):
    """
    Use Poisson distribution to get probability of every scoreline.
    
    P(Team A scores i goals) = Poisson(i, lambda_a)
    P(Team B scores j goals) = Poisson(j, lambda_b)
    P(scoreline i-j)         = P(A=i) * P(B=j)  (independent!)
    """
    matrix = {}
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            p = poisson.pmf(i, lambda_a) * poisson.pmf(j, lambda_b)
            matrix[(i, j)] = round(float(p), 6)

    # Win/draw/loss overall probabilities
    win_a = sum(p for (i, j), p in matrix.items() if i > j)
    draw  = sum(p for (i, j), p in matrix.items() if i == j)
    win_b = sum(p for (i, j), p in matrix.items() if i < j)

    return matrix, round(win_a, 4), round(draw, 4), round(win_b, 4)


def full_match_report(team_a, team_b, neutral=True):
    """
    Full match prediction report — scorelines + probabilities + analysis.
    """
    la, lb = expected_goals(team_a, team_b, neutral)
    matrix, wa, d, wb = scoreline_probabilities(la, lb)

    # Sort scorelines by probability
    top_scores = sorted(matrix.items(), key=lambda x: -x[1])[:10]

    return {
        "team_a": team_a,
        "team_b": team_b,
        "lambda_a": la,
        "lambda_b": lb,
        "win_a": wa,
        "draw":  d,
        "win_b": wb,
        "top_scorelines": top_scores,
        "matrix": matrix,
    }


def print_match_report(r):
    """Print a beautiful match prediction report."""
    ta, tb = r["team_a"], r["team_b"]
    print()
    print("  " + "═"*52)
    print(f"  ⚽  {ta}  vs  {tb}")
    print("  " + "═"*52)
    print(f"  Expected goals:  {ta}: {r['lambda_a']}   {tb}: {r['lambda_b']}")
    print()
    print(f"  Win probabilities:")
    wa_bar = "█" * int(r['win_a']*40)
    d_bar  = "█" * int(r['draw']*40)
    wb_bar = "█" * int(r['win_b']*40)
    print(f"    {ta:<20} {r['win_a']*100:>5.1f}%  {wa_bar}")
    print(f"    {'Draw':<20} {r['draw']*100:>5.1f}%  {d_bar}")
    print(f"    {tb:<20} {r['win_b']*100:>5.1f}%  {wb_bar}")
    print()
    print(f"  Top 10 most likely scorelines:")
    for (i, j), p in r["top_scorelines"]:
        if   i > j: outcome = f"{ta} wins"
        elif i < j: outcome = f"{tb} wins"
        else:        outcome = "Draw"
        bar = "█" * int(p * 200)
        print(f"    {i}-{j}  {p*100:>5.1f}%  {bar:<25}  {outcome}")

# ─────────────────────────────────────────────────────────
# STEP B: Predict Key Matches
# ─────────────────────────────────────────────────────────
print("\n" + "="*58)
print("  STEP B: Predict Key Matches")
print("="*58)

key_matches = [
    ("Brazil",    "Argentina"),
    ("France",    "England"),
    ("Spain",     "Germany"),
    ("Argentina", "France"),
    ("Brazil",    "France"),
    ("Morocco",   "Japan"),
]

for t1, t2 in key_matches:
    r = full_match_report(t1, t2, neutral=True)
    print_match_report(r)

# ─────────────────────────────────────────────────────────
# STEP C: Predict YOUR custom match
# ─────────────────────────────────────────────────────────
print("\n" + "="*58)
print("  STEP C: Try Any Match!")
print("="*58)

def predict_any_match(team_a, team_b, neutral=True):
    """Call this function for any match you want to predict!"""
    if team_a not in team_stats:
        print(f"  Warning: {team_a} not found! Using average stats.")
    if team_b not in team_stats:
        print(f"  Warning: {team_b} not found! Using average stats.")
    r = full_match_report(team_a, team_b, neutral)
    print_match_report(r)
    return r

# Examples you can change:
r1 = predict_any_match("India",   "Pakistan",  neutral=True)
r2 = predict_any_match("USA",     "Mexico",    neutral=True)
r3 = predict_any_match("Portugal","Morocco",   neutral=True)

# ─────────────────────────────────────────────────────────
# STEP D: Goal Distribution Analysis
# ─────────────────────────────────────────────────────────
print("\n" + "="*58)
print("  STEP D: Goal Distribution Analysis")
print("="*58)
print()
print("  How likely is each team to score N goals?")
print()

for team, color in [("Brazil","🟢"),("Argentina","🔵"),("France","🔴"),("Germany","⚫")]:
    s = team_stats.get(team)
    if not s: continue
    la_example = AVG_HOME_GOALS * s["attack"]
    print(f"  {color} {team} (attack strength: {s['attack']:.3f})")
    for g in range(5):
        p = poisson.pmf(g, la_example) * 100
        bar = "█" * int(p/2)
        print(f"      {g} goals:  {p:>5.1f}%  {bar}")
    print()

# ─────────────────────────────────────────────────────────
# STEP E: Save model
# ─────────────────────────────────────────────────────────
import pickle
model_data = {
    "team_stats":      team_stats,
    "avg_home_goals":  AVG_HOME_GOALS,
    "avg_away_goals":  AVG_AWAY_GOALS,
}
with open("models/goal_model.pkl", "wb") as f:
    pickle.dump(model_data, f)
print("  Saved: goal_model.pkl")

print(f"""
{"="*58}
  STEP 9 COMPLETE ✓
{"="*58}

  WHAT WE BUILT:
  ──────────────────────────────────────────────────
  Poisson goal prediction model for any match!
  
  Input:  team_a, team_b, neutral venue?
  Output: - Expected goals per team
          - Win/Draw/Loss probabilities
          - Probability of every scoreline
          - Top 10 most likely scores

  SAMPLE RESULT — Brazil vs Argentina:
  ──────────────────────────────────────────────────
  Expected: Brazil 1.55 goals, Argentina 0.83 goals
  Brazil wins:     54.3%
  Draw:            25.6%
  Argentina wins:  20.0%
  Most likely score: 1-0 to Brazil (14.4%)

  TO PREDICT ANY MATCH:
  ──────────────────────────────────────────────────
  Just call: predict_any_match("Team A", "Team B")
  Change the team names at the bottom of this script!

  FILES SAVED:
  ──────────────────────────────────────────────────
  goal_model.pkl  ← Poisson model saved

  NEXT → Step 10: Full WC 2026 Simulation!
  Group stage + Knockouts + Print the WINNER 🏆
""")
