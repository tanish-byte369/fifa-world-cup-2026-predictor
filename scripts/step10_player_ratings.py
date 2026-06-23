"""
FIFA World Cup 2026 Match Predictor
Step 10: FIFA Player Ratings Integration
Run AFTER step9_goal_prediction.py

SOURCES:
  Option A: Download from Kaggle → kaggle.com/datasets/nyagami/ea-sports-fc-25-database-ratings-and-stats
  Option B: Download from Kaggle → kaggle.com/datasets/rovnez/fc-26-fifa-26-player-data (latest)
  Option C: Use built-in manual ratings below (fast start, no download needed)

WHY PLAYER RATINGS?
  Tera current model team-level history use karta hai.
  But WC 2026 mein Spain ke paas Yamal+Pedri+Morata hai.
  Morocco ke paas Hakimi+Mazraoui hai.
  Player ratings se model samjhega SQUAD QUALITY directly!
"""
from pathlib import Path

Path("models").mkdir(exist_ok=True)
Path("data").mkdir(exist_ok=True)

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle
import warnings
warnings.filterwarnings("ignore")

print("=" * 60)
print("  Step 10: FIFA Player Ratings Integration")
print("=" * 60)

# ─────────────────────────────────────────────────────────────
# OPTION A: Load from Kaggle CSV (agar download kiya ho)
# ─────────────────────────────────────────────────────────────
# Uncomment karo agar FIFA25 CSV download kiya hai:
#
# raw_players = pd.read_csv("fc25_players.csv")   # Kaggle se download karo
# raw_players.columns = raw_players.columns.str.lower().str.strip()
#
# # Nation column ka naam different ho sakta hai — check karo
# # Common names: 'nationality_name', 'nationality', 'nation'
# nation_col = [c for c in raw_players.columns
#               if 'nation' in c or 'country' in c][0]
# raw_players = raw_players.rename(columns={nation_col: "nationality"})
#
# USE_KAGGLE_DATA = True

USE_KAGGLE_DATA = False   # True karo jab Kaggle CSV ho

# ─────────────────────────────────────────────────────────────
# OPTION B / C: Built-in manual ratings (FC25 based)
# These are approximate squad averages — good enough to start!
# ─────────────────────────────────────────────────────────────
# Format: country → (avg_overall, gk_rating, attack, defense, depth_rating, best_player)
MANUAL_RATINGS = {
    # Top Tier (OVR 80+)
    "Brazil":           (82, 83, 84, 81, 80, 88),   # Vinicius, Rodrygo, Alisson
    "France":           (83, 84, 85, 82, 82, 91),   # Mbappe, Griezmann, Lloris
    "Spain":            (83, 80, 84, 83, 82, 89),   # Yamal, Pedri, Morata
    "Argentina":        (83, 81, 85, 81, 81, 94),   # Messi, Di Maria, Martinez
    "England":          (82, 83, 83, 82, 81, 88),   # Bellingham, Saka, Pickford
    "Germany":          (81, 82, 82, 81, 81, 87),   # Musiala, Wirtz, Ter Stegen
    "Portugal":         (82, 80, 84, 80, 80, 91),   # Ronaldo, B.Silva, Cancelo
    "Netherlands":      (82, 81, 83, 81, 80, 88),   # Van Dijk, Dumfries, Koopemeiners
    "Belgium":          (81, 80, 82, 80, 79, 87),   # De Bruyne, Hazard, Courtois
    "Italy":            (80, 82, 80, 81, 80, 84),   # Chiesa, Barella, Donnarumma

    # Strong Mid Tier (OVR 76-80)
    "Croatia":          (79, 78, 80, 79, 77, 87),   # Modric, Kovacic
    "Uruguay":          (78, 77, 80, 78, 76, 85),   # Suarez, Valverde, Nunez
    "Denmark":          (79, 80, 79, 80, 78, 85),   # Eriksen, Schmeichel
    "Switzerland":      (78, 78, 78, 79, 77, 82),   # Xhaka, Sommer
    "Morocco":          (78, 79, 77, 80, 76, 83),   # Hakimi, En-Nesyri, Bono
    "Senegal":          (77, 76, 78, 77, 75, 84),   # Mane, Koulibaly
    "Mexico":           (77, 76, 78, 77, 75, 82),   # Lozano, Jimenez
    "United States":    (76, 76, 77, 76, 74, 80),   # Pulisic, McKennie
    "Canada":           (76, 77, 76, 76, 74, 80),   # Davies, David
    "Japan":            (76, 75, 77, 76, 74, 80),   # Mitoma, Endo
    "South Korea":      (76, 74, 77, 75, 73, 83),   # Son Heung-min
    "Australia":        (74, 73, 74, 74, 72, 78),   # Hrustic, Ryan
    "Ecuador":          (74, 73, 75, 74, 71, 78),   # Caicedo, Valencia
    "Colombia":         (77, 76, 78, 76, 75, 83),   # J. Rodriguez, Cuadrado
    "Poland":           (77, 75, 77, 77, 75, 84),   # Lewandowski, Szczesny
    "Serbia":           (77, 76, 78, 77, 75, 83),   # Vlahovic, Milinkovic-Savic
    "Turkey":           (77, 76, 78, 77, 74, 82),   # Calhanoglu, Guler

    # Mid Tier (OVR 72-75)
    "Ghana":            (72, 71, 73, 72, 70, 76),
    "Cameroon":         (72, 71, 73, 72, 70, 77),
    "Nigeria":          (74, 72, 75, 73, 72, 79),   # Osimhen, Iheanacho
    "Egypt":            (75, 73, 75, 74, 73, 84),   # Salah
    "Tunisia":          (72, 72, 72, 73, 70, 76),
    "Algeria":          (73, 72, 74, 72, 71, 78),
    "Ivory Coast":      (73, 71, 74, 73, 71, 79),   # Pepe
    "South Africa":     (69, 68, 70, 69, 67, 73),
    "DR Congo":         (69, 68, 70, 69, 67, 73),
    "Mali":             (70, 69, 71, 70, 68, 74),
    "Iran":             (73, 73, 73, 74, 71, 77),   # Azmoun
    "Saudi Arabia":     (72, 71, 72, 72, 70, 76),   # Al-Dawsari
    "Qatar":            (71, 70, 71, 72, 69, 75),
    "New Zealand":      (68, 68, 68, 68, 66, 72),
    "Paraguay":         (72, 71, 73, 72, 70, 76),
    "Chile":            (73, 72, 74, 72, 71, 78),
    "Bolivia":          (69, 68, 70, 69, 67, 72),
    "Venezuela":        (70, 69, 71, 70, 68, 74),
    "Honduras":         (68, 67, 69, 68, 66, 71),
    "Costa Rica":       (70, 70, 70, 70, 68, 74),
    "Panama":           (69, 68, 70, 69, 67, 73),
    "Jamaica":          (69, 68, 70, 69, 67, 72),
    "Trinidad and Tobago": (68, 67, 69, 68, 66, 71),
    "Haiti":            (67, 66, 68, 67, 65, 70),
    "Cuba":             (65, 64, 66, 65, 63, 68),
    "Guatemala":        (66, 65, 67, 66, 64, 69),
    "Czech Republic":   (78, 77, 78, 78, 76, 82),
    "Bosnia and Herzegovina": (74, 73, 75, 73, 72, 79),
    "Slovakia":         (75, 75, 75, 75, 73, 79),
    "Hungary":          (73, 73, 73, 74, 71, 77),
    "Romania":          (73, 73, 73, 74, 71, 76),
    "Bulgaria":         (70, 69, 71, 70, 68, 74),
    "Scotland":         (74, 74, 74, 74, 72, 78),
    "Wales":            (74, 73, 75, 74, 72, 82),   # Bale era fading
    "Republic of Ireland": (72, 71, 72, 72, 70, 75),
    "Norway":           (76, 75, 78, 75, 74, 87),   # Haaland
    "Sweden":           (76, 75, 76, 76, 74, 79),
    "Austria":          (76, 75, 76, 76, 74, 80),
    "Ukraine":          (75, 74, 76, 75, 73, 79),
    "Greece":           (72, 71, 72, 72, 70, 75),
    "Israel":           (71, 70, 72, 71, 69, 74),
    "North Macedonia":  (70, 69, 71, 70, 68, 74),
    "Albania":          (70, 69, 70, 70, 68, 73),
    "Iceland":          (72, 71, 72, 72, 70, 76),
    "Finland":          (71, 71, 71, 72, 69, 74),
    "Russia":           (74, 74, 74, 74, 72, 79),
    "Uzbekistan":       (69, 68, 69, 69, 67, 72),
    "Indonesia":        (67, 66, 67, 67, 65, 70),
    "Thailand":         (66, 65, 67, 66, 64, 69),
    "Vietnam":          (65, 64, 66, 65, 63, 68),
    "China PR":         (68, 67, 68, 68, 66, 71),
    "Iraq":             (70, 69, 71, 70, 68, 74),
    "Jordan":           (68, 67, 69, 68, 66, 71),
    "Curaçao":          (69, 68, 70, 69, 67, 72),
    "Burkina Faso":     (70, 69, 71, 70, 68, 74),
    "Zambia":           (67, 66, 68, 67, 65, 70),
    "Zimbabwe":         (67, 66, 68, 67, 65, 70),
    "Kenya":            (66, 65, 67, 66, 64, 69),
    "Tanzania":         (65, 64, 66, 65, 63, 68),
    "Uganda":           (66, 65, 67, 66, 64, 69),
    "Ethiopia":         (65, 64, 66, 65, 63, 68),
    "Myanmar":          (63, 62, 64, 63, 61, 66),
    "Eswatini":         (61, 60, 62, 61, 59, 64),
    "Benin":            (67, 66, 68, 67, 65, 70),
    "Malawi":           (64, 63, 65, 64, 62, 67),
    "Malaysia":         (65, 64, 66, 65, 63, 68),
    "Djibouti":         (60, 59, 61, 60, 58, 63),
    "Vanuatu":          (58, 57, 59, 58, 56, 61),
    "Guinea-Bissau":    (65, 64, 66, 65, 63, 68),
    "Samoa":            (59, 58, 60, 59, 57, 62),
    "North Korea":      (67, 66, 68, 67, 65, 70),
    "Cuba":             (65, 64, 66, 65, 63, 68),
}

print(f"\n  {len(MANUAL_RATINGS)} teams ke ratings ready hain")

# ─────────────────────────────────────────────────────────────
# FUNCTION: Get player rating features for a team
# ─────────────────────────────────────────────────────────────
DEFAULT_RATINGS = (70, 70, 70, 70, 68, 74)   # koi unknown team ke liye

def get_rating_features(team, prefix):
    """
    Rating features extract karo ek team ke liye.
    prefix = 'h' ya 'a' (home/away)
    """
    r = MANUAL_RATINGS.get(team, DEFAULT_RATINGS)
    overall, gk, attack, defense, depth, best = r

    # Derived features
    balance = (attack + defense) / 2           # overall squad balance
    star_gap = best - overall                  # star player ka advantage (e.g. Messi effect)

    return {
        f"{prefix}_overall":  overall,
        f"{prefix}_gk":       gk,
        f"{prefix}_attack":   attack,
        f"{prefix}_defense":  defense,
        f"{prefix}_depth":    depth,
        f"{prefix}_best":     best,
        f"{prefix}_balance":  round(balance, 2),
        f"{prefix}_star_gap": round(star_gap, 2),
    }


def get_rating_diff_features(home_team, away_team):
    """
    Difference features — yahi model ke liye most useful hain!
    Model ko direct difference chahiye, absolute values nahi.
    """
    h = MANUAL_RATINGS.get(home_team, DEFAULT_RATINGS)
    a = MANUAL_RATINGS.get(away_team, DEFAULT_RATINGS)

    return {
        "rating_overall_diff": h[0] - a[0],
        "rating_gk_diff":      h[1] - a[1],
        "rating_attack_diff":  h[2] - a[2],
        "rating_defense_diff": h[3] - a[3],
        "rating_depth_diff":   h[4] - a[4],
        "rating_best_diff":    h[5] - a[5],
    }


# ─────────────────────────────────────────────────────────────
# OPTION A: Process Kaggle CSV into team averages
# ─────────────────────────────────────────────────────────────
def process_kaggle_players(filepath):
    """
    Kaggle FIFA player CSV se national team averages compute karo.
    filepath = 'fc25_players.csv' (tumhara downloaded file)
    """
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.lower().str.strip()

    # Column dhundo
    print("  Columns found:", df.columns.tolist()[:20])

    # Nationality column
    nat_col = next((c for c in df.columns if 'nation' in c or 'country' in c), None)
    ovr_col = next((c for c in df.columns if 'overall' in c or 'ovr' == c), None)
    pos_col = next((c for c in df.columns if 'position' in c or 'pos' == c), None)

    if not nat_col or not ovr_col:
        print("  ERROR: Nationality ya overall column nahi mila!")
        return {}

    df = df.rename(columns={nat_col: "nationality", ovr_col: "overall_rating"})
    df["overall_rating"] = pd.to_numeric(df["overall_rating"], errors="coerce")
    df = df.dropna(subset=["overall_rating", "nationality"])

    # GK aur outfield alag karo
    if pos_col:
        df = df.rename(columns={pos_col: "position"})
        gk_df = df[df["position"].str.upper() == "GK"]
    else:
        gk_df = pd.DataFrame()

    team_ratings = {}
    for nation, grp in df.groupby("nationality"):
        top23 = grp.nlargest(23, "overall_rating")
        top11 = grp.nlargest(11, "overall_rating")
        gk_nation = gk_df[gk_df["nationality"] == nation] if len(gk_df) > 0 else pd.DataFrame()

        overall  = round(top11["overall_rating"].mean(), 1)
        depth    = round(top23["overall_rating"].mean(), 1)
        gk_rat   = round(gk_nation["overall_rating"].max(), 1) if len(gk_nation) > 0 else overall

        # Position-based attack/defense (agar columns hon)
        atk_cols = [c for c in df.columns if any(x in c for x in ["attacking", "finishing", "shooting"])]
        def_cols = [c for c in df.columns if any(x in c for x in ["defending", "interception", "marking"])]

        if atk_cols:
            attack = round(top11[atk_cols[0]].mean(), 1)
        else:
            attack = overall

        if def_cols:
            defense = round(top11[def_cols[0]].mean(), 1)
        else:
            defense = overall

        best = round(top23["overall_rating"].max(), 1)

        team_ratings[nation] = (overall, gk_rat, attack, defense, depth, best)

    print(f"  Kaggle data se {len(team_ratings)} teams processed!")
    return team_ratings


# Agar Kaggle CSV hai toh uncomment karo:
# if USE_KAGGLE_DATA:
#     kaggle_ratings = process_kaggle_players("fc25_players.csv")
#     MANUAL_RATINGS.update(kaggle_ratings)   # Kaggle data override karega
#     print(f"  Total teams with ratings: {len(MANUAL_RATINGS)}")


# ─────────────────────────────────────────────────────────────
# STEP A: Load existing ELO features + ADD player ratings
# ─────────────────────────────────────────────────────────────
print("\n[Step A] Loading existing features + adding player ratings...")

try:
    feat = pd.read_csv("features_elo.csv")
    print(f"  Loaded features_elo.csv: {feat.shape}")
    HAS_ELO = True
except FileNotFoundError:
    feat = pd.read_csv("features.csv")
    print(f"  Loaded features.csv: {feat.shape}")
    HAS_ELO = False

# Add player rating features to every row
print("  Adding player rating features...")

rating_rows = []
for _, row in feat.iterrows():
    h_team = row.get("home_team", "Unknown")
    a_team = row.get("away_team", "Unknown")

    h_rat = get_rating_features(h_team, "h")
    a_rat = get_rating_features(a_team, "a")
    diff  = get_rating_diff_features(h_team, a_team)

    rating_rows.append({**h_rat, **a_rat, **diff})

rat_df = pd.DataFrame(rating_rows)
feat_enhanced = pd.concat([feat.reset_index(drop=True), rat_df], axis=1)

print(f"  Enhanced features shape: {feat_enhanced.shape}")
print(f"  New rating columns added: {rat_df.columns.tolist()}")

# ─────────────────────────────────────────────────────────────
# STEP B: Train + Compare — Without vs With Player Ratings
# ─────────────────────────────────────────────────────────────
print("\n[Step B] Comparing accuracy — Without vs With Player Ratings...")

# Old feature columns
if HAS_ELO:
    OLD_COLS = ["h_form","h_gs","h_gc","h_gd","h_wr","h_mp",
                "a_form","a_gs","a_gc","a_gd","a_wr","a_mp",
                "neutral","tw","h_elo","a_elo","elo_diff","home_exp_win"]
else:
    OLD_COLS = ["h_form","h_gs","h_gc","h_gd","h_wr","h_mp",
                "a_form","a_gs","a_gc","a_gd","a_wr","a_mp","neutral","tw"]

OLD_COLS = [c for c in OLD_COLS if c in feat_enhanced.columns]

# New columns = old + ratings
RATING_COLS = [
    "rating_overall_diff", "rating_gk_diff",
    "rating_attack_diff",  "rating_defense_diff",
    "rating_depth_diff",   "rating_best_diff",
    "h_overall", "a_overall", "h_attack", "a_attack",
    "h_defense", "a_defense", "h_gk", "a_gk",
]
RATING_COLS = [c for c in RATING_COLS if c in feat_enhanced.columns]
NEW_COLS = OLD_COLS + RATING_COLS

y = feat_enhanced["result"]
split = int(len(feat_enhanced) * 0.8)
y_tr = y.iloc[:split];  y_te = y.iloc[split:]

def train_gbm(X_tr, y_tr, X_te, y_te, label):
    """Train GBM and return accuracy."""
    model = GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.05,
        max_depth=5, subsample=0.8,
        min_samples_leaf=20, random_state=42
    )
    model.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, model.predict(X_te)) * 100
    print(f"  {label:<45} {acc:.2f}%")
    return model, acc

print()
X_old = feat_enhanced[OLD_COLS].fillna(0)
m_old, acc_old = train_gbm(X_old.iloc[:split], y_tr, X_old.iloc[split:], y_te, "Without player ratings (ELO only)")

X_new = feat_enhanced[NEW_COLS].fillna(0)
m_new, acc_new = train_gbm(X_new.iloc[:split], y_tr, X_new.iloc[split:], y_te, "With player ratings added")

improvement = acc_new - acc_old
print(f"\n  📈 Improvement from player ratings: {improvement:+.2f}%")

# ─────────────────────────────────────────────────────────────
# STEP C: Feature Importances — Which ratings matter most?
# ─────────────────────────────────────────────────────────────
print("\n[Step C] Which player rating features matter most?")
imp = pd.Series(m_new.feature_importances_, index=NEW_COLS).sort_values(ascending=False)

print()
print(f"  {'Feature':<30} {'Importance':>12}  Bar")
print("  " + "-"*60)
for name, val in imp.head(15).items():
    bar = "█" * int(val * 120)
    tag = "  ⭐ RATING!" if "rating" in name else ""
    print(f"  {name:<30} {val:>12.4f}  {bar}{tag}")

# ─────────────────────────────────────────────────────────────
# STEP D: Save enhanced features + model
# ─────────────────────────────────────────────────────────────
print("\n[Step D] Saving enhanced features...")
feat_enhanced.to_csv("features_with_ratings.csv", index=False)
print(f"  features_with_ratings.csv saved: {feat_enhanced.shape}")

with open("model_best.pkl",   "wb") as f: pickle.dump(m_new, f)
with open("feature_cols.pkl", "wb") as f: pickle.dump(NEW_COLS, f)
print("  model_best.pkl updated!")
print("  feature_cols.pkl updated!")

# ─────────────────────────────────────────────────────────────
# STEP E: Update WC 2026 features
# ─────────────────────────────────────────────────────────────
print("\n[Step E] Adding player ratings to WC 2026 match features...")

try:
    wc_feat = pd.read_csv("features_wc2026_elo.csv")
    print(f"  Loaded features_wc2026_elo.csv: {wc_feat.shape}")
except FileNotFoundError:
    wc_feat = pd.read_csv("features_wc2026.csv")
    print(f"  Loaded features_wc2026.csv: {wc_feat.shape}")

wc_rating_rows = []
for _, row in wc_feat.iterrows():
    ht = row.get("home_team", "Unknown")
    at = row.get("away_team", "Unknown")
    h_rat = get_rating_features(ht, "h")
    a_rat = get_rating_features(at, "a")
    diff  = get_rating_diff_features(ht, at)
    wc_rating_rows.append({**h_rat, **a_rat, **diff})

wc_rat_df = pd.DataFrame(wc_rating_rows)
wc_enhanced = pd.concat([wc_feat.reset_index(drop=True), wc_rat_df], axis=1)
wc_enhanced.to_csv("features_wc2026_final.csv", index=False)
print(f"  features_wc2026_final.csv saved: {wc_enhanced.shape}")

# ─────────────────────────────────────────────────────────────
# STEP F: Quick WC 2026 Group Stage Predictions
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  WC 2026 — GROUP STAGE PREDICTIONS")
print("=" * 60)

wc_matches = pd.read_csv("wc2026_matches.csv")
model = m_new
classes = model.classes_

# Only predict known teams
missing_teams = set()
predictions = []

for _, row in wc_matches.iterrows():
    ht = str(row["home_team"])
    at = str(row["away_team"])

    if ht not in MANUAL_RATINGS: missing_teams.add(ht)
    if at not in MANUAL_RATINGS: missing_teams.add(at)

    # Build feature vector
    h_rat = get_rating_features(ht, "h")
    a_rat = get_rating_features(at, "a")
    diff  = get_rating_diff_features(ht, at)

    # Combine with ELO/form if available
    feat_row = {c: 0.33 for c in NEW_COLS}    # defaults
    feat_row.update(h_rat)
    feat_row.update(a_rat)
    feat_row.update(diff)
    feat_row["neutral"] = 1
    feat_row["tw"] = 4

    X_pred = pd.DataFrame([feat_row])[NEW_COLS].fillna(0)
    probs = model.predict_proba(X_pred)[0]
    pred  = model.predict(X_pred)[0]

    prob_dict = dict(zip(classes, probs))

    predictions.append({
        "date":     row["date"],
        "home":     ht,
        "away":     at,
        "pred":     pred,
        "p_home":   round(prob_dict.get("Home Win", 0) * 100, 1),
        "p_draw":   round(prob_dict.get("Draw", 0) * 100, 1),
        "p_away":   round(prob_dict.get("Away Win", 0) * 100, 1),
    })

print(f"\n  {'Date':<12} {'Home Team':<22} {'Away Team':<22} {'Prediction':<12} {'H%':>5} {'D%':>5} {'A%':>5}")
print("  " + "-" * 88)
for p in predictions:
    flag = "🔥" if p["p_home"] > 60 or p["p_away"] > 60 else "⚔️ "
    print(f"  {p['date'][:10]:<12} {p['home']:<22} {p['away']:<22} "
          f"{p['pred']:<12} {p['p_home']:>4.0f}% {p['p_draw']:>4.0f}% {p['p_away']:>4.0f}%  {flag}")

if missing_teams:
    print(f"\n  ⚠️  Teams not in ratings dict (used defaults): {sorted(missing_teams)}")
    print("     MANUAL_RATINGS dict mein inhe add karo for better accuracy!")

# Save predictions
pred_df = pd.DataFrame(predictions)
pred_df.to_csv("wc2026_predictions_with_ratings.csv", index=False)
print(f"\n  wc2026_predictions_with_ratings.csv saved!")

# ─────────────────────────────────────────────────────────────
# STEP G: Top Favorites based on squad ratings
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  WC 2026 SQUAD RATINGS — ALL TEAMS RANKED")
print("=" * 60)
print(f"\n  {'Rank':<5} {'Team':<25} {'Overall':>8} {'GK':>5} {'Attack':>7} {'Defense':>8} {'Depth':>6} {'Best':>5}")
print("  " + "-" * 70)

sorted_teams = sorted(MANUAL_RATINGS.items(), key=lambda x: x[1][0], reverse=True)
for rank, (team, (overall, gk, attack, defense, depth, best)) in enumerate(sorted_teams, 1):
    tier = "🥇" if rank <= 3 else "🥈" if rank <= 8 else "  "
    print(f"  {rank:<5} {team:<25} {overall:>8} {gk:>5} {attack:>7} {defense:>8} {depth:>6} {best:>5}  {tier}")

print(f"""
{"=" * 60}
  STEP 10 COMPLETE ✓
{"=" * 60}

  WHAT WE ADDED:
  ──────────────────────────────────────────────────────────
  8 rating features per team (16 total):
    overall, gk, attack, defense, depth, best, balance, star_gap

  6 difference features:
    overall_diff, gk_diff, attack_diff, defense_diff,
    depth_diff, best_diff

  Total new features: 22 player-rating features!

  HOW TO IMPROVE FURTHER:
  ──────────────────────────────────────────────────────────
  1. Download Kaggle FC25/FC26 dataset:
     kaggle.com/datasets/nyagami/ea-sports-fc-25-database-ratings-and-stats
     
     Phir uncomment karo: USE_KAGGLE_DATA = True
     Aur process_kaggle_players("fc25_players.csv") call karo

  2. Injured player penalty:
     e.g. Mbappe injured → France attack -= 5

  3. Tournament form:
     Teams jo recently achha kiya (Nations League, AFCON etc.)

  4. Squad age:
     Young team = more energy but less experience

  FILES CREATED:
  ──────────────────────────────────────────────────────────
  features_with_ratings.csv     ← full training data + ratings
  features_wc2026_final.csv     ← WC 2026 predict karo with this
  wc2026_predictions_with_ratings.csv  ← predictions!
  model_best.pkl                ← updated best model
  feature_cols.pkl              ← updated feature list

  NEXT STEP → Step 11: Full Tournament Simulation
  Group stage → Round of 32 → Quarterfinals → Final → 🏆
""")
