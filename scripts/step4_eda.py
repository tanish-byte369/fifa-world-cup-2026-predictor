"""
FIFA World Cup 2026 Match Predictor
Step 4: Exploratory Data Analysis (EDA)
Run AFTER step3_names.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────
df = pd.read_csv("results_clean.csv")
df["date"]        = pd.to_datetime(df["date"])
df["year"]        = df["date"].dt.year
df["month"]       = df["date"].dt.month
df["decade"]      = (df["year"] // 10) * 10
df["total_goals"] = df["home_score"] + df["away_score"]
df["scoreline"]   = df["home_score"].astype(str) + "-" + df["away_score"].astype(str)

print("="*55)
print("  Step 4: Exploratory Data Analysis (EDA)")
print("="*55)
print(f"\n  Loaded: {len(df):,} matches")

# ─────────────────────────────────────────────────────────
# EDA 1 — Goals per match (overall + by decade)
# ─────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  1. GOALS PER MATCH")
print("="*55)
print(f"\n  Overall average goals per match : {df['total_goals'].mean():.2f}")
print(f"  Home team scores on average     : {df['home_score'].mean():.2f}")
print(f"  Away team scores on average     : {df['away_score'].mean():.2f}")
print(f"  Home advantage (goal difference): {df['home_score'].mean() - df['away_score'].mean():.2f} extra goals")
print("\n  Goals per match by decade:")
decade_goals = df[df["year"] <= 2025].groupby("decade")["total_goals"].mean()
for decade, avg in decade_goals.items():
    bar = "█" * int(avg * 5)
    print(f"    {decade}s  {avg:.2f}  {bar}")
print("\n  → Notice: goals were higher in old eras (5+)")
print("    Modern football (1990+) averages ~2.75 goals")
print("    Reason: better tactics, fitness, goalkeepers")

# ─────────────────────────────────────────────────────────
# EDA 2 — Most common scorelines
# ─────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  2. MOST COMMON SCORELINES")
print("="*55)
top_scores = df["scoreline"].value_counts().head(10)
for score, count in top_scores.items():
    home, away = score.split("-")
    if int(home) > int(away):   outcome = "Home Win"
    elif int(home) < int(away): outcome = "Away Win"
    else:                        outcome = "Draw    "
    pct = count / len(df) * 100
    print(f"    {score:<6}  {outcome}  {count:>5,} times  ({pct:.1f}%)")
print("\n  → 1-0 is the MOST common result")
print("    Boring 0-0 draws happen 3,965 times (8%)")

# ─────────────────────────────────────────────────────────
# EDA 3 — Home advantage
# ─────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  3. HOME ADVANTAGE")
print("="*55)
for context, subset in [
    ("All Matches",    df),
    ("Non-Neutral",    df[df["neutral"]==False]),
    ("Neutral Venue",  df[df["neutral"]==True]),
    ("World Cup Only", df[df["tournament_type"]=="World Cup"]),
]:
    hw = (subset["result"]=="Home Win").mean()*100
    dw = (subset["result"]=="Draw").mean()*100
    aw = (subset["result"]=="Away Win").mean()*100
    print(f"\n  {context} ({len(subset):,} matches):")
    print(f"    Home Win: {hw:.1f}%  Draw: {dw:.1f}%  Away Win: {aw:.1f}%")
print("\n  → Home teams win MORE on home ground (50.7%)")
print("    At neutral venues: drops to 44.2%")
print("    World Cup (always neutral): 46.6%")
print("    This is why we add is_neutral as a feature!")

# ─────────────────────────────────────────────────────────
# EDA 4 — Top teams win rates
# ─────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  4. TOP TEAMS — WIN RATES")
print("="*55)
top_teams = ["Brazil","England","Germany","Argentina","France",
             "Spain","Italy","Netherlands","Portugal","Uruguay"]
print(f"\n  {'Team':<20} {'Played':>8} {'Wins':>6} {'Draws':>6} {'Win%':>6}")
print("  " + "-"*50)
for team in top_teams:
    mask   = (df["home_team"]==team) | (df["away_team"]==team)
    played = mask.sum()
    if played == 0: continue
    wins   = ((df["home_team"]==team)&(df["result"]=="Home Win")).sum() + \
             ((df["away_team"]==team)&(df["result"]=="Away Win")).sum()
    draws  = df[mask]["result"].eq("Draw").sum()
    losses = played - wins - draws
    print(f"  {team:<20} {played:>8,} {wins:>6,} {draws:>6,} {wins/played*100:>5.1f}%")
print("\n  → Brazil leads all-time with 63.5% win rate")
print("    Spain not in top matches count (fewer matches total)")

# ─────────────────────────────────────────────────────────
# EDA 5 — Key Head-to-Head rivalries
# ─────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  5. HEAD-TO-HEAD RIVALRIES")
print("="*55)
rivalries = [
    ("Brazil",    "Argentina"),
    ("England",   "Germany"),
    ("Brazil",    "Germany"),
    ("France",    "Germany"),
    ("Argentina", "Germany"),
]
for t1, t2 in rivalries:
    h2h = df[((df["home_team"]==t1)&(df["away_team"]==t2)) |
             ((df["home_team"]==t2)&(df["away_team"]==t1))]
    if len(h2h) == 0: continue
    t1_wins = ((df["home_team"]==t1)&(df["away_team"]==t2)&(df["result"]=="Home Win")).sum() + \
              ((df["away_team"]==t1)&(df["home_team"]==t2)&(df["result"]=="Away Win")).sum()
    t2_wins = len(h2h) - t1_wins - (h2h["result"]=="Draw").sum()
    draws   = (h2h["result"]=="Draw").sum()
    print(f"\n  {t1} vs {t2}  ({len(h2h)} matches)")
    print(f"    {t1}: {t1_wins} wins  |  Draws: {draws}  |  {t2}: {t2_wins} wins")

# ─────────────────────────────────────────────────────────
# EDA 6 — Draw rates
# ─────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  6. DRAW RATES BY TOURNAMENT")
print("="*55)
for tt in ["World Cup","Continental","Qualifier","Friendly","Other"]:
    sub = df[df["tournament_type"]==tt]
    rate = (sub["result"]=="Draw").mean()*100
    bar  = "█" * int(rate / 2)
    print(f"  {tt:<15} {rate:.1f}%  {bar}")
print("\n  → Friendlies have MORE draws (25.1%)")
print("    Teams don't try as hard in friendlies")
print("    World Cup has FEWER draws — teams fight harder")

# ─────────────────────────────────────────────────────────
# GENERATE CHARTS
# ─────────────────────────────────────────────────────────
print("\n  Generating EDA charts...")

BG='#0d1117'; CARD='#161b22'; BORDER='#30363d'
TEXT='#e6edf3'; MUTED='#8b949e'
GREEN='#3fb950'; BLUE='#58a6ff'; AMBER='#d29922'
RED='#f85149'; PURPLE='#bc8cff'

def card_ax(ax):
    ax.set_facecolor(CARD)
    for s in ax.spines.values(): s.set_edgecolor(BORDER); s.set_linewidth(1.2)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.label.set_color(MUTED); ax.xaxis.label.set_color(MUTED)
    return ax

fig, axes = plt.subplots(2, 3, figsize=(20, 12), facecolor=BG)
fig.suptitle('FIFA WC 2026 Predictor — EDA Charts', color=TEXT,
             fontsize=16, fontweight='bold', fontfamily='monospace', y=1.01)

# Plot 1 - Goals by decade
ax = card_ax(axes[0,0])
decade_goals = df[df["year"]<=2025].groupby("decade")["total_goals"].mean()
col1 = [BLUE if d>=1990 else MUTED for d in decade_goals.index]
ax.bar(decade_goals.index, decade_goals.values, width=8, color=col1, edgecolor=BG)
ax.axhline(df["total_goals"].mean(), color=AMBER, linewidth=1.5, linestyle='--')
ax.set_title('Avg Goals per Match by Decade', color=TEXT, fontsize=10, fontweight='bold', fontfamily='monospace')
ax.set_xlabel('Decade', fontsize=9); ax.set_ylabel('Avg Goals', fontsize=9)
ax.grid(axis='y', color=BORDER, linewidth=0.7, alpha=0.6); ax.set_axisbelow(True)

# Plot 2 - Scorelines
ax = card_ax(axes[0,1])
top10 = df["scoreline"].value_counts().head(10)
cols2 = [GREEN if s.split('-')[0]>s.split('-')[1] else
         RED if s.split('-')[0]<s.split('-')[1] else AMBER
         for s in top10.index]
ax.barh(top10.index[::-1], top10.values[::-1], color=cols2[::-1], edgecolor=BG)
ax.set_title('Most Common Scorelines', color=TEXT, fontsize=10, fontweight='bold', fontfamily='monospace')
ax.set_xlabel('Count', fontsize=9)
ax.tick_params(axis='y', colors=TEXT)
ax.grid(axis='x', color=BORDER, linewidth=0.7, alpha=0.6); ax.set_axisbelow(True)

# Plot 3 - Home advantage
ax = card_ax(axes[0,2])
contexts = ['All\nMatches','Non-\nNeutral','Neutral\nVenue','World\nCup']
hw = [48.5, 50.7, 44.2, 46.6]
aw = [28.8, 27.5, 32.7, 32.2]
x = np.arange(4); w = 0.3
ax.bar(x-w/2, hw, width=w, color=GREEN, label='Home Win%', edgecolor=BG, alpha=0.9)
ax.bar(x+w/2, aw, width=w, color=BLUE,  label='Away Win%', edgecolor=BG, alpha=0.9)
ax.set_xticks(x); ax.set_xticklabels(contexts, color=MUTED, fontsize=8)
ax.set_title('Home Advantage Analysis', color=TEXT, fontsize=10, fontweight='bold', fontfamily='monospace')
ax.legend(fontsize=8, facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT)
ax.grid(axis='y', color=BORDER, linewidth=0.7, alpha=0.6); ax.set_axisbelow(True)

# Plot 4 - Top team win rates
ax = card_ax(axes[1,0])
teams_wr = []
for team in ["Brazil","England","Germany","Argentina","France","Spain","Italy","Mexico","Netherlands","Portugal"]:
    mask = (df["home_team"]==team)|(df["away_team"]==team)
    played = mask.sum()
    if played < 100: continue
    wins = ((df["home_team"]==team)&(df["result"]=="Home Win")).sum() + \
           ((df["away_team"]==team)&(df["result"]=="Away Win")).sum()
    teams_wr.append((team, wins/played*100))
teams_wr.sort(key=lambda x: x[1])
tnames, twins = zip(*teams_wr)
col4 = [GREEN if w>=55 else BLUE if w>=50 else AMBER for w in twins]
ax.barh(list(tnames), list(twins), color=col4, edgecolor=BG, height=0.6)
ax.axvline(50, color=AMBER, linewidth=1.5, linestyle='--', alpha=0.7)
ax.set_title('Win Rate — Top Teams', color=TEXT, fontsize=10, fontweight='bold', fontfamily='monospace')
ax.set_xlabel('Win %', fontsize=9)
ax.tick_params(axis='y', colors=TEXT, labelsize=8.5)
ax.grid(axis='x', color=BORDER, linewidth=0.7, alpha=0.6); ax.set_axisbelow(True)

# Plot 5 - Goal distribution
ax = card_ax(axes[1,1])
modern = df[df["year"]>=1990]
ax.hist(modern["home_score"], bins=range(0,9), color=GREEN, alpha=0.7,
        label=f'Home (avg={modern["home_score"].mean():.2f})', density=True, edgecolor=BG)
ax.hist(modern["away_score"], bins=range(0,9), color=BLUE, alpha=0.7,
        label=f'Away (avg={modern["away_score"].mean():.2f})', density=True, edgecolor=BG)
ax.set_title('Goals Distribution (1990+)', color=TEXT, fontsize=10, fontweight='bold', fontfamily='monospace')
ax.set_xlabel('Goals Scored', fontsize=9); ax.set_ylabel('Frequency', fontsize=9)
ax.legend(fontsize=8, facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT)
ax.grid(axis='y', color=BORDER, linewidth=0.7, alpha=0.6); ax.set_axisbelow(True)

# Plot 6 - Draw rates
ax = card_ax(axes[1,2])
draw_rates = {'Friendly':25.1,'Continental':23.5,'World Cup':21.2,'Qualifier':21.0,'Other':20.8}
dr_sorted = dict(sorted(draw_rates.items(), key=lambda x: x[1]))
col6 = [AMBER if v>=24 else BLUE if v>=22 else MUTED for v in dr_sorted.values()]
ax.barh(list(dr_sorted.keys()), list(dr_sorted.values()), color=col6, edgecolor=BG, height=0.55)
ax.axvline(22.7, color=AMBER, linewidth=1.5, linestyle='--', alpha=0.7)
ax.set_title('Draw Rate by Tournament Type', color=TEXT, fontsize=10, fontweight='bold', fontfamily='monospace')
ax.set_xlabel('Draw %', fontsize=9)
ax.tick_params(axis='y', colors=TEXT, labelsize=9.5)
ax.grid(axis='x', color=BORDER, linewidth=0.7, alpha=0.6); ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig("eda_charts.png", dpi=130, bbox_inches='tight', facecolor=BG, edgecolor='none')
print("  Charts saved as: eda_charts.png")

print("\n" + "="*55)
print("  STEP 4 COMPLETE ✓")
print("="*55)
print("""
  WHAT WE LEARNED:
  ──────────────────────────────────────────────────
  1. Goals are FALLING over time (5+ → ~2.75 modern)
     → Model should use recent data more

  2. Home teams score 0.57 MORE goals per match
     → is_neutral is a critical feature

  3. Most common score is 1-0
     → Tight matches are the norm

  4. Brazil 63.5% win rate — strongest team overall
     Draw rates: Friendly > Continental > WC

  5. Brazil vs Argentina = almost 50-50 rivalry
     (43 Brazil wins, 41 Argentina wins, 26 draws)

  THESE PATTERNS = what our ML model will learn!

  NEXT STEP → Step 5: Feature Engineering
  (Build the actual numbers our model will use)
""")
