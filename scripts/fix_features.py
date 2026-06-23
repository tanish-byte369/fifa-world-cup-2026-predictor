"""
QUICK FIX — Run this BEFORE step6_model.py
Yeh features.csv ko rebuild karega correct column names ke saath
"""
import pandas as pd
import numpy as np
import time

print("Rebuilding features.csv with correct column names...")

df = pd.read_csv("results_clean.csv")
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# Build team cache
all_teams = pd.concat([df["home_team"], df["away_team"]]).unique()
cache = {}
for team in all_teams:
    m = df[(df["home_team"]==team)|(df["away_team"]==team)].copy()
    m["s"] = np.where(m["home_team"]==team, m["home_score"], m["away_score"])
    m["c"] = np.where(m["home_team"]==team, m["away_score"], m["home_score"])
    m["w"] = ((m["home_team"]==team)&(m["result"]=="Home Win")) | \
             ((m["away_team"]==team)&(m["result"]=="Away Win"))
    m["p"] = np.where(m["w"], 3, np.where(m["result"]=="Draw", 1, 0))
    cache[team] = m[["date","s","c","w","p"]].reset_index(drop=True)

print(f"Cache built for {len(all_teams)} teams")

def get_stats(team, before_date, px):
    t    = cache.get(team)
    past = t[t["date"] < before_date] if t is not None else pd.DataFrame()
    if len(past) < 2:
        return {f"{px}_form":0.33, f"{px}_gs":1.0, f"{px}_gc":1.0,
                f"{px}_gd":0.0,   f"{px}_wr":0.33, f"{px}_mp":0}
    l5  = past.tail(5)
    l10 = past.tail(10)
    l20 = past.tail(20)
    gs  = float(l10["s"].mean())
    gc  = float(l10["c"].mean())
    return {
        f"{px}_form": round(float(l5["p"].sum()  / (len(l5)*3)), 4),
        f"{px}_gs":   round(gs, 4),
        f"{px}_gc":   round(gc, 4),
        f"{px}_gd":   round(gs - gc, 4),
        f"{px}_wr":   round(float(l20["w"].mean()), 4),
        f"{px}_mp":   len(past),
    }

print("Building features row by row (takes ~2 mins)...")
rows = []
total = len(df)
start = time.time()

for i, row in df.iterrows():
    if i % 5000 == 0:
        pct = i/total*100
        print(f"  {i:>6,}/{total:,}  ({pct:.0f}%)")

    hf = get_stats(row["home_team"], row["date"], "h")
    af = get_stats(row["away_team"], row["date"], "a")
    rows.append({
        **hf, **af,
        "neutral": int(row["neutral"]),
        "tw":      row["tournament_weight"],
        "result":  row["result"],
    })

feat = pd.DataFrame(rows)
feat = feat[(feat["h_mp"] >= 5) & (feat["a_mp"] >= 5)]
feat.to_csv("features.csv", index=False)

print(f"\nDone! features.csv saved: {feat.shape}")
print(f"Columns: {feat.columns.tolist()}")
print(f"\nResult distribution:")
print(feat["result"].value_counts())
print("\nNow run: python step6_model.py")
