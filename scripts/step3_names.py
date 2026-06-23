"""
FIFA World Cup 2026 Match Predictor
Step 3: Team Name Standardization
Run AFTER step2_clean.py
"""

import pandas as pd

print("="*55)
print("  Step 3: Team Name Standardization")
print("="*55)

# ─────────────────────────────────────────────────────────
# LOAD CLEAN DATA
# ─────────────────────────────────────────────────────────
df = pd.read_csv("results_clean.csv")
print(f"\n  Loaded: {len(df):,} matches")

# ─────────────────────────────────────────────────────────
# WHY DO WE NEED THIS STEP?
# ─────────────────────────────────────────────────────────
# Countries change names over time.
# Example: Yugoslavia split into Serbia, Croatia, etc. in 1992.
# In our data:
#   - "Yugoslavia" played 483 matches (1920-1992)
#   - "Serbia"     played 348 matches (1994-now)
#
# When we later compute "Serbia's last 5 matches" or
# "Serbia vs Brazil head-to-head", we want to include
# Yugoslavia's matches too — it's the same country!
#
# So we RENAME all old names to modern names.

# ─────────────────────────────────────────────────────────
# THE RENAMING MAP
# Only rename teams that actually appear in OUR dataset
# ─────────────────────────────────────────────────────────
name_map = {
    # Old Name              : New Name
    "Yugoslavia"            : "Serbia",
    "FR Yugoslavia"         : "Serbia",
    "Serbia and Montenegro" : "Serbia",
    "Czechoslovakia"        : "Czech Republic",
    "German DR"             : "Germany",       # East Germany
    "Soviet Union"          : "Russia",
    "CIS"                   : "Russia",        # Commonwealth of Independent States
    "Zaïre"                 : "DR Congo",
    "Zaire"                 : "DR Congo",
    "Burma"                 : "Myanmar",
    "Swaziland"             : "Eswatini",
    "Macedonia"             : "North Macedonia",
    "Western Samoa"         : "Samoa",
    "Netherlands Antilles"  : "Curaçao",
    "Irish Free State"      : "Republic of Ireland",
    "Éire"                  : "Republic of Ireland",
    "United Arab Republic"  : "Egypt",
    "Gold Coast"            : "Ghana",
    "Nyasaland"             : "Malawi",
    "Malaya"                : "Malaysia",
    "Dutch East Indies"     : "Indonesia",
    "Tanganyika"            : "Tanzania",
    "Dahomey"               : "Benin",
    "Upper Volta"           : "Burkina Faso",
    "Northern Rhodesia"     : "Zambia",
    "Southern Rhodesia"     : "Zimbabwe",
    "New Hebrides"          : "Vanuatu",
    "Portuguese Guinea"     : "Guinea-Bissau",
    "French Somaliland"     : "Djibouti",
}

# ─────────────────────────────────────────────────────────
# APPLY THE RENAMING
# ─────────────────────────────────────────────────────────
print("\n  Applying name changes...")

# Count how many rows change
changed_home = df["home_team"].isin(name_map.keys()).sum()
changed_away = df["away_team"].isin(name_map.keys()).sum()
print(f"  Rows where home_team changes: {changed_home}")
print(f"  Rows where away_team changes: {changed_away}")

# Do the actual replacement
df["home_team"] = df["home_team"].replace(name_map)
df["away_team"] = df["away_team"].replace(name_map)

print("\n  Name changes applied:")
for old, new in name_map.items():
    print(f"    {old:<35} → {new}")

# ─────────────────────────────────────────────────────────
# VERIFY — Check Serbia now has more history
# ─────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  VERIFICATION — Serbia's history grew:")
print("="*55)

serbia = df[(df["home_team"] == "Serbia") | (df["away_team"] == "Serbia")]
print(f"\n  Serbia matches (including Yugoslavia era): {len(serbia)}")
print(f"  Earliest Serbia match: {serbia['date'].min()}")
print(f"  Latest Serbia match:   {serbia['date'].max()}")
print("\n  Sample of earliest matches (Yugoslavia era):")
print(serbia[["date","home_team","away_team","tournament"]].head(5).to_string(index=False))

# ─────────────────────────────────────────────────────────
# CHECK — Any old names still in data?
# ─────────────────────────────────────────────────────────
print("\n  Checking for leftover old names...")
all_teams = set(pd.concat([df["home_team"], df["away_team"]]).unique())
leftover = [name for name in name_map.keys() if name in all_teams]
if leftover:
    print(f"  ⚠  Still found: {leftover}")
else:
    print("  ✅  All old names successfully replaced!")

# ─────────────────────────────────────────────────────────
# SAVE THE MAPPING TABLE (for reference)
# ─────────────────────────────────────────────────────────
map_df = pd.DataFrame(
    [(old, new) for old, new in name_map.items()],
    columns=["old_name", "new_name"]
)
map_df.to_csv("team_name_map.csv", index=False)
print(f"\n  Saved: team_name_map.csv ({len(map_df)} mappings)")

# ─────────────────────────────────────────────────────────
# SAVE UPDATED CLEAN FILE
# ─────────────────────────────────────────────────────────
df.to_csv("results_clean.csv", index=False)
print(f"  Saved: results_clean.csv (updated with standardized names)")

# ─────────────────────────────────────────────────────────
# FINAL TEAM COUNT
# ─────────────────────────────────────────────────────────
all_teams_after = pd.concat([df["home_team"], df["away_team"]]).nunique()
print(f"\n  Unique teams before: 336")
print(f"  Unique teams after:  {all_teams_after}  (reduced because old names merged)")

print("\n" + "="*55)
print("  STEP 3 COMPLETE ✓")
print("="*55)
print("""
  WHAT WE DID:
  ──────────────────────────────────────────────────
  • Renamed ~28 old country names to modern names
  • Yugoslavia → Serbia (483 extra matches added!)
  • Czechoslovakia → Czech Republic
  • German DR → Germany (East Germany)
  • Soviet Union → Russia
  • + 24 more changes

  WHY IT MATTERS:
  ──────────────────────────────────────────────────
  • Head-to-head stats now include full history
  • Recent form uses complete team records
  • Model gets more accurate data to learn from

  FILES UPDATED:
  ──────────────────────────────────────────────────
  results_clean.csv    ← updated (same file, better names)
  team_name_map.csv    ← new (full mapping table)

  NEXT STEP → Step 4: Exploratory Data Analysis (EDA)
  (We look at patterns, charts, and insights in the data)
""")
