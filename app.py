#==========================================
# PLaySearch - Find more about your favorite player
# Streamlit project
#==========================================
from pathlib import Path

import pandas as pd
import streamlit as st

from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

#==========================================
#1. Page settings
#==========================================
st.set_page_config(page_title="PLaySearch", page_icon=":soccer:", layout="centered")

# ==========================================
# 2. Load the data 
# ==========================================
@st.cache_data   # remember the result, so the CSV is only read once and not on every click
def load_data():
    # Look for the CSV in the same folder as app.py, so it works from any terminal folder
    df = pd.read_csv(Path(__file__).parent / "dataset - 2020-09-24.csv")
    df = df.fillna(0)   # empty cell = "stat does not apply to this position" -> 0
    return df

df = load_data()

# ==========================================
# 3. Header: name + slogan
# ==========================================
st.title("⚽ PLaySearch")
st.caption("Find more about your favorite player")

# ==========================================
# 4. Search bar
# ==========================================
def search_player(name):
    """Return all players whose name contains the search text (not case-sensitive).
    Same as notebook 3.1, plus regex=False so special characters like ( or + don't cause errors."""
    mask = df["Name"].str.contains(name, case=False, na=False, regex=False)
    return df[mask]

# Session state = Streamlit's "memory" between re-runs.
# The first time the app runs, no player has been selected yet.
if "selected_player" not in st.session_state:
    st.session_state["selected_player"] = None

# The search bar itself. Whatever the user types ends up in the variable "search".
search = st.text_input("🔍 Search a player", placeholder="Type a name, e.g. Salah").strip()   # .strip() removes spaces around the text

if search:   # only search when something has been typed (an empty text counts as False)
    results = search_player(search)

    if results.empty:   # .empty is True when no rows were found
        st.info("No player found. Check the spelling or try part of the name.")
    else:
        # Your design: show at most 3 players. Most appearances first, so well-known players come on top.
        top3 = results.sort_values("Appearances", ascending=False).head(3)

        if len(results) > 3:
            st.caption(f"Showing 3 of {len(results)} players. Type more of the name to narrow it down.")

        # One button per player. iterrows() loops over the rows: index = row number, player = that row.
        for index, player in top3.iterrows():
            label = f"{player['Name']}  ·  {player['Club']}  ·  {player['Position']}"
            # key = a unique name for each button, so Streamlit can tell them apart
            if st.button(label, key=f"search_{index}", width="stretch"):
                st.session_state["selected_player"] = index   # remember who was clicked

# ==========================================
# 5. Player card
# ==========================================
# A dictionary: for each position, the 6 stats that describe that role best
POSITION_STATS = {
    "Forward":    ["Goals", "Assists", "Shots on target", "Big chances created", "Shooting accuracy %", "Hit woodwork"],
    "Midfielder": ["Goals", "Assists", "Passes", "Big chances created", "Tackles", "Interceptions"],
    "Defender":   ["Tackles", "Interceptions", "Clearances", "Blocked shots", "Clean sheets", "Tackle success %"],
    "Goalkeeper": ["Clean sheets", "Saves", "Goals conceded", "Penalties saved", "High Claims", "Errors leading to goal"],
}

def show_player_card(index):
    """Draw a card with the most important data for this player's position."""
    player = df.loc[index]                 # the row of this player
    apps = int(player["Appearances"])

    # Everything inside this "with" block is drawn inside one box with a border = the card
    with st.container(border=True):

        # --- Top of the card: name and basic info ---
        st.subheader(player["Name"])
        # A few players have no nationality, age or jersey number in the CSV (fillna made it 0),
        # so we only show the info that is really there
        info = [player["Club"], player["Position"]]
        if player["Nationality"] != 0:
            info.append(player["Nationality"])
        if player["Age"] > 0:
            info.append(f"Age {int(player['Age'])}")
        if player["Jersey Number"] > 0:
            info.append(f"#{int(player['Jersey Number'])}")
        st.caption("  ·  ".join(info))   # .join() glues the pieces together with a dot in between

        # --- Row 1: the same 3 numbers for every position ---
        col1, col2, col3 = st.columns(3)   # split the width into 3 equal columns
        col1.metric("Appearances", apps)
        col2.metric("Wins", int(player["Wins"]))
        # :.0% shows 0.73 as "73%". Players with 0 matches get "–" (you can't divide by 0)
        col3.metric("Win rate", f"{player['Wins'] / apps:.0%}" if apps > 0 else "–")

        # --- Rows 2 and 3: the 6 stats for this position ---
        st.markdown(f"**Key stats for a {player['Position'].lower()}**")
        stats = POSITION_STATS[player["Position"]]   # pick the right list from the dictionary

        # Show the 6 stats in rows of 3: first stats 0–2, then stats 3–5
        for row_start in range(0, len(stats), 3):          # row_start = 0, then 3
            cols = st.columns(3)
            # zip() pairs each column with one stat: (column 1, stat 1), (column 2, stat 2)...
            for col, stat in zip(cols, stats[row_start:row_start + 3]):
                value = player[stat]
                if "%" in stat:
                    # % columns are stored as TEXT in the CSV (like "45%"), so we show them as they are
                    col.metric(stat, value if value != 0 else "–")
                else:
                    col.metric(stat, int(value))
                    if apps > 0:
                        col.caption(f"{value / apps:.2f} per match")   # per match, like in the notebook

# ==========================================
# 6. Best and underrated players per position (the 4 chips)
# ==========================================
# Columns the model may NOT use (same list as notebook 5a)
NOT_FEATURES = ["Name", "Jersey Number", "Club", "Position", "Nationality", "Age",
                "Appearances", "Wins", "Losses", "Clean sheets", "Goals conceded",
                "Goals per match", "Passes per match", "Shooting accuracy %",
                "Tackle success %", "Cross accuracy %"]

@st.cache_data   # the model is trained once per position, then remembered
def score_players(position, min_apps=20):
    """Train Ridge for one position (notebook 5f) and return EVERY player with
    his real and predicted win rate, plus the R² of the model."""
    # --- Prepare X and y, same as notebook 5a ---
    players = df[(df["Position"] == position) & (df["Appearances"] >= min_apps)].copy()
    features = [c for c in df.columns if c not in NOT_FEATURES and players[c].sum() > 0]
    X = players[features].div(players["Appearances"], axis=0)   # stats per match
    y = players["Wins"] / players["Appearances"]                # win rate

    # --- Test and train Ridge, same as notebook 5f ---
    model = make_pipeline(StandardScaler(), Ridge(alpha=30))
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    r2 = cross_val_score(model, X, y, cv=kf, scoring="r2").mean()

    model.fit(X, y)
    players["Real win rate"] = y
    players["Predicted win rate"] = model.predict(X)
    return players, r2

st.markdown("#### 🏆 Best players per position")

# The text on each chip (with an emoji), and the position name it stands for in the data
POSITIONS = {"🧤 Goalkeeper": "Goalkeeper", "🛡️ Defender": "Defender",
             "⚙️ Midfielder": "Midfielder", "⚡ Forward": "Forward"}

# st.pills = a row of clickable chips. It gives back the text of the clicked chip (or None)
chip = st.pills("Choose a position", options=list(POSITIONS.keys()), label_visibility="collapsed")

# A switch with 2 options. default="Best" so one option is chosen from the start.
mode = st.segmented_control("Show", options=["Best", "Underrated"], default="Best",
                            label_visibility="collapsed")

if chip and mode:   # both must be chosen (mode becomes None if the user clicks it off)
    position = POSITIONS[chip]
    players, r2 = score_players(position)   # trained once, then remembered (cached)

    if mode == "Best":
        # Best = highest predicted win rate
        top3 = players.sort_values("Predicted win rate", ascending=False).head(3)
        st.caption(f"Top 3 {position.lower()}s by predicted win rate · model reliability R² = {r2:.2f}")
    else:
        # Underrated = stats look much better than the results.
        # A new column: predicted minus real. A big positive number = underrated.
        players["Difference"] = players["Predicted win rate"] - players["Real win rate"]
        top3 = players.sort_values("Difference", ascending=False).head(3)
        st.caption(f"Top 3 underrated {position.lower()}s: their stats predict more wins than their team got "
                   f"· model reliability R² = {r2:.2f}")

    if r2 < 0:
        st.warning("⚠️ This ranking is not reliable: there are too few players "
                   "in this position for the model to learn from.")

    medals = ["🥇", "🥈", "🥉"]
    for medal, (index, player) in zip(medals, top3.iterrows()):
        label = (f"{medal} {player['Name']}  ·  {player['Club']}  ·  "
                 f"predicted {player['Predicted win rate']:.0%}  ·  real {player['Real win rate']:.0%}")
        if st.button(label, key=f"best_{index}", width="stretch"):
            st.session_state["selected_player"] = index

# ==========================================
# 7. Show the player card
# ==========================================
# This must come AFTER all the buttons (search + rankings). Streamlit runs from top to bottom,
# so a click must be saved in the memory first, before the card is drawn.
if st.session_state["selected_player"] is not None:
    st.divider()   # a thin line between the rankings and the card
    show_player_card(st.session_state["selected_player"])
