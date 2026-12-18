# ⚽ PLaySearch

**Find more about your favorite player.**

PLaySearch is a small prototype that lets you search Premier League players, see a card with the stats that matter for their position, and discover the **best** and **underrated** players per position with a machine learning model that explains its choices.

It was made as a school assignment (HAN minor, Techniek, Blok 3): experiment with Python and Jupyter Notebook, apply what we learned in the SIG lessons (supervised learning with scikit-learn and explainable AI), and turn the result into a working prototype with Streamlit.

> **PL** + **Search** = **PLaySearch**: the "PL" stands for Premier League.

---

## Contents

1. [What the app does](#1-what-the-app-does)
2. [Quick start](#2-quick-start)
3. [Project structure](#3-project-structure)
4. [How it works – the big picture](#4-how-it-works--the-big-picture)
5. [The process step by step (notebook)](#5-the-process-step-by-step-notebook)
6. [Data decisions](#6-data-decisions)
7. [The model: an experiment with 3 models](#7-the-model-an-experiment-with-3-models)
8. [Best vs. underrated players](#8-best-vs-underrated-players)
9. [Explainable AI (XAI)](#9-explainable-ai-xai)
10. [The complex code explained](#10-the-complex-code-explained)
11. [Link to the SIG lessons](#11-link-to-the-sig-lessons)
12. [Conclusions and limitations](#12-conclusions-and-limitations)

---

## 1. What the app does

| Feature | What the user sees |
|---|---|
| 🔍 **Search bar** | Type (part of) a name, in any case: `salah`, `SALAH` or `sal`. Shows at most 3 players, most matches played first. |
| 🃏 **Player card** | Club, position, nationality, age and shirt number, then appearances, wins and win rate, then **6 key stats chosen for that position**, each also shown per match. |
| 🏆 **4 position chips** | 🧤 Goalkeeper · 🛡️ Defender · ⚙️ Midfielder · ⚡ Forward |
| 🔀 **Best / Underrated switch** | **Best**: the top 3 by the model's predicted win rate. **Underrated**: the top 3 whose stats predict many more wins than their team got. |
| 📏 **Honesty** | Every ranking shows the model's reliability (R²). Goalkeepers get a warning because their model is not reliable. |

Key stats on the card per position:

| Position | Stats on the card |
|---|---|
| Forward | Goals, Assists, Shots on target, Big chances created, Shooting accuracy %, Hit woodwork |
| Midfielder | Goals, Assists, Passes, Big chances created, Tackles, Interceptions |
| Defender | Tackles, Interceptions, Clearances, Blocked shots, Clean sheets, Tackle success % |
| Goalkeeper | Clean sheets, Saves, Goals conceded, Penalties saved, High Claims, Errors leading to goal |

---

## 2. Quick start

You need **Python 3.10 or newer**.

```bash
# 1. Get the code
git clone https://github.com/JSolChacon/PlaySearch.git
cd PlaySearch

# 2. (Recommended) make a virtual environment: a private set of packages for this project
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Install the packages
python -m pip install -r requirements.txt

# 4. Start the app
python -m streamlit run app.py
```

Your browser opens at **http://localhost:8501**. If it doesn't, open that address yourself.
`localhost` means "this computer": the app runs on your own laptop. Keep the terminal open while you use it, and press **Ctrl+C** in the terminal to stop it.

To open the notebook: open `explore.ipynb` in VS Code (with the Python and Jupyter extensions) or run `jupyter notebook`, then click **Run All**.

---

## 3. Project structure

```
PlaySearch/
├── app.py                      ← the Streamlit prototype (the app)
├── explore.ipynb               ← the experiment notebook: every step explained
├── dataset - 2020-09-24.csv    ← the data: 571 Premier League players, 59 columns
├── requirements.txt            ← the Python packages to install
└── README.md                   ← this file
```

**The notebook is where the thinking happens; the app is where the result is used.** Every function in `app.py` was first built and tested in a notebook step, and the comments in the app point back to that step (for example "same as notebook 5a").

---

## 4. How it works – the big picture

```
            dataset - 2020-09-24.csv
                       │
                       ▼
        Load + clean (empty cells → 0)
                       │
        ┌──────────────┼───────────────────────────┐
        ▼              ▼                           ▼
   Search bar     Position chip          Ridge model per position
   (name)         (+ Best/Underrated)    (stats per match → win rate)
        │              │                           │
        │              └────────── top 3 ◄─────────┘
        │                            │
        └──────────► click a player ◄┘
                          │
                          ▼
                     Player card
```

**The data:** a CSV with 571 Premier League players (saved on 24 September 2020). The numbers are **career totals in the Premier League**, not one season. Each row is one player with his club, position, age and up to 59 stats (goals, passes, tackles, saves …).

---

## 5. The process step by step (notebook)

`explore.ipynb` follows the order in which the project was built. Every code cell has an explanation above it with the same structure: **What · Why · How it works · What you should see**. In VS Code, open the **Outline** panel to jump between steps.

| Step | What we did | Why it matters |
|---|---|---|
| **0** Setup | Load the CSV into a table (`df`) and fill empty cells | Every other step uses this table |
| **1** Explore | Columns, players per position, one example player | You can only make good choices if you know your data |
| **2** Clean | Check that no empty cells are left | Empty cells break sorting and models |
| **3** Search | `search_player()`: find a player by (part of) a name | Becomes the search bar of the app |
| **4** Rank | `top_players()`: top list per position for one stat, per match | First version of the rankings |
| **5a** Prepare | X = stats per match, y = win rate | A model needs numbers in and one answer out |
| **5b** Visualise (EDA) | Histogram, correlation chart, scatter plot | See for ourselves which stats go with winning, before any model |
| **5c** Compare 3 models | Linear Regression, KNN, Decision Tree with cross-validation | Pick a model with a fair test, not a guess |
| **5d** XAI | Look at the coefficients of Linear Regression | Know *why* the model decides |
| **5e** Fix overfitting | Ridge + GridSearchCV to choose alpha | Linear Regression failed on other positions |
| **5f** Best player | Predicted win rate per player, all positions | The final ranking the app shows |
| **6** Prototype | `app.py` with Streamlit | Turns the notebook into a tool other people can use |

---

## 6. Data decisions

| Decision | Reason |
|---|---|
| **Empty cells become 0** | An empty cell means "this stat does not apply to this position" (for example *Saves* only exists for goalkeepers). We always compare players **within one position**, so a 0 never makes an unfair comparison. scikit-learn models also refuse empty cells (`Input X contains NaN`). |
| **Players with 0 appearances stay in the data** | You still want to find them with the search bar. Rankings and the model only use players with **at least 20 matches**, because a player with 1 match and 1 goal is not really better than Salah. |
| **Per match, not totals** | The data holds career totals. A player with 300 matches almost always has more goals than one with 50. Dividing by appearances makes them comparable. |
| **Target = win rate** (wins ÷ appearances) | "Best player" needs something to measure. Win rate is in the data and is what a team ultimately wants. |
| **Clean sheets and Goals conceded are left out of the model** | They mostly measure the **team's** defence, not the individual player. Leaving them out makes R² lower but the model more honest. |
| **% columns are not used by the model** | Columns like *Shooting accuracy %* are stored as **text** (`"45%"`) in the CSV. The app shows them on the card as they are. |

---

## 7. The model: an experiment with 3 models

**The question the model answers:** *"If we only know a player's stats per match, what win rate would we expect?"*
That predicted win rate is the player's **"best player" score**.

### Step 1 – Compare 3 models (defenders, 5-fold cross-validation)

| Model | How it works | R² |
|---|---|---|
| **Linear Regression** | Gives every stat a weight and adds them up | **0.27** ✅ |
| KNN (k = 5) | Averages the 5 most similar players | 0.17 |
| Decision Tree (depth 3) | Asks yes/no questions about the stats | 0.19 |

**How to read R²:** 1 = perfect prediction, 0 = no better than always guessing the average, below 0 = worse than that. An R² of 0.27 means the stats explain about 27% of the differences in win rate; the rest is the team, the coach and luck.

### Step 2 – Overfitting found, fixed with Ridge

Linear Regression worked for defenders but **failed** on the other positions. With ~32 stats and only 33–130 players, it memorised the training players instead of learning general patterns (**overfitting**). **Ridge** is Linear Regression with a "brake" on large weights:

| Position | Players | Linear Regression R² | **Ridge (alpha = 30) R²** |
|---|---|---|---|
| Forward | 81 | 0.02 | **0.32** |
| Midfielder | 130 | 0.05 | **0.23** |
| Defender | 117 | 0.27 | **0.38** |
| Goalkeeper | 33 | −1.73 | **−0.40** ⚠️ |

### Step 3 – Choosing alpha with GridSearchCV

`alpha` is the strength of the brake. Too small → overfitting; too large → the model learns almost nothing (underfitting). GridSearchCV tried 7 values with 5-fold cross-validation (forwards):

| alpha | 0.1 | 1 | 3 | 10 | **30** | 100 | 300 |
|---|---|---|---|---|---|---|---|
| R² | 0.10 | 0.18 | 0.24 | 0.29 | **0.32** | 0.31 | 0.23 |

**alpha = 30** was best for forwards and midfielders, and nearly best for defenders (0.38 vs 0.39 at alpha 10), so the app uses one value for every position.

---

## 8. Best vs. underrated players

Every player gets two numbers:

| Column | Question it answers | Source |
|---|---|---|
| **Real win rate** | How often did his team actually win when he played? | The CSV: wins ÷ appearances. Includes team, coach and luck. |
| **Predicted win rate** | How often would you expect him to win, judging only by his own stats? | The Ridge model |

- **Best** = sort on **predicted** win rate. This judges the player by what *he* does.
- **Underrated** = sort on **predicted − real**. Big positive gap: his stats promise more wins than his team delivered.

| Chip | Best (top 3) | Underrated (top 3) |
|---|---|---|
| ⚡ Forward | Salah, Agüero, Aubameyang | Trossard, Bowen, Vydra |
| ⚙️ Midfielder | Pulisic, Pogba, Dele Alli | McDonald, Cairney, Forshaw |
| 🛡️ Defender | Zinchenko, Alexander-Arnold, Laporte | Jamal Lewis, Webster, Le Marchand |
| 🧤 Goalkeeper | Ederson, Alisson, Karius | Ramsdale, Ryan, Ruddy |

**Best** is full of Manchester City and Liverpool players; **Underrated** is full of players from smaller clubs. Together they show clearly that football results depend strongly on the team.

---

## 9. Explainable AI (XAI)

A ranking without an explanation is a black box. Two ways of looking were compared in the notebook:

1. **Correlation (5b)** – looks at **one stat at a time** next to win rate. No model.
2. **Coefficients (5d)** – the weights the linear model gives each stat, looking at **all stats together**. Because the stats are scaled with `StandardScaler`, the weights can be compared fairly.

For defenders:

| Stat | Correlation (alone) | Coefficient (all together) |
|---|---|---|
| Passes | +0.65, the strongest | +0.087, also the strongest |
| Assists | +0.31 | +0.066 |
| Big chances created | **+0.20** | **−0.045** |
| Clearances | −0.20 | −0.065 |

- **Agreement:** we and the model both find **Passes** the most important stat for defenders.
- **A surprise:** *Big chances created* flips from + to −. Defenders who create chances also pass a lot, so the model already "explains" that with Passes.
- **A warning:** the top defenders by passes (Laporte, Zinchenko, Mendy) all play for Manchester City, a team that keeps the ball and wins a lot. So Passes partly measures the **team** too.

Why coefficients and not SHAP or permutation importance: the prototype needs one model, and for a linear model the coefficients *are* the explanation: quick, exact and easy to show.

---

## 10. The complex code explained

### In the app (`app.py`)

**Streamlit runs the whole file again on every action.**
Every typed letter and every click makes Streamlit run `app.py` from top to bottom again. That explains three choices in the code:

```python
@st.cache_data          # 1. Cache: remember the result of a function
def load_data():        #    → the CSV is read once, not on every click
    ...

@st.cache_data          #    → the model is trained once per position, then reused,
def score_players(position, min_apps=20):   # so switching Best/Underrated is instant
    ...
```
Rule: `@st.cache_data` only goes above functions that **return data**, never above code that **draws** something on the page.

```python
# 2. Session state: the app's memory between re-runs
if "selected_player" not in st.session_state:
    st.session_state["selected_player"] = None
...
if st.button(label, key=f"search_{index}"):
    st.session_state["selected_player"] = index   # remember who was clicked
```
Normal variables are forgotten on each re-run; `st.session_state` is kept. The search bar **and** the chips write to the same `selected_player`, so both open the same card.

```python
# 3. Order matters: the card is drawn at the very END of the file
if st.session_state["selected_player"] is not None:
    show_player_card(st.session_state["selected_player"])
```
Because the file runs top to bottom, a click must be saved first, before the card is drawn.

**The chips and the switch**

```python
chip = st.pills("Choose a position", options=list(POSITIONS.keys()))       # None until clicked
mode = st.segmented_control("Show", options=["Best", "Underrated"], default="Best")
if chip and mode:   # both must be chosen
```

**The card in rows of 3**

```python
for row_start in range(0, len(stats), 3):            # row_start = 0, then 3
    cols = st.columns(3)                              # 3 equal columns
    for col, stat in zip(cols, stats[row_start:row_start + 3]):   # pair each column with a stat
        col.metric(stat, ...)
```

**The model inside the app** (same as notebook 5a + 5f):

```python
players = df[(df["Position"] == position) & (df["Appearances"] >= min_apps)].copy()
X = players[features].div(players["Appearances"], axis=0)   # every stat ÷ that player's matches
y = players["Wins"] / players["Appearances"]                # win rate

model = make_pipeline(StandardScaler(), Ridge(alpha=30))    # scale first, then Ridge
r2 = cross_val_score(model, X, y, cv=KFold(5, shuffle=True, random_state=42), scoring="r2").mean()
model.fit(X, y)                                             # train on all players
players["Predicted win rate"] = model.predict(X)            # the "best player" score
```

### In the notebook (`explore.ipynb`)

| Code | Meaning |
|---|---|
| `df[df["Name"] == "Mohamed Salah"]` | **Boolean mask**: the inner part gives True/False per row, the outer part keeps the True rows |
| `(cond1) & (cond2)` | Both conditions must be true. Each condition needs its own brackets. |
| `.str.contains(name, case=False)` | Text search that ignores upper/lower case and also finds parts of names |
| `.div(..., axis=0)` | Divide each **row** by its own number (that player's appearances) |
| `make_pipeline(StandardScaler(), model)` | Chain steps: first put all stats on the same scale, then the model |
| `KFold(5)` + `cross_val_score` | Split into 5 parts, train on 4, test on 1, repeat 5 times → a fairer score |
| `GridSearchCV(..., {"ridge__alpha": [...]})` | Try every alpha with cross-validation; `ridge__alpha` = setting `alpha` of the pipeline step `ridge` |
| `model.named_steps["linearregression"].coef_` | Get the learned weights out of a pipeline (the `_` means "learned during fit") |
| `X.corrwith(y)` | Correlation of every stat with win rate |

---

## 11. Link to the SIG lessons

The project uses two SIG courses (DataCamp material): **Supervised Learning with scikit-learn** and **Explainable AI in Python**.

| SIG lesson | Topic | Where it is used in this project |
|---|---|---|
| Supervised Learning, **ch. 1** – Machine learning with scikit-learn | What supervised learning is, KNN, overfitting vs underfitting, exploratory data analysis | KNN as one of the 3 models (5c); EDA charts before modelling (5b); recognising overfitting (5e) |
| Supervised Learning, **ch. 2** – Introduction to regression | Linear regression, R², cross-validation, regularised regression (Ridge, Lasso) | Linear Regression (5c/5d); R² as score; 5-fold cross-validation (5c, app); **Ridge** to fix overfitting (5e, app) |
| Supervised Learning, **ch. 3** – How good is your model? | Measuring performance, hyperparameter tuning with GridSearchCV | Choosing **alpha = 30** with GridSearchCV (5e) |
| Supervised Learning, **ch. 4** – Preprocessing data | No missing values, scaling with StandardScaler, pipelines | `fillna(0)` (Step 0/2); `StandardScaler` + `make_pipeline` (5c–5f, app) |
| Explainable AI, **ch. 1** – Introduction to explainable AI | Model-specific explanations: linear coefficients, decision tree feature importance | **Coefficients** of the linear model as the explanation (5d); Decision Tree as one of the 3 models (5c) |
| Explainable AI, **ch. 2** – Model-agnostic explanations | Permutation importance, SHAP, partial dependence | Considered as options; not used, because the coefficients already explain a linear model directly (see section 9) |

---

## 12. Conclusions and limitations

**Conclusions**
- Of the 3 tested models, **Linear Regression** scored best for defenders, but it **overfitted** on the other positions. **Ridge (alpha = 30)** fixed that: R² 0.23–0.38 for outfield players.
- **Passes** is the most important stat for defenders, both in the correlation chart and in the model.
- **Best** rankings are dominated by top clubs and **Underrated** by smaller clubs: the model partly measures the **team**, not only the player.

**Limitations**
- **Goalkeepers:** only 33 keepers with 20+ matches; the model is not reliable (R² −0.40). The app shows a warning.
- **R² of 0.23–0.38** means most of the difference in win rate is *not* explained by individual stats. The ranking is a well-founded indication, not the truth.
- **Old data:** the dataset is from 24 September 2020 and contains career Premier League totals; players' current form is not included.
- The model predicts on the same players it was trained on, so "Underrated" shows where a player differs from the pattern, not a prediction for the future.

**Possible next steps**
- Show a small "Why this ranking?" chart with the coefficients in the app.
- Add more recent data or per-season data.
- Try SHAP (XAI ch. 2) to explain the score of one specific player.

---

## Built with

Python · pandas · scikit-learn · matplotlib · Jupyter · Streamlit

*School project – HAN minor, Techniek, Blok 3.*
