# NSE Stock Direction Predictor

A small, **beginner-friendly machine-learning project** that tries to predict
whether an NSE-listed Indian stock will close **higher tomorrow than today**
(a binary up/down classification), using historical prices, a handful of simple
technical features, and **Logistic Regression**.

> ⚠️ **Read this first:** This is a *teaching* project about **methodology**, not
> a trading system. Realistic accuracy is ~**52–56%** — barely better than a coin
> flip. If you ever see 65%+, that's a **bug (data leakage)**, not a discovery.
> See **[Honest Limitations](#honest-limitations)**.

---

## What this project teaches

By reading the code and running the notebooks in order, you will learn:

- How to **load and clean time-series data** (downloading OHLCV data with `yfinance`).
- How to **engineer features** from raw price/volume data (returns, moving averages, ratios).
- The **correct way to split time-series data** for train/test (chronological, *never* random).
- How to **train a Logistic Regression classifier** with scikit-learn.
- How to **evaluate a classifier** (accuracy, precision, recall, F1, confusion matrix).
- How to **compare a model against a naive baseline** (and why that comparison is essential).
- How to **structure a small ML project** cleanly (`src/` modules + numbered notebooks).
- How to **report results honestly** without overclaiming.

---

## Setup instructions

You need **Python 3.10+**.

```bash
# 1. Go into the project folder
cd stock-direction-predictor

# 2. Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install the dependencies
pip install -r requirements.txt

# 4. Launch Jupyter and run the notebooks IN ORDER
jupyter notebook
```

Then open and run, **top to bottom, in this order**:

1. `notebooks/01_eda.ipynb`  — downloads data, saves CSVs, explores it.
2. `notebooks/02_features.ipynb` — builds features and the target.
3. `notebooks/03_model.ipynb` — trains, evaluates, and compares the model.

> Notebook 01 must be run first because it **downloads the data** that the other
> two notebooks read from `data/`. An internet connection is required for 01.

---

## File-by-file explanation

```
stock-direction-predictor/
├── README.md              # you are here
├── requirements.txt       # the (minimal) list of dependencies
├── .gitignore             # keeps data CSVs, caches, venvs out of git
├── build_notebooks.py     # regenerates the notebooks from Python (optional)
├── data/                  # downloaded CSVs land here (git-ignored)
│
├── src/                   # reusable, type-hinted, heavily-commented code
│   ├── __init__.py        # makes `from src import ...` work
│   ├── data_loader.py     # download / save / load stock data via yfinance
│   ├── features.py        # the 7 features + the target + build_dataset()
│   ├── utils.py           # the CHRONOLOGICAL train/test split (the key idea)
│   └── model.py           # scaling, training, evaluation, baseline, probabilities
│
└── notebooks/
    ├── 01_eda.ipynb       # download + exploratory data analysis + plots
    ├── 02_features.ipynb  # feature engineering + correlations + heatmap
    └── 03_model.ipynb     # split + train + evaluate + compare 3 stocks
```

| File | What it does |
|---|---|
| `src/data_loader.py` | `download_stock_data`, `save_stock_data`, `load_stock_data`, and a `download_and_save_many` helper. Uses `auto_adjust=True` so splits/dividends don't look like fake crashes. |
| `src/features.py` | `add_features` (the 7 features), `add_target` (`Close.shift(-1)`), and `build_dataset` (the full features→target→clean pipeline returning `X, y`). |
| `src/utils.py` | `chronological_split` — slices the date-ordered data at 80% with **no shuffling**, plus `describe_split` to print the train/test date ranges. |
| `src/model.py` | `scale_features` (fit on train only!), `train_model`, `evaluate_model`, `get_confusion_matrix`, `naive_baseline_accuracy`, `predicted_probabilities`. |

---

## Methodology

### Why predict *direction* instead of *price*?
Predicting the exact future price is extremely hard and the error metric (rupees)
isn't very meaningful. Predicting **direction** (up or down) turns the problem
into a clean **binary classification** task with an obvious, interpretable
baseline (the % of up-days) and standard metrics (accuracy/precision/recall/F1).
It's the right shape of problem for a beginner.

### Why Logistic Regression?
Despite its name, Logistic Regression is a **classification** algorithm — the
textbook *first model to try* for a yes/no problem. It is fast, needs almost no
tuning, returns an interpretable **probability**, and rarely overfits a tiny
feature set. If a complicated model can't clearly beat this simple one, the
complexity isn't earning its keep. The project brief deliberately forbids
heavier models (XGBoost, random forests, neural nets) to keep the focus on
*method*, not horsepower.

### Why a CHRONOLOGICAL split (the most important idea here)
For time-series data you must train on the **past** and test on the **future**:

```
WRONG (random/shuffled split):          CORRECT (chronological split):
  TRAIN: Jan, Mar, Dec, Jun, ...          TRAIN: years 1–8  (the past)
  TEST : Feb, Sep, Apr, ...               TEST : years 9–10 (the future)
  -> trains on December to predict        -> only ever uses information that
     June  (peeks into the future)           would have been available in real life
  -> DATA LEAKAGE, fake-high accuracy     -> honest, realistic evaluation
```

A random split lets the model "peek into the future": adjacent trading days are
correlated, so if tomorrow's row is in the training set and today's is in the
test set, the model effectively memorises the neighbourhood and scores
unrealistically high — accuracy that **collapses** on genuinely unseen data.
`utils.chronological_split` enforces the correct setup. **We never use
`train_test_split(..., shuffle=True)` on this data.** The same discipline
applies to scaling: `StandardScaler` is **fit on the training set only**, then
used to transform the test set, so no future statistics leak into preprocessing.

---

## Results

Logistic Regression on a chronological 80/20 split, evaluated on the most recent
~20% of ~10 years of daily data. (Numbers below are from a run with data through
**June 2026**; they will drift slightly as more data accrues — that's expected.)

| Stock | Accuracy | Precision | Recall | F1 | Baseline (always "up") | Beats baseline? |
|---|---|---|---|---|---|---|
| RELIANCE.NS | 0.4898 | 0.4894 | 0.9625 | 0.6489 | 0.4898 | no |
| TCS.NS | 0.4898 | 0.4568 | 0.7489 | 0.5675 | 0.4469 | yes (barely) |
| INFY.NS | 0.5265 | 0.5200 | 0.5372 | 0.5285 | 0.4939 | yes (barely) |

**How to read this table:**
- Accuracy sits around **49–53%** — essentially a coin flip, exactly as expected.
- For RELIANCE the model **ties** the baseline (it learned nothing useful);
  the high recall (0.96) just means it predicts "up" for almost every day.
- The two "yes" cases beat the baseline by only ~**1–4 percentage points** — a
  razor-thin edge that would not survive real-world trading costs.
- **None** of these are anywhere near 65%, which is the whole point: this is what
  an *honest, leakage-free* result looks like.

---

## Honest Limitations

This model **cannot be used to make money**, and pretending otherwise would be
dishonest. Here's why:

1. **The Efficient Market Hypothesis (EMH).** Liquid large-cap stocks like
   Reliance, TCS and Infosys are watched by thousands of professionals with
   faster data and better models. Any simple, obvious pattern in daily prices is
   arbitraged away almost instantly. A 7-feature Logistic Regression on free
   daily data has no edge they don't already have.
2. **Next-day direction is ~50/50.** The EDA and feature-correlation plots show
   it directly: daily returns are tightly centred on zero and every feature's
   correlation with tomorrow's direction is tiny. There is very little signal to
   learn.
3. **Transaction costs & slippage.** Even a *real* 53% edge gets eaten by
   brokerage, the bid–ask spread, STT/taxes, and slippage (the price moving
   between your decision and your fill). The tiny statistical edge here is far
   smaller than those costs.
4. **A coin-flip confidence.** The predicted-probability plots in notebook 03
   hug the 0.50 line — the model is rarely confident, because there's rarely
   anything to be confident about.
5. **No risk management, position sizing, or regime awareness.** Real strategies
   need far more than a direction guess.

**The lesson is not "this stock is unpredictable, try harder."** The lesson is
that the *methodology* — clean data, leakage-free features, a chronological
split, scaling fit on train only, and honest comparison to a baseline — is what
matters and what transfers to every serious ML problem. A correctly-built model
that honestly scores 52% taught you more than a buggy one that "scores" 80%.

> **Rule of thumb:** on this problem, **65%+ accuracy means you have a bug** —
> usually a leaked future feature, a shuffled split, or a scaler fit on the full
> dataset. Go find it.

---

## Screenshots of key plots

The notebooks generate all plots inline when you run them. Key visuals to look for:

- **Notebook 01:** closing-price-over-time line charts; daily-return histograms
  (note how tightly centred on 0%); the printed up/down baseline percentages.
  *(See `notebooks/01_eda.ipynb`.)*
- **Notebook 02:** feature-distribution grid; feature-vs-target correlation bar
  chart (note how small the bars are); the feature correlation heatmap.
  *(See `notebooks/02_features.ipynb`.)*
- **Notebook 03:** confusion-matrix heatmap; predicted-probability-over-time line
  (hugging 0.5); the model-vs-baseline accuracy bar chart.
  *(See `notebooks/03_model.ipynb`.)*

---

## Regenerating the notebooks (optional)

The notebooks are generated from `build_notebooks.py` so their source stays
readable as plain Python. To rebuild the `.ipynb` files from scratch:

```bash
python build_notebooks.py
```

(You normally don't need to — the executed notebooks ship with the project.)
