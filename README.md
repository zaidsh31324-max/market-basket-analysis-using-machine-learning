# Market Basket Analysis System

A local Flask dashboard for exploring retail baskets, mining association rules, and trying product bundle recommendations.

## Run locally

Use Python 3.10 or newer. From this folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000>. The included `data/transactions.csv` uses one row per purchased item, with `TransactionID` and `Item` columns. Optional `Category` and `Quantity` columns are supported. Upload your own CSV from the dashboard or reset to the sample dataset.

## Project layout

- `app.py` — Flask page and JSON API routes.
- `ml/preprocess.py` — CSV cleanup, transaction grouping, and `mlxtend` one-hot encoding.
- `ml/mine_rules.py` — Apriori and association-rule generation.
- `data/transactions.csv` — bundled sample retail data.
- `models/rules.pkl` — cached latest mining result.
- `templates/` and `static/` — dashboard, styles, and browser interactions.

The dashboard reports support, confidence, and lift. Support is the fraction of all baskets containing an itemset; confidence estimates the chance of the consequent given the antecedent; lift compares that confidence with the consequent's overall frequency.
