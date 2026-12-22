# Market Basket Analysis Using Apriori Algorithm

An interactive Streamlit application for grocery transaction cleaning, frequent
itemset mining, association-rule analysis, and product recommendations. Mining
and rule metrics are calculated from the selected dataset using MLxtend; results
are not hardcoded.

## Features

- Bundled grocery transactions plus CSV upload.
- Three input layouts: long item rows, one delimited basket per row, or wide
  product columns. Uploads may use `,` `;` tab or `|` delimiters, UTF-8 or
  Latin-1 encoding, ragged rows, and may have no header row (untick *First row
  contains column names*).
- Configurable transaction/product column mapping, including combined
  identifiers such as member number + date.
- Cleaning for missing values, blank product names, whitespace/case
  inconsistencies, and duplicate products within a basket.
- Boolean one-hot transaction matrix and preprocessing summary.
- Adjustable minimum support, maximum frequent-itemset size, minimum
  confidence, and minimum lift.
- Interactive Plotly charts, rule and itemset tables, product recommendations,
  and downloadable CSV reports.
- If no rule for the selected product passes the minimum-lift filter, the
  recommendation panel shows confidence-qualified co-purchases as a labeled
  fallback, with lift displayed for context.

## Dataset

The bundled `dataset/groceries.csv` is derived from the real grocery purchase
dataset published as [Groceries dataset on Kaggle](https://www.kaggle.com/datasets/heeraldedhia/groceries-dataset).
Its source records have `Member_number`, `Date`, and `itemDescription` fields.
Records are grouped by member and date into a transaction identifier; the
bundled CSV contains `transaction_id` and `product` columns. It has 38,765
item records, 14,963 customer-day transactions, and 167 distinct products
before the app's cleaning step.

The Kaggle dataset mirror used for the bundled copy is
[Groceries_dataset.csv in sroman0/Data-analytics](https://github.com/sroman0/Data-analytics/blob/master/Esercizi/Esercizio6/Groceries_dataset.csv).
Use the Kaggle page for dataset attribution and terms. The original source
contains anonymized member identifiers; this project does not attempt to
identify customers.

## Project structure

```text
.
├── app.py
├── apriori_model.py
├── association_rules.py
├── preprocessing.py
├── recommendation.py
├── requirements.txt
├── README.md
└── dataset/
    └── groceries.csv
```

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Activate the virtual environment:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run locally

From the project directory:

```bash
streamlit run app.py
```

Streamlit opens the dashboard in your browser. The bundled dataset is loaded
automatically. To analyze your own data, upload a `.csv` file and choose its
layout in the sidebar:

1. **Long format:** one item per row; select one or more transaction identifier
   columns and a product-name column. For a dataset with `Member_number`,
   `Date`, and `itemDescription`, select both `Member_number` and `Date` as
   transaction identifiers.
2. **Basket per row:** each row is one transaction and a single column contains
   delimited product names; select that column and its separator.
3. **Wide format:** each row is a transaction and its non-empty cells are
   products.

Set the support, confidence, lift, and maximum itemset length in the sidebar.
The default minimum support is 0.001 (about 15 of the 14,963 bundled baskets);
with the bundled data this gives roughly 750 itemsets and 94 rules at lift >= 1.
Raising support to 0.003 leaves only pairs and about 13 rules, because grocery
baskets in this dataset are small (about 2.5 items).
Review the one-hot matrix and preprocessing summary, then download itemset and
rule CSV reports from their respective sections.

## Analysis workflow

1. Read the bundled or uploaded CSV and validate its structure.
2. Convert the selected input layout into transaction/product records.
3. Remove rows with missing identifiers/products, normalize product names,
   discard empty baskets, and remove duplicate products within each basket.
4. Build a boolean transaction-by-product matrix.
5. Run MLxtend Apriori to mine frequent itemsets at the selected minimum support.
6. Generate association rules from those itemsets, then filter by confidence
   and lift.
7. Visualize product counts, itemsets, rule metrics, and product co-occurrence.
8. Recommend consequent products from rules where the selected item is the
   complete antecedent.

Support is the fraction of all baskets containing an itemset. Confidence is the
conditional frequency of the consequent given the antecedent. Lift compares
that confidence with the consequent's overall support; lift above 1 indicates
positive association, not causation.

## Tests

```bash
python -m pip install pytest
python -m pytest -q
```

The tests cover cleaning, one-hot encoding, Apriori support values, rule
confidence/lift, recommendations with the lift fallback, CSV reading and
compatibility with different MLxtend versions.

## Deploy to Streamlit Community Cloud

1. Create a GitHub repository and push this folder so that `app.py`,
   `requirements.txt` and `dataset/groceries.csv` are in the repository root.
2. Sign in at <https://share.streamlit.io> with GitHub and choose
   **Create app**.
3. Select the repository and branch, set the main file path to `app.py`, and
   click **Deploy**. Streamlit installs `requirements.txt` automatically and
   gives you a public `*.streamlit.app` link.
4. If the build fails, open **Manage app > Logs**. Choosing Python 3.12 under
   *Advanced settings* is the usual fix for library-compatibility errors.

## Troubleshooting

- `TypeError ... num_itemsets`: caused by calling MLxtend's `association_rules`
  without the transaction count in MLxtend 0.23.2+; this project already
  handles both old and new versions.
- Very low support on a large upload can use a lot of memory; raise the
  minimum support or lower the maximum itemset length.

- If no itemsets appear, lower minimum support.
- If no rules appear, lower minimum confidence or lift, or use a lower support.
- In long format, a transaction must be identified correctly. Use a combination
  of columns (for example member number and date) when one column alone is not
  unique per basket.
- The app reports unreadable or empty CSVs and missing/incorrect column
  selections rather than silently continuing.
