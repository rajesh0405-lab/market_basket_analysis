# Market Basket Analysis Using Apriori and FP-Growth

A Streamlit application that explores grocery transactions, discovers frequent itemsets, generates association rules, analyzes product correlations, and filters rules involving selected products.

## Features
- Transaction data cleaning and basket conversion
- Apriori and FP-Growth frequent itemset mining
- Association rules evaluated with support, confidence, and lift
- Binary product correlation heatmap
- Constraint-based rule filtering by product
- Algorithm runtime comparison
- CSV downloads

## Dataset format
The included `data/groceries.csv` uses long format with two columns:
- `TransactionID`: transaction identifier
- `Item`: product name

You can upload a CSV in the same format through the sidebar. A wide-format CSV with one transaction per row and products in cells is also supported.

## Setup
Python 3.9 or newer is recommended.

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Metrics
- **Support**: fraction of transactions containing an itemset.
- **Confidence**: fraction of transactions containing the antecedent that also contain the consequent.
- **Lift**: confidence divided by the consequent's support. Lift above 1 indicates a positive association relative to independence.

Correlation is calculated using Pearson correlation on binary purchase indicators. Association and correlation do not establish causation.

## Project structure
```text
market_basket_analysis/
├── app.py
├── requirements.txt
├── README.md
├── data/groceries.csv
├── src/
└── visualizations/
```

## Notes
Execution times depend on the machine, dataset size, and support threshold. Very low support values can produce many itemsets and take longer to compute.
