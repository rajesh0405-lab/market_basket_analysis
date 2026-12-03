import pandas as pd
from pathlib import Path

def load_transactions(source):
    """Load long-format (TransactionID, Item) or wide-format transaction CSV."""
    if isinstance(source, (str, Path)):
        df = pd.read_csv(source)
    else:
        df = pd.read_csv(source)
    df.columns = [str(c).strip() for c in df.columns]
    lower = {c.lower(): c for c in df.columns}
    if "transactionid" in lower and "item" in lower:
        tx_col, item_col = lower["transactionid"], lower["item"]
        df = df[[tx_col, item_col]].dropna()
        df[tx_col] = df[tx_col].astype(str).str.strip()
        df[item_col] = df[item_col].astype(str).str.strip().str.lower()
        df = df[(df[tx_col] != "") & (df[item_col] != "")]
        df = df.drop_duplicates()
        return df.rename(columns={tx_col: "TransactionID", item_col: "Item"})
    # Wide format: each row is a basket, cells contain products.
    records = []
    for row_num, row in df.iterrows():
        for value in row.dropna().tolist():
            item = str(value).strip().lower()
            if item and item != "nan":
                records.append({"TransactionID": str(row_num), "Item": item})
    if not records:
        raise ValueError("No usable products found. Expected TransactionID/Item columns or one basket per row.")
    return pd.DataFrame(records).drop_duplicates()

def transactions_to_basket(raw):
    if not {"TransactionID", "Item"}.issubset(raw.columns):
        raise ValueError("Input must contain TransactionID and Item columns.")
    basket = (raw.assign(purchased=1)
              .pivot_table(index="TransactionID", columns="Item", values="purchased",
                           aggfunc="max", fill_value=0))
    basket.columns.name = None
    return basket.astype(bool)

def dataset_summary(raw, basket):
    return {
        "transactions": len(basket),
        "products": len(basket.columns),
        "density": float(basket.to_numpy().mean()) if basket.size else 0.0
    }
