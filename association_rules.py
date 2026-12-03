import pandas as pd
from mlxtend.frequent_patterns import association_rules

def generate_rules(frequent_itemsets, min_confidence=0.3, min_lift=1.0):
    if frequent_itemsets.empty:
        return pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift"])
    prepared = frequent_itemsets.copy()
    # Algorithms above stringify itemsets for display; convert them back for rule generation.
    if prepared["itemsets"].map(lambda x: isinstance(x, str)).all():
        prepared["itemsets"] = prepared["itemsets"].apply(lambda x: frozenset(i.strip() for i in x.split(",") if i.strip()))
    rules = association_rules(prepared, metric="confidence", min_threshold=min_confidence)
    rules = rules[rules["lift"] >= min_lift].copy()
    for col in ["antecedents", "consequents"]:
        rules[col] = rules[col].apply(lambda x: ", ".join(sorted(x)))
    cols = ["antecedents", "consequents", "support", "confidence", "lift"]
    return rules[cols].sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)
