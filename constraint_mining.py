def filter_rules_by_product(rules, product):
    if rules.empty:
        return rules.copy()
    target = str(product).lower()
    mask = (rules["antecedents"].str.lower().str.contains(target, regex=False) |
            rules["consequents"].str.lower().str.contains(target, regex=False))
    return rules.loc[mask].reset_index(drop=True)
