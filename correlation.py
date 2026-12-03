def product_correlation(basket):
    # Remove products with no variance; correlation is undefined for them.
    varying = basket.loc[:, basket.nunique() > 1]
    return varying.astype(int).corr()
