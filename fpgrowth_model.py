import time
from mlxtend.frequent_patterns import fpgrowth

def run_fpgrowth(basket, min_support=0.03):
    start = time.perf_counter()
    result = fpgrowth(basket, min_support=min_support, use_colnames=True)
    elapsed = time.perf_counter() - start
    if not result.empty:
        result["itemsets"] = result["itemsets"].apply(lambda x: ", ".join(sorted(x)))
    return result, elapsed
