import matplotlib.pyplot as plt
import seaborn as sns

def top_products_chart(basket, n=10):
    counts = basket.sum().sort_values(ascending=False).head(n).sort_values()
    fig, ax = plt.subplots(figsize=(9, 5))
    counts.plot(kind="barh", ax=ax)
    ax.set_title(f"Top {n} Products by Transaction Count")
    ax.set_xlabel("Number of transactions")
    fig.tight_layout()
    return fig

def itemsets_chart(itemsets, n=15):
    fig, ax = plt.subplots(figsize=(9, 5))
    if itemsets.empty:
        ax.text(.5, .5, "No frequent itemsets for this support threshold", ha="center", va="center")
    else:
        data = itemsets.nlargest(n, "support").sort_values("support")
        labels = data["itemsets"].astype(str)
        ax.barh(labels, data["support"])
        ax.set_xlabel("Support")
        ax.set_title("Frequent Itemsets")
    fig.tight_layout()
    return fig

def scatter_rules(rules):
    fig, ax = plt.subplots(figsize=(8, 5))
    if not rules.empty:
        points = ax.scatter(rules["support"], rules["confidence"], c=rules["lift"], alpha=.75)
        fig.colorbar(points, ax=ax, label="Lift")
    ax.set_xlabel("Support")
    ax.set_ylabel("Confidence")
    ax.set_title("Association Rules: Support vs Confidence")
    fig.tight_layout()
    return fig

def lift_chart(rules):
    fig, ax = plt.subplots(figsize=(8, 4))
    if not rules.empty:
        ax.hist(rules["lift"], bins=20)
    ax.set_xlabel("Lift")
    ax.set_ylabel("Number of rules")
    ax.set_title("Lift Distribution")
    fig.tight_layout()
    return fig

def correlation_heatmap(corr):
    size = max(7, min(16, len(corr) * .45))
    fig, ax = plt.subplots(figsize=(size, size * .8))
    if not corr.empty:
        sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Product Purchase Correlation")
    fig.tight_layout()
    return fig

def runtime_chart(comparison):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(comparison["Algorithm"], comparison["Execution time (seconds)"])
    ax.set_ylabel("Seconds")
    ax.set_title("Apriori vs FP-Growth Runtime")
    fig.tight_layout()
    return fig
