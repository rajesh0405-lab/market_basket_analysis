import streamlit as st
import pandas as pd
from pathlib import Path
from src.preprocessing import load_transactions, transactions_to_basket, dataset_summary
from src.apriori_model import run_apriori
from src.fpgrowth_model import run_fpgrowth
from src.association_rules import generate_rules
from src.correlation import product_correlation
from src.constraint_mining import filter_rules_by_product
from visualizations.charts import top_products_chart, itemsets_chart, scatter_rules, lift_chart, correlation_heatmap, runtime_chart

st.set_page_config(page_title="Market Basket Analysis", page_icon="🛒", layout="wide")
st.title("🛒 Market Basket Analysis")
st.caption("Discover grocery purchase patterns using Apriori, FP-Growth and association rule mining.")

@st.cache_data
def load_default():
    return load_transactions("data/groceries.csv")

with st.sidebar:
    st.header("Data & Parameters")
    uploaded = st.file_uploader("Upload transaction CSV", type=["csv"])
    min_support = st.slider("Minimum support", 0.001, 0.50, 0.03, 0.001, format="%.3f")
    min_confidence = st.slider("Minimum confidence", 0.0, 1.0, 0.30, 0.05)
    min_lift = st.slider("Minimum lift", 0.0, 10.0, 1.0, 0.1)

try:
    raw = load_transactions(uploaded if uploaded is not None else "data/groceries.csv")
    basket = transactions_to_basket(raw)
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.info("Use a CSV with columns TransactionID and Item, or one transaction per row with item columns.")
    st.stop()

summary = dataset_summary(raw, basket)
with st.container():
    c1, c2, c3 = st.columns(3)
    c1.metric("Transactions", f"{summary['transactions']:,}")
    c2.metric("Unique products", f"{summary['products']:,}")
    c3.metric("Basket density", f"{summary['density']:.1%}")

pages = ["Overview", "Dataset Exploration", "Apriori", "FP-Growth", "Association Rules",
         "Correlation Analysis", "Constraint-Based Mining", "Algorithm Comparison"]
page = st.sidebar.radio("Navigate", pages)

@st.cache_data
def mine(data, support):
    a, atime = run_apriori(data, support)
    f, ftime = run_fpgrowth(data, support)
    return a, atime, f, ftime

if page == "Overview":
    st.subheader("Project overview")
    st.write("This application finds products that frequently occur together in grocery baskets. "
             "Support measures frequency, confidence measures rule reliability, and lift measures "
             "how much more often items occur together than expected under independence.")
    st.markdown("""
    **Workflow**
    1. Load and clean transaction data.
    2. Convert purchases into a one-hot basket matrix.
    3. Find frequent itemsets with Apriori and FP-Growth.
    4. Generate and evaluate association rules.
    5. Explore product co-occurrence and filter rules by selected products.
    """)
    st.pyplot(top_products_chart(basket), use_container_width=True)

elif page == "Dataset Exploration":
    st.subheader("Dataset preview")
    st.dataframe(raw.head(30), use_container_width=True)
    st.write("Basket matrix (first 20 transactions)")
    st.dataframe(basket.head(20), use_container_width=True)
    st.pyplot(top_products_chart(basket), use_container_width=True)
    st.download_button("Download cleaned transactions", raw.to_csv(index=False).encode(), "cleaned_transactions.csv", "text/csv")

elif page in ["Apriori", "FP-Growth", "Association Rules", "Constraint-Based Mining", "Algorithm Comparison"]:
    with st.spinner("Mining frequent itemsets..."):
        apriori_sets, apriori_time, fp_sets, fp_time = mine(basket, min_support)
    if page == "Apriori":
        st.subheader("Apriori frequent itemsets")
        st.metric("Execution time", f"{apriori_time:.4f} seconds")
        st.dataframe(apriori_sets.sort_values("support", ascending=False), use_container_width=True)
        st.pyplot(itemsets_chart(apriori_sets), use_container_width=True)
        st.download_button("Download Apriori itemsets", apriori_sets.to_csv(index=False).encode(), "apriori_itemsets.csv", "text/csv")
    elif page == "FP-Growth":
        st.subheader("FP-Growth frequent itemsets")
        st.metric("Execution time", f"{fp_time:.4f} seconds")
        st.dataframe(fp_sets.sort_values("support", ascending=False), use_container_width=True)
        st.pyplot(itemsets_chart(fp_sets), use_container_width=True)
        st.download_button("Download FP-Growth itemsets", fp_sets.to_csv(index=False).encode(), "fpgrowth_itemsets.csv", "text/csv")
    else:
        rules = generate_rules(apriori_sets, min_confidence, min_lift)
        if page == "Association Rules":
            st.subheader("Association rules (generated from Apriori itemsets)")
            if rules.empty:
                st.warning("No rules match these thresholds. Try lowering confidence or lift.")
            else:
                st.dataframe(rules, use_container_width=True)
                st.pyplot(scatter_rules(rules), use_container_width=True)
                st.pyplot(lift_chart(rules), use_container_width=True)
                st.download_button("Download association rules", rules.to_csv(index=False).encode(), "association_rules.csv", "text/csv")
        elif page == "Constraint-Based Mining":
            st.subheader("Filter rules involving selected products")
            products = sorted(basket.columns.tolist())
            selected = st.selectbox("Choose a product", products)
            filtered = filter_rules_by_product(rules, selected)
            st.write(f"Rules involving **{selected}**: {len(filtered)}")
            st.dataframe(filtered, use_container_width=True)
            st.download_button("Download filtered rules", filtered.to_csv(index=False).encode(), "constrained_rules.csv", "text/csv")
        else:
            st.subheader("Apriori vs FP-Growth")
            comparison = pd.DataFrame({
                "Algorithm": ["Apriori", "FP-Growth"],
                "Frequent itemsets": [len(apriori_sets), len(fp_sets)],
                "Execution time (seconds)": [apriori_time, fp_time]
            })
            st.dataframe(comparison, use_container_width=True)
            st.pyplot(runtime_chart(comparison), use_container_width=True)
            st.write("Both algorithms should return the same frequent itemsets (up to ordering and floating-point precision) for the same support threshold.")
            st.download_button("Download comparison", comparison.to_csv(index=False).encode(), "algorithm_comparison.csv", "text/csv")

elif page == "Correlation Analysis":
    st.subheader("Product correlation analysis")
    corr = product_correlation(basket)
    st.caption("Pearson correlation on binary purchase indicators. Correlation describes association, not causation.")
    st.pyplot(correlation_heatmap(corr), use_container_width=True)
    st.dataframe(corr, use_container_width=True)
    st.download_button("Download correlation matrix", corr.to_csv().encode(), "product_correlation.csv", "text/csv")

st.divider()
st.caption("Market Basket Analysis | Educational project")
