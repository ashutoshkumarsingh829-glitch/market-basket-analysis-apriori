"""Streamlit dashboard for end-to-end market basket analysis."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from apriori_model import mine_frequent_itemsets
from association_rules import (
    format_itemset,
    generate_association_rules,
    rules_for_display,
)
from preprocessing import preprocess_transactions
from recommendation import recommend_products_with_fallback


PROJECT_DIR = Path(__file__).resolve().parent
SAMPLE_DATASET = PROJECT_DIR / "dataset" / "groceries.csv"

st.set_page_config(
    page_title="Market Basket Analysis",
    page_icon="🛒",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_sample_dataset() -> pd.DataFrame:
    """Load the bundled grocery transactions."""
    return pd.read_csv(SAMPLE_DATASET, dtype=str)


@st.cache_data(show_spinner=False)
def preprocess_cached(
    data: pd.DataFrame,
    layout: str,
    transaction_columns: tuple[str, ...] | None,
    product_column: str | None,
    basket_column: str | None,
    separator: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    return preprocess_transactions(
        data=data,
        layout=layout,
        transaction_columns=transaction_columns,
        product_column=product_column,
        basket_column=basket_column,
        separator=separator,
    )


@st.cache_data(show_spinner=False)
def mine_cached(
    transaction_matrix: pd.DataFrame,
    min_support: float,
    max_len: int,
) -> pd.DataFrame:
    return mine_frequent_itemsets(transaction_matrix, min_support, max_len)


@st.cache_data(show_spinner=False)
def rules_cached(
    itemsets: pd.DataFrame,
    min_confidence: float,
    min_lift: float,
) -> pd.DataFrame:
    return generate_association_rules(itemsets, min_confidence, min_lift)


def _read_uploaded_csv(uploaded_file: Any) -> pd.DataFrame:
    """Read an uploaded CSV and report parse/encoding errors to the caller."""
    contents = uploaded_file.getvalue()
    if not contents:
        raise ValueError("The uploaded CSV is empty.")
    try:
        data = pd.read_csv(BytesIO(contents), dtype=str, encoding="utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(
            "The CSV must be saved as UTF-8. Re-export it from your spreadsheet "
            "application and try again."
        ) from error
    except pd.errors.EmptyDataError as error:
        raise ValueError("The uploaded file does not contain a CSV table.") from error
    except pd.errors.ParserError as error:
        raise ValueError(f"Could not parse the CSV: {error}") from error
    if data.empty:
        raise ValueError("The CSV contains a header but no transaction rows.")
    return data


def _find_column(columns: list[str], names: set[str]) -> str | None:
    normalized = {str(column).strip().casefold(): column for column in columns}
    for name in names:
        if name in normalized:
            return normalized[name]
    return None


def _itemsets_for_display(itemsets: pd.DataFrame) -> pd.DataFrame:
    if itemsets.empty:
        return pd.DataFrame(columns=["Products", "Length", "Support"])
    result = itemsets.copy()
    result["Products"] = result["itemsets"].map(format_itemset)
    result["Length"] = result["itemsets"].map(len)
    return result[["Products", "Length", "support"]].rename(
        columns={"support": "Support"}
    )


def _association_heatmap(
    transaction_matrix: pd.DataFrame,
    popular_products: list[str],
) -> go.Figure:
    products = popular_products[:15]
    cooccurrence = transaction_matrix[products].astype(int).T.dot(
        transaction_matrix[products].astype(int)
    )
    cooccurrence.values[range(len(products)), range(len(products))] = 0
    figure = px.imshow(
        cooccurrence,
        labels={"x": "Product", "y": "Product", "color": "Shared baskets"},
        color_continuous_scale="Teal",
        aspect="auto",
    )
    figure.update_layout(
        title="Products appearing together in the same basket",
        margin=dict(l=20, r=20, t=55, b=20),
    )
    return figure


st.title("🛒 Market Basket Analysis")
st.caption(
    "Discover products purchased together with transaction cleaning, "
    "Apriori frequent itemsets, association rules, and recommendations."
)

with st.sidebar:
    st.header("Dataset")
    uploaded_file = st.file_uploader("Upload a transaction CSV", type=["csv"])

if uploaded_file is None:
    try:
        source_data = load_sample_dataset()
    except (OSError, pd.errors.ParserError) as error:
        st.error(f"Could not load the bundled grocery dataset: {error}")
        st.stop()
    dataset_label = "Bundled grocery dataset"
    layout_label = "Long format (one row per item)"
else:
    try:
        source_data = _read_uploaded_csv(uploaded_file)
    except ValueError as error:
        st.error(str(error))
        st.stop()
    dataset_label = uploaded_file.name
    with st.sidebar:
        layout_label = st.selectbox(
            "CSV layout",
            [
                "Long format (one row per item)",
                "Basket per row (delimited product list)",
                "Wide format (items in separate columns)",
            ],
            help="Choose the structure that matches the uploaded CSV.",
        )

layout_map = {
    "Long format (one row per item)": "long",
    "Basket per row (delimited product list)": "basket",
    "Wide format (items in separate columns)": "wide",
}
layout = layout_map[layout_label]
columns = list(source_data.columns)
transaction_columns: tuple[str, ...] | None = None
product_column: str | None = None
basket_column: str | None = None
separator = ","

if layout == "long":
    default_transaction = _find_column(
        columns,
        {"transaction_id", "transaction", "invoice", "invoiceno", "order_id"},
    )
    default_member = _find_column(columns, {"member_number", "customer_id", "customer"})
    default_date = _find_column(columns, {"date", "invoicedate", "order_date"})
    default_transaction_columns = (
        [default_member, default_date]
        if default_member and default_date
        else [default_transaction]
        if default_transaction
        else []
    )
    with st.sidebar:
        selected_transaction_columns = st.multiselect(
            "Transaction identifier column(s)",
            columns,
            default=default_transaction_columns,
            help=(
                "Select multiple columns when a basket is identified by a combination, "
                "such as member number and date."
            ),
        )
        default_product = _find_column(
            columns,
            {"product", "item", "itemdescription", "description", "product_name"},
        )
        product_column = st.selectbox(
            "Product name column",
            columns,
            index=columns.index(default_product) if default_product else 0,
        )
    transaction_columns = tuple(selected_transaction_columns)
elif layout == "basket":
    with st.sidebar:
        default_basket = _find_column(columns, {"products", "items", "basket", "product"})
        basket_column = st.selectbox(
            "Basket column",
            columns,
            index=columns.index(default_basket) if default_basket else 0,
        )
        separator = st.text_input("Product separator", value=",")

with st.sidebar:
    st.header("Apriori settings")
    min_support = st.slider(
        "Minimum support",
        min_value=0.001,
        max_value=1.0,
        value=0.003,
        step=0.001,
        format="%.3f",
        help="Fraction of all baskets that must contain an itemset.",
    )
    max_len = st.slider(
        "Maximum itemset length",
        min_value=2,
        max_value=5,
        value=3,
        help="Limits the size of combinations Apriori searches for.",
    )
    min_confidence = st.slider(
        "Minimum confidence",
        min_value=0.0,
        max_value=1.0,
        value=0.05,
        step=0.05,
        help="Minimum probability of the consequent given the antecedent.",
    )
    min_lift = st.number_input(
        "Minimum lift",
        min_value=0.0,
        max_value=20.0,
        value=1.0,
        step=0.1,
        help="A lift above 1 indicates a positive association.",
    )

try:
    cleaned, transaction_matrix, preprocessing_stats = preprocess_cached(
        source_data,
        layout,
        transaction_columns,
        product_column,
        basket_column,
        separator,
    )
except ValueError as error:
    st.error(str(error))
    st.stop()

with st.spinner("Mining frequent itemsets and association rules..."):
    try:
        frequent_itemsets = mine_cached(transaction_matrix, min_support, max_len)
        rules = rules_cached(frequent_itemsets, min_confidence, min_lift)
    except (ValueError, TypeError, KeyError) as error:
        st.error(f"Analysis could not be completed: {error}")
        st.stop()

st.subheader(dataset_label)
st.caption(
    "Product names are trimmed, normalized to lowercase, empty records are removed, "
    "and repeated products within a basket count only once."
)

metric_columns = st.columns(4)
metric_columns[0].metric("Transactions", f"{preprocessing_stats['transactions']:,}")
metric_columns[1].metric("Unique products", f"{preprocessing_stats['unique_products']:,}")
metric_columns[2].metric("Frequent itemsets", f"{len(frequent_itemsets):,}")
metric_columns[3].metric("Association rules", f"{len(rules):,}")

with st.expander("Dataset preview and preprocessing results", expanded=False):
    preview_tab, cleaning_tab, matrix_tab = st.tabs(
        ["Uploaded data", "Cleaning summary", "One-hot transaction matrix"]
    )
    with preview_tab:
        st.dataframe(source_data.head(10), width="stretch")
    with cleaning_tab:
        st.dataframe(
            pd.DataFrame(
                [
                    ("Rows read", preprocessing_stats["source_rows"]),
                    ("Rows with missing identifiers/products", preprocessing_stats["missing_rows"]),
                    ("Empty basket/blank product rows", preprocessing_stats["blank_rows"]),
                    ("Duplicate transaction/product records removed", preprocessing_stats["duplicate_item_rows"]),
                    ("Clean item records", preprocessing_stats["clean_rows"]),
                    ("Transactions after cleaning", preprocessing_stats["transactions"]),
                    ("Unique products after cleaning", preprocessing_stats["unique_products"]),
                ],
                columns=["Preprocessing step", "Rows / count"],
            ),
            hide_index=True,
            width="stretch",
        )
        st.dataframe(cleaned.head(10), hide_index=True, width="stretch")
    with matrix_tab:
        st.caption(
            f"{transaction_matrix.shape[0]:,} transactions × "
            f"{transaction_matrix.shape[1]:,} products (boolean presence/absence)."
        )
        st.dataframe(
            transaction_matrix.head(10).reset_index(),
            hide_index=True,
            width="stretch",
        )

itemset_display = _itemsets_for_display(frequent_itemsets)
rule_display = rules_for_display(rules)
popular_products = (
    transaction_matrix.sum()
    .sort_values(ascending=False)
    .head(20)
    .rename_axis("Product")
    .reset_index(name="Transactions")
)

st.header("Dashboard")
left_chart, right_chart = st.columns(2)
with left_chart:
    top_products_figure = px.bar(
        popular_products.head(12).sort_values("Transactions"),
        x="Transactions",
        y="Product",
        orientation="h",
        title="Most frequently purchased products",
        color="Transactions",
        color_continuous_scale="Teal",
    )
    top_products_figure.update_layout(
        showlegend=False,
        coloraxis_showscale=False,
        yaxis_title=None,
        margin=dict(l=10, r=15, t=55, b=10),
    )
    st.plotly_chart(top_products_figure, use_container_width=True)

with right_chart:
    if itemset_display.empty:
        st.info("No frequent itemsets meet the current minimum support.")
    else:
        itemset_chart_data = itemset_display.nlargest(15, "Support").sort_values("Support")
        itemset_figure = px.bar(
            itemset_chart_data,
            x="Support",
            y="Products",
            orientation="h",
            color="Length",
            title="Most frequent itemsets",
            color_continuous_scale="Teal",
            hover_data={"Support": ":.3f"},
        )
        itemset_figure.update_layout(
            yaxis_title=None,
            margin=dict(l=10, r=15, t=55, b=10),
        )
        st.plotly_chart(itemset_figure, use_container_width=True)

st.subheader("Support, confidence, and lift")
if rules.empty:
    st.info("No association rules meet the current support, confidence, and lift settings.")
else:
    scatter_data = rules.copy()
    scatter_data["Rule"] = (
        scatter_data["antecedent_items"] + " → " + scatter_data["consequent_items"]
    )
    scatter_figure = px.scatter(
        scatter_data,
        x="support",
        y="confidence",
        color="lift",
        size="lift",
        hover_name="Rule",
        hover_data={"support": ":.3f", "confidence": ":.3f", "lift": ":.2f"},
        title="Association rules",
        color_continuous_scale="Teal",
    )
    scatter_figure.update_layout(
        xaxis_title="Support",
        yaxis_title="Confidence",
        margin=dict(l=10, r=15, t=55, b=10),
    )
    st.plotly_chart(scatter_figure, use_container_width=True)

st.subheader("Product association heatmap")
st.plotly_chart(
    _association_heatmap(
        transaction_matrix,
        popular_products["Product"].tolist(),
    ),
    use_container_width=True,
)
st.caption(
    "Each cell shows the number of baskets containing both products. "
    "The diagonal is hidden because every product co-occurs with itself."
)

st.header("Frequent itemsets")
if itemset_display.empty:
    st.info("Try lowering minimum support to discover frequent itemsets.")
else:
    st.dataframe(
        itemset_display,
        hide_index=True,
        width="stretch",
        column_config={"Support": st.column_config.NumberColumn(format="%.4f")},
    )
st.download_button(
    "Download frequent itemsets CSV",
    data=itemset_display.to_csv(index=False).encode("utf-8"),
    file_name="frequent_itemsets.csv",
    mime="text/csv",
    disabled=itemset_display.empty,
)

st.header("Association rules")
if rule_display.empty:
    st.info("No rules meet these filters. Lower minimum confidence or lift to see more.")
else:
    st.dataframe(
        rule_display,
        hide_index=True,
        width="stretch",
        column_config={
            "Support": st.column_config.NumberColumn(format="%.4f"),
            "Confidence": st.column_config.NumberColumn(format="%.4f"),
            "Lift": st.column_config.NumberColumn(format="%.3f"),
        },
    )
st.download_button(
    "Download association rules CSV",
    data=rule_display.to_csv(index=False).encode("utf-8"),
    file_name="association_rules.csv",
    mime="text/csv",
    disabled=rule_display.empty,
)

st.header("Product recommendations")
recommendation_products = sorted(transaction_matrix.columns.tolist())
fallback_rules = (
    rules
    if min_lift == 0
    else rules_cached(frequent_itemsets, min_confidence, 0.0)
)
single_item_rules = rules.loc[
    rules["antecedents"].map(lambda items: len(items) == 1)
]
default_recommendation_rules = (
    rules
    if not single_item_rules.empty
    else fallback_rules.loc[
        fallback_rules["antecedents"].map(lambda items: len(items) == 1)
    ]
)
default_recommendation_product = (
    next(iter(default_recommendation_rules.iloc[0]["antecedents"]))
    if not default_recommendation_rules.empty
    else recommendation_products[0]
)
selected_product = st.selectbox(
    "Choose a product to find products bought with it",
    recommendation_products,
    index=recommendation_products.index(default_recommendation_product),
)
recommendations, used_recommendation_fallback = recommend_products_with_fallback(
    selected_product,
    rules,
    fallback_rules,
)
if recommendations.empty:
    st.info(
        "No frequent product association was found for this item at the current "
        "support and confidence settings. Try lowering minimum support or confidence."
    )
else:
    if used_recommendation_fallback:
        st.info(
            "No recommendation for this product meets the minimum lift filter. "
            "Showing its strongest co-purchases that meet minimum confidence instead; "
            "lift is included so you can judge the strength of each association."
        )
    st.dataframe(
        recommendations,
        hide_index=True,
        width="stretch",
        column_config={
            "Support": st.column_config.NumberColumn(format="%.4f"),
            "Confidence": st.column_config.NumberColumn(format="%.4f"),
            "Lift": st.column_config.NumberColumn(format="%.3f"),
        },
    )

with st.expander("How to interpret these results"):
    st.markdown(
        """
        - **Support** is the share of all baskets containing the itemset or rule.
        - **Confidence** is the share of baskets containing the antecedent that also
          contain the consequent.
        - **Lift** compares that confidence with the consequent's overall frequency.
          Lift above `1` suggests a positive association; it does not prove causation.
        - Recommendations use generated rules whose antecedent is exactly the selected
          product, so each recommendation is actionable from that one selection.
        """
    )
