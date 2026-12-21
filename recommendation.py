"""Product recommendations derived from generated association rules."""

from __future__ import annotations

import pandas as pd

from association_rules import format_itemset


def recommend_products(
    product: str,
    rules: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    """Recommend consequent products from rules triggered by one selected item."""
    if top_n < 1:
        raise ValueError("The number of recommendations must be at least 1.")

    result_columns = [
        "Selected product",
        "Recommended product(s)",
        "Support",
        "Confidence",
        "Lift",
    ]
    if rules.empty:
        return pd.DataFrame(columns=result_columns)

    selected_item = str(product).strip().casefold()
    matching = rules.loc[
        rules["antecedents"].map(lambda items: items == frozenset({selected_item}))
    ]
    if matching.empty:
        return pd.DataFrame(columns=result_columns)

    recommendations = matching[
        ["consequents", "support", "confidence", "lift"]
    ].copy()
    recommendations["Recommended product(s)"] = recommendations["consequents"].map(
        format_itemset
    )
    recommendations = recommendations.rename(
        columns={
            "support": "Support",
            "confidence": "Confidence",
            "lift": "Lift",
        }
    )
    recommendations["Selected product"] = product
    return recommendations[
        result_columns
    ].sort_values(
        ["Lift", "Confidence", "Support"],
        ascending=False,
        ignore_index=True,
    ).head(top_n)


def recommend_products_with_fallback(
    product: str,
    rules: pd.DataFrame,
    fallback_rules: pd.DataFrame,
    top_n: int = 10,
) -> tuple[pd.DataFrame, bool]:
    """Use filtered rules first, then confidence-qualified co-purchases if needed."""
    recommendations = recommend_products(product, rules, top_n)
    if not recommendations.empty:
        return recommendations, False

    fallback_recommendations = recommend_products(product, fallback_rules, top_n)
    return fallback_recommendations, not fallback_recommendations.empty
