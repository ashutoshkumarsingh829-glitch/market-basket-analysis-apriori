"""Association-rule generation and presentation helpers."""

from __future__ import annotations

from typing import Iterable

import pandas as pd
from mlxtend.frequent_patterns import association_rules as mlxtend_association_rules


RULE_COLUMNS = [
    "antecedents",
    "consequents",
    "antecedent_items",
    "consequent_items",
    "support",
    "confidence",
    "lift",
]


def format_itemset(items: Iterable[str]) -> str:
    """Return an itemset as a stable, readable string."""
    return ", ".join(sorted(map(str, items)))


def generate_association_rules(
    frequent_itemsets: pd.DataFrame,
    min_confidence: float = 0.3,
    min_lift: float = 1.0,
) -> pd.DataFrame:
    """Generate rules with mlxtend and filter them by confidence and lift."""
    if not 0 <= min_confidence <= 1:
        raise ValueError("Minimum confidence must be between 0 and 1.")
    if min_lift < 0:
        raise ValueError("Minimum lift cannot be negative.")
    if frequent_itemsets.empty or not frequent_itemsets["itemsets"].map(
        lambda itemset: len(itemset) > 1
    ).any():
        return pd.DataFrame(columns=RULE_COLUMNS)

    rules = mlxtend_association_rules(
        frequent_itemsets,
        metric="confidence",
        min_threshold=min_confidence,
    )
    if rules.empty:
        return pd.DataFrame(columns=RULE_COLUMNS)

    rules = rules.loc[rules["lift"] >= min_lift].copy()
    if rules.empty:
        return pd.DataFrame(columns=RULE_COLUMNS)

    rules["antecedent_items"] = rules["antecedents"].map(format_itemset)
    rules["consequent_items"] = rules["consequents"].map(format_itemset)
    return rules.sort_values(
        ["lift", "confidence", "support"],
        ascending=False,
        ignore_index=True,
    )


def rules_for_display(rules: pd.DataFrame) -> pd.DataFrame:
    """Select the readable fields used in the dashboard and CSV export."""
    if rules.empty:
        return pd.DataFrame(
            columns=["If a basket contains", "Then it may also contain", "Support", "Confidence", "Lift"]
        )
    display = rules[
        ["antecedent_items", "consequent_items", "support", "confidence", "lift"]
    ].rename(
        columns={
            "antecedent_items": "If a basket contains",
            "consequent_items": "Then it may also contain",
            "support": "Support",
            "confidence": "Confidence",
            "lift": "Lift",
        }
    )
    return display.reset_index(drop=True)
