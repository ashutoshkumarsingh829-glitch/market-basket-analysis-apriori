"""Frequent itemset mining using mlxtend's Apriori implementation."""

from __future__ import annotations

import pandas as pd
from mlxtend.frequent_patterns import apriori


def mine_frequent_itemsets(
    transaction_matrix: pd.DataFrame,
    min_support: float = 0.02,
    max_len: int = 3,
) -> pd.DataFrame:
    """Return frequent product combinations and their support values."""
    if not 0 < min_support <= 1:
        raise ValueError("Minimum support must be greater than 0 and at most 1.")
    if max_len < 1:
        raise ValueError("Maximum itemset length must be at least 1.")
    if transaction_matrix.empty or transaction_matrix.shape[1] == 0:
        raise ValueError("The transaction matrix contains no transactions or products.")

    itemsets = apriori(
        transaction_matrix.astype(bool),
        min_support=min_support,
        use_colnames=True,
        max_len=max_len,
    )
    if itemsets.empty:
        return pd.DataFrame(columns=["support", "itemsets"])
    return itemsets.sort_values(
        ["support", "itemsets"], ascending=[False, True], ignore_index=True
    )
