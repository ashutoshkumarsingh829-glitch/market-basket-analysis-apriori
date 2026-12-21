"""Helpers for cleaning transaction data and building a basket matrix."""

from __future__ import annotations

import re
from typing import Any, Sequence

import pandas as pd


CANONICAL_COLUMNS = ["transaction_id", "product"]


def _clean_product(value: Any) -> str:
    """Normalize whitespace and case so equivalent product names are grouped."""
    return re.sub(r"\s+", " ", str(value)).strip().casefold()


def preprocess_transactions(
    data: pd.DataFrame,
    layout: str,
    transaction_columns: str | Sequence[str] | None = None,
    product_column: str | None = None,
    basket_column: str | None = None,
    separator: str = ",",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Clean a CSV-shaped DataFrame into unique transaction/product pairs.

    Supported layouts are ``long`` (one row per item), ``basket`` (one
    delimited basket per row), and ``wide`` (items in separate columns).
    """
    if not isinstance(data, pd.DataFrame):
        raise ValueError("The uploaded data could not be read as a table.")
    if data.empty:
        raise ValueError("The dataset is empty.")

    source_rows = len(data)

    if layout == "long":
        if isinstance(transaction_columns, str):
            transaction_columns = [transaction_columns]
        if not transaction_columns:
            raise ValueError("Select at least one transaction identifier column.")
        transaction_columns = list(transaction_columns)
        if product_column is None:
            raise ValueError("Select the column containing product names.")
        missing_columns = [
            column
            for column in [*transaction_columns, product_column]
            if column not in data.columns
        ]
        if missing_columns:
            raise ValueError(
                "Selected column(s) are missing from the dataset: "
                + ", ".join(map(str, missing_columns))
            )
        if product_column in transaction_columns:
            raise ValueError("A product column cannot also be a transaction identifier.")

        selected = data[[*transaction_columns, product_column]].copy()
        missing_mask = selected.isna().any(axis=1)
        missing_rows = int(missing_mask.sum())
        selected = selected.loc[~missing_mask]

        identifier_values = selected[transaction_columns].astype(str).apply(
            lambda column: column.str.strip()
        )
        ids = identifier_values.apply(
            lambda row: "\x1f".join(value.strip() for value in row), axis=1
        )
        products = selected[product_column].map(_clean_product)
        blank_mask = identifier_values.eq("").any(axis=1) | products.eq("")
        blank_rows = int(blank_mask.sum())
        cleaned = pd.DataFrame(
            {
                "transaction_id": ids.loc[~blank_mask],
                "product": products.loc[~blank_mask],
            }
        )
    elif layout == "basket":
        if basket_column is None or basket_column not in data.columns:
            raise ValueError("Select the column containing the product baskets.")
        if not separator:
            raise ValueError("The item separator cannot be empty.")

        source = data[basket_column]
        missing_rows = int(source.isna().sum())
        records: list[tuple[str, str]] = []
        blank_rows = 0
        for row_number, value in enumerate(source.tolist()):
            if pd.isna(value):
                continue
            items = [item for item in str(value).split(separator) if _clean_product(item)]
            if not items:
                blank_rows += 1
                continue
            transaction_id = f"row_{row_number}"
            records.extend(
                (transaction_id, _clean_product(item)) for item in items
            )
        cleaned = pd.DataFrame(records, columns=CANONICAL_COLUMNS)
    elif layout == "wide":
        if len(data.columns) == 0:
            raise ValueError("The dataset has no product columns.")

        records = []
        blank_rows = 0
        missing_rows = 0
        for row_number, row in enumerate(data.itertuples(index=False, name=None)):
            products = [
                _clean_product(value)
                for value in row
                if not pd.isna(value) and _clean_product(value)
            ]
            missing_rows += sum(pd.isna(value) for value in row)
            if not products:
                blank_rows += 1
                continue
            records.extend((f"row_{row_number}", product) for product in products)
        cleaned = pd.DataFrame(records, columns=CANONICAL_COLUMNS)
    else:
        raise ValueError("Choose a supported CSV layout: long, basket, or wide.")

    if cleaned.empty:
        raise ValueError("No usable transaction/product records remain after cleaning.")

    duplicate_rows = int(cleaned.duplicated(CANONICAL_COLUMNS).sum())
    cleaned = cleaned.drop_duplicates(CANONICAL_COLUMNS).reset_index(drop=True)
    if cleaned.empty:
        raise ValueError("No usable transaction/product records remain after removing duplicates.")

    matrix = pd.crosstab(cleaned["transaction_id"], cleaned["product"]).astype(bool)
    if matrix.empty or matrix.shape[1] == 0:
        raise ValueError("Could not build a transaction matrix from this dataset.")

    stats = {
        "source_rows": source_rows,
        "missing_rows": missing_rows,
        "blank_rows": blank_rows,
        "duplicate_item_rows": duplicate_rows,
        "clean_rows": len(cleaned),
        "transactions": matrix.shape[0],
        "unique_products": matrix.shape[1],
    }
    return cleaned, matrix, stats
