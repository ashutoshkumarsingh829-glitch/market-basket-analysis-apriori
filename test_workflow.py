import pandas as pd
import pytest

from apriori_model import mine_frequent_itemsets
from association_rules import generate_association_rules
from preprocessing import preprocess_transactions
from recommendation import recommend_products, recommend_products_with_fallback


def test_long_format_preprocessing_cleans_and_deduplicates_baskets():
    source = pd.DataFrame(
        {
            "member": ["1", "1", "1", "2", None, "3"],
            "date": ["2025-01-01"] * 4 + ["2025-01-01", "2025-01-01"],
            "item": [" Milk  ", "bread", "milk", None, "eggs", "  "],
        }
    )

    cleaned, matrix, stats = preprocess_transactions(
        source,
        layout="long",
        transaction_columns=("member", "date"),
        product_column="item",
    )

    assert cleaned.to_dict("records") == [
        {"transaction_id": "1\x1f2025-01-01", "product": "milk"},
        {"transaction_id": "1\x1f2025-01-01", "product": "bread"},
    ]
    assert matrix.shape == (1, 2)
    assert matrix.to_numpy().all()
    assert stats["missing_rows"] == 2
    assert stats["duplicate_item_rows"] == 1


def test_apriori_rules_and_recommendations_use_transaction_data():
    source = pd.DataFrame(
        {
            "transaction": [
                "1", "1", "2", "2", "3", "3", "4", "4", "5", "6", "6"
            ],
            "product": [
                "milk", "bread", "milk", "bread", "milk", "eggs",
                "milk", "bread", "eggs", "bread", "eggs",
            ],
        }
    )
    _, matrix, _ = preprocess_transactions(
        source,
        layout="long",
        transaction_columns="transaction",
        product_column="product",
    )

    itemsets = mine_frequent_itemsets(matrix, min_support=0.25, max_len=2)
    rules = generate_association_rules(itemsets, min_confidence=0.5, min_lift=1.0)
    recommendations = recommend_products("milk", rules)

    milk_bread = itemsets.loc[
        itemsets["itemsets"].map(lambda value: value == frozenset({"milk", "bread"}))
    ]
    assert milk_bread.iloc[0]["support"] == pytest.approx(0.5)
    assert not recommendations.empty
    assert "bread" in recommendations.iloc[0]["Recommended product(s)"]
    assert recommendations.iloc[0]["Confidence"] == pytest.approx(0.75)


def test_invalid_dataset_and_empty_rules_are_handled():
    with pytest.raises(ValueError, match="empty"):
        preprocess_transactions(pd.DataFrame(), layout="long")

    rules = generate_association_rules(
        pd.DataFrame(columns=["support", "itemsets"]),
        min_confidence=0.5,
    )
    assert rules.empty
    assert recommend_products("milk", rules).empty


def test_recommendations_fall_back_when_lift_filter_hides_all_product_rules():
    source = pd.DataFrame(
        {
            "transaction": ["1", "1", "2", "2", "3", "3", "4"],
            "product": ["milk", "bread", "milk", "bread", "milk", "eggs", "bread"],
        }
    )
    _, matrix, _ = preprocess_transactions(
        source,
        layout="long",
        transaction_columns="transaction",
        product_column="product",
    )
    itemsets = mine_frequent_itemsets(matrix, min_support=0.25, max_len=2)
    filtered_rules = generate_association_rules(
        itemsets,
        min_confidence=0.5,
        min_lift=1.0,
    )
    fallback_rules = generate_association_rules(
        itemsets,
        min_confidence=0.5,
        min_lift=0.0,
    )

    recommendations, used_fallback = recommend_products_with_fallback(
        "milk",
        filtered_rules,
        fallback_rules,
    )

    assert used_fallback
    assert not recommendations.empty
    assert recommendations.iloc[0]["Recommended product(s)"] == "bread"
    assert recommendations.iloc[0]["Lift"] < 1.0


def test_basket_and_wide_layouts_create_distinct_clean_baskets():
    basket_data = pd.DataFrame(
        {"items": [" Milk, bread, milk ", None, "  "]}
    )
    basket_rows, basket_matrix, basket_stats = preprocess_transactions(
        basket_data,
        layout="basket",
        basket_column="items",
    )
    assert basket_rows.to_dict("records") == [
        {"transaction_id": "row_0", "product": "milk"},
        {"transaction_id": "row_0", "product": "bread"},
    ]
    assert basket_matrix.shape == (1, 2)
    assert basket_stats["missing_rows"] == 1
    assert basket_stats["blank_rows"] == 1
    assert basket_stats["duplicate_item_rows"] == 1

    wide_data = pd.DataFrame(
        {"first": ["Milk", "bread"], "second": ["bread", None]}
    )
    wide_rows, wide_matrix, _ = preprocess_transactions(
        wide_data,
        layout="wide",
    )
    assert len(wide_rows) == 3
    assert wide_matrix.shape == (2, 2)


# ---------------------------------------------------------------------------
# CSV reading, placeholder cleaning and mlxtend-version handling
# ---------------------------------------------------------------------------
from preprocessing import read_csv_bytes  # noqa: E402


def test_read_csv_bytes_headerless_ragged_file_keeps_first_basket():
    raw = b"milk,bread,eggs\nbread\nmilk,eggs\n"
    data = read_csv_bytes(raw, has_header=False)
    assert data.shape == (3, 3)
    assert data.iloc[0].tolist() == ["milk", "bread", "eggs"]
    assert data.iloc[1].isna().tolist() == [False, True, True]

    _, matrix, stats = preprocess_transactions(data, layout="wide")
    assert matrix.shape == (3, 3)
    assert stats["transactions"] == 3


def test_read_csv_bytes_header_semicolon_latin1_and_blank_cells():
    raw = "transaction;product\n1;caf\xe9\n1; \n2;milk\n".encode("latin-1")
    data = read_csv_bytes(raw, has_header=True)
    assert list(data.columns) == ["transaction", "product"]
    assert data["product"].tolist()[0] == "caf\xe9"
    assert data["product"].isna().sum() == 1  # blank cell became a real missing value


def test_read_csv_bytes_rejects_bad_files():
    with pytest.raises(ValueError, match="empty"):
        read_csv_bytes(b"   \n ")
    with pytest.raises(ValueError, match="Excel"):
        read_csv_bytes(b"PK\x03\x04rest")
    with pytest.raises(ValueError, match="no transaction rows"):
        read_csv_bytes(b"transaction,product\n", has_header=True)


def test_placeholder_names_and_variants_are_cleaned():
    source = pd.DataFrame(
        {
            "tid": ["1", "1", "1", "2", "2", "2"],
            "item": ["Whole_Milk", "whole  milk.", "NaN", "N/A", "Bread ", "whole milk"],
        }
    )
    cleaned, matrix, stats = preprocess_transactions(
        source, layout="long", transaction_columns="tid", product_column="item"
    )
    assert sorted(matrix.columns) == ["bread", "whole milk"]
    assert stats["blank_rows"] == 2          # "NaN" and "N/A"
    assert stats["duplicate_item_rows"] == 1  # Whole_Milk == whole  milk.


def test_rules_work_with_and_without_num_itemsets_argument(monkeypatch):
    import association_rules as ar

    source = pd.DataFrame(
        {"t": list("112233"), "p": ["a", "b", "a", "b", "a", "c"]}
    )
    _, matrix, _ = preprocess_transactions(
        source, layout="long", transaction_columns="t", product_column="p"
    )
    itemsets = mine_frequent_itemsets(matrix, min_support=0.3, max_len=2)
    with_n = generate_association_rules(itemsets, 0.5, 0.0, num_transactions=len(matrix))
    assert not with_n.empty

    # Older mlxtend releases have no ``num_itemsets`` parameter at all.
    original = ar.mlxtend_association_rules

    def old_signature(df, df_orig=None, null_values=False, metric="confidence", min_threshold=0.8):
        return original(df, len(matrix), metric=metric, min_threshold=min_threshold)

    monkeypatch.setattr(ar, "mlxtend_association_rules", old_signature)
    old = generate_association_rules(itemsets, 0.5, 0.0)
    assert len(old) == len(with_n)
