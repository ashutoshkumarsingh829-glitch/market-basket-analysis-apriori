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
