"""Functions for reading and preparing transaction data."""

from pathlib import Path

import pandas as pd
from mlxtend.preprocessing import TransactionEncoder


def load_transactions(file_path, filename=None):
    """Read a CSV with TransactionID and Item columns and make baskets."""
    data = pd.read_csv(file_path)
    if not {"TransactionID", "Item"}.issubset(data.columns):
        raise ValueError("CSV must contain TransactionID and Item columns.")

    data = data.dropna(subset=["TransactionID", "Item"])
    data["Item"] = data["Item"].astype(str).str.strip()
    data = data[data["Item"] != ""]
    baskets = data.groupby("TransactionID")["Item"].apply(lambda items: list(set(items))).tolist()
    if not baskets:
        raise ValueError("No valid transactions were found.")

    encoder = TransactionEncoder()
    encoded = pd.DataFrame(
        encoder.fit(baskets).transform(baskets), columns=encoder.columns_
    )
    top_items = data["Item"].value_counts().head(10)
    average_basket_size = round(sum(len(basket) for basket in baskets) / len(baskets), 1)
    basket_sizes = pd.Series([len(basket) for basket in baskets]).value_counts().sort_index()
    categories = []
    if "Category" in data.columns:
        categories = [
            {"name": str(name), "count": int(count)}
            for name, count in data["Category"].dropna().value_counts().head(6).items()
        ]
    return {
        "encoded": encoded,
        "summary": {
            "filename": filename or Path(file_path).name,
            "transactions": len(baskets),
            "items": len(encoded.columns),
            "average_basket_size": average_basket_size,
            "all_items": sorted(encoded.columns.tolist()),
            "top_items": [{"item": item, "count": int(count)} for item, count in top_items.items()],
            "basket_sizes": [{"size": int(size), "count": int(count)} for size, count in basket_sizes.items()],
            "categories": categories,
        },
    }
