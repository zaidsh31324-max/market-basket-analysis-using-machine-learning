"""Apriori association rule functions."""

from mlxtend.frequent_patterns import apriori, association_rules


def mine_association_rules(encoded_data, min_support, min_confidence, min_lift, max_length=3, sort_by="lift"):
    """Run Apriori and return simple JSON-friendly rule details."""
    itemsets = apriori(encoded_data, min_support=min_support, use_colnames=True, max_len=max_length)
    if itemsets.empty:
        return {"count": 0, "rules": [], "all_rules": [], "itemsets": [], "metrics": {"average_confidence": 0, "average_lift": 0}}

    rules = association_rules(itemsets, metric="confidence", min_threshold=min_confidence)
    rules = rules[rules["lift"] >= min_lift].sort_values(sort_by, ascending=False)
    result = []
    for _, row in rules.iterrows():
        result.append({
            "antecedents": sorted(row["antecedents"]),
            "consequents": sorted(row["consequents"]),
            "support": round(float(row["support"]), 3),
            "confidence": round(float(row["confidence"]), 3),
            "lift": round(float(row["lift"]), 3),
        })
    frequent_sets = []
    for _, row in itemsets[itemsets["itemsets"].apply(len) > 1].sort_values("support", ascending=False).head(10).iterrows():
        frequent_sets.append({"items": sorted(row["itemsets"]), "support": round(float(row["support"]), 3)})
    return {
        "count": len(result), "rules": result[:50], "all_rules": result,
        "itemsets": frequent_sets,
        "metrics": {
            "average_confidence": round(float(rules["confidence"].mean()), 3) if not rules.empty else 0,
            "average_lift": round(float(rules["lift"].mean()), 3) if not rules.empty else 0,
        },
    }


def recommend_products(rules, selected_items):
    """Suggest products from rules matching the selected basket."""
    selected = set(selected_items)
    suggestions = {}
    for rule in rules:
        if set(rule["antecedents"]).issubset(selected):
            for item in set(rule["consequents"]) - selected:
                if item not in suggestions or rule["lift"] > suggestions[item]["lift"]:
                    suggestions[item] = {
                        "item": item,
                        "confidence": rule["confidence"],
                        "lift": rule["lift"],
                    }
    return sorted(suggestions.values(), key=lambda item: item["lift"], reverse=True)[:5]
