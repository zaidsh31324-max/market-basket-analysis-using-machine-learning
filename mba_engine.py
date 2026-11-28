"""
Core Market Basket Analysis Engine
Handles CSV ingestion, data cleaning, TransactionEncoder one-hot encoding,
Apriori frequent itemset mining, association rule generation, and cart simulation.
"""

from __future__ import annotations

import csv
import io
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder


NON_PRODUCT_ITEMS = {
    "POSTAGE",
    "DOTCOM POSTAGE",
    "MANUAL",
    "BANK CHARGES",
    "ADJUST",
    "CARRIAGE",
    "DISCOUNT",
    "SAMPLES",
    "AMAZON FEE",
    "CRUK COMMISSION",
    "NAN",
    "NONE",
    "NULL",
}

TXN_COL_ALIASES = [
    "transactionid",
    "transaction_id",
    "transaction",
    "billno",
    "bill_no",
    "invoiceno",
    "invoice_no",
    "invoice",
    "orderid",
    "order_id",
    "receiptno",
    "receipt_no",
    "basketid",
    "basket_id",
    "txn_id",
]

ITEM_COL_ALIASES = [
    "item",
    "itemname",
    "item_name",
    "product",
    "productname",
    "product_name",
    "description",
    "item_description",
    "sku",
    "goods",
    "merchandise",
]

QTY_COL_ALIASES = ["quantity", "qty", "count", "units", "amount_qty"]
CATEGORY_COL_ALIASES = ["category", "dept", "department", "product_group", "group"]
PRICE_COL_ALIASES = ["unitprice", "unit_price", "price", "item_price"]


def _safe_float(value: Any, decimals: int = 4) -> float | None:
    """Convert numeric values into JSON-safe rounded floats (mapping NaN/Inf to None)."""
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return round(num, decimals)


def _detect_delimiter(sample_text: str) -> str:
    """Detect CSV delimiter among comma, semicolon, and tab."""
    lines = [line for line in sample_text.splitlines() if line.strip()][:15]
    joined = "\n".join(lines)
    try:
        dialect = csv.Sniffer().sniff(joined, delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        counts = {d: joined.count(d) for d in [",", ";", "\t"]}
        return max(counts, key=counts.get)


def _decode_bytes(raw_bytes: bytes) -> str:
    """Decode uploaded CSV bytes using common encodings."""
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def _find_matching_column(columns: list[str], aliases: list[str]) -> str | None:
    """Find the first column matching any alias case-insensitively."""
    normalized = {col.strip().lower().replace(" ", "_"): col for col in columns}
    for alias in aliases:
        if alias in normalized:
            return normalized[alias]
    return None


class MarketBasketEngine:
    """Stateful engine managing the active dataset, frequent itemsets, and mined rules."""

    MAX_UNIQUE_ITEMS = 150

    def __init__(self) -> None:
        self.filename: str = ""
        self.baskets: list[list[str]] = []
        self.df_encoded: pd.DataFrame = pd.DataFrame()
        self.item_categories: dict[str, str] = {}
        self.dataset_summary: dict[str, Any] = {}
        self.frequent_itemsets_df: pd.DataFrame = pd.DataFrame()
        self.rules: list[dict[str, Any]] = []
        self.last_mining_result: dict[str, Any] = {}

    def load_from_path(self, file_path: str | Path) -> dict[str, Any]:
        """Load and clean a transaction CSV file from disk."""
        path = Path(file_path)
        raw_bytes = path.read_bytes()
        return self.load_from_bytes(raw_bytes, filename=path.name)

    def load_from_bytes(self, raw_bytes: bytes, filename: str = "dataset.csv") -> dict[str, Any]:
        """Parse, clean, encode, and summarize a CSV dataset from raw bytes."""
        text = _decode_bytes(raw_bytes)
        if not text.strip():
            raise ValueError("The uploaded CSV file is empty.")

        delimiter = _detect_delimiter(text)
        df_raw = pd.read_csv(io.StringIO(text), sep=delimiter, dtype=str, keep_default_na=False)

        if df_raw.empty:
            raise ValueError("No rows found in the CSV dataset.")

        df_raw.columns = [str(c).strip() for c in df_raw.columns]
        raw_rows = int(len(df_raw))

        txn_col = _find_matching_column(list(df_raw.columns), TXN_COL_ALIASES)
        item_col = _find_matching_column(list(df_raw.columns), ITEM_COL_ALIASES)
        qty_col = _find_matching_column(list(df_raw.columns), QTY_COL_ALIASES)
        cat_col = _find_matching_column(list(df_raw.columns), CATEGORY_COL_ALIASES)

        item_categories: dict[str, str] = {}
        duplicate_pairs_removed = 0

        if txn_col and item_col:
            baskets, cleaned_rows, duplicate_pairs_removed, item_categories = self._clean_transactional_df(
                df_raw, txn_col=txn_col, item_col=item_col, qty_col=qty_col, cat_col=cat_col
            )
            detected_format = "transactional"
        else:
            baskets, cleaned_rows = self._clean_basket_per_row(df_raw, text, delimiter)
            detected_format = "basket_per_row"

        if not baskets:
            raise ValueError(
                "Could not extract valid transaction baskets. Ensure the CSV has TransactionID and Item columns "
                "(or comma-separated items per row)."
            )

        # Cap unique items on massive datasets so Apriori stays interactive in memory
        item_counts = pd.Series([item for basket in baskets for item in basket]).value_counts()
        original_unique_items = int(len(item_counts))
        item_cap_applied = False

        if original_unique_items > self.MAX_UNIQUE_ITEMS:
            top_allowed = set(item_counts.head(self.MAX_UNIQUE_ITEMS).index)
            baskets = [[item for item in basket if item in top_allowed] for basket in baskets]
            baskets = [basket for basket in baskets if basket]
            item_cap_applied = True
            item_counts = pd.Series([item for basket in baskets for item in basket]).value_counts()

        te = TransactionEncoder()
        te_array = te.fit(baskets).transform(baskets)
        df_encoded = pd.DataFrame(te_array, columns=te.columns_)

        basket_sizes = [len(b) for b in baskets]
        total_transactions = len(baskets)
        unique_items = int(len(df_encoded.columns))
        total_cells = max(total_transactions * unique_items, 1)
        matrix_density_pct = round((sum(basket_sizes) / total_cells) * 100.0, 2)

        top_items = [
            {
                "item": str(item),
                "count": int(count),
                "support": round(float(count) / total_transactions, 4),
                "category": item_categories.get(str(item), "General"),
            }
            for item, count in item_counts.head(15).items()
        ]

        size_series = pd.Series(basket_sizes).value_counts().sort_index()
        basket_size_distribution = [
            {"size": int(size), "count": int(cnt)} for size, cnt in size_series.items()
        ]

        category_breakdown = []
        if item_categories:
            cat_counts: dict[str, int] = {}
            for basket in baskets:
                for item in basket:
                    cat = item_categories.get(item, "General")
                    cat_counts[cat] = cat_counts.get(cat, 0) + 1
            category_breakdown = [
                {"category": cat, "count": cnt}
                for cat, cnt in sorted(cat_counts.items(), key=lambda x: x[1], reverse=True)
            ]

        self.filename = filename
        self.baskets = baskets
        self.df_encoded = df_encoded
        self.item_categories = item_categories
        self.rules = []
        self.frequent_itemsets_df = pd.DataFrame()

        self.dataset_summary = {
            "filename": filename,
            "detected_format": detected_format,
            "raw_rows": raw_rows,
            "cleaned_rows": cleaned_rows,
            "dropped_rows": max(raw_rows - cleaned_rows, 0),
            "duplicate_pairs_removed": duplicate_pairs_removed,
            "total_transactions": total_transactions,
            "unique_items": unique_items,
            "original_unique_items": original_unique_items,
            "item_cap_applied": item_cap_applied,
            "avg_basket_size": round(float(np.mean(basket_sizes)), 2),
            "min_basket_size": int(min(basket_sizes)),
            "max_basket_size": int(max(basket_sizes)),
            "matrix_density_pct": matrix_density_pct,
            "top_items": top_items,
            "all_items": sorted([str(c) for c in df_encoded.columns]),
            "basket_size_distribution": basket_size_distribution,
            "category_breakdown": category_breakdown,
            "sample_baskets": [b[:8] for b in baskets[:6]],
        }
        return self.dataset_summary

    def _clean_transactional_df(
        self,
        df_raw: pd.DataFrame,
        txn_col: str,
        item_col: str,
        qty_col: str | None,
        cat_col: str | None,
    ) -> tuple[list[list[str]], int, int, dict[str, str]]:
        """Clean line-item transactional dataframe and group rows into deduplicated baskets."""
        cols = [txn_col, item_col]
        if qty_col:
            cols.append(qty_col)
        if cat_col:
            cols.append(cat_col)

        df = df_raw[cols].copy()
        df[txn_col] = df[txn_col].astype(str).str.strip()
        df[item_col] = df[item_col].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()

        # Drop missing IDs or item names
        df = df[(df[txn_col] != "") & (df[item_col] != "")]
        df = df[~df[txn_col].str.lower().isin({"nan", "none", "null"})]
        df = df[~df[item_col].str.upper().isin(NON_PRODUCT_ITEMS)]

        # Filter out return/cancellation invoices (e.g. C536379 or negative/zero quantities)
        credit_note_mask = df[txn_col].str.match(r"^[Cc]\d+", na=False)
        df = df[~credit_note_mask]

        if qty_col:
            qty_clean = df[qty_col].astype(str).str.replace(",", ".", regex=False)
            qty_numeric = pd.to_numeric(qty_clean, errors="coerce")
            df = df[qty_numeric.notna() & (qty_numeric > 0)]

        cleaned_rows = int(len(df))

        item_categories: dict[str, str] = {}
        if cat_col:
            df[cat_col] = df[cat_col].astype(str).str.strip()
            valid_cats = df[df[cat_col] != ""]
            item_categories = (
                valid_cats.drop_duplicates(subset=[item_col])
                .set_index(item_col)[cat_col]
                .to_dict()
            )

        before_dedup = len(df)
        df_unique = df.drop_duplicates(subset=[txn_col, item_col])
        duplicate_pairs_removed = int(before_dedup - len(df_unique))

        grouped = df_unique.groupby(txn_col, sort=False)[item_col].apply(list)
        baskets = [sorted(items) for items in grouped.tolist() if items]
        return baskets, cleaned_rows, duplicate_pairs_removed, item_categories

    def _clean_basket_per_row(
        self, df_raw: pd.DataFrame, text: str, delimiter: str
    ) -> tuple[list[list[str]], int]:
        """Fallback parser for basket-per-row CSVs (single list column or multi-column rows)."""
        baskets: list[list[str]] = []
        cleaned_rows = 0

        if len(df_raw.columns) == 1:
            col = df_raw.columns[0]
            for val in df_raw[col]:
                parts = [
                    re.sub(r"\s+", " ", p).strip()
                    for p in str(val).split(",")
                    if p.strip() and p.strip().upper() not in NON_PRODUCT_ITEMS
                ]
                unique_parts = sorted(set(parts))
                if unique_parts:
                    baskets.append(unique_parts)
                    cleaned_rows += 1
        else:
            reader = csv.reader(io.StringIO(text), delimiter=delimiter)
            rows = list(reader)
            # Skip header if first row looks like column titles (Item 1, Item 2, etc.)
            start_idx = 1 if rows and any("item" in cell.lower() for cell in rows[0]) else 0
            for row in rows[start_idx:]:
                parts = [
                    re.sub(r"\s+", " ", cell).strip()
                    for cell in row
                    if cell.strip() and cell.strip().upper() not in NON_PRODUCT_ITEMS
                ]
                unique_parts = sorted(set(parts))
                if unique_parts:
                    baskets.append(unique_parts)
                    cleaned_rows += 1

        return baskets, cleaned_rows

    def mine_rules(
        self,
        min_support: float = 0.04,
        min_confidence: float = 0.35,
        min_lift: float = 1.1,
        max_len: int = 3,
        sort_by: str = "lift",
    ) -> dict[str, Any]:
        """Run Apriori frequent itemset mining and extract filtered association rules."""
        if self.df_encoded.empty:
            raise ValueError("No dataset is loaded. Please load or upload a CSV dataset first.")

        min_support = max(0.005, min(float(min_support), 0.95))
        min_confidence = max(0.01, min(float(min_confidence), 1.0))
        min_lift = max(0.0, float(min_lift))
        max_len = max(2, min(int(max_len), 5))

        valid_sorts = {"lift", "confidence", "support", "leverage", "conviction", "zhangs_metric"}
        if sort_by not in valid_sorts:
            sort_by = "lift"

        t0 = time.perf_counter()

        frequent_itemsets = apriori(
            self.df_encoded,
            min_support=min_support,
            use_colnames=True,
            max_len=max_len,
            low_memory=len(self.df_encoded.columns) > 80,
        )

        self.frequent_itemsets_df = frequent_itemsets

        if frequent_itemsets.empty or frequent_itemsets["itemsets"].apply(len).max() < 2:
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
            self.rules = []
            result = self._empty_mining_response(
                min_support, min_confidence, min_lift, max_len, sort_by, frequent_itemsets, elapsed_ms
            )
            self.last_mining_result = result
            return result

        try:
            rules_df = association_rules(
                frequent_itemsets,
                num_itemsets=len(self.df_encoded),
                metric="confidence",
                min_threshold=min_confidence,
            )
        except TypeError:
            rules_df = association_rules(
                frequent_itemsets,
                metric="confidence",
                min_threshold=min_confidence,
            )

        if not rules_df.empty:
            rules_df = rules_df[rules_df["lift"] >= min_lift].copy()

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        if rules_df.empty:
            self.rules = []
            result = self._empty_mining_response(
                min_support, min_confidence, min_lift, max_len, sort_by, frequent_itemsets, elapsed_ms
            )
            self.last_mining_result = result
            return result

        if sort_by in rules_df.columns:
            rules_df = rules_df.sort_values(by=[sort_by, "confidence", "support"], ascending=False)
        else:
            rules_df = rules_df.sort_values(by=["lift", "confidence"], ascending=False)

        formatted_rules: list[dict[str, Any]] = []
        for idx, (_, row) in enumerate(rules_df.iterrows(), start=1):
            antecedents = sorted(str(x) for x in row["antecedents"])
            consequents = sorted(str(x) for x in row["consequents"])
            conf = _safe_float(row.get("confidence"), 4) or 0.0
            lift_val = _safe_float(row.get("lift"), 4) or 0.0
            supp = _safe_float(row.get("support"), 4) or 0.0

            if lift_val >= 2.0 and conf >= 0.55:
                strength = "Strong"
            elif lift_val >= 1.35 and conf >= 0.35:
                strength = "Moderate"
            else:
                strength = "Mild"

            formatted_rules.append(
                {
                    "id": idx,
                    "antecedents": antecedents,
                    "consequents": consequents,
                    "antecedent_str": " + ".join(antecedents),
                    "consequent_str": " + ".join(consequents),
                    "antecedent_support": _safe_float(row.get("antecedent support"), 4),
                    "consequent_support": _safe_float(row.get("consequent support"), 4),
                    "support": supp,
                    "confidence": conf,
                    "lift": lift_val,
                    "leverage": _safe_float(row.get("leverage"), 4),
                    "conviction": _safe_float(row.get("conviction"), 4),
                    "zhangs_metric": _safe_float(row.get("zhangs_metric"), 4),
                    "strength": strength,
                }
            )

        self.rules = formatted_rules

        total_txns = max(len(self.df_encoded), 1)
        freq_sorted = frequent_itemsets.copy()
        freq_sorted["length"] = freq_sorted["itemsets"].apply(len)
        freq_sorted = freq_sorted.sort_values(by=["support", "length"], ascending=[False, True])

        freq_items_payload = [
            {
                "items": sorted(str(x) for x in row["itemsets"]),
                "label": " + ".join(sorted(str(x) for x in row["itemsets"])),
                "length": int(row["length"]),
                "support": round(float(row["support"]), 4),
                "count": int(round(float(row["support"]) * total_txns)),
            }
            for _, row in freq_sorted.head(30).iterrows()
        ]

        lifts = [r["lift"] for r in formatted_rules]
        confs = [r["confidence"] for r in formatted_rules]
        strong_count = sum(1 for r in formatted_rules if r["strength"] == "Strong")

        result = {
            "params": {
                "min_support": min_support,
                "min_confidence": min_confidence,
                "min_lift": min_lift,
                "max_len": max_len,
                "sort_by": sort_by,
            },
            "metrics_summary": {
                "frequent_itemset_count": int(len(frequent_itemsets)),
                "total_rules": len(formatted_rules),
                "strong_rules_count": strong_count,
                "avg_confidence": round(float(np.mean(confs)), 4),
                "avg_lift": round(float(np.mean(lifts)), 4),
                "max_lift": round(float(max(lifts)), 4),
                "execution_ms": elapsed_ms,
            },
            "frequent_itemsets": freq_items_payload,
            "rules": formatted_rules[:250],
            "total_rules_untruncated": len(formatted_rules),
        }
        self.last_mining_result = result
        return result

    def _empty_mining_response(
        self,
        min_support: float,
        min_confidence: float,
        min_lift: float,
        max_len: int,
        sort_by: str,
        frequent_itemsets: pd.DataFrame,
        elapsed_ms: float,
    ) -> dict[str, Any]:
        """Build a consistent response object when no association rules meet thresholds."""
        total_txns = max(len(self.df_encoded), 1)
        freq_payload = []
        if not frequent_itemsets.empty:
            freq_sorted = frequent_itemsets.copy()
            freq_sorted["length"] = freq_sorted["itemsets"].apply(len)
            freq_sorted = freq_sorted.sort_values(by="support", ascending=False)
            freq_payload = [
                {
                    "items": sorted(str(x) for x in row["itemsets"]),
                    "label": " + ".join(sorted(str(x) for x in row["itemsets"])),
                    "length": int(row["length"]),
                    "support": round(float(row["support"]), 4),
                    "count": int(round(float(row["support"]) * total_txns)),
                }
                for _, row in freq_sorted.head(30).iterrows()
            ]

        return {
            "params": {
                "min_support": min_support,
                "min_confidence": min_confidence,
                "min_lift": min_lift,
                "max_len": max_len,
                "sort_by": sort_by,
            },
            "metrics_summary": {
                "frequent_itemset_count": int(len(frequent_itemsets)),
                "total_rules": 0,
                "strong_rules_count": 0,
                "avg_confidence": 0.0,
                "avg_lift": 0.0,
                "max_lift": 0.0,
                "execution_ms": elapsed_ms,
            },
            "frequent_itemsets": freq_payload,
            "rules": [],
            "total_rules_untruncated": 0,
        }

    def recommend_for_cart(self, cart_items: list[str], top_k: int = 6) -> dict[str, Any]:
        """
        Simulate real-time cart cross-sell recommendations based on mined rules,
        with empirical conditional co-occurrence fallback when strict rules do not match.
        """
        if self.df_encoded.empty:
            raise ValueError("Dataset not loaded.")

        known_items = set(self.df_encoded.columns)
        cleaned_cart = [item for item in dict.fromkeys(cart_items) if item in known_items]
        cart_set = set(cleaned_cart)

        if not cart_set:
            return {
                "cart_items": [],
                "recommendations": [],
                "source": "none",
                "message": "Select one or more items to simulate basket recommendations.",
            }

        aggregated: dict[str, dict[str, Any]] = {}

        for rule in self.rules:
            ant_set = set(rule["antecedents"])
            cons_set = set(rule["consequents"])
            if ant_set.issubset(cart_set) and not cons_set.issubset(cart_set):
                new_items = cons_set - cart_set
                for item in new_items:
                    score = rule["confidence"] * rule["lift"]
                    entry = aggregated.setdefault(
                        item,
                        {
                            "item": item,
                            "category": self.item_categories.get(item, "General"),
                            "best_confidence": 0.0,
                            "best_lift": 0.0,
                            "best_support": 0.0,
                            "score": 0.0,
                            "matched_rules": [],
                        },
                    )
                    entry["best_confidence"] = max(entry["best_confidence"], rule["confidence"])
                    entry["best_lift"] = max(entry["best_lift"], rule["lift"])
                    entry["best_support"] = max(entry["best_support"], rule["support"])
                    entry["score"] = max(entry["score"], score)
                    if len(entry["matched_rules"]) < 3:
                        entry["matched_rules"].append(
                            {
                                "antecedent": rule["antecedent_str"],
                                "consequent": rule["consequent_str"],
                                "confidence": rule["confidence"],
                                "lift": rule["lift"],
                                "support": rule["support"],
                            }
                        )

        if aggregated:
            recs = sorted(
                aggregated.values(),
                key=lambda x: (x["score"], x["best_lift"], x["best_confidence"]),
                reverse=True,
            )[:top_k]
            for rec in recs:
                top_rule = rec["matched_rules"][0]
                rec["reason"] = (
                    f"Customers buying {top_rule['antecedent']} also add {rec['item']} "
                    f"{top_rule['confidence'] * 100:.1f}% of the time ({top_rule['lift']:.2f}x lift)."
                )
            return {
                "cart_items": cleaned_cart,
                "recommendations": recs,
                "source": "apriori_rules",
                "message": f"Matched {len(recs)} cross-sell recommendation(s) from active Apriori rules.",
            }

        # Fallback: compute empirical co-occurrence across baskets containing at least one cart item
        mask = self.df_encoded[list(cart_set)].any(axis=1)
        matching_txns = self.df_encoded[mask]
        if matching_txns.empty:
            return {
                "cart_items": cleaned_cart,
                "recommendations": [],
                "source": "none",
                "message": "No matching transactions found for the selected items.",
            }

        total_txns = len(self.df_encoded)
        cond_probs = matching_txns.mean(axis=0)
        base_probs = self.df_encoded.mean(axis=0)

        fallback_recs: list[dict[str, Any]] = []
        for item in self.df_encoded.columns:
            if item in cart_set:
                continue
            conf = float(cond_probs[item])
            base = float(base_probs[item])
            if conf <= 0 or base <= 0:
                continue
            lift_val = conf / base
            if lift_val >= 1.05:
                supp = float((self.df_encoded[item] & mask).mean())
                fallback_recs.append(
                    {
                        "item": str(item),
                        "category": self.item_categories.get(str(item), "General"),
                        "best_confidence": round(conf, 4),
                        "best_lift": round(lift_val, 4),
                        "best_support": round(supp, 4),
                        "score": round(conf * lift_val, 4),
                        "matched_rules": [],
                        "reason": (
                            f"Empirical co-occurrence: appears in {conf * 100:.1f}% of baskets "
                            f"containing your selected items ({lift_val:.2f}x lift vs baseline)."
                        ),
                    }
                )

        fallback_recs.sort(key=lambda x: (x["score"], x["best_lift"]), reverse=True)
        top_fallback = fallback_recs[:top_k]

        return {
            "cart_items": cleaned_cart,
            "recommendations": top_fallback,
            "source": "empirical_fallback",
            "message": (
                "No strict Apriori rule matched the current thresholds; showing empirical "
                "co-occurrence suggestions instead (try lowering Min Support or Min Confidence)."
            ),
        }

    def export_rules_csv(self) -> str:
        """Serialize currently mined rules to CSV text."""
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(
            [
                "Rule_ID",
                "Antecedents",
                "Consequents",
                "Support",
                "Confidence",
                "Lift",
                "Leverage",
                "Conviction",
                "Zhangs_Metric",
                "Strength",
            ]
        )
        for rule in self.rules:
            writer.writerow(
                [
                    rule["id"],
                    rule["antecedent_str"],
                    rule["consequent_str"],
                    rule["support"],
                    rule["confidence"],
                    rule["lift"],
                    rule["leverage"],
                    rule["conviction"] if rule["conviction"] is not None else "Inf",
                    rule["zhangs_metric"],
                    rule["strength"],
                ]
            )
        return output.getvalue()
