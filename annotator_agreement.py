"""
Inter-annotator agreement + label-usage statistics for several annotators.

Input: a dict {person_name: DataFrame}. Each DataFrame has a language column
and a label column. Within a language, the rows of every person are in the
same order, so the n-th row for language X is the same item for everyone.

Usage
-----
    from annotator_agreement import run_all
    res = run_all(dfs, lang_col="language", label_col="edit")
    res["pairwise_kappa"]          # Cohen's kappa per pair, per language + pooled
    res["fleiss_kappa"]            # items labelled by >= 3 people
    res["label_counts"]            # how often each person uses each label
    res["label_share"]             # same, as share of that person's labels
    res["label_share_by_language"] # per language
    res["shared_label_share"]      # label shares on the shared items only
    res["per_label_agreement"]     # per pair & label: specific agreement + one-vs-rest kappa
    res["confusion"]               # {(a, b, lang): crosstab}
"""
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ITEM = "item_idx"


# --------------------------------------------------------------------------- #
# 1. Align everyone's labels item by item
# --------------------------------------------------------------------------- #
def align(dfs, lang_col="language", label_col="edit"):
    """Wide table: index = (language, item_idx), one column per person.
    NaN where a person did not label that language/item."""
    parts = []
    for person, df in dfs.items():
        d = df[[lang_col, label_col]].copy()
        d[ITEM] = d.groupby(lang_col, sort=False).cumcount()
        d["person"] = person
        parts.append(d)
    long = pd.concat(parts, ignore_index=True)
    wide = (long.set_index([lang_col, ITEM, "person"])[label_col]
                .unstack("person")
                .reindex(columns=list(dfs)))

    # warn if people have different numbers of rows for the same language
    sizes = long.groupby([lang_col, "person"]).size().unstack("person")
    uneven = sizes[sizes.nunique(axis=1) > 1]
    if not uneven.empty:
        print("WARNING: different number of rows per person for these languages "
              "(only positions everyone has are compared):\n", uneven, "\n")
    return wide


def coverage(wide, lang_col="language"):
    """Which person labelled which language (number of items)."""
    return wide.notna().groupby(level=lang_col).sum()


# --------------------------------------------------------------------------- #
# 2. Cohen's kappa (pairwise) and Fleiss' kappa (3+ raters)
# --------------------------------------------------------------------------- #
def _kappa(a, b, weights=None):
    if len(a) == 0:
        return np.nan
    if pd.Series(np.concatenate([a, b])).nunique() < 2:
        return np.nan  # everybody used one single label -> undefined
    return cohen_kappa_score(a, b, weights=weights)


def pairwise_kappa(wide, lang_col="language", weights=None):
    """Cohen's kappa for every pair of people, per shared language and pooled.
    weights: None (nominal labels) or 'linear' / 'quadratic' (ordinal scores)."""
    rows = []
    for a, b in combinations(wide.columns, 2):
        pair = wide[[a, b]].dropna()
        if pair.empty:
            continue
        for lang, g in list(pair.groupby(level=lang_col)) + [("ALL (pooled)", pair)]:
            rows.append({
                "rater_a": a, "rater_b": b, "language": lang, "n_items": len(g),
                "raw_agreement": (g[a] == g[b]).mean(),
                "cohen_kappa": _kappa(g[a].values, g[b].values, weights),
            })
    return pd.DataFrame(rows)


def fleiss_kappa(wide, lang_col="language", min_raters=3):
    """Fleiss' kappa on items labelled by at least `min_raters` people
    (computed separately for each group of people that share languages)."""
    rows = []
    rated = wide.notna()
    for lang, g in wide.groupby(level=lang_col):
        raters = [c for c in g.columns if rated.loc[g.index, c].any()]
        if len(raters) < min_raters:
            continue
        sub = g[raters].dropna()
        k = _fleiss(sub)
        rows.append({"language": lang, "raters": ", ".join(map(str, raters)),
                     "n_items": len(sub), "fleiss_kappa": k})
    return pd.DataFrame(rows)


def _fleiss(sub):
    """Fleiss' kappa for a table items x raters (all cells filled)."""
    if sub.empty:
        return np.nan
    counts = sub.apply(lambda r: r.value_counts(), axis=1).fillna(0).values
    n = counts.sum(axis=1)[0]                      # raters per item
    N = counts.shape[0]
    p_j = counts.sum(axis=0) / (N * n)
    P_i = ((counts ** 2).sum(axis=1) - n) / (n * (n - 1))
    P_bar, P_e = P_i.mean(), (p_j ** 2).sum()
    return np.nan if P_e == 1 else (P_bar - P_e) / (1 - P_e)


# --------------------------------------------------------------------------- #
# 3. Label usage statistics
# --------------------------------------------------------------------------- #
def label_usage(wide, lang_col="language"):
    long = (wide.rename_axis(columns="person")
                .stack(future_stack=True).dropna()
                .rename("label").reset_index())

    counts = pd.crosstab(long["label"], long["person"], margins=True,
                         margins_name="TOTAL")
    share = pd.crosstab(long["label"], long["person"], normalize="columns").round(3)
    share_by_lang = (long.groupby([lang_col, "person"])["label"]
                         .value_counts(normalize=True).round(3)
                         .unstack("label", fill_value=0))
    return counts, share, share_by_lang


def shared_label_share(wide, lang_col="language"):
    """Label shares per person, restricted to items that >= 2 people labelled,
    so differences reflect annotator behaviour, not different languages."""
    out = {}
    for lang, g in wide.groupby(level=lang_col):
        g = g.dropna(axis=1, how="all").dropna()
        if g.shape[1] < 2:
            continue
        out[lang] = g.apply(lambda s: s.value_counts(normalize=True)).fillna(0).round(3)
    return pd.concat(out, names=[lang_col, "label"]) if out else pd.DataFrame()


def confusion_tables(wide, lang_col="language"):
    """Crosstab of labels for every pair and shared language (+ pooled)."""
    out = {}
    for a, b in combinations(wide.columns, 2):
        pair = wide[[a, b]].dropna()
        if pair.empty:
            continue
        for lang, g in list(pair.groupby(level=lang_col)) + [("ALL", pair)]:
            out[(a, b, lang)] = pd.crosstab(g[a], g[b], rownames=[a], colnames=[b],
                                            margins=True, margins_name="TOTAL")
    return out


def per_label_agreement(wide):
    """For each pair and label:
    - n_a / n_b: how often each person used the label on the shared items
    - specific_agreement: 2*both / (n_a + n_b)  (1 = they always agree on it)
    - kappa_one_vs_rest: Cohen's kappa treating the label as binary"""
    rows = []
    for a, b in combinations(wide.columns, 2):
        pair = wide[[a, b]].dropna()
        if pair.empty:
            continue
        for lab in sorted(pd.unique(pair.values.ravel()), key=str):
            xa, xb = pair[a] == lab, pair[b] == lab
            na, nb, both = xa.sum(), xb.sum(), (xa & xb).sum()
            rows.append({
                "rater_a": a, "rater_b": b, "label": lab,
                "n_a": na, "n_b": nb, "both": both,
                "specific_agreement": 2 * both / (na + nb) if na + nb else np.nan,
                "kappa_one_vs_rest": _kappa(xa.values, xb.values),
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 4. Everything at once
# --------------------------------------------------------------------------- #
def run_all(dfs, lang_col="language", label_col="edit", weights=None, show=True):
    wide = align(dfs, lang_col, label_col)
    counts, share, share_by_lang = label_usage(wide, lang_col)
    res = {
        "wide": wide,
        "coverage": coverage(wide, lang_col),
        "pairwise_kappa": pairwise_kappa(wide, lang_col, weights),
        "fleiss_kappa": fleiss_kappa(wide, lang_col),
        "label_counts": counts,
        "label_share": share,
        "label_share_by_language": share_by_lang,
        "shared_label_share": shared_label_share(wide, lang_col),
        "per_label_agreement": per_label_agreement(wide),
        "confusion": confusion_tables(wide, lang_col),
    }
    if show:
        with pd.option_context("display.width", 160, "display.max_columns", 30,
                               "display.float_format", "{:.3f}".format):
            for key in ["coverage", "pairwise_kappa", "fleiss_kappa", "label_counts",
                        "label_share", "label_share_by_language",
                        "shared_label_share", "per_label_agreement"]:
                print(f"\n=== {key} ===\n{res[key]}")
            for (a, b, lang), tab in res["confusion"].items():
                print(f"\n=== confusion {a} vs {b} [{lang}] ===\n{tab}")
    return res


def to_excel(res, path="agreement_results.xlsx"):
    """Write all tables to one Excel file (one sheet per table)."""
    with pd.ExcelWriter(path) as xw:
        for k, v in res.items():
            if isinstance(v, pd.DataFrame) and k != "wide":
                v.to_excel(xw, sheet_name=k[:31])
        for i, ((a, b, lang), tab) in enumerate(res["confusion"].items()):
            tab.to_excel(xw, sheet_name=f"cm_{i}_{a}_{b}_{lang}"[:31])
