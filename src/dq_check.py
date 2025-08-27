from __future__ import annotations
import pandas as pd
from typing import Iterable, Dict, Tuple, Optional

__all__ = [
    "miss", "pk", "fk", "to_dt", "as_cat",
    "nonneg", "valset", "date_order", "price_ok", "qsum"
]


# % missing per column(or for given cols under a condition)
def miss(df: pd.DataFrame,
         cond: Optional[pd.Series] = None,
         cols: Optional[Iterable[str]] = None,
         top: Optional[int] = 20) -> pd.Series:
    sub = df.loc[cond] if cond is not None else df
    if cols is not None:
        sub = sub[list(cols)] 
    if sub.empty:
        return pd.Series(dtype=float, name="missing_pct")
    s = (sub.isna().mean() * 100).sort_values(ascending=False)
    s.name = "missing_pct"
    return s.head(top) if (isinstance(top, int) and top > 0) else s

# check primary key uniqueness
def pk(df: pd.DataFrame, key: str) -> Dict[str, object]:
    n = len(df)
    u = df[key].nunique(dropna=False)
    ok = (u == n)
    dup = pd.DataFrame()
    if not ok:
        m = df.duplicated(key, keep=False)
        dup = df.loc[m, [key]].head(5).copy()
    return {"ok": ok, "unique": u, "rows": n, "dup_sample": dup}

# check foreign key integrity 
def fk(child: pd.DataFrame, ccol: str, parent: pd.DataFrame, pcol: str) -> Dict[str, object]:
    pidx = pd.Index(parent[pcol].dropna().unique())
    vals = pd.Series(child[ccol].values)
    m = vals.notna() & ~vals.isin(pidx)
    n_orph = int(m.sum())
    ratio = (100.0 * n_orph / len(child)) if len(child) else 0.0
    samp = child.loc[m, [ccol]].head(5).copy() if n_orph else pd.DataFrame(columns=[ccol])
    return {"orphans": n_orph, "ratio_pct": round(ratio, 3), "sample": samp}

# convert to datetime
def to_dt(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df

# convert to category
def as_cat(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = df[c].astype("category")
    return df

# check allowed value set
def valset(df: pd.DataFrame, col: str, allowed: Iterable[object]) -> Dict[str, object]:
    if col not in df.columns:
        return {"unknown": [], "ok": True}
    vals = pd.Index(df[col].dropna().unique())
    allow = set(allowed)
    unk = [v for v in vals if v not in allow]
    return {"unknown": unk[:20], "ok": len(unk) == 0}

# check numeric cols are non-negative
def nonneg(df: pd.DataFrame, cols: Iterable[str]) -> Dict[str, int]:
    bad = {}
    for c in cols:
        if c in df.columns:
            k = int((df[c] < 0).sum())
            if k:
                bad[c] = k
    return bad  

#check enddate >= startdate
def date_order(df: pd.DataFrame, start_col: str, end_col: str, sample: int = 5) -> Dict[str, object]:
    if start_col not in df.columns or end_col not in df.columns:
        return {"bad": 0, "sample": pd.DataFrame(columns=[start_col, end_col])}
    s = pd.to_datetime(df[start_col], errors="coerce")
    e = pd.to_datetime(df[end_col], errors="coerce")
    m = (e.notna()) & (s.notna()) & (e < s)
    bad = int(m.sum())
    samp = df.loc[m, [start_col, end_col]].head(sample).copy() if bad else pd.DataFrame(columns=[start_col, end_col])
    return {"bad": bad, "sample": samp}

# check incl >= excl for project prices
def price_ok(project_df: pd.DataFrame,
             col_incl: str = "total_price_including_optional_support",
             col_excl: str = "total_price_excluding_optional_support",
             sample: int = 5) -> Dict[str, object]:
    if {col_incl, col_excl}.issubset(project_df.columns) is False:
        return {"bad": 0, "sample": pd.DataFrame(columns=[col_incl, col_excl])}
    m = project_df[col_incl] < project_df[col_excl]
    bad = int(m.sum())
    samp = project_df.loc[m, [col_incl, col_excl]].head(sample).copy() if bad else pd.DataFrame(columns=[col_incl, col_excl])
    return {"bad": bad, "sample": samp}

# numeric distribution 
def qsum(df: pd.DataFrame, col: str,
         qs: Tuple[float, ...] = (0.01, 0.5, 0.95, 0.99)) -> pd.Series:
    if col not in df.columns:
        return pd.Series(dtype=float)
    return df[col].describe(percentiles=list(qs))
