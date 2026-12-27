"""Customer groups for the fairness audit."""

import numpy as np
import pandas as pd

GROUP_ORDER = {
    "sex": ["male", "female"],
    "age": ["21-29", "30-39", "40-49", "50+"],
    "education": ["graduate", "university", "high school", "other"],
    "marital": ["married", "single", "other"],
}


def make_groups(df: pd.DataFrame) -> pd.DataFrame:
    """One column per protected attribute, with readable names."""
    return pd.DataFrame({
        "sex": df["SEX"].map({1: "male", 2: "female"}),
        "age": np.select([df["AGE"] < 30, df["AGE"] < 40, df["AGE"] < 50], GROUP_ORDER["age"][:3], "50+"),
        "education": df["EDUCATION"].map({1: "graduate", 2: "university", 3: "high school"}).fillna("other"),
        "marital": df["MARRIAGE"].map({1: "married", 2: "single"}).fillna("other"),
    }, index=df.index)


def recall_gap(y, flagged, group, min_rows: int = 1000) -> float:
    """Largest minus smallest recall among groups with enough rows."""
    y, flagged, group = np.asarray(y), np.asarray(flagged), np.asarray(group)
    recalls = [flagged[(group == g) & (y == 1)].mean() for g in np.unique(group) if (group == g).sum() >= min_rows]
    return float(max(recalls) - min(recalls))
