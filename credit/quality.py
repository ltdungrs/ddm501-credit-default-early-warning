"""Data quality rules for the training file. Every rule returns a message when it is broken."""

import pandas as pd

from credit.features import PROTECTED, RAW_COLUMNS

LABEL = "DEFAULT"
COLUMNS = ["ID", *RAW_COLUMNS, *PROTECTED, LABEL]
STATUS_COLUMNS = [c for c in RAW_COLUMNS if c.startswith("PAY_") and "AMT" not in c]
PAID_COLUMNS = [c for c in RAW_COLUMNS if c.startswith("PAY_AMT")]
# Codes seen in the file. The source documents fewer: EDUCATION 1-4, MARRIAGE 1-3, status -1 and 1-9.
ALLOWED = {"SEX": {1, 2}, "EDUCATION": set(range(7)), "MARRIAGE": set(range(4)), LABEL: {0, 1}}
DOCUMENTED = {"EDUCATION": {1, 2, 3, 4}, "MARRIAGE": {1, 2, 3}}
REFERENCE_DEFAULT_RATE = 0.2212


def find_problems(df: pd.DataFrame) -> list[str]:
    """Blocking problems. Training must not start unless this list is empty."""
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        return [f"missing columns: {missing}"]
    problems = []

    def check(ok: bool, message: str) -> None:
        if not ok:
            problems.append(message)

    check(len(df) >= 1000, f"too few rows: {len(df)}")
    text = [c for c in COLUMNS if not pd.api.types.is_numeric_dtype(df[c])]
    check(not text, f"non-numeric columns: {text}")
    if text:
        return problems
    check(not df[COLUMNS].isna().any().any(), "missing values")
    check(df["ID"].is_unique, "repeated customer ID")
    for column, codes in ALLOWED.items():
        unknown = set(df[column].dropna().unique()) - codes
        check(not unknown, f"unknown codes in {column}: {sorted(unknown)}")
    check(df[STATUS_COLUMNS].isin(range(-2, 10)).all().all(), "repayment status outside -2..9")
    check(df["AGE"].between(18, 100).all(), "AGE outside 18..100")
    check((df["LIMIT_BAL"] > 0).all(), "credit limit not positive")
    check((df[PAID_COLUMNS] >= 0).all().all(), "negative payment")
    rate = df[LABEL].mean()
    check(abs(rate - REFERENCE_DEFAULT_RATE) <= 0.05, f"default rate {rate:.3f} is far from {REFERENCE_DEFAULT_RATE}")
    return problems


def find_warnings(df: pd.DataFrame) -> dict[str, int]:
    """Oddities that do not block training but belong in the log."""
    return {
        "rows repeated except for the ID": int(df.duplicated(subset=[c for c in COLUMNS if c != "ID"]).sum()),
        "undocumented EDUCATION codes": int((~df["EDUCATION"].isin(DOCUMENTED["EDUCATION"])).sum()),
        "undocumented MARRIAGE codes": int((~df["MARRIAGE"].isin(DOCUMENTED["MARRIAGE"])).sum()),
        "undocumented repayment status (-2 or 0), latest month": int(df["PAY_0"].isin([-2, 0]).sum()),
        "negative bill, latest month": int((df["BILL_AMT1"] < 0).sum()),
    }
