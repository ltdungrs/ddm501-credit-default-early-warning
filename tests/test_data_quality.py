"""Data quality tests: the rules catch damage, and the real file passes them."""

import numpy as np
import pytest

from credit.quality import LABEL, find_problems, find_warnings
from pipeline import ingest


def test_clean_data_has_no_problem(customers):
    assert find_problems(customers) == []


@pytest.mark.parametrize("damage, message", [
    (lambda d: d.drop(columns="PAY_0"), "missing columns"),
    (lambda d: d.head(10), "too few rows"),
    (lambda d: d.assign(LIMIT_BAL="abc"), "non-numeric"),
    (lambda d: d.assign(BILL_AMT1=d.BILL_AMT1.where(d.ID > 5)), "missing values"),
    (lambda d: d.assign(ID=1), "repeated customer ID"),
    (lambda d: d.assign(SEX=d.SEX.replace(1, 3)), "unknown codes in SEX"),
    (lambda d: d.assign(EDUCATION=9), "unknown codes in EDUCATION"),
    (lambda d: d.assign(PAY_3=12), "repayment status"),
    (lambda d: d.assign(AGE=5), "AGE"),
    (lambda d: d.assign(LIMIT_BAL=0), "credit limit"),
    (lambda d: d.assign(PAY_AMT2=-1), "negative payment"),
    (lambda d: d.assign(**{LABEL: np.where(d.ID % 2, 1, 0)}), "default rate"),
])
def test_damaged_data_is_refused(customers, damage, message):
    assert any(message in p for p in find_problems(damage(customers)))


def test_warnings_count_undocumented_codes(customers):
    assert find_warnings(customers)["undocumented MARRIAGE codes"] == (customers.MARRIAGE == 0).sum()


@pytest.mark.real
@pytest.mark.skipif(not ingest.DATA_FILE.exists(), reason="dataset not downloaded")
def test_real_file_passes():
    data = ingest.load()
    assert len(data) == 30_000 and find_problems(data) == []
