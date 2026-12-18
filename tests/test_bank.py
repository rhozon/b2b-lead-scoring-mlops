import numpy as np
import pandas as pd
import pytest

from leadflow.anchors import data_dir
from leadflow.bank import bank_file, load_bank, month_index

BANK = bank_file(data_dir() / "bank")
needs_bank = pytest.mark.skipif(BANK is None, reason="UCI Bank Marketing not downloaded (python -m scripts.run_bank)")


def test_month_index_rebuilds_years_from_row_order():
    months = pd.Series(["may", "may", "jun", "dec", "mar", "mar", "nov", "jan"])
    assert month_index(months).tolist() == ["2008-05", "2008-05", "2008-06", "2008-12", "2009-03", "2009-03",
                                            "2009-11", "2010-01"]


@needs_bank
def test_bank_no_duration_column():
    df = load_bank(BANK)
    assert "duration" not in df.columns
    assert set(df.y.unique()) == {0, 1}


@needs_bank
def test_bank_row_count_41188():
    df = load_bank(BANK)
    assert len(df) == 41188
    p = df.period.astype(str)
    assert p.iloc[0] == "2008-05" and p.iloc[-1] == "2010-11"
    assert (np.diff(df.period.map(lambda x: x.ordinal).to_numpy()) >= 0).all()
