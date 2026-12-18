import json
from datetime import date

import numpy as np
import pandas as pd
from conftest import DAY

from leadflow.crm_sink import sales_queue


def test_queue_has_k_rows_and_reasons():
    rng = np.random.default_rng(1)
    acc = pd.DataFrame({"account_id": [f"001{i:05d}" for i in range(50)], "score": rng.random(50),
                        "reasons": [["Asked for a demo or a trial once in the last 13 weeks.", "Came in through webinar."]] * 50})
    q = sales_queue(pd.concat([acc, acc.head(3)]), 10, scored_on=date(2024, 3, 4))
    assert len(q) == 10 and q.account_id.is_unique and q["rank"].tolist() == list(range(1, 11))
    assert q.score.is_monotonic_decreasing and (q.reasons.str.len() > 0).all() and (q.scored_on == "2024-03-04").all()
    assert len(sales_queue(acc.head(4), 10)) == 4


def test_cli_daily_and_weekly_monitor(tiny_export, tiny_scorer, tmp_path):
    from leadflow.cli import main
    from leadflow.scorer import save_scorer
    from leadflow.world import write_raw

    raw = tmp_path / "raw"
    write_raw(tiny_export[0], raw)
    model = tmp_path / "model"
    save_scorer(tiny_scorer, model)
    out = tmp_path / "out"
    common = ["--date", str(DAY), "--raw", str(raw), "--model", str(model), "--out", str(out)]
    main(["daily", *common, "--k", "5"])
    q = pd.read_csv(out / f"queue_{DAY}.csv")
    assert 0 < len(q) <= 5 and q.account_id.is_unique and q.reasons.notna().all()
    main(["weekly-monitor", *common])
    rep = json.loads((out / f"monitor_{DAY}.json").read_text(encoding="utf-8"))
    assert [m["name"] for m in rep["monitors"]] == ["m1", "m2", "m3", "m4"]
    assert all(m["status"] in ("ok", "alarm", "insufficient_data") for m in rep["monitors"])
