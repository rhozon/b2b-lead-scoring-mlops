"""Aggregate the two SUSB 2022 tables into public/susb_firms.csv.

Inputs (downloaded once from census.gov into $LEADS_DATA/susb/):
- us_state_naics_detailedsizes_2022.txt: U.S. by sector, detailed size classes up to 5,000+;
- us_naicssector_large_emplsize_2022.xlsx: U.S. by sector, large classes that split 5,000-9,999 from 10,000+.
"""
from __future__ import annotations

import csv
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pandas as pd

from leadflow.anchors import ROOT, data_dir

SECTOR = re.compile(r"^\d\d(-\d\d)?$")


def _lower_bound(descr: str) -> int | None:
    m = re.match(r"\s*\d+:\s*([\d,]+)", descr)
    return int(m.group(1).replace(",", "")) if m and "<" not in descr else None


def _class_from_lower(lo: int) -> str | None:
    if 20 <= lo < 100:
        return "20-99"
    if 100 <= lo < 500:
        return "100-499"
    if 500 <= lo < 1000:
        return "500-999"
    if 1000 <= lo < 5000:
        return "1000-4999"
    return None


def detailed(path: Path) -> pd.DataFrame:
    rows = []
    with open(path, encoding="latin-1") as fh:
        for r in csv.DictReader(fh):
            if r["STATE"] != "00" or not (SECTOR.match(r["NAICS"]) or r["NAICS"] == "--") or r["NAICS"] == "99":
                continue
            lo = _lower_bound(r["ENTRSIZEDSCR"])
            cls = _class_from_lower(lo) if lo is not None else None
            if cls:
                rows.append((r["NAICS"], cls, int(r["FIRM"]), int(r["EMPL"])))
    return pd.DataFrame(rows, columns=["naics2", "size_class", "firms", "employees"])


def _xlsx_rows(path: Path) -> list[list[str]]:
    z = zipfile.ZipFile(path)
    ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    ss = ["".join(t.itertext()) for t in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("a:si", ns)]
    sheet = sorted(n for n in z.namelist() if n.startswith("xl/worksheets/sheet"))[0]
    out = []
    for r in ET.fromstring(z.read(sheet)).find("a:sheetData", ns).findall("a:row", ns):
        vals = []
        for c in r.findall("a:c", ns):
            v = c.find("a:v", ns)
            vals.append("" if v is None else (ss[int(v.text)] if c.get("t") == "s" else v.text))
        out.append(vals)
    return out


def large(path: Path) -> pd.DataFrame:
    rows = []
    for r in _xlsx_rows(path):
        if len(r) < 6 or not (SECTOR.match(r[0]) or r[0] == "--") or r[0] == "99":
            continue
        code = r[2][:2]
        cls = {"09": "5000-9999", "10": "10000+", "11": "10000+"}.get(code)
        if cls:
            rows.append((r[0], cls, int(r[3]), int(r[5])))
    df = pd.DataFrame(rows, columns=["naics2", "size_class", "firms", "employees"])
    return df.groupby(["naics2", "size_class"], as_index=False).sum()


def main(src: Path | None = None) -> pd.DataFrame:
    src = src or data_dir() / "susb"
    d = detailed(src / "us_state_naics_detailedsizes_2022.txt")
    d = d.groupby(["naics2", "size_class"], as_index=False).sum()
    both = pd.concat([d, large(src / "us_naicssector_large_emplsize_2022.xlsx")], ignore_index=True)
    # A firm with establishments in several sectors is counted once per sector, so sector rows
    # over-count large firms. Rescale each size class so its sector rows sum to the national count.
    national = both[both.naics2 == "--"].set_index("size_class")
    out = both[both.naics2 != "--"].copy()
    tot = out.groupby("size_class")[["firms", "employees"]].transform("sum")
    for col in ("firms", "employees"):
        out[col] = (out[col] * out.size_class.map(national[col]) / tot[col]).round().astype(int)
    out = out[out.firms > 0].sort_values(["naics2", "size_class"])
    out.to_csv(ROOT / "public" / "susb_firms.csv", index=False)
    return out


if __name__ == "__main__":
    o = main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
    print(o.groupby("size_class").firms.sum().to_string())
    print("sectors", o.naics2.nunique(), "rows", len(o))
