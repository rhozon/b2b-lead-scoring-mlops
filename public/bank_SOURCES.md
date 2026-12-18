# Bank Marketing (real data)

| Item | Value |
|---|---|
| Dataset | Bank Marketing, UCI Machine Learning Repository, 2014 |
| Creators | S. Moro, P. Rita (as registered with the DOI) |
| Dataset DOI | 10.24432/C5K306 |
| Download | https://archive.ics.uci.edu/static/public/222/bank+marketing.zip |
| License | CC BY 4.0 |
| File used | `bank-additional-full.csv` (inside `bank-additional.zip`), 41,188 rows, 20 inputs and the outcome `y` |
| Paper | Moro, S., Cortez, P. and Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. Decision Support Systems 62, 22-31. DOI 10.1016/j.dss.2014.03.001 |

`python -m scripts.run_bank` downloads the zip into `LEADS_DATA/bank/` and keeps the CSV; the file
is not copied into this repository. Its SHA-256 is written to `results/bank.json`.

Processing (`leadflow/bank.py`):
- `duration` (length of the call) is dropped: it is known only after the call, and the
  documentation says to leave it out of a realistic model.
- The file is ordered by date, May 2008 to November 2010, and gives the month of each contact but
  not the year. The year is rebuilt from the row order: each time the month goes back, a year has
  passed. The rebuilt calendar matches the 3-month Euribor in the file, which falls from about 4.9
  in mid-2008 to about 0.7 at the end of 2009.
- The bank chose whom to call. There is no randomized contact, so the effect of a call is not
  identified in these data and no uplift is estimated on them.
