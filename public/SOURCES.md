# Data sources

## U.S. firms by sector and size (real)

`public/susb_firms.csv` is built by `python -m scripts.build_susb` from two tables of the
U.S. Census Bureau, Statistics of U.S. Businesses (SUSB), reference year 2022, released 10 April 2025.
SUSB is public domain.

| File | URL | Used for |
|---|---|---|
| `us_state_naics_detailedsizes_2022.txt` | https://www2.census.gov/programs-surveys/susb/tables/2022/us_state_naics_detailedsizes_2022.txt | U.S. rows (STATE 00), NAICS sectors, enterprise size classes 20-99, 100-499, 500-999 and 1,000-4,999 |
| `us_naicssector_large_emplsize_2022.xlsx` | https://www2.census.gov/programs-surveys/susb/tables/2022/us_naicssector_large_emplsize_2022.xlsx | the split of 5,000+ into 5,000-9,999 and 10,000+ |

Processing:
- 19 NAICS sectors are kept; "99 Industries not classified" is dropped. Firms under 20 employees are out of the market of the simulated vendor.
- A firm with establishments in several sectors appears once in each sector, so sector rows over-count large firms. Each size class is rescaled so that its sector rows add up to the national firm count of that class (the "--" total row of the same table). Sector shares inside a class are kept as published.
- Columns: `naics2` (sector code, e.g. `31-33`), `size_class`, `firms`, `employees`.

## Calendar (real)

`configs/calendar.yaml`: U.S. federal holidays 2022-2025 as observed (OPM federal holiday rules, Saturday to Friday and Sunday to Monday), calendar quarter ends. Checked against the holiday rules in code.

## Schemas (real), records synthetic

The raw tables reproduce public schemas only: the GA4 export to BigQuery, Salesforce standard objects (Lead, Contact, Account, Opportunity, OpportunityHistory, Campaign, CampaignMember, Task) and Marketo activity types. No record comes from any of these systems.
