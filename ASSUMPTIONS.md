# Assumptions of the synthetic world

**The company data are synthetic.** What is real: the firm counts by sector and size (SUSB 2022), the U.S. calendar, the public schemas of GA4, Salesforce and Marketo, and the UCI Bank Marketing data used in the real-data section.

No public source gives funnel rates of a B2B SaaS vendor with randomized sales outreach, so every rate below is an assumption, chosen to be plausible for a mid-market SaaS seller, and pinned in `configs/world.yaml`. The scale of the world changes counts only, never rates.

| Quantity | Range used | Source |
|---|---|---|
| Market | U.S. firms with 20 to about 10,000+ employees, drawn by SUSB sector and size shares | SUSB 2022 (real) |
| Contacts per account (buying group) | 1 to 8, more in larger firms | assumption |
| Roles | decision maker, champion, user, IT | assumption |
| Weekly call capacity K | 1% of accounts per week (300 at 30,000 accounts) | assumption |
| Call attempts that reach someone | 85% | assumption |
| Holdout among selected accounts (production) | 10% | design choice |
| Exploration share of capacity (production) | 5% by default; 0%, 10%, 20% in the loop study | design choice |
| Opportunity cycle length | 30 to 180 days, longer for larger firms | assumption |
| Win rate of opportunities | about 15% to 35% by segment and source | assumption |
| ARR per won deal | lognormal, median from about US$ 8 thousand (20-99 employees) to about US$ 300 thousand (10,000+), synthetic US$ | assumption |
| Closed-lost cool-down | 180 days before the account can reopen | assumption |
| Fiscal year end of buyers | December by default; January in retail (44-45), June in education (61) | assumption |
| Response types among eligible account-weeks | sure things, persuadables, lost causes, sleeping dogs; shares pinned in the config | assumption |

The exact values, and the check that each share falls in its range, are in `configs/world.yaml` and `tests/test_world_pilot.py`.
