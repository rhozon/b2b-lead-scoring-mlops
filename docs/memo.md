# Who should sales call this week? A one-page memo

**The company data are synthetic.** One simulated B2B software seller, built on real U.S. firm counts and real public data schemas. A real bank telemarketing data set serves for the check on real drift. No number here describes a real company.

**The question.** Sales can call 300 accounts a week out of about 30,000. Which ones, and how do you know the model that picks them still works?

## What the study found

1. **The likeliest buyers are not where a call helps most.** In the simulated world the true effect of every call is known. The top list by chance of buying and the top list by effect of the call share only 10.3% of accounts, and calling by effect adds $1.11M more annual recurring revenue over two years than calling by chance of buying.
2. **Learning that effect from past calls is hard.** Rules learned from the data did not beat the points rule the team already used. What made the comparison possible was a random holdout: a tenth of each week's list, left uncalled, shows what the calls added.
3. **A model that learns only from the accounts it chose to call learns badly.** Spending a tenth of the week's calls at random cost $45K over two years, in smaller simulated worlds, and did not fix it.
4. **The model can break without any alarm.** A budget freeze that cut sales in two sectors, while the leads looked the same as before, was seen by no monitor in more than 3% of 100 simulated runs. Meanwhile the input monitors rang on harmless changes, such as a drop in tracked web sessions.
5. **Retraining on a schedule or on alarms did not pay** beyond the noise of the simulation.
6. **On real data, the usual test flatters.** A model of a bank's telemarketing contacts scored 0.803 (AUC) on a random split and 0.557 on the months that came after, when the economy changed.

## What to do

- Keep a random holdout in every week's list. Without it nobody can say what the calls add.
- Judge a lead model by the revenue the calls add, not by how well it predicts who buys.
- Test models on later months, never on a random split.
- Watch calibration by segment as outcomes arrive, and listen to sales: a demand shock that leaves the leads unchanged reaches the reps before it reaches the model.

## What this is not

It is not a forecast for any real company: every rate in the simulated world is an assumption, listed in the repository. The findings are about which methods recover a known truth in this world.
