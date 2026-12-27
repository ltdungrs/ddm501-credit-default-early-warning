# Responsible AI

Numbers come from `results/fairness.csv`, `results/fairness_gaps.csv` and `results/mitigation.csv`. Square brackets hold 95% bootstrap intervals.

## Intended use

Rank existing card holders so that a credit officer reviews the riskiest ones first. Not intended for approving or refusing new cards,
setting prices, scoring people outside the population of the data, or deciding without a person.

## Protected attributes

**The model does not use sex, age, education or marital status.** They are read only to audit it, and the API refuses requests that
contain them. Adding all four changed PR-AUC by +0.0004 in cross-validation, so leaving them out costs nothing measurable.

Leaving them out does not make the model fair by itself: other columns can carry the same information. That is why groups are measured.

## Fairness

Gap = largest minus smallest group. The main estimate uses 23,972 development customers scored by models that never saw them; the test
set (5,993) is the confirmation. A gap between the largest and smallest group is never negative, so its interval cannot contain values below 0.

| Attribute | Recall gap, development | Recall gap, test | False alarm gap, development | False alarm gap, test |
|---|---|---|---|---|
| Sex | 0.031 [0.008, 0.054] | 0.019 [0.001, 0.065] | 0.029 [0.015, 0.043] | 0.026 [0.002, 0.053] |
| Age | 0.051 [0.034, 0.084] | 0.053 [0.022, 0.139] | 0.080 [0.062, 0.106] | 0.066 [0.040, 0.101] |
| Education | 0.036 [0.011, 0.071] | 0.119 [0.063, 0.187] | 0.098 [0.077, 0.119] | 0.062 [0.029, 0.104] |
| Marital status | 0.027 [0.004, 0.048] | 0.005 [0.001, 0.053] | 0.013 [0.001, 0.027] | 0.009 [0.001, 0.038] |

- **Most consistent finding:** honest customers with high-school education are reviewed without need more often than those with a graduate
  degree (43% against 33% on development data, 41% against 34% on the test set). Their default rate is higher (25% against 20%), which
  explains why scores differ, not why an individual should carry the burden.
- **Sex:** men had the higher recall on development data, women on the test set. No stable direction.
- **Small group "education other or undocumented"** (378 customers): the model predicts 16% defaults, 7% happened. It is wrong for them.

**Mitigation, tried on age** (largest recall gap on development data), measured on the test set:

| Method | Recall gap | PR-AUC | Cost per 1,000 |
|---|---|---|---|
| None | 0.053 [0.022, 0.139] | 0.557 | 571 |
| Reweighing the training data | 0.072 [0.026, 0.158] | 0.559 | 567 |
| One threshold per age group | 0.040 [0.018, 0.126] | 0.557 | 561 |

Reweighing did not shrink the gap. Group thresholds shrank it a little, but the intervals overlap almost completely, and the method needs
the customer's age at decision time. Neither is deployed.

## Explanations

`/explain` returns exact TreeSHAP values, added up by group of related columns. They describe the model, not the cause of default.

## Privacy

- The dataset is public and has no names. The API stores no request. Logs hold no customer values; a test checks it.
- Error answers name the field, not the value.
- Prometheus holds counts only. The drift window keeps bin numbers of the last 200 customers in memory, not their data.
- Scoring needs a key, and ports are open on the local machine only. There is no encryption in transit, no user accounts and no audit
  log of who asked for what. A real deployment needs all three.

## Ethical risks

| Risk | What is done | What is left |
|---|---|---|
| A needless review burdens an honest customer | Threshold and cost assumption are written down; review, not refusal | The 5:1 cost is borrowed, not measured |
| Officers trust the score too much | Reasons are shown; limits are in the user guide | Nobody has tested how officers use it |
| Groups are treated differently | Audit by four attributes; the gate blocks a recall gap between sexes above 0.05 | Gaps by education and age remain |
| Old, foreign data | Said openly: Taiwan, 2005 | Must be retrained and audited on local data before any real use |
| Feedback loop: reviewed customers get help and stop defaulting, so new labels mislead | None | Keep a small random group for measurement |
