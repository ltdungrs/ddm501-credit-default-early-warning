# Experiment plan (written 2026-12-25, before any model was trained)

Rules fixed here are not changed after seeing results. Anything done differently is listed at the end under "Deviations".

**What was already known.** Only the file structure had been looked at: 30,000 rows, 25 columns, no missing values, 35 rows that repeat
another row in everything but the ID, 22.12% defaults, and the value counts of SEX, EDUCATION, MARRIAGE and the PAY columns. From
general knowledge of this public dataset, ROC-AUC around 0.77 to 0.78 is typical, so the size of the main result is not a surprise.

## Question and decision

Input: credit limit, six months of repayment status, bills and payments. Output: probability that the card holder defaults next
month. Use: rank existing card holders so that a credit officer reviews the riskiest ones. The model never closes an account.

**Cost assumption.** A missed defaulter costs 5, an unnecessary review costs 1. The 5:1 ratio is borrowed from the cost matrix
published with the German Credit dataset; it is not a measured cost of any bank. Ratios 2, 3, 10 and 20 are reported as well.

## Protected attributes

SEX, AGE, EDUCATION and MARRIAGE are never inputs of the deployed model, whatever the results say. They are used only to audit it.
One experiment adds them back, only to measure what leaving them out costs.

## Data and splits

- UCI 350, checked against a fixed SHA-256. The 35 repeated rows are dropped (first copy kept).
- Test set: 20%, stratified by label, seed 42, scored once by `final_test.py`, which refuses to run a second time.
- Everything else is the development set. Every choice uses repeated stratified 5-fold cross-validation, seeds 42 to 46, 25 folds.
  All models see the same folds. Scaling is fitted inside each training fold.
- The data has no time stamp per customer beyond one common period, so the split is random, not by time.

## Metrics

- Primary: PR-AUC (average precision), because defaulters are the minority. Also ROC-AUC, Brier score, log loss, expected calibration
  error (ECE, 10 equal-size bins), F1 at 0.5, best F1, and cost per 1,000 customers at the best threshold.
- Mean and standard deviation over 25 folds. Folds share training data, so no p-value is computed.

## Models

| Name | What it is |
|---|---|
| prior | the same probability for everyone (majority-class answer) |
| rule_late | flag everyone whose latest repayment status is late; score = months late |
| logistic | logistic regression on standardised features, C in {0.01, 0.1, 1, 10} |
| lgbm | LightGBM, 18 settings: leaves {7, 15, 31} x trees {100, 200, 400} x min rows per leaf {50, 200}; learning rate 0.05, 80% of rows and columns per tree |

Selection: highest mean PR-AUC; among settings within 0.001 of the best, the one with the fewest leaves x trees, then the larger
minimum leaf. LightGBM replaces logistic regression only if mean PR-AUC is at least 0.01 higher. The grid is not extended.

Variants of the selected setting, same folds:
- `raw_only`: without the engineered features. Engineered features stay either way; this measures their value.
- `with_protected`: with the four protected attributes. Never deployed.
- `monotone`: risk may not fall when months late rise. Adopted if mean PR-AUC falls by at most 0.002.

Calibration: raw, sigmoid and isotonic, compared by Brier score on cross-fitted out-of-fold predictions. Raw is kept unless another
one lowers Brier by at least 0.0005.

Threshold: from 0.01 to 0.99 in steps of 0.01, lowest mean cost over the five seeds of out-of-fold predictions. Compared with 0.5 and with the
theoretical value 1/(1+5) = 0.167 for a calibrated model.

## Learning curves

Selected setting and the largest setting (31 leaves, 50 rows per leaf): log loss on training and validation for 1 to 800 trees, seed 42, 5 folds.
Validation PR-AUC against training size 10, 20, 40, 60, 80, 100%, for logistic and the selected setting.

## Error analysis

Out-of-fold predictions, seed 42: recall, precision and share of defaulters by latest repayment status and by credit limit quartile.

## Final test

prior, rule_late, logistic, selected; trained on the development set with model seeds 42 to 46. Seed 42 is the deployed model. 95% intervals and
differences to logistic from 2,000 bootstrap resamples of customers, seed 42.

## Fairness

- Groups: sex; age 21-29, 30-39, 40-49, 50 and over; education graduate school, university, high school, other or undocumented;
  marital status married, single, other or undocumented.
- Main estimate on out-of-fold development predictions (more rows, narrower intervals), then the test set as confirmation. Review rate, recall
  (TPR), false alarm rate (FPR), precision, ROC-AUC, mean predicted minus observed rate. Gap = largest minus smallest group among
  groups with at least 1,000 development rows. 95% intervals from 2,000 bootstrap resamples.
- Mitigation is tried on the attribute with the largest recall gap on the development set:
  M1 reweighing (group x label weights during training, no attribute needed when scoring);
  M2 one threshold per group, set on development predictions so that each group reaches the overall recall (needs the attribute when scoring).
  Both are reported with their cost in PR-AUC and in cost per 1,000 customers. Neither is deployed; that is a policy decision.

## Release gate (blocking, on development out-of-fold numbers)

ROC-AUC >= 0.75; PR-AUC at least 0.01 above logistic; Brier <= 0.15; ECE <= 0.03; recall gap between sexes <= 0.05; raising the latest
delay by one month lowers the score by more than 0.01 for at most 5% of customers; same input gives same output; p95 of one
prediction inside the process <= 20 ms. Recall gaps above 0.10 for age, education or marital status give a warning, not a block.

## Drift (simulated; there is no later data)

PSI (population stability index) per feature against the development set, 10 quantile bins (or the distinct values of a discrete feature).
1. No shift: 500 random windows of 200, 500, 1000 and 2000 test rows. The smallest window with a false alarm share (any feature > 0.2) of at most 1% is used online.
2. Simulated shifts on the test set: (a) bills x 1.5; (b) 30% of customers one month later in the latest status; (c) credit limit x 0.5.
   Report PSI and what happens to ROC-AUC, Brier and the review rate. Labels are kept, which is itself an assumption.

## System

- Targets: p95 of `/predict` <= 50 ms with one client; no failed request with 8 clients; ready within 30 s; the service keeps scoring while MLflow is down.
- Client in a second container on the same network, keep-alive, 200 warm-up requests, 5 rounds. `/predict` with 1, 8, 32 clients, 2,000 requests per round;
  `/predict/batch` with 10, 100, 1000 rows, 200 requests per round; `/explain` with 1 client. p50, p95, p99: median round.
- Alerts are fired for real: stop the API; start it without a model; send shifted traffic. Times come from the Prometheus API.
- Failure behaviour: missing model, changed model file, invalid input, wrong API key, MLflow down.
- Tests with coverage in the container, then deliberate damage to the code: tests must fail.

## What is stored

Aggregated tables only. The data file, per-customer predictions, model files and the MLflow store stay in ignored folders.

## Deviations

None of these changed the model, the threshold or a number measured on the test set.

1. The pipeline first chose its own threshold from one seed and got 0.17; the experiments use five seeds and got 0.16. The threshold is now
   fixed in `pipeline/config.json`. The first three trial versions in the registry were deleted and the pipeline was run again.
2. The API was slower than expected under parallel load (p95 155 ms with 32 clients). `/predict` and the timing layer were rewritten, and
   both versions were measured under the same conditions (`latency_before_tuning.csv`, `latency.csv`). The two changes were measured together.
3. The alert demo ran twice. The first run (`alerts_first_run.txt`) showed ReviewRateShift firing without a model. The rule was corrected,
   a rule test was added, and the whole demo was repeated (`alerts.csv`).
4. The mutation check was added after the plan was written.
