# SPEC — churnpulse-bis

**Monthly membership churn prediction, honest cohort retention, and an offer-ROI
simulator whose treatment effect comes from a randomised experiment rather than a
hard-coded uplift assumption.**

## Problem

Retention teams are often handed three disconnected spreadsheets: a churn model with no
cohort context, a cohort triangle that counts anyone who ever bought as retained, and an
offer business case that assumes "this discount will save 20% of at-risk members". The
numbers do not share a definition, so the ROI cannot be defended.

churnpulse-bis connects them:

- monthly member snapshots with behavioural features and a next-month churn label;
- a churn model evaluated on a future time window, with queue-aware metrics;
- a cohort retention matrix computed from the same snapshots;
- a randomised offer experiment, a two-model uplift estimator evaluated with Qini and
  decile lift, and an ROI simulator that uses predicted incremental retention;
- a single HTML review that shows the model, the cohorts, the experiment, and the ROI
  sensitivity table side by side.

The domain is a multi-studio boutique fitness chain in MENA. The data is synthetic and
deterministic; the README and the report say so.

## Membership dataset

One row per member-month, from signup until cancellation or the end of the observation
window.

| Column | Meaning |
| --- | --- |
| `member_id`, `month` | identifiers (`M#####`, `YYYY-MM`) |
| `signup_month` | cohort key |
| `tenure_months` | months since signup |
| `plan` | `flex`, `standard`, `unlimited` |
| `monthly_fee` | USD |
| `auto_renew` | 0/1 |
| `classes_30d`, `classes_prev_30d` | attended classes |
| `app_logins_30d` | app sessions |
| `missed_bookings_30d` | no-shows and late cancels |
| `support_tickets_90d` | support contacts |
| `payment_failures_12m` | failed charges |
| `referrals_12m` | member referrals |
| `acquisition_channel` | `referral`, `walk_in`, `instagram`, `google`, `corporate` |
| `home_studio` | `cairo`, `alexandria`, `dubai`, `riyadh` |
| `month_of_year` | 1-12 |
| `churn_next` | 1 if the member cancels before the next snapshot |

The simulator maintains per-member engagement and a latent monthly hazard; churn is
sampled from a logistic function of behaviours, plan, tenure, season, and an individual
random effect. Cancellation is absorbing: no snapshots appear after the final month.
Members still active at the end of the window are censored, not labelled churned.

## Churn model

Features: tenure, fee, plan and channel codes, auto-renew, attendance (current and
previous month), attendance change, logins, missed bookings, support tickets, payment
failures, referrals, month-of-year. The label is `churn_next`.

- Model: scikit-learn `HistGradientBoostingClassifier`, class-weighted by
  `negatives / positives` within the training window.
- Split: strictly temporal by snapshot month, 60% train / 20% validation / 20% test.
- Threshold: F1-maximising on validation, stored with the model.
- Metrics on the future test window: PR-AUC, ROC-AUC, Brier, log loss, precision, recall,
  F1, confusion matrix, alert volume, top-decile capture, and calibration bins.
- No random split anywhere in the pipeline.

## Cohort retention

Cohorts are `signup_month`. For each cohort and each month offset, retention is the share
of the original cohort with an active snapshot in that month. The first month is always
100% by construction, so the matrix reports offsets where history exists and marks
censored cells as `null` rather than zero. Month-1, month-3, and month-6 retention are
extracted for the CLI summary.

## Offer experiment and uplift

A randomised experiment is generated from at-risk snapshots:

- inclusion: members with at least three months of tenure and a latent churn hazard in
  the top third at that snapshot;
- treatment assignment: 50/50 Bernoulli, independent of features;
- outcome: `retained_90d`, sampled from a logistic retention probability whose treatment
  effect is heterogeneous in price sensitivity and engagement;
- `true_uplift` is stored for evaluation only and is never a model feature.

Uplift estimation is a cross-fitted S-learner: one logistic retention model with treatment
and treatment-by-engagement/tenure interactions, trained in five folds so every experiment
row receives an out-of-fold prediction. Predicted uplift is
`P(retain | treatment = 1) - P(retain | treatment = 0)`, scaled once so its mean matches
the observed randomised difference. Evaluation uses all out-of-fold predictions:

- Qini curve and Qini coefficient over the full cross-fitted experiment;
- decile table of mean predicted uplift vs observed retention difference;
- uplift@top-30% and observed incremental retention at the same cut.

The Qini calculation uses randomised outcomes, not model scores alone. A negative or
flat result would be reported honestly rather than hidden.

## ROI simulation

Inputs: current snapshot per member, churn probability, predicted uplift if offered, offer
cost per member, and a horizon in months.

- at-risk definition: churn probability at or above the stored churn threshold;
- expected saved members = sum(predicted uplift) over the targeted population;
- expected saved revenue = sum(uplift * monthly_fee * horizon), with a documented
  linear-horizon approximation;
- cost = targeted members * offer cost;
- net = saved revenue - cost; ROI = net / cost;
- break-even uplift = cost / (members * mean monthly fee * horizon);
- sensitivity table over uplift multipliers (0.5, 0.75, 1.0, 1.25) and offer costs
  (0.75x, 1x, 1.25x);
- when `--max-members` caps the budget, three policies ranked by churn probability, by
  predicted uplift, and by their product, each evaluated on the same subset size.

The simulator is an expected-value calculator under stated assumptions. It is not a
causal guarantee, and the report repeats that.

## CLI

```
churnpulse generate --out data/members.csv [--experiment-out data/experiment.csv]
                    [--members 5000] [--months 24] [--seed 7]
churnpulse train --data ... --model artifacts/churn.joblib [--json]
churnpulse evaluate --data ... --model ... [--json]
churnpulse retention --data ... [--cohorts 8] [--json]
churnpulse uplift train --experiment ... --model artifacts/uplift.joblib [--json]
churnpulse uplift evaluate --experiment ... --model ... [--json]
churnpulse roi --data ... --churn-model ... --uplift-model ...
               --offer-cost 20 --horizon 6 [--max-members N] [--json]
churnpulse report --data ... --experiment ... --churn-model ... --uplift-model ...
                  --out reports/churn.html [--json]
churnpulse --version
```

Every command supports `--json`; errors exit 2 with a one-line message.

## Non-goals

- No real member data, PII, or payment integration.
- No causal claim beyond the randomised synthetic experiment.
- No automatic retraining, scheduling, or CRM integration.
- No survival model; the churn label is a one-month horizon and the cohort matrix is
  descriptive.
- No claim that the linear-horizon ROI approximation matches a full cash-flow model.
