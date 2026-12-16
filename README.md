# churnpulse-bis

Monthly churn prediction, cohort retention, and an offer-ROI case that is driven by a randomised uplift experiment instead of a spreadsheet assumption.

![License: MIT](https://img.shields.io/badge/license-MIT-success)
![CI](https://github.com/ymorningstar/churnpulse-bis/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![Uplift](https://img.shields.io/badge/uplift-randomised%20experiment-success)
![Cohorts](https://img.shields.io/badge/cohorts-monthly%20retention-success)
![Synthetic benchmark](https://img.shields.io/badge/data-synthetic%20benchmark-lightgrey)

![Live Demo](docs/demo.gif)

*Recorded from the real CLI-generated report: churn model, calibration, permutation importance, cohort retention, uplift deciles, and offer ROI.*

A boutique fitness chain with four studios, twelve thousand members, and twenty-four months of history is the synthetic setting. The pipeline is not tied to fitness: any monthly membership business with a cancellation event can use the same contract.

## The three-spreadsheet problem

Retention decisions usually arrive in three incompatible artefacts:

- a churn model scored on a random split, reporting an AUC that flatters itself;
- a cohort chart where "retained" means "ever seen again", so month 6 looks better than month 1;
- a discount proposal that assumes a 20% save rate because someone remembers a campaign.

churnpulse-bis makes the definitions explicit and puts them in one run. The churn label is cancellation before the next monthly snapshot. The cohort matrix counts an active snapshot in a specific month offset, not activity at any point. The offer effect comes from a 50/50 randomised experiment and is evaluated out-of-fold with Qini and observed decile differences. The ROI is an expected-value calculator whose assumptions are printed next to its output.

## What one run produces

| Artefact | What it answers |
| --- | --- |
| Churn model + metadata sidecar | Who is likely to cancel next month, with a threshold selected on validation |
| Future-window evaluation | How the model actually performed on months it never saw |
| Cohort matrix | What share of each signup cohort is still active at m0 through m12 |
| Uplift experiment + cross-fit | How much an offer moves 90-day retention, and for whom |
| ROI simulator | Expected saved revenue, cost, net, break-even uplift, and policy comparison |
| HTML review | All of the above in one self-contained page for a retention meeting |

## Inside the membership file

One row per member-month, from the signup snapshot until cancellation or censoring:

| Column | Meaning |
| --- | --- |
| `member_id`, `month` | identifiers (`M#####`, `YYYY-MM`) |
| `signup_month` | cohort key |
| `tenure_months` | months since signup |
| `plan` | `flex`, `standard`, or `unlimited` |
| `monthly_fee` | USD |
| `auto_renew` | 0/1 |
| `classes_30d`, `classes_prev_30d` | attended classes |
| `app_logins_30d` | app sessions |
| `missed_bookings_30d` | no-shows and late cancels |
| `support_tickets_90d` | support contacts in the rolling window |
| `payment_failures_12m` | failed charges in the rolling window |
| `referrals_12m` | member referrals |
| `acquisition_channel` | referral, walk-in, Instagram, Google, corporate |
| `home_studio` | Cairo, Alexandria, Dubai, Riyadh |
| `month_of_year` | 1-12 |
| `churn_next` | 1 if the member cancels before the next snapshot |

Cancellation is absorbing: the final row gets `churn_next = 1` and no later rows exist. Members still active at the end of the window are censored, not called churned. The simulator maintains a latent monthly hazard from attendance, attendance drop, logins, missed bookings, payment failures, support tickets, auto-renew, price pressure, tenure, seasonality, and an individual effect. Churn is sampled from that hazard; the hazard itself is never written to the file.

The shipped example, `examples/members-sample.csv`, contains 1,185 member-months and 186 churn events from seed 42. The full benchmark regenerates 67,102 rows from twelve thousand members in about 4.5 seconds.

## Retention is a triangle, not a headline number

For each signup cohort, the matrix answers one precise question: of the members who joined in that month, how many have an active snapshot at offset m0, m1, ... m12? The first cell is 100% by construction. A cell is `null` when the cohort has not yet reached that offset inside the observation window, and the CLI prints a dash rather than a zero. That distinction alone prevents most cohort-chart arguments.

From the benchmark run:

```text
cohort   size  m 0  m 1  m 2  m 3  m 4  m 5  m 6  m 7  m 8  m 9  m10  m11  m12
2025-09    535  100.0%   81.9%   67.1%   58.9%    -      -      -      -      -      -      -      -      -
2025-10    513  100.0%   82.3%   68.8%    -      -      -      -      -      -      -      -      -      -
2025-11    481  100.0%   85.2%    -      -      -      -      -      -      -      -      -      -      -
2025-12    490  100.0%    -      -      -      -      -      -      -      -      -      -      -      -
average retention: m1 84.1% | m3 61.1% | m6 40.3% | m12 22.0%
```

## Why the offer effect is measured

An offer ROI is only as credible as its treatment effect. Instead of assuming a save rate, the simulator generates a randomised experiment:

- inclusion: at-risk snapshots with both observable warning signs and at least two months of tenure;
- treatment: an independent 50/50 coin flip;
- outcome: retention after 90 days, sampled from a logistic probability with heterogeneous treatment effects;
- `true_uplift` is stored for evaluation and is never a model feature.

The uplift estimator is a cross-fitted S-learner: one logistic model with treatment and treatment-by-engagement/tenure interactions, trained five times so every experiment row receives an out-of-fold prediction. The ranking is evaluated with Qini, and the decile table prints predicted uplift beside the observed treated-minus-control difference. The mean prediction is scaled once on the same randomised experiment; the scale is stored in the metadata and shown in the report.

Benchmark result on 5,000 experiment rows:

| Metric | Value |
| --- | --- |
| Qini AUC | 0.7111 |
| Observed uplift, all rows | 6.43 pp |
| Observed uplift, top 30% | 12.94 pp |
| Calibration scale | 1.0023 |

The top-30% observed effect is roughly twice the overall effect. That is what makes targeting worth discussing; the noisy decile tails are printed rather than trimmed.

## Budgets and targeting policies

The ROI simulator targets at-risk members at the churn threshold and caps the campaign with `--max-members`. Under the same budget it ranks the pool three ways and reports all three:

```text
targeted 1,000 of 12,000 members | mean churn 0.935 | mean uplift 0.159
expected saved members: 159.4 | saved revenue: $65,048 | cost: $20,000
net: $45,048 | ROI: 2.25x | break-even uplift: 4.89 pp
targeting policies at the same budget:
  churn_rank     net $    39,971  ROI  2.00x
  uplift_rank    net $    47,628  ROI  2.38x
  combined_rank  net $    45,048  ROI  2.25x
```

Ranking by predicted uplift wins here, ranking by churn alone is the weakest, and the combined score lands between them. Those are model estimates from a synthetic experiment, not a promise. The point is that the comparison is one flag away, not a separate consulting deck.

## Getting it running

Requires Python 3.12 or newer; the benchmark used 3.14.10.

Windows PowerShell:

```powershell
git clone https://github.com/ymorningstar/churnpulse-bis.git
cd churnpulse-bis
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
churnpulse generate --out data/members.csv --experiment-out data/experiment.csv
churnpulse train --data data/members.csv --model artifacts/churn.joblib
churnpulse uplift train --experiment data/experiment.csv --model artifacts/uplift.joblib
churnpulse report --data data/members.csv --experiment data/experiment.csv `
  --churn-model artifacts/churn.joblib --uplift-model artifacts/uplift.joblib `
  --out reports/retention.html
```

macOS / Linux:

```bash
git clone https://github.com/ymorningstar/churnpulse-bis.git
cd churnpulse-bis
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
churnpulse generate --out data/members.csv --experiment-out data/experiment.csv
churnpulse train --data data/members.csv --model artifacts/churn.joblib
churnpulse uplift train --experiment data/experiment.csv --model artifacts/uplift.joblib
churnpulse report --data data/members.csv --experiment data/experiment.csv \
  --churn-model artifacts/churn.joblib --uplift-model artifacts/uplift.joblib \
  --out reports/retention.html
```

The package is not on PyPI; the editable install is the supported path. This is a CLI and library, not a service, so there is no Docker image. Outputs go to git-ignored `data/`, `artifacts/`, and `reports/`.

### Windows executable

Tagged builds publish `churnpulse-<version>-windows-x64.exe` under
[Releases](https://github.com/ymorningstar/churnpulse-bis/releases/latest). It is a
PyInstaller one-file CLI with Python, scikit-learn, and joblib embedded: not an installer,
unsigned, and it unpacks for a few seconds on first start. The tag workflow generates a
synthetic membership export, trains churn and uplift models, and computes cohorts before
publishing. Verify the download first:

```powershell
certutil -hashfile .\churnpulse-0.2.0-windows-x64.exe SHA256
.\churnpulse-0.2.0-windows-x64.exe --version
.\churnpulse-0.2.0-windows-x64.exe generate --out data\members.csv --experiment-out data\experiment.csv
```

## Command deck

### `churnpulse generate`

```text
churnpulse generate --out data/members.csv [--experiment-out data/experiment.csv]
                    [--members 12000] [--months 24] [--seed 7]
                    [--experiment-size 5000] [--json]
```

Writes member-months and the randomised experiment. The same seed reproduces both files exactly.

### `churnpulse train`

```text
churnpulse train --data ... --model artifacts/churn.joblib [--seed 7] [--json]
```

Builds features, splits by month, trains `HistGradientBoostingClassifier` with balanced
sample weights, selects the F1 threshold on validation, and writes the model plus a
`.meta.json` sidecar. Held-out test metrics from the benchmark run:

```text
threshold (validation F1): 0.6087
PR-AUC: 0.4061
ROC-AUC: 0.7496
Brier: 0.1681
precision: 0.4388
recall: 0.3941
alerts: 2035 (2266 churners in window)
top-decile precision / recall: 0.4508 / 0.3800
```

### `churnpulse evaluate`

```text
churnpulse evaluate --data ... --model ... [--json]
```

Recomputes the future-window metrics at the stored threshold and at 0.5, including the
confusion matrix, calibration bins, and top-decile capture.

### `churnpulse retention`

```text
churnpulse retention --data ... [--cohorts 8] [--offsets 13] [--json]
```

Prints the latest N cohort rows and the average m1/m3/m6/m12 retention. `--offsets`
controls how many month columns are calculated.

### `churnpulse uplift train` / `uplift evaluate`

```text
churnpulse uplift train --experiment ... --model artifacts/uplift.joblib [--seed 7] [--json]
churnpulse uplift evaluate --experiment ... --model ... [--json]
```

Trains the cross-fitted S-learner and prints Qini, overall observed uplift, top-30%
uplift, and the decile table. The evaluate command recomputes the out-of-fold evaluation
from the experiment using the seed stored in the model metadata.

### `churnpulse roi`

```text
churnpulse roi --data ... --churn-model ... --uplift-model ...
               [--offer-cost 20] [--horizon 6] [--uplift-multiplier 1.0]
               [--max-members N] [--json]
```

Scores the latest snapshot per member, targets at-risk members at the churn threshold,
and computes saved revenue, cost, net, ROI, break-even uplift, a 4x3 sensitivity grid, and
— when `--max-members` is supplied — the three targeting policies shown above.

### `churnpulse report`

```text
churnpulse report --data ... --experiment ... --churn-model ... --uplift-model ...
                  [--out reports/retention.html] [--max-members N] [--json]
```

Writes the self-contained HTML review: metric cards, permutation importance, cohort heat
matrix, calibration, uplift deciles, ROI cards, policy table, and sensitivity grid.

### `churnpulse --version`

Prints the version. Every command accepts `--json`; errors exit 2 with one line on stderr.

## Three working plays

### 1. A retention board pack that survives scrutiny

Generate the month's snapshot, retrain with a fixed seed, evaluate on the future window, and archive the model, metadata sidecar, CSV, and HTML report together. The report states the label definition, the split months, the threshold, and the observed uplift. When someone asks why month-6 retention differs from the old spreadsheet, the matrix and the label definition are in the same artefact.

### 2. A win-back campaign with a budget, not a vibe

Set the offer cost and horizon from finance, cap the campaign with `--max-members`, and read the three policy rows. If ranking by predicted uplift beats ranking by churn risk, that is evidence for spending the modelling effort; if it does not, the report says so and the simpler ranking wins. The sensitivity grid shows where the offer stops paying for itself.

### 3. A cohort deep dive after a price change

Filter the matrix to cohorts before and after the change and compare m1/m3 curves. Because the same snapshot pipeline feeds the churn model, the model's calibration bins and top-decile capture show whether the change also shifted who leaves, not only how many.

## Under the hood

```mermaid
flowchart LR
  S[Membership simulator] --> M[Member-month snapshots]
  S --> X[Randomised offer experiment]
  M --> F[Shared features]
  F --> C[Monthly temporal split]
  C --> H[Churn model]
  M --> R[Cohort matrix]
  X --> U[Cross-fitted S-learner]
  H --> O[At-risk pool]
  U --> O
  O --> E[Offer ROI + policies]
  H --> P[HTML review]
  R --> P
  U --> P
  E --> P
```

```text
src/churnpulse/
  schema.py       column contracts, plan/channel/studio codes, validation
  simulator.py    membership lifecycles and the randomised 90-day offer experiment
  features.py     16 shared churn/uplift features and latest-snapshot selection
  model.py        month split, HistGradientBoosting churn, persistence, scoring
  metrics.py      PR-AUC, ROC-AUC, Brier, calibration, top-decile capture
  retention.py    cohort triangle with nulls for censored offsets
  uplift.py       cross-fitted S-learner, Qini, decile lift, scale calibration
  roi.py          expected-value ROI, break-even, sensitivity, targeting policies
  report.py       self-contained HTML retention review
  cli.py          generate / train / evaluate / retention / uplift / roi / report
examples/
  members-sample.csv       1,185 member-months
  experiment-sample.csv    120 randomised offer rows
benchmarks/
  benchmark.py             stage-by-stage measured harness
  RESULTS.md               environment, timings, metrics, limits
```

## What the benchmark measured

Full method in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md). One run on Windows 11,
Python 3.14.10, pandas 3.1.2, scikit-learn 1.10.0:

| Stage | Measured |
| --- | --- |
| Simulate 12,000 members (67,102 rows) | 4.48 s |
| Build 16 features | 0.217 s |
| Train churn | 1.338 s |
| Churn scoring throughput | 594,500 rows/s |
| Cohort matrix (24 x 13) | 0.058 s |
| Train cross-fitted uplift (5 folds) | 0.175 s |
| ROI with sensitivity and policies | 0.204 s |
| Churn model / uplift model | 208,444 B / 3,617 B |

The test suite holds 51 tests across 9 test files and runs in about 12 seconds on the same machine.

## Where the model stops being useful

- **Synthetic data.** The simulator and the feature builder share the same definitions, so the churn AUC and uplift Qini describe this generator. They are not evidence of performance on a real chain.
- **The churn Brier score is high (0.1681).** Balanced sample weights inflate probabilities; the threshold and queue metrics are the useful outputs, and `evaluate` prints metrics at 0.5 for comparison.
- **The threshold is F1-optimal, not cost-optimal.** A real operation should choose it from the cost of a false positive versus a missed churn.
- **Uplift deciles are noisy.** Each decile in the benchmark has roughly 250 treated and 250 control rows; the observed differences swing. Qini and top-30% are the headline numbers, and even they are single-experiment estimates.
- **Uplift calibration is mean-only.** The scale maps average predicted uplift onto the randomised difference; it does not recalibrate each decile.
- **ROI is a linear-horizon expected value.** Predicted uplift times fee times horizon, minus offer cost. No discounting, no expansion revenue, no cannibalisation.
- **Cohort histories can cross model splits.** Features are snapshot-based and causal, but a test-month row can belong to a member seen in training. That is realistic for churn and stated rather than hidden.
- **No service or CRM integration.** Scheduling, campaign delivery, and case management are out of scope.
- **No real people or payments.** The data contains no PII and no payment-network access.

## Straight answers

**Why a S-learner instead of a T-learner?** A T-learner trains separate models per arm and was noticeably noisier on the experiment; with a shared logistic baseline and explicit treatment interactions, the cross-fitted ranking was more stable. The estimator is still a real model with out-of-fold evaluation, not a hard-coded uplift.

**Why cross-fitting?** A single train/test split on 5,000 randomised rows produces very noisy Qini estimates. Five-fold out-of-fold predictions give every row a score from a model that did not see it, and the Qini is computed over the whole experiment. The deployment model is then refit on all experiment rows.

**Why is the experiment pre-filtered to at-risk members?** Because the offer would only be sent to at-risk members. The uplift estimate applies to that population; it is not an average treatment effect for everyone.

**Does a positive Qini prove the offer works?** It proves the model ranks incremental retention better than random on this randomised experiment. Whether the offer is worth sending also depends on cost, horizon, and cannibalisation, which is what the ROI and sensitivity tables are for.

**Can I use my own data?** Yes, if it follows the contracts in `SPEC.md`: member-month rows with `churn_next` for training, and experiment rows with `treatment` and `retained_90d` for uplift. Unknown plans, channels, studios, duplicate member-months, and invalid flags are rejected with a specific message.

## License

MIT © Youssif Abdelfattah
