# Measured retention pipeline

One run of `benchmarks/benchmark.py` on the machine below. The dataset is synthetic and
deterministic. Timings are single wall-clock samples; the churn scoring throughput is the
mean of three passes over the test window.

## Environment

| Component | Version |
| --- | --- |
| OS | Windows 11 Pro, build 26300 |
| Python | 3.14.10 |
| numpy / pandas | 2.5.5 / 3.1.2 |
| scikit-learn | 1.10.0 |

## Dataset and split

`SimulationConfig(members=12000, months=24, seed=7, experiment_size=5000)`.

| Property | Value |
| --- | --- |
| Member-month rows | 67,102 |
| Members | 12,000 |
| Row-level churn rate | 12.7433% (8,551 churn events) |
| Experiment rows | 5,000 |
| True mean uplift in the experiment | 6.531 pp |
| Train window | 30,897 rows / 4,310 churn |
| Validation window | 17,107 rows / 1,975 churn |
| Test window | 19,098 rows / 2,266 churn |

## Timings

| Stage | Time |
| --- | --- |
| Simulate 12,000 membership lifecycles | 4.48 s |
| Simulate the offer experiment | 0.274 s |
| Build 16 features | 0.217 s |
| Split by month | 0.015 s |
| Train the churn model | 1.338 s |
| Score 19,098 rows | 594,500 rows/s |
| Cohort retention, 24 cohorts x 13 offsets | 0.058 s |
| Train cross-fitted uplift (5 folds + final model) | 0.175 s |
| Predict uplift for 5,000 experiment rows | 9.51 ms |
| Offer ROI with sensitivity and three policies | 0.204 s |
| Render and write the HTML review | 0.0027 s |
| Churn model / uplift model files | 208,444 B / 3,617 B |

Feature construction is fast because the simulator already stores per-month snapshots;
the expensive parts are simulation and model training, not the cohort mathematics.

## Churn model, future test window

Threshold selected by maximum F1 on the validation window, applied unchanged to the test
window.

| Metric | Value |
| --- | --- |
| Threshold | 0.6087 |
| PR-AUC | 0.4061 |
| ROC-AUC | 0.7496 |
| Brier | 0.1681 |
| Precision | 0.4388 |
| Recall | 0.3941 |
| Alerts | 2,035 (2,266 churners) |
| Top-decile precision | 0.4508 |
| Top-decile recall | 0.3800 |

The Brier score is high because the balanced sample weights inflate predicted churn
probabilities. The queue metrics are the useful ones: the top decile catches 38% of all
churners at 45% precision, against a 12.7% base rate.

## Cohort retention

| Offset | Average retention |
| --- | --- |
| Month 1 | 84.13% |
| Month 3 | 61.12% |
| Month 6 | 40.32% |
| Month 12 | 22.00% |

Cells beyond a cohort's observed history are reported as null, not zero. The earliest
cohorts have full 12-month histories; the last cohort only has month 0.

## Uplift, cross-fitted on the randomised experiment

Five-fold out-of-fold predictions over all 5,000 experiment rows; the scale factor
(1.0023) maps the average prediction onto the observed randomised difference.

| Metric | Value |
| --- | --- |
| Qini AUC | 0.7111 |
| Qini coefficient (AUC - 0.5) | 0.2111 |
| Observed uplift, all rows | 6.43 pp |
| Observed uplift, top 30% by prediction | 12.94 pp |
| Predicted uplift, decile 1 | 15.70 pp |
| Predicted uplift, decile 10 | -2.90 pp |

Top-30% observed uplift is roughly twice the overall effect, which is the point of
targeting. Decile-level observed differences remain noisy because each decile has about
250 treated and 250 control rows; the report prints both predicted and observed values
rather than only the model's view.

## Offer economics at a 1,000-member budget

Offer cost $20/member, six-month linear horizon, predictions at the cross-fit scale.

| Measure | Value |
| --- | --- |
| At-risk pool at the churn threshold | 3,766 |
| Targeted under the budget | 1,000 |
| Mean churn probability | 0.9353 |
| Mean predicted uplift | 0.1594 |
| Expected saved members | 159.4 |
| Expected saved revenue | $65,048 |
| Offer cost | $20,000 |
| Net | $45,048 |
| ROI | 2.25x |
| Break-even uplift | 4.89 pp |

Same budget, three ranking policies:

| Policy | Net | ROI |
| --- | --- | --- |
| Rank by churn probability | $39,971 | 2.00x |
| Rank by predicted uplift | $47,628 | 2.38x |
| Rank by churn x uplift | $45,048 | 2.25x |

Uplift ranking produces the best expected ROI on this synthetic experiment, but the
differences are model estimates, not a guarantee. The report shows all three.

## Reproducing

```bash
python benchmarks/benchmark.py
```

The script prints each stage, writes `benchmarks/tmp/results.json`, and saves the reviewed
model files and HTML under `benchmarks/tmp/`.

## What these numbers do not establish

- Absolute timings are from one Windows machine, not an average across hardware.
- The data is simulated; the churn AUC and uplift Qini describe this generator, not a real
  studio chain.
- The ROI uses a linear-horizon expected-value approximation, not discounted cash flow.
- Uplift predictions are mean-calibrated on the same randomised experiment used for the
  cross-fitted evaluation. The Qini ranking is out-of-fold; the scale factor itself is not.
- Decile-level observed uplift is noisy with roughly 250 rows per arm per decile.
- No memory, mobile, or browser measurements are included; this project is a Python CLI.
