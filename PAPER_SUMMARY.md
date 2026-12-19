# Paper summary

**“A Review of Agreement and Predictive Performance Measures for Model Assessment and Validation”** by HM Nayem and B. M. Golam Kibria brings together methods for assessing predictive performance that have developed across measurement science, classical statistics, Bayesian modeling, forecasting, machine learning, and deep learning.

## Main contribution

The review offers a common framework for choosing and interpreting performance measures. Its central distinction is between **absolute agreement**—whether predictions match observed values—and **relational agreement**—whether they have a consistent relationship that could be corrected by an allowed transformation. This helps clarify why correlation is not itself a measure of agreement and why calibration and discrimination capture different properties.

The paper frames assessment around the target of prediction and the expected loss or scoring rule. It covers point predictions, predictive distributions, and set-valued predictions; explains the role of out-of-sample validation; and organizes measures by continuous, count, binary, and multiclass outcomes. It also discusses criteria and uncertainty tools specific to parametric, nonparametric, Bayesian, machine-learning, and deep-learning models, including proper scores, calibration diagnostics, predictive checks, cross-validation, and methods for comparing models.

## Section 3 illustrations

The simulation section applies several model families to synthetic continuous, count, binary, and multiclass data. It evaluates each on multiple test-set measures rather than relying on a single score, and uses pooled Monte Carlo summaries to illustrate count-distribution diagnostics, ROC and precision–recall curves, reliability, and multiclass confusion patterns. The new [`simulation_section3.py`](code/section3/simulation_section3.py) and [`figures_section3.py`](code/section3/figures_section3.py) scripts reproduce those analyses.

The broader practical message is that a performance measure should be selected to match the prediction target, outcome type, and decision context. Complementary measures are often needed to assess accuracy, calibration, discrimination, agreement, and uncertainty. The simulations are illustrative and should not be read as a general ranking of model classes.

*This summary is based on the December 17 manuscript supplied with the project. The manuscript itself is not included in this repository.*

## References

The full bibliography from the review is available in [`REFERENCES.md`](REFERENCES.md).
