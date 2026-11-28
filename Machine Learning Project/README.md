# Machine Learning Project

20 machine learning projects on one dataset: `Dataset/student_dataset.csv`
(10,000 students, target `Result` — Pass / Fail).

Each project has its own folder, named after the project. Inside every folder:
- `main.ipynb` — the code file, as a Colab notebook. Open it in Google Colab and choose Runtime > Run all.
- `REPORT.md` — conclusions, what happened in the code, what to do in the code, and the full results.
- `README.md` — short summary of the project.
- `output/` — graph picture(s) only.

| No. | Project | Objective |
|-----|---------|-----------|
| 01 | [Data Leakage Detection Lab](01-Data-Leakage-Detection-Lab/) | Identify leakage, build programmatic checks, rebuild a leakage-free pipeline, and quantify the before/after performance difference. |
| 02 | [Missing Data Mechanism Analysis](02-Missing-Data-Mechanism-Analysis/) | Determine MCAR / MAR / MNAR, use statistical and visual diagnostics, implement two imputation strategies and compare downstream impact. |
| 03 | [Feature Stability Under Distribution Shift](03-Feature-Stability-Under-Distribution-Shift/) | Detect covariate shift between a historical and a future time slice, identify unstable features, and retrain on stable features only. |
| 04 | [Model Explainability vs Performance Tradeoff](04-Model-Explainability-vs-Performance-Tradeoff/) | Apply permutation importance to a black-box model, replace it with an interpretable model, and quantify performance loss vs explainability gain. |
| 05 | [Custom Cross-Validation Strategy](05-Custom-CrossValidation-Strategy/) | Design a valid cross-validation scheme for grouped, time-ordered data, implement it manually, and show why standard KFold is invalid here. |
| 06 | [Bias & Fairness Evaluation Lab](06-Bias-Fairness-Evaluation-Lab/) | Measure demographic parity and equalized odds for a binary classifier, identify bias sources, and apply a fairness mitigation technique. |
| 07 | [High-Dimensional Feature Selection](07-HighDimensional-Feature-Selection/) | Apply multiple feature selection techniques, compare stability and model performance, and justify the final feature subset statistically. |
| 08 | [Anomaly Detection with No Labels](08-Anomaly-Detection-with-No-Labels/) | Implement at least two unsupervised anomaly methods, compare detection overlap, and validate anomalies using proxy metrics. |
| 09 | [Time-Series Forecasting Under Concept Drift](09-TimeSeries-Forecasting-Under-Concept-Drift/) | Detect drift, retrain adaptively, and compare static vs rolling models. |
| 10 | [Class Imbalance Strategy Comparison](10-Class-Imbalance-Strategy-Comparison/) | Compare resampling, class weighting, and threshold tuning, evaluate with appropriate metrics, and argue for the best production strategy. |
| 11 | [Feature Engineering from Raw Text Logs](11-Feature-Engineering-from-Raw-Text-Logs/) | Extract structured features from raw text, reduce dimensionality, and evaluate the contribution of text-derived features. |
| 12 | [Model Calibration Lab](12-Model-Calibration-Lab/) | Assess calibration of a classifier, apply Platt scaling and isotonic regression, and measure calibration improvement quantitatively. |
| 13 | [Causal Inference vs Prediction](13-Causal-Inference-vs-Prediction/) | Estimate a causal effect using matching or regression, compare with a predictive model, and explain discrepancies. |
| 14 | [Hyperparameter Search Efficiency](14-Hyperparameter-Search-Efficiency/) | Compare grid search, random search, and Bayesian-style sequential search under limited compute, measure convergence efficiency, and recommend a production strategy. |
| 15 | [Model Robustness to Noise Injection](15-Model-Robustness-to-Noise-Injection/) | Inject noise into features and labels, measure robustness degradation, identify sensitive features, and improve robustness via regularisation or augmentation. |
| 16 | [Ensemble Diversity Analysis](16-Ensemble-Diversity-Analysis/) | Build an ensemble of models, measure model correlation, remove redundant models, and evaluate the ensemble performance change. |
| 17 | [Dimensionality Reduction for Visualization](17-Dimensionality-Reduction-for-Visualization/) | Apply PCA, t-SNE, and UMAP, compare class separability, and justify the visualization choice analytically. |
| 18 | [Streaming Data Simulation Lab](18-Streaming-Data-Simulation-Lab/) | Simulate real-time incoming data, update a model incrementally, detect performance decay, and trigger retraining automatically. |
| 19 | [Error Analysis & Model Debugging](19-Error-Analysis-Model-Debugging/) | Perform systematic error analysis, identify failure modes, and propose data or model fixes and validate them. |
| 20 | [End-to-End ML System Design](20-EndtoEnd-ML-System-Design/) | Translate a vague business problem into an ML formulation, design the data pipeline, select models and metrics, and justify all assumptions and tradeoffs. |

## How to run any project
Open the project's `main.ipynb` in Google Colab and choose Runtime > Run all.
To run it locally instead:
```bash
pip install -r ../requirements.txt
jupyter nbconvert --to notebook --execute "01-Data-Leakage-Detection-Lab/main.ipynb"
```
The dataset is shared: every project reads `Dataset/student_dataset.csv` in this folder.
