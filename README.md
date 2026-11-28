# University Project ML

Machine learning university projects — 20 projects on one student dataset,
each with its own code file, report, and graph.

## Dataset
`Machine Learning Project/Dataset/student_dataset.csv` — 10,000 students, 18 columns,
target `Result` (Pass / Fail: 9,013 Pass, 987 Fail). Every project uses this one file.

## Structure
- `Machine Learning Project/` — all 20 projects, plus the shared `Dataset/` folder.
- `Machine Learning Project/<project>/main.ipynb` — the code file for that project, as a Colab notebook.
- `Machine Learning Project/<project>/REPORT.md` — conclusions, what happened in the
  code, what to do in the code, and the full printed results.
- `Machine Learning Project/<project>/README.md` — short summary of the project.
- `Machine Learning Project/<project>/output/` — graph picture(s) only.
- `requirements.txt` — Python packages needed to run the code.

## Projects
| No. | Project | Objective |
|-----|---------|-----------|
| 01 | [Data Leakage Detection Lab](Machine%20Learning%20Project/01-Data-Leakage-Detection-Lab/) | Identify leakage, build programmatic checks, rebuild a leakage-free pipeline, and quantify the before/after performance difference. |
| 02 | [Missing Data Mechanism Analysis](Machine%20Learning%20Project/02-Missing-Data-Mechanism-Analysis/) | Determine MCAR / MAR / MNAR, use statistical and visual diagnostics, implement two imputation strategies and compare downstream impact. |
| 03 | [Feature Stability Under Distribution Shift](Machine%20Learning%20Project/03-Feature-Stability-Under-Distribution-Shift/) | Detect covariate shift between a historical and a future time slice, identify unstable features, and retrain on stable features only. |
| 04 | [Model Explainability vs Performance Tradeoff](Machine%20Learning%20Project/04-Model-Explainability-vs-Performance-Tradeoff/) | Apply permutation importance to a black-box model, replace it with an interpretable model, and quantify performance loss vs explainability gain. |
| 05 | [Custom Cross-Validation Strategy](Machine%20Learning%20Project/05-Custom-CrossValidation-Strategy/) | Design a valid cross-validation scheme for grouped, time-ordered data, implement it manually, and show why standard KFold is invalid here. |
| 06 | [Bias & Fairness Evaluation Lab](Machine%20Learning%20Project/06-Bias-Fairness-Evaluation-Lab/) | Measure demographic parity and equalized odds for a binary classifier, identify bias sources, and apply a fairness mitigation technique. |
| 07 | [High-Dimensional Feature Selection](Machine%20Learning%20Project/07-HighDimensional-Feature-Selection/) | Apply multiple feature selection techniques, compare stability and model performance, and justify the final feature subset statistically. |
| 08 | [Anomaly Detection with No Labels](Machine%20Learning%20Project/08-Anomaly-Detection-with-No-Labels/) | Implement at least two unsupervised anomaly methods, compare detection overlap, and validate anomalies using proxy metrics. |
| 09 | [Time-Series Forecasting Under Concept Drift](Machine%20Learning%20Project/09-TimeSeries-Forecasting-Under-Concept-Drift/) | Detect drift, retrain adaptively, and compare static vs rolling models. |
| 10 | [Class Imbalance Strategy Comparison](Machine%20Learning%20Project/10-Class-Imbalance-Strategy-Comparison/) | Compare resampling, class weighting, and threshold tuning, evaluate with appropriate metrics, and argue for the best production strategy. |
| 11 | [Feature Engineering from Raw Text Logs](Machine%20Learning%20Project/11-Feature-Engineering-from-Raw-Text-Logs/) | Extract structured features from raw text, reduce dimensionality, and evaluate the contribution of text-derived features. |
| 12 | [Model Calibration Lab](Machine%20Learning%20Project/12-Model-Calibration-Lab/) | Assess calibration of a classifier, apply Platt scaling and isotonic regression, and measure calibration improvement quantitatively. |
| 13 | [Causal Inference vs Prediction](Machine%20Learning%20Project/13-Causal-Inference-vs-Prediction/) | Estimate a causal effect using matching or regression, compare with a predictive model, and explain discrepancies. |
| 14 | [Hyperparameter Search Efficiency](Machine%20Learning%20Project/14-Hyperparameter-Search-Efficiency/) | Compare grid search, random search, and Bayesian-style sequential search under limited compute, measure convergence efficiency, and recommend a production strategy. |
| 15 | [Model Robustness to Noise Injection](Machine%20Learning%20Project/15-Model-Robustness-to-Noise-Injection/) | Inject noise into features and labels, measure robustness degradation, identify sensitive features, and improve robustness via regularisation or augmentation. |
| 16 | [Ensemble Diversity Analysis](Machine%20Learning%20Project/16-Ensemble-Diversity-Analysis/) | Build an ensemble of models, measure model correlation, remove redundant models, and evaluate the ensemble performance change. |
| 17 | [Dimensionality Reduction for Visualization](Machine%20Learning%20Project/17-Dimensionality-Reduction-for-Visualization/) | Apply PCA, t-SNE, and UMAP, compare class separability, and justify the visualization choice analytically. |
| 18 | [Streaming Data Simulation Lab](Machine%20Learning%20Project/18-Streaming-Data-Simulation-Lab/) | Simulate real-time incoming data, update a model incrementally, detect performance decay, and trigger retraining automatically. |
| 19 | [Error Analysis & Model Debugging](Machine%20Learning%20Project/19-Error-Analysis-Model-Debugging/) | Perform systematic error analysis, identify failure modes, and propose data or model fixes and validate them. |
| 20 | [End-to-End ML System Design](Machine%20Learning%20Project/20-EndtoEnd-ML-System-Design/) | Translate a vague business problem into an ML formulation, design the data pipeline, select models and metrics, and justify all assumptions and tradeoffs. |

## How to run
Open any project's `main.ipynb` in Google Colab and choose Runtime > Run all.
To run locally: `pip install -r requirements.txt`, then open the notebook with Jupyter.
The code first tries the Drive path
`/content/drive/MyDrive/ML_Lab_Projects/Dataset/student_dataset.csv`, then the
dataset inside this repo.

## Results
Every project was run in Google Colab: 20/20 ran with 0 errors, and every project
produces at least one graph (Project 17 produces three: PCA, t-SNE, UMAP).
See each project's `REPORT.md` for its numbers and conclusions.
