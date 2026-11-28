# Project 08 — Anomaly Detection with No Labels

**Objective:** Implement at least two unsupervised anomaly methods, compare detection overlap, and validate anomalies using proxy metrics.

## Files in this folder
- `main.ipynb` — the full code for this project, as a Colab notebook. Open it in Google Colab and choose Runtime > Run all.
- `REPORT.md` — conclusions, what happened in the code, what to do in the code, and the full printed results.
- `output/` — graph picture(s) only, produced by the Colab run:
  - `graph.png`

## Dataset
`../Dataset/student_dataset.csv` (10,000 students). The code also accepts the
Google Drive path `/content/drive/MyDrive/ML_Lab_Projects/Dataset/student_dataset.csv`
when run in Colab.

## Key result
Conclusion: overlap (Jaccard) tells you whether the two methods agree; the proxy table tells you whether
flagged students look extreme on interpretable quantities. Neither replaces labelled validation.
