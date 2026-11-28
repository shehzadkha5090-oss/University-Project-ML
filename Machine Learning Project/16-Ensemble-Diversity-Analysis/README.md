# Project 16 — Ensemble Diversity Analysis

**Objective:** Build an ensemble of models, measure model correlation, remove redundant models, and evaluate the ensemble performance change.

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
Conclusion: pruning helps only if the pruned ensemble's printed accuracy / ROC-AUC is not worse than the full
ensemble's — diversity alone is not a win; the comparison above is the evidence.
