# Project 10 — Class Imbalance Strategy Comparison

**Objective:** Compare resampling, class weighting, and threshold tuning, evaluate with appropriate metrics, and argue for the best production strategy.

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
Conclusion: at 9.87% minority, class weighting / threshold tuning usually beat naive accuracy-chasing;
oversampling helps recall but can inflate false alarms. Choose by Fail recall + F1 + PR-AUC, with the
cost of missing a Fail (at-risk student) versus the cost of a false alarm stated explicitly.
