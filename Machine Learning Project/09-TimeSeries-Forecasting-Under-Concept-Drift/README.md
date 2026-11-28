# Project 09 — Time-Series Forecasting Under Concept Drift

**Objective:** Detect drift, retrain adaptively, and compare static vs rolling models.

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
Conclusion: with only 8 semester points, the MAE comparison is illustrative, not a production forecast.
A real demand series would need many more time points, seasonality tests, and a drift detector on residuals —
none of which this student file can supply.
