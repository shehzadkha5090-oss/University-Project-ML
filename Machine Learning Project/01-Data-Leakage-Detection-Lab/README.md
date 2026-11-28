# Project 01 — Data Leakage Detection Lab

**Objective:** Identify leakage, build programmatic checks, rebuild a leakage-free pipeline, and quantify the before/after performance difference.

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
Conclusion: the leaky pipeline's advantage (if any) is NOT real predictive power — it uses information
unavailable at prediction time. The clean pipeline is the only deployable one for early at-risk prediction.
