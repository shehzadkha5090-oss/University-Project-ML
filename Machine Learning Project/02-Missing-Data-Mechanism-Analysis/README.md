# Project 02 — Missing Data Mechanism Analysis

**Objective:** Determine MCAR / MAR / MNAR, use statistical and visual diagnostics, implement two imputation strategies and compare downstream impact.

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
Conclusion: mean imputation is adequate under MCAR, biased under MAR/MNAR where missingness is systematic;
KNN imputation uses observed neighbours and usually recovers more signal, but it cannot fully correct MNAR,
because MNAR missingness depends on the unobserved value itself. The original dataset itself needs no imputation.
