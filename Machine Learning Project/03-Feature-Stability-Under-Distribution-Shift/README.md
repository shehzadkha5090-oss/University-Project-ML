# Project 03 — Feature Stability Under Distribution Shift

**Objective:** Detect covariate shift between a historical and a future time slice, identify unstable features, and retrain on stable features only.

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
Conclusion: if stable-only performance on the future slice is close to all-feature performance,
the unstable features added little transferable signal; if it drops, the shift itself, not just the
features, must be addressed (reweighting / retraining on recent data). The PSI table above is the evidence.
