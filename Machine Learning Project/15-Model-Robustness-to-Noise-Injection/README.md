# Project 15 — Model Robustness to Noise Injection

**Objective:** Inject noise into features and labels, measure robustness degradation, identify sensitive features, and improve robustness via regularisation or augmentation.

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
Conclusion: report which features the model is most sensitive to, and whether regularisation / augmentation
actually recovered accuracy under noise in this run — the numbers above, not a general claim.
