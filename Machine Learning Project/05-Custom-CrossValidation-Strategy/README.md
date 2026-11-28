# Project 05 — Custom Cross-Validation Strategy

**Objective:** Design a valid cross-validation scheme for grouped, time-ordered data, implement it manually, and show why standard KFold is invalid here.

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
Conclusion: standard KFold can look optimistic because the same department and later semesters leak into
training. The grouped-time scheme is the honest estimate for 'new department / future semester' performance,
even if its mean accuracy is lower — that lower number is the trustworthy one.
