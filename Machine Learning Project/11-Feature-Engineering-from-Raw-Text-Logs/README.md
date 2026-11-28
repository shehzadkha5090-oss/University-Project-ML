# Project 11 — Feature Engineering from Raw Text Logs

**Objective:** Extract structured features from raw text, reduce dimensionality, and evaluate the contribution of text-derived features.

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
Conclusion: engineered score aggregates usually add more than the categorical-text TF-IDF here, because the
'text' in this file is short category labels, not logs. A real log lab would need timestamped log lines — absent here.
