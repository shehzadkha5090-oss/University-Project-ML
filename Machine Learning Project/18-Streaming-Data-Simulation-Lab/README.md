# Project 18 — Streaming Data Simulation Lab

**Objective:** Simulate real-time incoming data, update a model incrementally, detect performance decay, and trigger retraining automatically.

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
Conclusion: a trigger fires only when the printed rolling accuracy actually fell below best - 0.05.
If no trigger fired, that is the result — do not invent one.
