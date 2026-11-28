# Project 14 — Hyperparameter Search Efficiency

**Objective:** Compare grid search, random search, and Bayesian-style sequential search under limited compute, measure convergence efficiency, and recommend a production strategy.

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
Conclusion: grid wastes evaluations on unimportant dimensions; random finds near-optimal settings faster;
sequential refinement squeezes a little more at the cost of more evaluations. For limited compute, recommend
random search first, then a short sequential refinement around the winner — not a full grid.
