# Project 17 — Dimensionality Reduction for Visualization

**Objective:** Apply PCA, t-SNE, and UMAP, compare class separability, and justify the visualization choice analytically.

## Files in this folder
- `main.ipynb` — the full code for this project, as a Colab notebook. Open it in Google Colab and choose Runtime > Run all.
- `REPORT.md` — conclusions, what happened in the code, what to do in the code, and the full printed results.
- `output/` — graph picture(s) only, produced by the Colab run:
  - `graph-pca.png`
  - `graph-tsne.png`
  - `graph-umap.png`

## Dataset
`../Dataset/student_dataset.csv` (10,000 students). The code also accepts the
Google Drive path `/content/drive/MyDrive/ML_Lab_Projects/Dataset/student_dataset.csv`
when run in Colab.

## Key result
Conclusion: choose the embedding with the best kNN / silhouette separability AND a readable plot —
PCA is global and fast, t-SNE/UMAP show local structure but distort global distances. The numbers above decide.
