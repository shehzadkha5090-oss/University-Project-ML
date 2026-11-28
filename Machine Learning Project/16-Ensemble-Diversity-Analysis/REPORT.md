# Project 16 — Ensemble Diversity Analysis — Report

## Objective
Build an ensemble of models, measure model correlation, remove redundant models, and evaluate the ensemble performance change.

## Dataset
`student_dataset.csv` — 10,000 students, target `Result` (Pass / Fail: 9,013 Pass, 987 Fail).
All base models are trained on the same split so their prediction correlation is comparable. Soft voting requires predict_proba for every member, so SVC is run with probability=True.

## What happened in this code
Members: Logistic Regression, Decision Tree, Random Forest, HistGradientBoosting, KNN, SVM. Diversity = pairwise correlation / agreement of test predictions. Pruning removes the most redundant member (highest mean correlation with others) and the pruned ensemble is re-evaluated.

The notebook loads the dataset, builds the features, runs the method for this project,
prints the results below, and draws the graph at the end of the code.

## Results (printed output, Colab run)
```text
Drive already mounted at /content/drive; to attempt to forcibly remount, call drive.mount("/content/drive", force_remount=True).
Dataset path used: /content/drive/MyDrive/ML_Lab_Projects/Dataset/student_dataset.csv
Dataset loaded successfully. Shape: (10000, 18)
Shape: (10000, 18)

Columns: ['StudentID', 'StudentName', 'Gender', 'Age', 'Department', 'Semester', 'Attendance', 'AssignmentScore', 'QuizScore', 'MidtermScore', 'FinalExamScore', 'StudyHoursPerDay', 'PreviousGPA', 'Extracurricular', 'InternetAccess', 'FamilyIncome', 'SleepHours', 'Result']

Dtypes:
 StudentID            object
StudentName          object
Gender               object
Age                   int64
Department           object
Semester              int64
Attendance            int64
AssignmentScore       int64
QuizScore             int64
MidtermScore          int64
FinalExamScore        int64
StudyHoursPerDay    float64
PreviousGPA         float64
Extracurricular      object
InternetAccess       object
FamilyIncome         object
SleepHours          float64
Result               object
dtype: object

Missing values per column:
 StudentID           0
StudentName         0
Gender              0
Age                 0
Department          0
Semester            0
Attendance          0
AssignmentScore     0
QuizScore           0
MidtermScore        0
FinalExamScore      0
StudyHoursPerDay    0
PreviousGPA         0
Extracurricular     0
InternetAccess      0
FamilyIncome        0
SleepHours          0
Result              0
dtype: int64

Target (Result) counts:
 Result
Pass    9013
Fail     987
Name: count, dtype: int64

Target proportions:
 Result
Pass    0.9013
Fail    0.0987
Name: proportion, dtype: float64

Numeric summary:
             Age  Semester  Attendance  AssignmentScore  QuizScore  MidtermScore  FinalExamScore  StudyHoursPerDay  PreviousGPA  SleepHours
count  10000.00  10000.00    10000.00         10000.00   10000.00      10000.00        10000.00          10000.00     10000.00    10000.00
mean      21.52      4.48       70.01            67.27      65.14         62.55           62.55              5.21         2.75        6.50
std        2.29      2.29       17.75            19.06      20.44         22.01           21.87              2.74         0.72        1.44
min       18.00      1.00       40.00            35.00      30.00         25.00           25.00              0.50         1.50        4.00
25%       20.00      2.00       55.00            51.00      48.00         44.00           44.00              2.80         2.12        5.30
50%       22.00      4.00       70.00            67.00      65.00         62.00           63.00              5.20         2.74        6.50
75%       24.00      6.00       85.00            84.00      83.00         82.00           82.00              7.60         3.37        7.70
max       25.00      8.00      100.00           100.00     100.00        100.00          100.00             10.00         4.00        9.00
lr: Accuracy=0.9972 ROC-AUC=0.9999
dt: Accuracy=0.9264 ROC-AUC=0.7915
rf: Accuracy=0.9428 ROC-AUC=0.9880
gb: Accuracy=0.9768 ROC-AUC=0.9949
knn: Accuracy=0.9316 ROC-AUC=0.9107
svm: Accuracy=0.9876 ROC-AUC=0.9984

Prediction-probability correlation matrix:
         lr     dt     rf     gb    knn    svm
   lr 1.00  0.62  0.86  0.94  0.72  0.97
   dt 0.62  1.00  0.68  0.67  0.53  0.61
   rf 0.86  0.68  1.00  0.89  0.78  0.84
   gb 0.94  0.67  0.89  1.00  0.73  0.93
  knn 0.72  0.53  0.78  0.73  1.00  0.72
  svm 0.97  0.61  0.84  0.93  0.72  1.00

Most redundant member (highest mean correlation): gb (0.834)
Full soft-voting ensemble: Accuracy=0.9772 ROC-AUC=0.9979
Pruned ensemble (removed gb): Accuracy=0.9764 ROC-AUC=0.9976
```

## Conclusions
Conclusion: pruning helps only if the pruned ensemble's printed accuracy / ROC-AUC is not worse than the full
ensemble's — diversity alone is not a win; the comparison above is the evidence.

## What to do in this code
1. Install the requirements: `pip install -r ../../requirements.txt` (from the repo root: `pip install -r requirements.txt`).
2. Open `main.ipynb` in Google Colab and choose Runtime > Run all (or run it locally with Jupyter).
3. Check the printed results against the Results section above — the numbers should match.
4. The graph is saved to `output/` and shown on screen.
5. To change the experiment, edit only the project code in the last cell of `main.ipynb`;
   the dataset loading in the first cell stays the same.

## Graph
![graph.png](output/graph.png)
