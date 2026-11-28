# Project 04 — Model Explainability vs Performance Tradeoff — Report

## Objective
Apply permutation importance to a black-box model, replace it with an interpretable model, and quantify performance loss vs explainability gain.

## Dataset
`student_dataset.csv` — 10,000 students, target `Result` (Pass / Fail: 9,013 Pass, 987 Fail).
SHAP is optional: it is not guaranteed in a fresh Colab runtime, so permutation importance (scikit-learn, always available) is the portable core. If SHAP is installed in Colab, its summary plot can be added in the same cell block.

## What happened in this code
Black-box: Random Forest. Interpretable: Logistic Regression and a shallow Decision Tree (max_depth=3, readable rules). Permutation importance is computed on a held-out test subset for speed.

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
Black-box RandomForest: Accuracy=0.9428 ROC-AUC=0.9880 F1=0.9692
Interpretable LogisticRegression: Accuracy=0.9972 ROC-AUC=0.9999 F1=0.9984
Interpretable DecisionTree depth=3: Accuracy=0.9112 ROC-AUC=0.8496 F1=0.9518

Permutation importance (black-box, top 8 input features):
  MidtermScore: 0.0337 (+/- 0.0040)
  FinalExamScore: 0.0313 (+/- 0.0041)
  Attendance: 0.0211 (+/- 0.0017)
  PreviousGPA: 0.0176 (+/- 0.0020)
  StudyHoursPerDay: 0.0124 (+/- 0.0006)
  AssignmentScore: 0.0084 (+/- 0.0026)
  QuizScore: 0.0054 (+/- 0.0013)
  Department: 0.0021 (+/- 0.0004)

Shallow tree rules (interpretable model):
|--- num__FinalExamScore <= -0.83
|   |--- num__MidtermScore <= -0.36
|   |   |--- num__PreviousGPA <= 0.22
|   |   |   |--- class: 0
|   |   |--- num__PreviousGPA >  0.22
|   |   |   |--- class: 1
|   |--- num__MidtermScore >  -0.36
|   |   |--- num__Attendance <= -1.21
|   |   |   |--- class: 1
|   |   |--- num__Attendance >  -1.21
|   |   |   |--- class: 1
|--- num__FinalExamScore >  -0.83
|   |--- num__MidtermScore <= -0.77
|   |   |--- num__FinalExamScore <= -0.28
|   |   |   |--- class: 1
|   |   |--- num__FinalExamScore >  -0.28
|   |   |   |--- class: 1
|   |--- num__MidtermScore >  -0.77
|   |   |--- num__FinalExamScore <= -0.24
|   |   |   |--- class: 1
|   |   |--- num__FinalExamScore >  -0.24
|   |   |   |--- class: 1
```

## Conclusions
Conclusion: report the accuracy / ROC-AUC gap between RandomForest and the interpretable models above.
Explainability gain = a readable rule set / direct coefficients, at the cost of that measured gap — not a guessed gap.

## What to do in this code
1. Install the requirements: `pip install -r ../../requirements.txt` (from the repo root: `pip install -r requirements.txt`).
2. Open `main.ipynb` in Google Colab and choose Runtime > Run all (or run it locally with Jupyter).
3. Check the printed results against the Results section above — the numbers should match.
4. The graph is saved to `output/` and shown on screen.
5. To change the experiment, edit only the project code in the last cell of `main.ipynb`;
   the dataset loading in the first cell stays the same.

## Graph
![graph.png](output/graph.png)
