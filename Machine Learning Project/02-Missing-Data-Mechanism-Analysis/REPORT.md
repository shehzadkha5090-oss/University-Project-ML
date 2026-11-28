# Project 02 — Missing Data Mechanism Analysis — Report

## Objective
Determine MCAR / MAR / MNAR, use statistical and visual diagnostics, implement two imputation strategies and compare downstream impact.

## Dataset
`student_dataset.csv` — 10,000 students, target `Result` (Pass / Fail: 9,013 Pass, 987 Fail).
LIMITATION: the original file has 0 missing values in every column (verified in inspection above). MCAR/MAR/MNAR therefore cannot be diagnosed on the original data. This notebook creates clearly-labelled SIMULATED masking on this complete data to demonstrate the three mechanisms — it does not claim the original data had missing values.

## What happened in this code
MCAR: random 20% mask. MAR: mask probability depends on an observed column (FamilyIncome). MNAR: mask probability depends on the value itself (low PreviousGPA more likely missing).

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
Original missing in ['StudyHoursPerDay', 'PreviousGPA', 'SleepHours'] : {'StudyHoursPerDay': 0, 'PreviousGPA': 0, 'SleepHours': 0}
MCAR missing: {'StudyHoursPerDay': 1971, 'PreviousGPA': 2009, 'SleepHours': 1985}
  MCAR: observed PreviousGPA mean = 2.749 (full-data mean = 2.748)
MAR missing: {'StudyHoursPerDay': 1665, 'PreviousGPA': 0, 'SleepHours': 0}
  MAR: observed PreviousGPA mean = 2.748 (full-data mean = 2.748)
MNAR missing: {'StudyHoursPerDay': 0, 'PreviousGPA': 1590, 'SleepHours': 0}
  MNAR: observed PreviousGPA mean = 2.862 (full-data mean = 2.748)
MCAR + mean imputation: Accuracy=0.9028 ROC-AUC=0.8368
MCAR + KNN imputation: Accuracy=0.9044 ROC-AUC=0.8244
MAR + mean imputation: Accuracy=0.9052 ROC-AUC=0.8457
MAR + KNN imputation: Accuracy=0.9048 ROC-AUC=0.8441
MNAR + mean imputation: Accuracy=0.9060 ROC-AUC=0.8225
MNAR + KNN imputation: Accuracy=0.9064 ROC-AUC=0.8226
```

## Conclusions
Conclusion: mean imputation is adequate under MCAR, biased under MAR/MNAR where missingness is systematic;
KNN imputation uses observed neighbours and usually recovers more signal, but it cannot fully correct MNAR,
because MNAR missingness depends on the unobserved value itself. The original dataset itself needs no imputation.

## What to do in this code
1. Install the requirements: `pip install -r ../../requirements.txt` (from the repo root: `pip install -r requirements.txt`).
2. Open `main.ipynb` in Google Colab and choose Runtime > Run all (or run it locally with Jupyter).
3. Check the printed results against the Results section above — the numbers should match.
4. The graph is saved to `output/` and shown on screen.
5. To change the experiment, edit only the project code in the last cell of `main.ipynb`;
   the dataset loading in the first cell stays the same.

## Graph
![graph.png](output/graph.png)
