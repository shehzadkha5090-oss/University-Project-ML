# Project 10 — Class Imbalance Strategy Comparison — Report

## Objective
Compare resampling, class weighting, and threshold tuning, evaluate with appropriate metrics, and argue for the best production strategy.

## Dataset
`student_dataset.csv` — 10,000 students, target `Result` (Pass / Fail: 9,013 Pass, 987 Fail).
PARTIAL PREMISE: Fail = 9.87% in this data, not <2% as the PDF states. Strategies are compared on the real 9.87% imbalance, and the <2% claim is not repeated as a fact about this dataset. Minority-class metrics (Fail recall, F1, PR-AUC) are the decision metrics, not accuracy alone.

## What happened in this code
Baseline Logistic Regression, class_weight='balanced', random oversampling of Fail in training data only, and threshold tuning on the baseline probabilities. All splits are stratified; resampling is applied to training data only to avoid leakage.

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
Train Fail share: 0.0987 | Test Fail share: 0.0988
Baseline: Accuracy=0.9972 ROC-AUC=0.9999 PR-AUC(Fail)=0.9994 Fail Precision=0.9959 Fail Recall=0.9757 Fail F1=0.9857
Class-weight balanced: Accuracy=0.9788 ROC-AUC=0.9999 PR-AUC(Fail)=0.9994 Fail Precision=0.8233 Fail Recall=1.0000 Fail F1=0.9031
Random oversampling (train only): Accuracy=0.9832 ROC-AUC=0.9999 PR-AUC(Fail)=0.9992 Fail Precision=0.8547 Fail Recall=1.0000 Fail F1=0.9216
  Threshold Pass-proba < 0.3: Fail F1=0.9330
  Threshold Pass-proba < 0.4: Fail F1=0.9644
  Threshold Pass-proba < 0.5: Fail F1=0.9857
  Threshold Pass-proba < 0.6: Fail F1=0.9685
  Threshold Pass-proba < 0.7: Fail F1=0.9356
  Threshold Pass-proba < 0.8: Fail F1=0.9015
Best threshold by Fail F1: 0.5 (F1=0.9857)
```

## Conclusions
Conclusion: at 9.87% minority, class weighting / threshold tuning usually beat naive accuracy-chasing;
oversampling helps recall but can inflate false alarms. Choose by Fail recall + F1 + PR-AUC, with the
cost of missing a Fail (at-risk student) versus the cost of a false alarm stated explicitly.

## What to do in this code
1. Install the requirements: `pip install -r ../../requirements.txt` (from the repo root: `pip install -r requirements.txt`).
2. Open `main.ipynb` in Google Colab and choose Runtime > Run all (or run it locally with Jupyter).
3. Check the printed results against the Results section above — the numbers should match.
4. The graph is saved to `output/` and shown on screen.
5. To change the experiment, edit only the project code in the last cell of `main.ipynb`;
   the dataset loading in the first cell stays the same.

## Graph
![graph.png](output/graph.png)
