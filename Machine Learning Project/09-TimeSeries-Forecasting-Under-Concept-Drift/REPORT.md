# Project 09 — Time-Series Forecasting Under Concept Drift — Report

## Objective
Detect drift, retrain adaptively, and compare static vs rolling models.

## Dataset
`student_dataset.csv` — 10,000 students, target `Result` (Pass / Fail: 9,013 Pass, 987 Fail).
ADAPTATION: there is no timestamp or demand series. Semester-ordered aggregates (mean FinalExamScore and Pass rate per semester, 8 points) form the series. This is a semester proxy, not real demand forecasting, and 8 points limit any drift claim.

## What happened in this code
Static model: fit a trend on Semesters 1-5, forecast 6-8 without updating. Rolling model: expand the training window one semester at a time and refit before each forecast.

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
 Semester  mean_final  pass_rate    n
        1      61.966      0.903 1226
        2      62.732      0.909 1312
        3      61.972      0.897 1255
        4      62.043      0.894 1261
        5      62.540      0.900 1285
        6      62.930      0.894 1212
        7      62.925      0.906 1186
        8      63.310      0.909 1263

Mean Final Sem 1-4 = 62.18, Sem 5-8 = 62.93, difference = 0.75
Pass rate Sem 1-4 = 0.9006, Sem 5-8 = 0.9019

Static (train Sem 1-5, forecast 6-8): predictions=[62.39 62.43 62.48] actual=[62.92986799 62.92495784 63.31037213] MAE=0.62
Rolling (refit before each forecast): predictions=[62.39 62.8  62.99] actual=[62.92986799 62.92495784 63.31037213] MAE=0.33
```

## Conclusions
Conclusion: with only 8 semester points, the MAE comparison is illustrative, not a production forecast.
A real demand series would need many more time points, seasonality tests, and a drift detector on residuals —
none of which this student file can supply.

## What to do in this code
1. Install the requirements: `pip install -r ../../requirements.txt` (from the repo root: `pip install -r requirements.txt`).
2. Open `main.ipynb` in Google Colab and choose Runtime > Run all (or run it locally with Jupyter).
3. Check the printed results against the Results section above — the numbers should match.
4. The graph is saved to `output/` and shown on screen.
5. To change the experiment, edit only the project code in the last cell of `main.ipynb`;
   the dataset loading in the first cell stays the same.

## Graph
![graph.png](output/graph.png)
