# Does Typing Speed Predict Coding Grades?

An analysis of keystroke logs from an introductory programming (CS1) course.
Final Individual Project for *Research Through Data Visualisation* (Faculty of Data Science and AI, National Economics University).

**Author:** Bế Thành Đạt, class AI66B, student ID 11247272
**Instructor:** Ngô Thái Hà

---

## 1. What this project is about

When students write code, every key press is logged. This project asks:

> **Within one CS1 class, do students who type faster while programming get higher grades,
> and is the link strong enough to predict an individual student's score?**

It is split into three sub-questions:

| | Question | Where it is answered |
|---|---|---|
| **RQ1** | How much does typing speed vary between students, and does the result depend on how speed is defined? | Figures 1 and 4 |
| **RQ2** | Is typing speed related to exam, homework and final scores? | Figures 2 and 3 |
| **RQ3** | Is that relationship explained by background (major, ACT), and does speed help *predict* a final score? | Section 3c, Figure 5 |

**Typing speed (WPM)** is computed as `keystrokes / active minutes / 5`.
A gap of 5 seconds or less between two keystrokes counts as active typing. Longer gaps are treated as pauses
(thinking, reading, away from the keyboard) and are left out.

---

## 2. Headline results

From the latest run of `analysis.ipynb` (n = 41 students with a final score):

| Finding | Result |
|---|---|
| Typing speed varies a lot | Mean 26.1 WPM, range 17.5 to 38.5 |
| Faster typists tend to score higher | Spearman ρ = 0.40 with final score (95% CI 0.08 to 0.66); ρ = 0.50 with Exam 1 |
| Survives multiple-testing correction | Holm-adjusted p = 0.040 (final score), 0.010 (Exam 1) |
| Not driven by one outlier | Without Student25: ρ = 0.36, p = 0.021 |
| Mostly *not* independent of prior aptitude | After controlling for ACT, ρ falls to about 0.25 and the CI includes 0 |
| Weak for prediction | In leave-one-out tests no model clearly beats "predict the class mean" (R² between -0.16 and 0.01) |

**Short answer:** faster typists do tend to rank higher, but speed is a weak signal and cannot be used to predict an individual's grade.
(Exact numbers can shift slightly between runs of the bootstrap and permutation steps. The authoritative values are in `results/results.json`.)

---

## 3. Quick start

### Requirements
- Python 3.10 or newer
- Packages:

```bash
pip install numpy pandas scipy scikit-learn matplotlib jupyter
```

### Run it

1. **Get the data.** Put these two files in a folder called `data/` (both come from the public dataset in [Section 9](#9-data-source-and-credits)):
   - `students.csv` (grades, major, ACT; included in this submission)
   - `keystrokes.csv` (raw keystroke log, about 190 MB, 2 million rows; too large to include, download it from the dataset page)
2. **Run `01_clean_data.ipynb`** from top to bottom (about 1 minute).
   It creates `data/cleaned_data.csv` and `data/cleaning_report.json`.
3. **Run `analysis.ipynb`** from top to bottom (a few minutes; the bootstrap and permutation tests take the longest).
   It creates the `results/` and `figures/` folders.

In Jupyter: *Run → Run All Cells*. Or from a terminal:

```bash
jupyter nbconvert --to notebook --execute --inplace 01_clean_data.ipynb
jupyter nbconvert --to notebook --execute --inplace analysis.ipynb
```

> The notebooks look for a `data/` folder next to them. If there is none, they look in the notebook's own folder.
> The random seed is fixed (`42`), so you get the same results every time on the same library versions.

---

## 4. Folder layout

```
.
├── README.md
├── 01_clean_data.ipynb        step 1: raw log  ->  tidy log
├── analysis.ipynb             step 2: features, statistics, figures
├── data/
│   ├── students.csv           input  (44 students)
│   ├── keystrokes.csv         input  (raw log, you add this)
│   ├── cleaned_data.csv       made by step 1 (about 155 MB)
│   └── cleaning_report.json   made by step 1 (what was removed and why)
├── results/                   made by step 2
│   ├── features.csv           one row per student: WPM, behaviour features, grades
│   ├── correlations.csv       Spearman table (CI, permutation p, Holm p)
│   ├── loocv.csv              cross-validation errors for every model
│   └── results.json           every number quoted in the paper
└── figures/                   made by step 2: fig1 to fig5, each as .pdf and .png
```

> **Why the big files are not in the repository.** `keystrokes.csv` (about 190 MB) and the generated `cleaned_data.csv` (about 155 MB)
> are larger than GitHub's 100 MB file limit, so they are not published. Download `keystrokes.csv` from the dataset page
> (see [Section 9](#9-data-source-and-credits)) and let `01_clean_data.ipynb` regenerate `cleaned_data.csv`.
> If you fork this repository, add these lines to `.gitignore` so they are never committed by accident:
>
> ```
> data/keystrokes.csv
> data/cleaned_data.csv
> ```

```
keystrokes.csv ──► 01_clean_data.ipynb ──► cleaned_data.csv ─┐
                                                              ├──► analysis.ipynb ──► results/ + figures/
students.csv ────────────────────────────────────────────────┘
```

---

## 5. What each notebook does

### `01_clean_data.ipynb`: cleaning the log
The raw file has columns that mean different things on different rows. This notebook turns it into one tidy table.

| Problem in the raw file | Fix |
|---|---|
| `X-Metadata` holds five different things (typed key, command, exit code, pasted text, ON/OFF) | Split into `key`, `action`, `exit_code`, `n_chars` |
| Exact duplicate events (26,404) | Removed |
| Empty "ghost" edit events (1,031) | Removed |
| Rows in logging order, not time order | Sorted by student, then time |
| 150+ spellings of file names (`Task1.py`, `task_1.py`, ...) | Lowercased, plus a `task` number where clear |
| Full inserted/deleted text stored in every row | Replaced by its length (`n_chars`) |
| Empty columns (`CodeStateID`, `ToolInstances`) | Dropped |

The notebook ends with **10 automatic checks** (unique IDs, time order, row count, and so on).
If any fails, it stops and nothing is saved.
Result: about 2.06 million events, 14 columns, one meaning per column.

### `analysis.ipynb`: the analysis

| Step | What happens |
|---|---|
| 1 | Load grades. A score of 0 is treated as "not submitted" and becomes missing. |
| 2 | Build one row of typing features per student (WPM, pause share, delete rate, paste and run rates). |
| 3 | **Spearman correlation** between WPM and each of 5 outcomes, with bootstrap 95% CIs, permutation p-values and Holm correction. |
| 3a to 3d | **Robustness checks:** remove the outlier, split by CS vs. other majors, control for ACT, vary the pause threshold (2, 3, 5, 10, 30 s). |
| 4 | **Prediction:** Huber and Ridge regression judged by leave-one-out cross-validation against a "class mean" baseline; per-assignment version with a by-student bootstrap. |
| 5 | Figures 1 to 5. |
| 6 | Save all numbers to `results/results.json`. |

### Methods in one line each
- **Spearman ρ**: do students who *rank* higher in speed also *rank* higher in score? Robust to extreme values.
- **Bootstrap CI**: resample students with replacement many times and take the middle 95% of the resulting ρ values.
- **Permutation p-value**: shuffle the scores many times and see how often chance alone gives a ρ this large.
- **Holm correction**: guards against false positives because five outcomes are tested at once.
- **Partial correlation**: the link between speed and score after removing what ACT explains in both.
- **Huber regression**: a straight-line fit that down-weights extreme points.
- **LOOCV**: fit on everyone but one student, predict that student, repeat for all. R² below 0 means worse than just predicting the class mean.

---

## 6. Figures

| File | Shows | RQ |
|---|---|---|
| `fig1_distribution` | Typing speed per student, and CS vs. other majors | RQ1 |
| `fig2_scatter` | WPM vs. Exam 1 and vs. final score, with robust line and 95% band | RQ2 |
| `fig3_forest` | All five correlations with confidence intervals | RQ2 |
| `fig4_sensitivity` | How ρ changes with the pause threshold | RQ1 |
| `fig5_diagnostics` | Residuals, Q-Q plot and prediction error of each model | RQ3 |

---

## 7. Assumptions and limitations

- **Small sample.** 41 students have a final score (35 have an ACT score), so the confidence intervals are wide.
- **Association, not causation.** This is one course at one point in time. Faster typists may also be more experienced programmers.
- **Outlier.** Student25 (final score 14.7, only 585 logged keystrokes) is kept in the main results and reported with and without.
- **Measurement choices.** The 5-second pause threshold and the 5-characters-per-word rule are choices, which is why the threshold is varied in the sensitivity check.
- **Zero scores** are treated as missing, not as real zeros.
- **Unused data.** `HighSchoolGPA` is in `students.csv` but is not used in the analysis.
- **Logging limits.** Keystrokes are only captured inside the course editor, so typing elsewhere (for example, copying from other sources) is not measured directly.

---

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError: keystrokes.csv` | Put the raw file in `data/` (or next to the notebook). |
| `FileNotFoundError: cleaned_data.csv` in `analysis.ipynb` | Run `01_clean_data.ipynb` first. |
| A cleaning check prints `FAIL` | The raw file differs from the original. Read the failing check name and compare against `cleaning_report.json`. |
| Numbers differ slightly from the paper | The bootstrap and permutation steps are random. Use the same seed, library versions and cleaned data, then copy numbers from `results/results.json`. |
| Memory errors while loading | The cleaned log is about 155 MB. Close other programs, or run the notebooks one at a time. |

---

## 9. Data source and credits

**Dataset.** Edwards, J. *2021 CS1 Keystroke Data*. Harvard Dataverse. https://doi.org/10.7910/DVN/BVOF7S
Keystroke logs, grades and demographics of 44 CS1 students at Utah State University, recorded in the ProgSnap2 format.
The data is deidentified and released as open data; the dataset authors ask users not to attempt to re-identify students.

**Paper describing the dataset.** J. Edwards, K. Hart and R. Shrestha, "Review of CSEDM Data and Introduction of Two Public CS1 Keystroke Datasets,"
*Journal of Educational Data Mining*, vol. 15, no. 1, pp. 1-31, 2023. https://doi.org/10.5281/zenodo.7646659

**Course.** Research Through Data Visualisation, Faculty of Data Science and Artificial Intelligence, College of Technology, National Economics University. Instructor: Ngô Thái Hà.

**Author.** Bế Thành Đạt (AI66B, 11247272)

**AI assistance.** The research question, the ideas, the study design, the interpretation of the results and this README are my own work.
I used an AI assistant (Claude) only for quick checking and fact-checking of my code, and for filtering through the raw keystroke data
to produce the cleaned dataset (`01_clean_data.ipynb`).