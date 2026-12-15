# -Ischemic-vs.-Hemorrhagic-Stroke-Classification-Using-Machine-Learning
A machine learning project that can be used to classify stroke cases as Ischemic or Hemorrhagic which is based on patient medical data.

----------------PROJECT INTRO -------------------

**Course:** Machine Learning, 4th Semester

**Students:** M. Kaleem-ullah, 
              Kumail Abbas, 
              Muhammad Ali




## 1. Introduction

A stroke is not one disease but two opposite emergencies. An **ischemic stroke** is caused by a blocked blood vessel, while a **hemorrhagic stroke** is caused by a burst vessel and bleeding inside the brain. Doctors must know which one they are facing before treating, because clot-dissolving and blood-thinning treatments that help in ischemic stroke can be dangerous when the brain is bleeding.

The standard way to tell them apart is a brain CT or MRI scan. In busy or low-resource settings a scanner may be far away or the queue may be long, and the first minutes after symptoms begin are the most valuable. This raises a practical question: **how much can basic bedside information alone, such as age, blood pressure, level of consciousness and the pattern of weakness, tell us about the stroke type before any scan is done?**

This project answers that question with machine learning. It trains and compares three classifiers on about 18,000 real patient records and wraps the best one in a web app. The aim is not to replace the scan, but to measure honestly how far bedside data can go, and to show why accuracy is a misleading score when one class is rare (only about 3% of the patients here are hemorrhagic).

## 2. Background Study

**Clinical scoring before machine learning.** Bedside scores such as the Siriraj Stroke Score were designed to separate hemorrhage from infarction when no scanner is available. Their reliability is limited, which is why scanning remains the reference standard.

**Machine learning on clinical data.** More recent work has reanalysed clinical scores with machine learning for distinguishing ischemic from hemorrhagic stroke in low-resource settings, showing that the idea is active and relevant. Most published stroke classifiers, however, use CT images with deep learning. This project deliberately uses **tabular clinical data**, which needs no imaging and can be collected at the bedside.

**The dataset.** The International Stroke Trial (IST) was a large randomised trial run in 1991 to 1996 across many countries. It enrolled 19,435 patients with suspected acute ischemic stroke to test aspirin and heparin. Its baseline data and later final diagnoses were released openly as the IST database. Because patients were enrolled as *suspected ischemic* strokes, the hemorrhagic cases in this data are patients whose final diagnosis turned out to be a bleed, so they are not typical of all strokes. This is an important limitation discussed below.

**The algorithms.**
- *Logistic Regression* models the log-odds of the outcome as a linear combination of features; it is simple, fast and easy to interpret.
- *Random Forest* (Breiman, 2001) averages many decision trees built on random subsets of data and features, capturing non-linear patterns and interactions.
- *Support Vector Machine* (Cortes and Vapnik, 1995) finds the boundary that separates the classes with the widest margin, and with an RBF kernel it can model curved boundaries.

**Imbalanced data.** When 97 of 100 patients belong to one class, a model that always predicts that class reaches 97% accuracy while being useless. Class weighting, recall, precision, ROC-AUC and precision-recall curves are therefore used instead of accuracy alone.

## 3. Objectives

1. **Prepare** the International Stroke Trial data into a clean binary dataset (ischemic = 0, hemorrhagic = 1) using only information available when the patient arrives.
2. **Explore and visualise** the data to understand how age, blood pressure, consciousness and stroke syndrome relate to stroke type.
3. **Train, tune and compare** three models (Logistic Regression, Random Forest and SVM) using cross-validation, with special handling for the class imbalance.
4. **Evaluate honestly** on an unseen test set using recall, precision, F1, balanced accuracy, ROC-AUC and precision-recall curves, and compare against a "always ischemic" baseline.
5. **Deploy** the selected model in a Streamlit web application that accepts patient details, shows a prediction, and displays the performance and data-exploration results.

## 4. Methodology

**Data preparation**
- Source file: `IST_corrected.csv` (19,435 patients).
- Only patients with exactly one final diagnosis, ischemic or hemorrhagic, were kept: **17,997 patients (17,398 ischemic, 599 hemorrhagic)**.
- Only variables recorded at admission were used, to avoid data leakage. Follow-up outcomes, treatment variables and CT findings were excluded.
- Missing values (750 in atrial fibrillation) were imputed inside the pipeline: median for numbers, most frequent value for categories.
- Numeric features were standardised and categorical features one-hot encoded.

**Experimental design**
- Stratified 80/20 train-test split (the test set was used once, at the end).
- 5-fold stratified cross-validation with grid search on the training set, scored by ROC-AUC.
- Class imbalance handled with `class_weight="balanced"`.
- All preprocessing sits inside a scikit-learn `Pipeline`, so nothing leaks from validation folds.

**Models**

| Model | Tuned settings |
|---|---|
| Logistic Regression | regularisation strength C: 0.01, 0.1, 1 |
| Random Forest | 300 trees; minimum samples per leaf: 10, 30, 60 |
| Support Vector Machine (RBF) | C: 0.1, 1; gamma = 0.01 |

**Decision threshold.** The cut-off on the model score was chosen on out-of-fold training predictions so that about 70% of hemorrhages are flagged. This reflects the clinical priority that missing a bleed is worse than a false alarm.

**Deployment.** The selected pipeline and its cut-off are saved with `joblib` and loaded by a Streamlit app with four tabs: Predict, Model performance, Dataset insights and About.

## 5. Scope of the Project

**In scope**
- Binary classification of ischemic vs. hemorrhagic stroke from 16 admission-time clinical variables.
- Comparison of three classical machine-learning models on one public dataset.
- Visual analysis, evaluation and a working demonstration app.

**Out of scope**
- Image-based diagnosis (CT or MRI) and deep learning.
- Prediction of whether a person *has* a stroke, or of recovery and survival.
- Clinical validation, regulatory approval or any real-world medical use.

**Known limitations**
- Data were collected in 1991 to 1996, and clinical practice has changed.
- Patients were enrolled as suspected ischemic strokes, so hemorrhagic cases are under-represented and not typical.
- Only about 600 hemorrhagic examples exist, which limits what any model can learn.
- No external validation dataset was available.

## 6. Expected Outcome

**Expected before experiments.** Bedside variables contain only weak signal about stroke type, so no model was expected to approach the near-perfect scores that image-based systems report. The realistic goal was a model that beats random guessing and finds most hemorrhages while accepting many false alarms.

**Observed results.**
- Cross-validation ROC-AUC was very similar for all three models: Logistic Regression 0.652, Random Forest 0.653 and SVM 0.656. **SVM was selected**, but the differences are too small to call one clearly superior.
- With the chosen cut-off, SVM found **65% of hemorrhages on the test set** (78 of 120), but only about **5% of its hemorrhage alerts were correct**.
- A baseline that always answers "ischemic" reaches about 97% accuracy while finding no bleeds at all, confirming that accuracy is the wrong yardstick here.

**Conclusion.** Basic clinical information gives some signal about stroke type, but not enough to replace a brain scan. The model could at most support triage or prioritisation, never diagnosis. A CT scan remains essential.

**Deliverables:** cleaned dataset, trained and tuned models, 12+ analysis figures, a Streamlit application, and this report.

## 7. References

1. Sandercock, P. A. G., Niewada, M., Czlonkowska, A., et al. (2011). The International Stroke Trial database. *Trials*, 12, 101. https://doi.org/10.1186/1745-6215-12-101
2. International Stroke Trial Collaborative Group (1997). The International Stroke Trial (IST): a randomised trial of aspirin, subcutaneous heparin, both, or neither among 19,435 patients with acute ischaemic stroke. *The Lancet*, 349, 1569-1581.
3. International Stroke Trial database (version 2). University of Edinburgh DataShare. https://datashare.ed.ac.uk/handle/10283/124
4. Poungvarin, N., Viriyavejakul, A., and Komontri, C. (1991). Siriraj stroke score and validation study to distinguish supratentorial intracerebral haemorrhage from infarction. *BMJ*, 302, 1565-1567.
5. Machine Learning Based Reanalysis of Clinical Scores for Distinguishing Between Ischemic and Hemorrhagic Stroke in Low Resource Setting. *medRxiv* (2022). https://doi.org/10.1101/2022.03.03.22271885
6. Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5-32.
7. Cortes, C., and Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20, 273-297.
8. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.

## 8. Appendices

### Appendix A: Features used

| Column | Meaning | Values |
|---|---|---|
| AGE | Age in years | number |
| SEX | Sex | M, F |
| RSBP | Systolic blood pressure (mmHg) | number |
| RDELAY | Hours from symptom onset to admission | number |
| RCONSC | Consciousness level | F alert, D drowsy, U unconscious |
| RATRIAL | Atrial fibrillation | Y, N |
| RSLEEP | Symptoms noticed on waking | Y, N |
| STYPE | Clinical stroke syndrome | TACS, PACS, POCS, LACS, OTH |
| RDEF1 | Face deficit | Y, N, C (can't assess) |
| RDEF2 | Arm/hand deficit | Y, N, C |
| RDEF3 | Leg/foot deficit | Y, N, C |
| RDEF4 | Speech disorder (dysphasia) | Y, N, C |
| RDEF5 | Loss of half the visual field | Y, N, C |
| RDEF6 | Visuospatial disorder | Y, N, C |
| RDEF7 | Brainstem or cerebellar signs | Y, N, C |
| RDEF8 | Other deficit | Y, N, C |
| **target** | **0 = ischemic, 1 = hemorrhagic** | derived from DDIAGISC and DDIAGHA |

### Appendix B: Project structure

```
stroke_project/
├── README.md
├── requirements.txt
├── data/          raw (IST_corrected.csv) and cleaned (stroke_clean.csv) data
├── notebooks/     Ischemic_vs_Hemorrhegic_Stroke.ipynb
├── models/        stroke_model.joblib, metrics.csv
├── figures/       all generated plots
├── app/           app.py (Streamlit frontend)
└── report/        report and slides
```

### Appendix C: How to run

```
pip install -r requirements.txt
python -m streamlit run app/app.py
```

Run the command from the `stroke_project` folder. The notebook can be re-run in Google Colab to retrain the models and regenerate the model file and figures.

### Appendix D: Figures generated

`class_balance`, `numeric_features`, `hemorrhage_rate`, `model_comparison`, `confusion_matrices`, `roc_pr`, `metrics_heatmap`, `score_distributions`, `cumulative_gain`, `cv_vs_test`, `model_drivers`, `feature_importance`, plus `correlation` and `categorical_features` from the extra EDA cell.

### Appendix E: Software

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, joblib, Streamlit, Google Colab.
