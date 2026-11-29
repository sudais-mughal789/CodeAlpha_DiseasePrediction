# CodeAlpha_DiseasePrediction

Diabetes prediction from patient medical data, built as Task 4 of the CodeAlpha Machine Learning internship.

## Objective

Predict whether a patient is likely to have diabetes using structured medical data and classification algorithms.

## Dataset

Pima Indians Diabetes dataset (UCI ML Repository).

- 768 patients, 8 features, 1 target
- Features: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age
- Target (Outcome): 1 = diabetic (268 patients), 0 = not diabetic (500 patients)

## Approach

1. **Data exploration**: checked shape, class balance and summary statistics.
2. **Missing values**: Glucose, BloodPressure, SkinThickness, Insulin and BMI contained zeros that are medically impossible, so they were treated as missing. Removing those rows would have discarded almost half the data (Insulin alone had 374 missing), so they were filled with the column median, calculated from the training set only to avoid data leakage.
3. **Train/test split**: 80/20, stratified so both sets keep the same diabetic ratio.
4. **Scaling**: StandardScaler, so features with large ranges (like Insulin) do not dominate.
5. **Models**: Logistic Regression, Random Forest, SVM and XGBoost.
6. **Class imbalance**: the data has about twice as many non-diabetic patients, which made models miss diabetic cases. Class weighting was used to improve recall.
7. **Evaluation**: Accuracy, Precision, Recall, F1-score and a confusion matrix. Recall was given priority, because missing a diabetic patient is the more serious mistake in a medical setting.

## Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.708 | 0.600 | 0.500 | 0.545 |
| Random Forest | 0.747 | 0.660 | 0.574 | 0.614 |
| SVM | 0.740 | 0.652 | 0.556 | 0.600 |
| Logistic Regression (balanced) | 0.734 | 0.603 | 0.704 | 0.650 |
| Random Forest (balanced) | 0.734 | 0.638 | 0.556 | 0.594 |
| SVM (balanced) | 0.727 | 0.591 | 0.722 | 0.650 |
| XGBoost | 0.766 | 0.696 | 0.593 | 0.640 |
| XGBoost (balanced) | 0.753 | 0.660 | 0.611 | 0.635 |

**Selected model: SVM with balanced class weights.** It found the most diabetic patients (recall 0.72) with the best F1-score (0.65, tied with balanced Logistic Regression).

Confusion matrix for the selected model (test set of 154 patients):

| | Predicted: No diabetes | Predicted: Diabetes |
|---|---|---|
| Actual: No diabetes | 73 (TN) | 27 (FP) |
| Actual: Diabetes | 15 (FN) | 39 (TP) |

Class balancing raised recall from about 0.50 to 0.72, at the cost of a small drop in accuracy.

## Key findings

- Glucose is the most important feature, followed by BMI and Age (from Random Forest feature importance).
- Handling the impossible zero values and the class imbalance mattered more than the choice of algorithm.

## Limitations

- The dataset is small (768 rows), so scores can shift noticeably between splits.
- The model is for learning purposes and is not suitable for real medical decisions without clinical validation.

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, Matplotlib. Built in Google Colab.

## How to run

1. Open the notebook in Google Colab or Jupyter.
2. Run all cells. The dataset is loaded directly from a public URL, so no manual download is needed.
