# Cross-Subject EEG Gesture Recognition

A machine learning project for classifying hand gestures from EEG-derived signal features, with an emphasis on cross-participant generalization, robust evaluation, class imbalance, and ensemble learning.

## 1. Project Overview

This project investigates whether EEG-derived features can distinguish six gesture classes across different participants.

Rather than relying exclusively on conventional random train-test splits, the project considers participant-level variation as a central challenge. EEG signals can exhibit substantial inter-subject differences due to individual physiology, electrode placement, recording conditions, and variations in signal characteristics.

The primary objective is to develop models that learn meaningful gesture-related patterns while remaining robust when evaluated on participants not represented during training.

### Objectives

- Develop a reproducible EEG gesture-classification pipeline.
- Extract and analyze temporal, statistical, frequency-domain, and nonlinear signal characteristics.
- Investigate inter-subject variability and cross-participant generalization.
- Evaluate classical machine learning algorithms under participant-aware validation.
- Address severe class imbalance, particularly the dominance of the resting state.
- Compare model performance using class-sensitive evaluation metrics.
- Develop a leakage-safe stacking ensemble using out-of-fold predictions.
- Generate predictions for the held-out test participants.

## 2. Dataset Description

The processed dataset contains engineered features extracted from EEG gesture segments.

| Dataset | Observations | Features |
|---|---:|---:|
| Training | 2,099 | 1,089 |
| Test | 348 | 1,089 |

The training dataset contains 28 participants, while the test dataset contains five participants.

### Target classes

The classification task contains six gesture categories:

- `rest`
- `fist`
- `open`
- `pinch`
- `point`
- `thumb-up`

### Class distribution

| Gesture | Training observations |
|---|---:|
| Rest | 1,259 |
| Fist | 168 |
| Open | 168 |
| Pinch | 168 |
| Point | 168 |
| Thumb-up | 168 |
| **Total** | **2,099** |

The resting class represents approximately 60% of the training observations. This imbalance makes accuracy alone an insufficient measure of model quality.

Macro-F1, balanced accuracy, class-specific precision, and class-specific recall are therefore important evaluation metrics.

### Dataset identifiers

The processed data contains several metadata fields:

| Column | Description |
|---|---|
| `action_key` | Unique segment identifier |
| `action_id` | External action identifier; populated in the test data |
| `dataset_type` | Dataset partition information |
| `participant_id` | Participant identifier |
| `source_file` | Original source-file reference |
| `label` | Target gesture class |

The training `action_id` column is entirely null. The unique training identifier is `action_key`.

The test set contains populated `action_id` values and no target labels.

Metadata and identifiers should not be used as predictive features unless their inclusion is explicitly justified and validated.

## 3. Feature Engineering

The processed feature matrix contains 1,089 columns, including metadata and engineered signal features.

The feature engineering process characterizes EEG segments through multiple statistical and signal-processing perspectives.

### 3.1 Time-domain features

Time-domain features describe the amplitude distribution and temporal behavior of EEG signals.

Examples include:

- Mean
- Standard deviation
- Variance
- Median
- Minimum and maximum
- Signal range
- Quantiles
- Interquartile range
- Root mean square
- Mean absolute value
- Signal energy
- Skewness
- Kurtosis
- Waveform length
- Zero crossings
- Slope sign changes
- Willison amplitude

These features provide information about signal magnitude, variability, distributional shape, and local temporal activity.

### 3.2 Frequency-domain features

Frequency-domain features characterize the spectral composition of EEG segments.

The extracted features include FFT-derived characteristics, such as dominant frequency.

Frequency-domain analysis is useful for identifying differences in oscillatory behavior that may be associated with distinct motor activities.

### 3.3 Nonlinear and structural analysis

The project also investigates the structure and variability of EEG signals beyond conventional descriptive statistics.

The broader analysis considers:

- Wave-to-wave comparisons
- Nonlinear signal behavior
- Distributional differences across gesture classes
- Quartile-based comparisons
- Structural variation across participants
- Statistical diagnostics and relationships between engineered variables

These analyses help investigate whether gesture-related information is consistent across observations or primarily reflects participant-specific characteristics.

## 4. Exploratory Data Analysis

The exploratory analysis focuses on understanding the structure of the dataset before model selection.

Key areas of investigation include:

1. **Class imbalance:** Examine the disproportionate representation of resting segments.
2. **Participant distribution:** Evaluate how observations and gesture classes are distributed across participants.
3. **Feature distributions:** Investigate skewness, kurtosis, dispersion, and heavy-tailed variables.
4. **Wave-to-wave analysis:** Compare changes in signal-derived features across observations.
5. **Nonlinear structure:** Investigate relationships that may not be adequately represented by linear assumptions.
6. **Quartile analysis:** Compare feature distributions across different portions of their empirical distributions.
7. **OLS diagnostics:** Examine statistical relationships and potential issues such as multicollinearity and residual behavior.

The purpose of EDA is not simply to identify features correlated with the target. It is to understand the underlying data-generating structure and potential sources of generalization failure.

## 5. Modeling Strategy

The project benchmarks multiple classical machine learning algorithms.

The model lineup includes:

| Model | Algorithm |
|---|---|
| LogisticRegression | Multinomial Logistic Regression |
| RidgeClassifier | Ridge Classification |
| SGDClassifier | Stochastic Gradient Descent |
| SVM_RBF | Support Vector Machine with RBF kernel |
| KNN | K-Nearest Neighbors |
| LDA | Linear Discriminant Analysis |
| GaussianNB | Gaussian Naive Bayes |
| DecisionTree | Decision Tree |
| ExtraTrees | Extremely Randomized Trees |
| RandomForest | Random Forest |
| GradientBoosting | Gradient Boosting |
| HistGradientBoosting | Histogram-based Gradient Boosting |
| XGBoost | Extreme Gradient Boosting |
| LightGBM | Light Gradient Boosting Machine |

The benchmark intentionally includes linear, distance-based, probabilistic, kernel-based, and tree-based methods to compare different assumptions about the underlying EEG feature space.

### 5.1 Baseline benchmark results

The following are the previously recorded five-fold benchmark OOF macro-F1 results.

| Model | OOF Macro-F1 |
|---|---:|
| XGBoost | **0.70641** |
| SVM_RBF | 0.69904 |
| LightGBM | 0.69811 |
| HistGradientBoosting | 0.69483 |
| ExtraTrees | 0.69374 |
| LDA | 0.69071 |
| RandomForest | 0.68067 |
| GradientBoosting | 0.65393 |
| LogisticRegression | 0.62820 |
| KNN | 0.62088 |
| SGDClassifier | 0.61762 |
| RidgeClassifier | 0.58246 |
| DecisionTree | 0.55084 |
| GaussianNB | 0.39247 |

**Best recorded baseline:** XGBoost, with an OOF macro-F1 of 0.70641.

These scores are baseline benchmark results, not a guarantee of performance on unseen test participants. Their interpretation depends on the exact validation split and whether participant groups were fully isolated.

## 6. Cross-Participant Validation

Participant-level generalization is a central concern in this project.

A model may perform well on observations from participants it has already encountered while performing poorly on entirely unseen participants.

To investigate this issue, the stacking workflow uses:

`StratifiedGroupKFold`

The grouping variable is:

`participant_id`

The intended validation design is:

- Five folds
- Stratification by gesture label
- Participant-level grouping
- No participant shared between a fold's training and validation partitions

This provides a more meaningful assessment of cross-subject generalization than ordinary random stratified cross-validation.

### Why group-aware validation matters

EEG recordings contain participant-specific characteristics. If observations from the same participant appear in both training and validation sets, a model may exploit subject-specific patterns rather than learn gesture-related information that transfers to unseen individuals.

Group-aware validation helps reduce this source of leakage.

## 7. Class Imbalance

The dataset has a pronounced imbalance between resting and active gesture observations.

A model that predicts `rest` excessively may achieve deceptively reasonable accuracy while failing to identify actual gestures.

The project therefore considers:

- Macro-F1
- Balanced accuracy
- Per-class precision
- Per-class recall
- Confusion matrices
- Prediction distributions

Class weighting and resampling are potential strategies for addressing imbalance. Any resampling method must be applied inside the training fold, never before cross-validation.

In particular, SMOTE must not be applied to the complete dataset before splitting. Doing so risks information leakage between training and validation observations.

## 8. Stacking Ensemble

The project includes an L2-regularized stacking approach that combines predictions from the 14 base models.

### 8.1 Why stacking?

Individual models capture different properties of the engineered feature space.

For example:

- Linear models provide relatively simple decision boundaries.
- SVMs capture nonlinear relationships through kernel transformations.
- Tree ensembles capture interactions and nonlinear feature dependencies.
- Boosting algorithms iteratively improve predictive performance.

Stacking provides a way to combine their complementary predictions through a second-level model.

### 8.2 Out-of-fold meta-features

The meta-training matrix must be generated using held-out predictions.

For each participant-aware fold:

1. Clone the base estimator.
2. Fit it using only the training participants.
3. Predict observations belonging to held-out participants.
4. Store the predictions in their original row positions.
5. Repeat until every training observation has received exactly one OOF prediction.

The resulting OOF matrix contains predictions from models that did not train on the corresponding observations.

### 8.3 L2-regularized meta-learner

The second-level model is a multinomial Logistic Regression classifier with L2 regularization.

Its role is to learn how to combine the predictions of the base models.

Regularization helps constrain the meta-model and reduce the risk of fitting excessive weights to individual base-model outputs.

### 8.4 Test inference

After generating the OOF meta-training matrix:

1. Train the meta-learner on the OOF features.
2. Generate predictions from the full-training base estimators on the test set.
3. Construct test meta-features using the same feature ordering and representation.
4. Apply the trained meta-learner.
5. Decode predictions into the original gesture labels.

**Important:** The previously saved 348-row prediction CSVs are test predictions, not OOF training predictions. They must not be used as the meta-training matrix.

The test prediction files correspond to the 348 test observations, identified by `action_id`.

## 9. Evaluation Metrics

The project emphasizes metrics that account for class imbalance.

### Macro-F1

Calculates the F1-score independently for each class and averages the results with equal class weighting.

This is particularly important because the resting class dominates the dataset.

### Balanced Accuracy

Calculates the average recall across all classes.

This helps reveal whether a classifier performs well across gesture categories rather than primarily on the majority class.

### Precision and Recall

Class-specific precision and recall provide insight into false positive and false negative behavior.

### Confusion Matrix

The confusion matrix reveals which gestures are frequently misclassified and whether certain classes are systematically confused.

### Prediction Distribution

The distribution of predicted labels should be compared against the expected class structure.

A classifier that predicts only `rest` is not an acceptable gesture-recognition solution, even if its overall accuracy appears reasonable.

## 10. Repository Structure

The project uses the following working structure:

```text
EEGPrediction/
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── train_features.parquet
│       └── test_features.parquet
│
├── models/
│   ├── LogisticRegression.joblib
│   ├── RidgeClassifier.joblib
│   ├── SGDClassifier.joblib
│   ├── SVM_RBF.joblib
│   ├── KNN.joblib
│   ├── LDA.joblib
│   ├── GaussianNB.joblib
│   ├── DecisionTree.joblib
│   ├── ExtraTrees.joblib
│   ├── RandomForest.joblib
│   ├── GradientBoosting.joblib
│   ├── HistGradientBoosting.joblib
│   ├── XGBoost.joblib
│   └── LightGBM.joblib
│
├── predictions/
│   ├── LogisticRegression_predictions.csv
│   ├── RidgeClassifier_predictions.csv
│   ├── SGDClassifier_predictions.csv
│   ├── SVM_RBF_predictions.csv
│   ├── KNN_predictions.csv
│   ├── LDA_predictions.csv
│   ├── GaussianNB_predictions.csv
│   ├── DecisionTree_predictions.csv
│   ├── ExtraTrees_predictions.csv
│   ├── RandomForest_predictions.csv
│   ├── GradientBoosting_predictions.csv
│   ├── HistGradientBoosting_predictions.csv
│   ├── XGBoost_predictions.csv
│   └── LightGBM_predictions.csv
│
├── outputs/
│   └── l2_stacking/
│       ├── oof_meta_features.parquet
│       ├── oof_meta_target.parquet
│       ├── oof_generation_summary.csv
│       ├── label_encoder.joblib
│       └── submission_l2_stacking.csv
│
├── scripts/
│
├── notebooks/
│
└── README.md
```

This represents the intended organization of the project; individual files may be generated as the workflow progresses.

## 11. Reproducibility

The project uses Python and common scientific machine learning libraries.

### Main dependencies

- Python 3.12
- NumPy
- pandas
- Polars
- SciPy
- scikit-learn
- XGBoost
- LightGBM
- Matplotlib
- Seaborn
- Joblib
- PyArrow

Install the primary dependencies with:

```bash
pip install numpy pandas polars scipy scikit-learn \
    xgboost lightgbm matplotlib seaborn joblib pyarrow
```

### Reproducibility considerations

- Set explicit random seeds for stochastic estimators and validation.
- Preserve participant-level grouping during evaluation.
- Fit preprocessing transformations only on training partitions.
- Keep validation observations isolated from model fitting.
- Save model artifacts and prediction outputs.
- Preserve feature ordering between training and inference.
- Verify that test identifiers remain aligned with generated predictions.

## 12. Current Limitations and Research Considerations

Several issues require particular attention before interpreting the final ensemble as a reliable cross-subject model.

### Inter-subject distribution shift

The training data contains 28 participants, while the test set contains five different participants. Their EEG feature distributions may differ substantially.

### Majority-class prediction collapse

Some saved test predictions currently classify every observation as `rest`. This indicates that the current test inference results require further investigation.

Potential explanations include:

- Distribution shift between training and test participants.
- Differences in feature preprocessing.
- Feature-schema inconsistencies.
- Differences in the model's fitted class representation.
- Model sensitivity to the resting-class imbalance.

### Baseline versus ensemble performance

The highest recorded baseline macro-F1 is 0.70641 for XGBoost. The stacking approach should be evaluated against this benchmark rather than assumed to improve performance.

### Meta-model evaluation

OOF base predictions prevent direct in-sample leakage into the meta-training features. However, evaluating the complete stacking procedure requires an additional outer validation layer if an unbiased estimate of generalization performance is desired.

## 13. Future Work

Potential extensions include:

- More detailed participant-level distribution-shift analysis.
- Feature stability analysis across participants.
- Class-weight optimization.
- Fold-local resampling experiments.
- Probability-based stacking where base estimators support reliable probability estimates.
- Calibration analysis.
- Model ablation studies.
- Feature-group ablation across temporal, spectral, and nonlinear characteristics.
- Nested group-aware validation.
- Robustness analysis under participant-level distribution shifts.
- Uncertainty estimation for predictions on unseen participants.

## 14. Conclusion

This project approaches EEG gesture recognition as a cross-participant generalization problem rather than simply a conventional multiclass classification task.

By combining signal-derived feature engineering, statistical analysis, classical machine learning, participant-aware validation, and leakage-safe stacking, the project aims to develop a more robust and interpretable gesture-recognition pipeline.

The central research question is whether the learned representations capture gesture-related information that generalizes across individuals, rather than merely exploiting participant-specific characteristics.

**The ultimate objective is reliable gesture recognition on previously unseen participants.**
