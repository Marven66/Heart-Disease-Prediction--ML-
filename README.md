# Heart Disease Classification

A machine learning project that predicts whether a patient has heart disease based on clinical and medical attributes.

> **Note:** This project is for educational and research purposes only. It is not a medical diagnostic system and should not be used to make clinical decisions.

## Project Overview

The goal of this project is to answer the following question:

> Given clinical parameters about a patient, can we predict whether or not they have heart disease?

The project follows an end-to-end machine learning workflow:

1. Problem definition
2. Data exploration and analysis
3. Feature analysis
4. Model training
5. Baseline model comparison
6. Hyperparameter tuning
7. Model evaluation
8. Cross-validation
9. Feature importance analysis

## Dataset

The dataset used by the project contains **303 samples and 14 columns**.

The main features include:

| Feature    | Description                                                      |
| ---------- | ---------------------------------------------------------------- |
| `age`      | Age of the patient                                               |
| `sex`      | Sex of the patient                                               |
| `cp`       | Chest pain type                                                  |
| `trestbps` | Resting blood pressure                                           |
| `chol`     | Serum cholesterol level                                          |
| `fbs`      | Fasting blood sugar indicator                                    |
| `restecg`  | Resting electrocardiographic results                             |
| `thalach`  | Maximum heart rate achieved                                      |
| `exang`    | Exercise-induced angina                                          |
| `oldpeak`  | ST depression induced by exercise                                |
| `slope`    | Slope of the peak exercise ST segment                            |
| `ca`       | Number of major vessels                                          |
| `thal`     | Thalassemia                                                      |
| `target`   | Target variable indicating the presence/absence of heart disease |

The notebook loads the dataset from:

```text
heart-disease.csv
```

## Exploratory Data Analysis

The project performs exploratory data analysis to understand the dataset and identify relationships between the clinical features and heart disease.

The analysis includes:

* Distribution of the target variable
* Heart disease frequency by sex
* Age vs. maximum heart rate
* Heart disease frequency by chest pain type
* Correlation matrix
* Feature relationships and distributions

## Technologies & Libraries

The project is implemented in Python using:

* Python
* NumPy
* Pandas
* Matplotlib
* Seaborn
* Scikit-learn

Scikit-learn documentation:

* [Scikit-learn](https://scikit-learn.org/stable/?utm_source=chatgpt.com)
* [Logistic Regression documentation](https://scikit-learn.org/stable/modules/linear_model.html?utm_source=chatgpt.com#logistic-regression)
* [K-Nearest Neighbors documentation](https://scikit-learn.org/stable/modules/neighbors.html?utm_source=chatgpt.com)
* [Random Forest documentation](https://scikit-learn.org/stable/modules/ensemble.html?utm_source=chatgpt.com#random-forests)

## Machine Learning Models

Three classification algorithms were initially compared:

### Logistic Regression

Used as one of the main baseline models and later selected for further optimization.

### K-Nearest Neighbors

KNN was tested with different values of `n_neighbors` from 1 to 20.

The best test score obtained during this experiment was:

**75.41%**

### Random Forest

Random Forest was evaluated as another baseline classification model and later optimized using `RandomizedSearchCV`.

## Model Evaluation

The project evaluates the models using:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix
* ROC Curve
* Cross-validation

The initial project evaluation goal was to reach **95% accuracy** during the proof-of-concept stage.

## Hyperparameter Tuning

Two approaches were used:

### RandomizedSearchCV

Randomized search was applied to:

* Logistic Regression
* Random Forest

For Logistic Regression, the search included different values of `C` and the `liblinear` solver.

For Random Forest, the search included:

* `n_estimators`
* `max_depth`
* `min_samples_split`
* `min_samples_leaf`

### GridSearchCV

Grid search was subsequently applied to Logistic Regression.

The best parameters found were:

```python
{
    "C": 0.20433597178569418,
    "solver": "liblinear"
}
```

The tuned Logistic Regression model achieved a test accuracy of:

**88.52%**

## Final Model Performance

The tuned Logistic Regression model produced the following classification report on the test set:

| Class                | Precision | Recall | F1-score |
| -------------------- | --------: | -----: | -------: |
| 0                    |      0.89 |   0.86 |     0.88 |
| 1                    |      0.88 |   0.91 |     0.89 |
| **Overall Accuracy** |           |        | **0.89** |

The test set contained **61 samples**.

### Cross-Validation

The final Logistic Regression configuration was evaluated using 5-fold cross-validation.

| Metric    | Mean Score |
| --------- | ---------: |
| Accuracy  |     84.47% |
| Precision |     82.08% |
| Recall    |     92.12% |
| F1-score  |     86.73% |

The relatively high recall indicates that the model identified a large proportion of the positive heart-disease cases in the cross-validation experiments.

## Feature Importance

The project also analyzes the coefficients of the Logistic Regression model to examine the relative contribution of the input features.

```python
feature_dict = dict(zip(df.columns, clf.coef_[0]))
```

The coefficients are visualized to help understand which features have stronger positive or negative relationships with the model's predictions.

## Project Structure

```text
heart-disease-project/
│
├── heart-disease.csv
├── end-to-end-heart-disease-classification.ipynb
├── README.md
└── ...
```

## Installation

Clone the repository:

```bash
git clone <your-repository-url>
cd heart-disease-project
```

Create a virtual environment:

```bash
python -m venv env
```

Activate it on Linux/macOS:

```bash
source env/bin/activate
```

Install the required libraries:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

Start Jupyter:

```bash
jupyter notebook
```

Then open:

```text
end-to-end-heart-disease-classification.ipynb
```

## Workflow

```text
Raw Data
   ↓
Exploratory Data Analysis
   ↓
Feature Analysis
   ↓
Train/Test Split
   ↓
Baseline Models
   ├── Logistic Regression
   ├── KNN
   └── Random Forest
   ↓
Hyperparameter Tuning
   ├── RandomizedSearchCV
   └── GridSearchCV
   ↓
Final Logistic Regression
   ↓
Model Evaluation
   ├── Accuracy
   ├── Precision
   ├── Recall
   ├── F1-score
   ├── Confusion Matrix
   └── ROC Curve
   ↓
5-Fold Cross-Validation
   ↓
Feature Importance
```

## Limitations

* The dataset contains only 303 samples.
* The model is trained and evaluated on a relatively small dataset.
* The notebook uses a single train/test split for the main test-set evaluation.
* The project does not implement a production deployment pipeline.
* The model should not be interpreted as a clinically validated diagnostic tool.
* The 95% accuracy target was not reached; the tuned Logistic Regression model achieved **88.52%** test accuracy.

## Future Improvements

Potential improvements include:

* Feature scaling and preprocessing pipelines
* More systematic feature engineering
* Stratified train/test splitting
* Larger and more diverse datasets
* Additional classification algorithms
* More extensive hyperparameter optimization
* Calibration of predicted probabilities
* External validation on an independent dataset
* Model deployment through an API or web application

## References

* [Scikit-learn Documentation](https://scikit-learn.org/stable/?utm_source=chatgpt.com)
* [Scikit-learn Model Selection Documentation](https://scikit-learn.org/stable/model_selection.html?utm_source=chatgpt.com)
* [Scikit-learn Metrics Documentation](https://scikit-learn.org/stable/modules/model_evaluation.html?utm_source=chatgpt.com)
