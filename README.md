# Loan Approval Prediction Pipeline

A machine learning project that predicts loan status using applicant and
loan-related information. The notebook compares three classification
algorithms---Decision Tree, Random Forest, and XGBoost---using a shared
preprocessing pipeline.

## Project Overview

The project uses a dataset containing **45,000 records** and 14 columns.
The target column is `loan_status`; the remaining columns are used as
input features.

The workflow includes: - Loading and exploring the loan dataset. -
Separating features and target. - Identifying numerical and categorical
columns. - Building preprocessing pipelines for both data types. -
Splitting the data into training and testing sets. - Training and
evaluating three classification models. - Comparing model accuracy and
reviewing class-wise performance.

## Dataset

The notebook expects a CSV file named `loan_data.csv` in the working
directory.

The dataset contains these columns:

  Column                             Description inferred from column name
  ---------------------------------- ---------------------------------------
  `person_age`                       Applicant age
  `person_gender`                    Applicant gender
  `person_education`                 Education category
  `person_income`                    Applicant income
  `person_emp_exp`                   Employment experience
  `person_home_ownership`            Home ownership category
  `loan_amnt`                        Requested loan amount
  `loan_intent`                      Loan purpose/category
  `loan_int_rate`                    Loan interest rate
  `loan_percent_income`              Loan amount as a proportion of income
  `cb_person_cred_hist_length`       Credit history length
  `credit_score`                     Credit score
  `previous_loan_defaults_on_file`   Previous default indicator
  `loan_status`                      Target variable

The notebook's data inspection shows 45,000 rows and no null values in
the supplied dataset.

## Preprocessing

The notebook uses a `ColumnTransformer` to apply different
transformations to numerical and categorical features.

### Numerical features

-   `SimpleImputer(strategy="median")` is configured in a numerical
    pipeline.

### Categorical features

-   `SimpleImputer(strategy="most_frequent")` is configured.
-   `OneHotEncoder(handle_unknown="ignore")` converts categorical values
    into encoded features and handles categories not seen during
    training.

These preprocessing steps are included in each model's `Pipeline`, so
transformations are fitted on the training data and applied consistently
to the test data. Although imputers are configured, the inspected
dataset contains no missing values, so the notebook does not demonstrate
actual missing-value replacement.

## Train-Test Split

The data is split using `train_test_split`: - Training set: 80% (36,000
records) - Test set: 20% (9,000 records) - `random_state=42`

## Models and Results

All three classifiers use the same preprocessing pipeline.

  ----------------------------------------------------------------------------
  Model                 Configuration in notebook                Test accuracy
  --------------------- ------------------------- ----------------------------
  Decision Tree         `max_depth=5`,                              **91.07%**
                        `random_state=42`         

  Random Forest         `n_estimators=200`,                         **92.32%**
                        `max_depth=10`,           
                        `random_state=42`         

  XGBoost               `n_estimators=200`,                         **93.42%**
                        `learning_rate=0.1`,      
                        `max_depth=6`,            
                        `random_state=42`,        
                        `eval_metric="logloss"`   
  ----------------------------------------------------------------------------

**Best accuracy:** XGBoost, with 93.42% test accuracy.

### Class-wise evaluation

The Random Forest classification report shows:

  Class     Precision   Recall   F1-score   Support
  ------- ----------- -------- ---------- ---------
  0              0.93     0.98       0.95     6,990
  1              0.91     0.73       0.81     2,010

The recall for class `1` is **0.73**. This is lower than the recall for
class `0` (0.98), indicating that overall accuracy alone does not
describe performance equally well across both classes.

> The notebook reports class labels as `0` and `1`; it does not define
> their business meaning. Confirm the dataset's label mapping before
> describing either class as "approved" or "rejected."

## Technologies Used

-   Python
-   pandas
-   NumPy
-   scikit-learn
-   XGBoost
-   Matplotlib

## Project Files

``` text
Loan-Approval-Prediction/
├── loan_data.csv
├── file.ipynb
└── README.md
```

The CSV file is an input required by the notebook. Add it to the project
directory before running the notebook.

## How to Run

1.  Clone or download this repository.

2.  Place `loan_data.csv` in the project directory.

3.  Install the required packages:

    ``` bash
    pip install pandas numpy scikit-learn xgboost matplotlib jupyter
    ```

4.  Launch Jupyter Notebook:

    ``` bash
    jupyter notebook
    ```

5.  Open `file.ipynb` and run the cells from top to bottom.

## Notes and Limitations

-   The reported scores are from the notebook's single 80/20 train-test
    split with `random_state=42`.
-   Accuracy is the metric used to compare the three models in the
    notebook.
-   The Random Forest classification report highlights a class-wise
    recall difference; additional evaluation (such as precision-recall
    analysis and threshold tuning) could provide a more complete
    assessment.
-   The notebook displays a confusion matrix for the Random Forest
    model.
-   Results may vary if the dataset, preprocessing, package versions, or
    split settings change.
