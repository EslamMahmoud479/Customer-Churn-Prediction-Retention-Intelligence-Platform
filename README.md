# Customer Churn Prediction & Retention Intelligence Platform

A machine-learning project that analyzes telecom customer data and
predicts the likelihood of customer churn. The project explores customer
behavior, prepares the data for modeling, compares classification
approaches, and evaluates a final model intended to help prioritize
customer-retention efforts.

## Table of Contents

-   [Project Overview](#project-overview)
-   [Problem Statement](#problem-statement)
-   [Objectives](#objectives)
-   [Dataset](#dataset)
-   [Team and Responsibilities](#team-and-responsibilities)
-   [Project Workflow](#project-workflow)
-   [Exploratory Data Analysis](#exploratory-data-analysis)
-   [Preprocessing](#preprocessing)
-   [Modeling and Evaluation](#modeling-and-evaluation)
-   [Key Results](#key-results)
-   [Technologies](#technologies)
-   [Repository Structure](#repository-structure)
-   [How to Run](#how-to-run)
-   [Limitations and Notes](#limitations-and-notes)
-   [Team](#team)

## Project Overview

Customer churn occurs when a customer stops using a company's services.
In telecommunications, churn can affect recurring revenue and increase
customer-acquisition costs. This project uses historical customer,
billing, usage, service, subscription, device, and profile information
to identify patterns associated with churn and build a binary
classification model.

The target variable is `Churn`:

-   `1`: customer churned (`Yes`)
-   `0`: customer did not churn (`No`)

The project is an analytical and machine-learning prototype. It is not
presented as a live production system or an automated retention-campaign
platform.

## Problem Statement

Telecom providers need to understand which customers are more likely to
leave their services. The project investigates whether customer
attributes and service-usage patterns contain useful signals for churn
prediction, and whether a machine-learning model can rank customers by
estimated churn risk to support retention planning.

## Objectives

-   Explore the dataset and study relationships between customer
    characteristics and churn.
-   Divide EDA into five feature groups and consolidate the analyses.
-   Identify missing values, hidden missing codes, invalid values,
    outliers, and redundant features.
-   Prepare a cleaned dataset and engineer useful features.
-   Compare classification algorithms and class-imbalance strategies.
-   Select a model and decision threshold using validation data.
-   Evaluate the selected approach on a held-out test set.
-   Document the workflow, findings, and limitations.

## Dataset

The project uses the **Cell2Cell customer churn dataset**, supplied as
`cell2celltrain.csv`.

The raw dataset contains:

-   **51,047 customer records**
-   **58 columns**, including the target column `Churn`
-   An overall churn rate of approximately **28.8%**

The preprocessing notebook produces `churn_preprocessed.csv`. According
to that notebook's final summary, the resulting dataset contains
**51,045 rows and 51 columns**: 50 input features and the `Churn`
target, with no remaining missing values in the retained columns.

> The raw CSV is not embedded in this README. Place the dataset file in
> the project data directory (or the same working directory as the
> notebooks, depending on how the notebook paths are configured) before
> running the workflow. Confirm that you have the right to use and
> redistribute the dataset before publishing it.

## Team and Responsibilities

The EDA work was divided into five feature groups. Each member also
performed an individual preprocessing and modeling workflow. The team
compared the resulting approaches and selected the strongest overall
result.

  --------------------------------------------------------------------------
  Member            Team member       EDA feature group Focus
  ----------------- ----------------- ----------------- --------------------
  1                 Mohannad Mohamed  Financial &       Revenue, recurring
                    Ali               Customer Value    charges, overage,
                                                        credit and
                                                        customer-value
                                                        attributes

  2                 Mariam Emad       Usage & Call      Call volumes,
                    Beshara           Behavior          minutes of use,
                                                        roaming, and usage
                                                        changes

  3                 Khaled Ahmed      Service Quality & Dropped/blocked
                    Fouad             Customer Care     calls, customer
                                                        care, retention
                                                        activity, and
                                                        engagement
                                                        indicators

  4                 Islam Mahmoud Ali Subscription &    Tenure,
                                      Handset           subscriptions,
                                                        handset ownership,
                                                        and device
                                                        characteristics

  5                 Ahmed El-Sayed    Customer Profile  Household/customer
                    Ali               & Marketing       profile, geographic
                                                        attributes, and
                                                        marketing response
  --------------------------------------------------------------------------

### Important feature consideration

Retention-related variables such as `RetentionCalls`,
`RetentionOffersAccepted`, and `MadeCallToRetentionTeam` require careful
review. Their availability and timestamp relative to the prediction
point must be verified before using them in a real predictive workflow,
because post-intervention information can cause data leakage.

## Project Workflow

1.  **Exploratory Data Analysis:** Each member analyzes the assigned
    feature group and its relationship with `Churn`.
2.  **EDA consolidation:** The separate analyses are brought together in
    the main EDA notebook.
3.  **Individual preprocessing:** Each member independently explores
    preprocessing decisions.
4.  **Individual modeling:** Each member independently compares
    candidate models and experiments.
5.  **Team comparison:** The team compares the resulting approaches and
    selects the strongest overall workflow.
6.  **Final evaluation:** The selected model is assessed using
    validation and test data.
7.  **Documentation:** The project workflow, results, and limitations
    are documented.

The project work started on **1 December**.

## Exploratory Data Analysis

The consolidated EDA investigates the five assigned feature groups:

-   Financial & Customer Value
-   Usage & Call Behavior
-   Service Quality & Customer Care
-   Subscription & Handset
-   Customer Profile & Marketing

The analyses examine distributions, missingness, category frequencies,
relationships with churn, correlations or associations between features,
and potential data-quality issues. EDA findings are used to inform
preprocessing decisions; an observed association does not by itself
establish causation.

## Preprocessing

The preprocessing notebook documents the following steps:

-   Inspecting missing values and hidden missing-value codes.
-   Creating missingness and usage flags before imputation.
-   Correcting impossible values, including negative equipment-age
    values and negative charges.
-   Removing identified erroneous records.
-   Filling selected numeric missing values using median-based
    approaches and handling selected percentage-change fields.
-   Engineering features such as tenure groups, old-equipment
    indicators, handsets per year of service, and customer-care
    interaction flags.
-   Encoding selected binary and categorical variables.
-   Removing identifier, high-cardinality, redundant, or weak
    categorical columns based on the notebook's analysis.
-   Applying `log1p` to selected right-skewed usage and call variables.
-   Saving the processed dataset as `churn_preprocessed.csv`.

The notebook's final summary reports a change from **51,047 rows and 58
columns** to **51,045 rows and 51 columns**, including the target.

**Reproducibility note:** The preprocessing notebook's summary notes
that some imputation medians are calculated on the full dataset. For a
strict production-grade evaluation, all learned preprocessing statistics
should be fitted using training data only and then applied to validation
and test data. This should be reviewed before treating the reported
evaluation as a fully leakage-controlled deployment estimate.

## Modeling and Evaluation

The modeling notebook uses `churn_preprocessed.csv` and follows a
stratified split:

-   **60% training**
-   **20% validation**
-   **20% test**

`RobustScaler` is fitted on the training set only. Validation is used
for model and decision-threshold selection, while the test set is
reserved for final evaluation.

The notebook compares multiple classification algorithms and
imbalance-handling approaches, including class weighting, SMOTE,
undersampling, and balanced bagging. It also performs threshold
selection, model tuning, and an ensemble comparison.

### Evaluation metrics

-   **F1-score (Churn class):** balances precision and recall for churn
    detection.
-   **Precision:** among customers predicted to churn, the proportion
    who actually churned.
-   **Recall:** among customers who churned, the proportion detected by
    the model.
-   **Macro F1:** treats both classes equally by averaging their
    class-level F1-scores.
-   **ROC-AUC:** measures the model's ability to rank churned customers
    above non-churned customers across thresholds.
-   **PR-AUC / Average Precision:** summarizes the precision-recall
    trade-off, particularly useful with an imbalanced target.

## Key Results

According to the modeling notebook, the final candidate is an ensemble
combining a tuned **HistGradientBoosting** model and **EasyEnsemble**.

  Metric             Validation    Test
  ---------------- ------------ -------
  Churn-class F1          0.505   0.498
  Precision                 ---   0.369
  Recall                    ---   0.766
  Macro F1                  ---   0.549
  ROC-AUC                   ---   0.676

The selected decision threshold reported by the notebook is
approximately **0.404**.

### Interpretation

-   The model detects approximately **76.6%** of churners on the test
    set (recall 0.766).
-   Precision is approximately **36.9%**, meaning many customers flagged
    by the model do not churn.
-   The highest-risk 10% segment has a reported churn rate of **54.5%**,
    compared with the overall rate of approximately 28.8%.
-   The top 20% highest-risk customers contain approximately **33% of
    all churners** in the reported analysis.

These results suggest the model may be more useful for **ranking and
prioritizing customers for further review** than for making definitive
decisions about individual customers. The appropriate operating
threshold depends on outreach capacity, intervention cost, and the
business value of retaining a customer.

## Technologies

The notebooks use the following tools and libraries:

-   Python
-   Pandas
-   NumPy
-   Matplotlib
-   Seaborn
-   Scikit-learn
-   Jupyter Notebook

The exact installed package versions should be recorded in a
`requirements.txt` file for reproducibility.

## Repository Structure

A suggested repository layout is:

``` text
Customer-Churn-Intelligence/
│
├── data/
│   ├── cell2celltrain.csv
│   └── churn_preprocessed.csv
│
├── notebooks/
│   ├── Main_Notebook.ipynb
│   ├── preprocessing.ipynb
│   └── modeling.ipynb
│
├── documentation/
│   ├── Project_Planning.docx
│   ├── Stakeholder_Analysis.docx
│   ├── Database_Design.docx
│   └── UI_UX_Design.docx
│
├── requirements.txt
└── README.md
```

This is a recommended organization. Adjust the names and folders to
match the actual GitHub repository. Do not commit generated files or
customer data unless permitted by the dataset's license and the team's
data-handling requirements.

## How to Run

1.  Clone or download the repository.
2.  Install the required Python libraries.
3.  Place `cell2celltrain.csv` in the location expected by the
    preprocessing notebook.
4.  Run `preprocessing.ipynb` from top to bottom to generate
    `churn_preprocessed.csv`.
5.  Ensure the generated CSV is in the location expected by
    `modeling.ipynb`.
6.  Run `modeling.ipynb` from top to bottom.
7.  Open `Main_Notebook.ipynb` to review the consolidated EDA.

Example environment setup:

``` bash
python -m venv .venv
```

Activate the environment, then install dependencies:

``` bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn jupyter
```

The notebooks may use additional libraries depending on the final code.
Verify imports and create a pinned `requirements.txt` from the actual
working environment before release.

## Limitations and Notes

-   The target is imbalanced: approximately 28.8% of records are churn
    cases.
-   Predictive performance is moderate; the model should not be
    described as perfectly accurate.
-   Precision-recall trade-offs affect how many customers would be
    contacted.
-   Retention-related variables need a prediction-time leakage review.
-   The preprocessing notebook notes that some imputation values are
    calculated before the train/validation/test split; this should be
    corrected for a strict leakage-safe pipeline.
-   The notebook evaluation is based on a historical dataset and does
    not establish performance on current customers or future telecom
    environments.
-   No live production deployment, CRM integration, or automated
    retention campaign is claimed by this README.

## Team

**Customer Churn Prediction & Retention Intelligence Platform**

-   Mohannad Mohamed Ali
-   Mariam Emad Beshara
-   Khaled Ahmed Fouad
-   Islam Mahmoud Ali
-   Ahmed El-Sayed Ali

------------------------------------------------------------------------

*This README describes the workflow and results recorded in the project
notebooks. Update it whenever the final code, dataset version, selected
model, or submission scope changes.*
