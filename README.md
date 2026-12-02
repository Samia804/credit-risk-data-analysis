# Credit Risk Data Analysis

How much can individual applicant characteristics tell us about repayment difficulties? In this machine learning coursework project, I cleaned 21,525 loan-applicant records and examined how age, employment duration, income, and other recorded features related to the dataset’s binary `debt` indicator.

[Explore the analysis notebook](credit_risk_analysis.ipynb)

## Preparing the data

The dataset contained 13 columns. The same 2,174 applicants had missing values for both income and employment duration. I filled each field using its median among applicants with the same education level and income type. This let me retain those records while accounting for differences between groups.

I standardized capitalization in education labels, inspected unusual values, and excluded records with a recorded age of zero or the gender code `XNA`. Some corrections depended on assumptions. For example, I treated a recorded child count of 20 as a likely typo for 2. The original records would be needed to verify that choice.

## What I found

I used histograms to inspect feature distributions and Pearson correlations to examine each numeric feature’s linear association with `debt`.

| Applicant feature | Correlation with debt |
|---|---:|
| Age | −0.070 |
| Employment duration | −0.043 |
| Number of children | +0.025 |
| Total income | −0.013 |

Age had the largest absolute correlation among the numeric features examined, and even that association was weak. The analysis stops at exploration. Assessing whether features jointly predict repayment difficulties would require training a model and evaluating it on held-out records.

## Run the notebook

1. Place the original course dataset, `credit_scoring_pre.csv`, in the same directory as `credit_risk_analysis.ipynb`.
2. Install the Python packages with `python -m pip install jupyterlab pandas matplotlib`.
3. Start Jupyter with `jupyter lab`, open the notebook, and run the cells in order.

**Author** · Samia Din Muhammad
