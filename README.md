# King County House Price Prediction

Coursework for CISC7204 Data Science and Data Visualization, Class B, Assignment 01 (Module 6 Final Project).

Author: MC642401 HUANG LINJIE

## Problem

A real estate investment trust wants to invest in residential property and needs a defensible way to estimate market price. The task is to predict the sale price of a house from its attributes and to compare how much explanatory power simple, multiple, and polynomial linear models provide.

## Data source and usage

King County house sales covering May 2014 to May 2015, 21,613 records and 21 columns. The dataset was published on Kaggle as House Sales in King County, USA (harlfoxem) and is loaded in the notebook from the course lab data URL, so no copy of the raw file is redistributed here. Variables include price, bedrooms, bathrooms, living area, lot size, floors, waterfront, view, condition, grade, above-ground and basement area, year built, year renovated, latitude, longitude, and neighbouring-area size variables.

The notebook follows the lab template provided by IBM Skills Network for the course. The original template copyright notice is retained inside the notebook, and the authored analytical answers are the student's own.

## Methods

The notebook works through four stages in Python with pandas, NumPy, Matplotlib, Seaborn, and scikit-learn.

1. Data preparation: inspect dtypes and descriptive statistics, replace missing bedrooms (13 rows) and bathrooms (10 rows) with the column mean, and check the resulting counts.
2. Exploratory analysis: box plots of price by waterfront and by floors, a regression plot of price against above-ground area, and a correlation ranking of all numeric features against price.
3. Model building: simple linear regression on living area, multiple linear regression on 11 selected features, and a second-order polynomial transform with standardisation.
4. Evaluation and refinement: an 85/15 train-test split with random seed 1, Ridge regression at alpha 0.1 on the raw features, then Ridge on the polynomial features.

## Key results

| Model | Test R squared |
| --- | --- |
| Simple linear regression, living area only | 0.493 |
| Multiple linear regression, 11 features | 0.658 |
| Polynomial degree 2 with standardisation | 0.751 |
| Ridge, alpha 0.1, raw features | 0.648 |
| Ridge, alpha 0.1, polynomial features | 0.700 |

Adding features and curvature roughly doubles the explained variance compared with living area alone, but about a quarter of price variation remains unexplained.

## Limitation

The evaluation relies on a single random split rather than cross-validation, so the reported R squared values carry split-to-split variance. The target is strongly right-skewed and is modelled in dollars, which lets a small number of expensive sales dominate the fit. Latitude, longitude, and zipcode encode location effects that a linear term cannot capture, and the model says nothing about causal drivers of price.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook king_county_price_model.ipynb
```

Run the cells in order. The data frame is downloaded automatically from the lab URL in the third code cell, so an internet connection is required on the first run.
