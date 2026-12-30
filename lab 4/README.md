# Lab 4: Multiple Linear Regression

## Student Information

| Field | Details |
|---|---|
| Name | |
| Roll Number | |
| Course | |
| Subject | |
| Lab Number | 4 |
| Date of Submission | |

## Objective

To build a multiple linear regression model that estimates house price using two independent variables, area and number of bedrooms, by calculating the regression coefficients with the normal equation.

## Tools Required

- Python 3
- Jupyter Notebook
- NumPy

## Theory

Multiple linear regression models the relationship between one dependent variable and two or more independent variables. For this experiment:

- \(y\) is house price.
- \(x_1\) is area.
- \(x_2\) is number of bedrooms.
- \(b_0\) is the intercept.
- \(b_1\) and \(b_2\) are the regression coefficients.

The model is:

\[
y = b_0 + b_1x_1 + b_2x_2
\]

In matrix form, the coefficients can be calculated using the normal equation:

\[
\boldsymbol{\beta} = (X^T X)^{-1}X^T y
\]

The design matrix \(X\) includes a column of ones for the intercept. In the program, `numpy.linalg.solve` solves the equivalent system \(X^T X\boldsymbol{\beta}=X^T y\) without explicitly calculating the matrix inverse.

## Dataset

The sample contains eight observations. The units for area and price are not specified in the notebook.

| Observation | Area | Bedrooms | Price |
|---:|---:|---:|---:|
| 1 | 1.0 | 2 | 200 |
| 2 | 1.5 | 3 | 250 |
| 3 | 2.0 | 3 | 280 |
| 4 | 2.5 | 4 | 320 |
| 5 | 3.0 | 4 | 350 |
| 6 | 3.5 | 5 | 400 |
| 7 | 4.0 | 5 | 430 |
| 8 | 4.5 | 6 | 480 |

## Procedure

1. Import NumPy.
2. Store area, bedroom count, and price values in row-aligned arrays.
3. Create the design matrix by adding a column of ones for the intercept.
4. Compute the coefficients by solving the normal-equation system.
5. Assign the coefficients to the intercept and feature terms.
6. Display the resulting regression equation.

## Program

```python
import numpy as np

area = [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5]
beds = [2, 3, 3, 4, 4, 5, 5, 6]
y = np.array([200, 250, 280, 320, 350, 400, 430, 480])

n = len(y)
x = np.column_stack((np.ones(n), area, beds))
beta = np.linalg.solve(x.T @ x, x.T @ y)
b0, b1, b2 = beta

print(f"price = {b0:.2f} + ({b1:.2f} * area) + ({b2:.2f} * beds)")
```

## Results and Observations

The fitted coefficients are:

| Coefficient | Value |
|---|---:|
| Intercept \(b_0\) | 105.25 |
| Area coefficient \(b_1\) | 58.00 |
| Bedroom coefficient \(b_2\) | 18.50 |

The resulting regression equation is:

\[
\text{Price} = 105.25 + 58.00(\text{Area}) + 18.50(\text{Bedrooms})
\]

For this fitted model, holding the other predictor constant:

- A one-unit increase in area corresponds to an estimated increase of 58.00 price units.
- One additional bedroom corresponds to an estimated increase of 18.50 price units.

These are model associations in the supplied sample; the units are unspecified, and the coefficients should not be interpreted as proof of causation.

| Observation | Actual Price | Predicted Price |
|---:|---:|---:|
| 1 | 200 | 200.25 |
| 2 | 250 | 247.75 |
| 3 | 280 | 276.75 |
| 4 | 320 | 324.25 |
| 5 | 350 | 353.25 |
| 6 | 400 | 400.75 |
| 7 | 430 | 429.75 |
| 8 | 480 | 477.25 |

The mean absolute error on these same eight observations is 2.125 price units, and the in-sample \(R^2\) is approximately 0.9992. These are training-data measurements, not estimates of performance on new houses.

## Conclusion

The multiple linear regression model was successfully fitted using area and number of bedrooms as predictors of price. The estimated equation is:

\[
\text{Price} = 105.25 + 58.00(\text{Area}) + 18.50(\text{Bedrooms})
\]

The predictions are close to the observed prices for the eight supplied examples. The results demonstrate how multiple linear regression can model the combined relationship of multiple numerical features with a target value. Since the sample is small and the measurement units are not provided, the fitted model should be treated as an exercise result rather than a reliable pricing tool.

## Precautions and Limitations

- Keep each area's, bedroom's, and price's values aligned by observation.
- Use lists or arrays (`[]`) for ordered observations. Sets (`{}`) are unordered and remove duplicate values, so they are not appropriate for these data vectors.
- Ensure that the design matrix has one row per observation and one column per model term.
- The normal equation requires \(X^T X\) to be invertible; for larger or poorly conditioned problems, a least-squares solver such as `numpy.linalg.lstsq` is generally preferable.
- Evaluate model performance on separate data before using it for prediction.

## Viva Questions

1. What is multiple linear regression?
2. What are the dependent and independent variables in this experiment?
3. What does the intercept represent?
4. What is the purpose of the column of ones in the design matrix?
5. What is the normal equation?
6. Why should ordered lists or arrays be used for observations instead of sets?
7. What does \(R^2\) measure?
8. Why does a high training \(R^2\) not guarantee good predictions on unseen data?
