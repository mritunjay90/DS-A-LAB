# Lab 3: Correlation and Association

## 1. Student Information

| Field | Details |
|---|---|
| Name | |
| Roll Number | |
| Course | |
| Subject | |
| Lab Number | 3 |
| Experiment Title | Correlation and Association |
| Date of Submission | |

---

## 2. Objective

To analyze relationships between numerical variables using Pearson and Spearman correlation coefficients, and to determine the association between categorical variables using a chi-square test and Cramer's V.

The experiment aims to:

1. Measure the strength and direction of linear correlation.
2. Measure the strength of monotonic correlation.
3. Visualize the relationship between variables using scatter plots and a correlation heatmap.
4. Test whether two categorical variables are independent.
5. Interpret the strength of categorical association.

---

## 3. Required Tools and Libraries

- Python
- Jupyter Notebook
- pandas
- NumPy
- Matplotlib
- seaborn
- SciPy

---

## 4. Dataset Used

### 4.1 Numerical Dataset

| Study_Hours | Marks | Attendance |
|---:|---:|---:|
| 1 | 35 | 65 |
| 2 | 40 | 70 |
| 3 | 45 | 75 |
| 4 | 50 | 72 |
| 5 | 55 | 80 |
| 6 | 65 | 85 |
| 7 | 70 | 88 |
| 8 | 75 | 90 |
| 9 | 85 | 95 |
| 10 | 90 | 98 |

The dataset contains 10 observations and three numerical variables:

- **Study_Hours:** Time spent studying
- **Marks:** Marks obtained
- **Attendance:** Attendance percentage

### 4.2 Categorical Dataset

The dataset contains two categorical variables:

- **Gender:** Male or Female
- **Preference:** Product Preference A or B

---

## 5. Theory

### 5.1 Pearson Correlation

Pearson correlation measures the strength and direction of a linear relationship between two numerical variables.

\[
r=\frac{\sum(x_i-\bar{x})(y_i-\bar{y})}
{\sqrt{\sum(x_i-\bar{x})^2\sum(y_i-\bar{y})^2}}
\]

The value of \(r\) lies from -1 to +1:

- \(r = +1\): Perfect positive linear correlation
- \(r = -1\): Perfect negative linear correlation
- \(r = 0\): No linear correlation

### 5.2 Spearman Correlation

Spearman rank correlation measures the strength and direction of a monotonic relationship. It is based on the ranks of the observations instead of their actual values.

### 5.3 Chi-square Test of Independence

The chi-square test checks whether two categorical variables are independent.

\[
\chi^2=\sum\frac{(O-E)^2}{E}
\]

Where:

- \(O\) = observed frequency
- \(E\) = expected frequency

Hypotheses:

- \(H_0\): Gender and preference are independent.
- \(H_1\): Gender and preference are associated.

If \(p < 0.05\), the null hypothesis is rejected at the 5% significance level.

### 5.4 Cramer's V

Cramer's V measures the strength of association between categorical variables:

\[
V=\sqrt{\frac{\chi^2}{n(k-1)}}
\]

Where \(n\) is the total number of observations and \(k\) is the smaller of the number of rows and columns.

Cramer's V ranges from 0 to 1:

- 0: No association
- 0.1: Small association
- 0.3: Moderate association
- 0.5 or above: Strong association

---

## 6. Procedure

1. Import the required Python libraries.
2. Create the numerical dataset using a pandas DataFrame.
3. Display the dataset shape, data types, and descriptive statistics.
4. Plot regression graphs for:
   - Study hours versus marks
   - Attendance versus marks
5. Calculate Pearson and Spearman correlation coefficients.
6. Generate a Pearson correlation matrix and heatmap.
7. Create a categorical dataset for gender and product preference.
8. Construct the observed frequency contingency table.
9. Apply the chi-square test of independence.
10. Calculate Cramer's V.
11. Visualize preference proportions by gender.
12. Interpret all results.

---

## 7. Program / Implementation

### 7.1 Numerical Dataset and Statistical Summary

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr

df = pd.DataFrame({
    "Study_Hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Marks": [35, 40, 45, 50, 55, 65, 70, 75, 85, 90],
    "Attendance": [65, 70, 75, 72, 80, 85, 88, 90, 95, 98]
})

print(df.shape)
print(df.info())
print(df.describe())
```

### 7.2 Correlation Visualization

```python
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

sns.regplot(
    data=df, x="Study_Hours", y="Marks", ax=axes[0]
)
axes[0].set_title("Study hours vs marks")

sns.regplot(
    data=df, x="Attendance", y="Marks", ax=axes[1]
)
axes[1].set_title("Attendance vs marks")

plt.tight_layout()
plt.show()
```

### 7.3 Pearson and Spearman Correlation

```python
pairs = [
    ("Study_Hours", "Marks"),
    ("Attendance", "Marks")
]

for x, y in pairs:
    r, p_r = pearsonr(df[x], df[y])
    rho, p_s = spearmanr(df[x], df[y])

    print(f"{x} vs {y}")
    print(f"Pearson r = {r:.3f}, p = {p_r:.2g}")
    print(f"Spearman rho = {rho:.3f}, p = {p_s:.2g}")
```

### 7.4 Correlation Heatmap

```python
corr = df.corr(method="pearson")

print(corr.round(3))
sns.heatmap(
    corr,
    annot=True,
    fmt=".4f",
    vmin=-1,
    vmax=1,
    cmap="coolwarm"
)
plt.title("Pearson correlation matrix")
plt.tight_layout()
plt.show()
```

### 7.5 Chi-square Test and Cramer's V

```python
from scipy.stats import chi2_contingency

df_cat = pd.DataFrame({
    "Gender": ["Male"] * 50 + ["Female"] * 50,
    "Preference": (
        ["A"] * 30 + ["B"] * 20 +
        ["A"] * 15 + ["B"] * 35
    )
})

observed = pd.crosstab(
    df_cat["Gender"],
    df_cat["Preference"]
)

print(observed)
print(observed.div(observed.sum(axis=1), axis=0))

chi2, p, dof, expected = chi2_contingency(
    observed, correction=False
)

print(f"chi2 = {chi2:.3f}")
print(f"Degrees of freedom = {dof}")
print(f"p = {p:.4f}")
print("Expected frequencies:")
print(expected)

n = observed.to_numpy().sum()
k = min(observed.shape)
v = np.sqrt(chi2 / (n * (k - 1)))

print(f"Cramer's V = {v:.3f}")
```

---

## 8. Observations and Results

### 8.1 Numerical Dataset Summary

The dataset has 10 rows and 3 columns.

| Variable | Mean | Minimum | Maximum |
|---|---:|---:|---:|
| Study_Hours | 5.50 | 1 | 10 |
| Marks | 61.00 | 35 | 90 |
| Attendance | 81.80 | 65 | 98 |

### 8.2 Pearson and Spearman Results

| Variable Pair | Pearson r | Pearson p-value | Spearman rho | Spearman p-value |
|---|---:|---:|---:|---:|
| Study_Hours vs Marks | 0.996 | 1 x 10^-9 | 1.000 | 6.6 x 10^-64 |
| Attendance vs Marks | 0.988 | 8.6 x 10^-8 | 0.988 | 9.3 x 10^-8 |

**Interpretation:**

- Study hours and marks have an almost perfect positive correlation.
- Attendance and marks have a very strong positive correlation.
- The p-values are much smaller than 0.05, so both correlations are statistically significant.

### 8.3 Pearson Correlation Matrix

|  | Study_Hours | Marks | Attendance |
|---|---:|---:|---:|
| Study_Hours | 1.000 | 0.996 | 0.987 |
| Marks | 0.996 | 1.000 | 0.988 |
| Attendance | 0.987 | 0.988 | 1.000 |

### 8.4 Contingency Table

| Gender | Preference A | Preference B |
|---|---:|---:|
| Male | 30 | 20 |
| Female | 15 | 35 |

Proportion by gender:

| Gender | Preference A | Preference B |
|---|---:|---:|
| Male | 60% | 40% |
| Female | 30% | 70% |

### 8.5 Chi-square Test and Cramer's V

| Measure | Result |
|---|---:|
| Chi-square statistic | 9.091 |
| Degrees of freedom | 1 |
| p-value | 0.0026 |
| Cramer's V | 0.302 |

**Expected frequencies:**

|  | Preference A | Preference B |
|---|---:|---:|
| Male | 22.5 | 27.5 |
| Female | 22.5 | 27.5 |

**Interpretation:**

- Since \(p = 0.0026 < 0.05\), reject \(H_0\).
- Gender and product preference are statistically associated.
- Cramer's V = 0.302 indicates a moderate association.
- Preference is more often A among males and B among females in the sample.

---

## 9. Inferences

1. Study hours and marks are strongly positively related.
2. Attendance and marks are strongly positively related.
3. Increases in study hours and attendance are associated with increases in marks.
4. The chi-square test shows that gender and preference are not independent.
5. The difference in preference proportions is significant and moderate in strength.

---

## 10. Conclusion

The numerical variables were successfully analyzed using Pearson and Spearman correlation methods. Study hours showed a Pearson correlation of 0.996 with marks, while attendance showed a Pearson correlation of 0.988 with marks. Both relationships were positive and statistically significant.

The categorical variables were also analyzed using the chi-square test of independence. The test gave \(\chi^2 = 9.091\), \(df = 1\), and \(p = 0.0026\). Because the p-value was less than 0.05, gender and product preference were found to be associated. Cramer's V was 0.302, indicating a moderate association.

Thus, correlation and association methods can be used effectively to identify and quantify relationships in numerical and categorical data.

---

## 11. Precautions

- Verify that all data values have the correct data type.
- Remove missing values before correlation analysis when appropriate.
- Use Pearson correlation only for suitable numerical and approximately linear relationships.
- Use Spearman correlation for monotonic relationships or ranked data.
- Ensure all expected frequencies are adequate before interpreting a chi-square test.
- Interpret p-values together with effect size, such as Cramer's V.
- Do not infer causation only from correlation or association.

---

## 12. VIVA Questions

1. What is correlation?
2. What is the difference between correlation and causation?
3. What does a Pearson coefficient of +1 indicate?
4. When should Spearman correlation be used?
5. What is a contingency table?
6. What are the null and alternative hypotheses in a chi-square test of independence?
7. What does a p-value less than 0.05 mean?
8. What is Cramer's V used for?
9. What is the range of Pearson correlation?
10. What is an observed frequency?
