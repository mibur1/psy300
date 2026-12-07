---
short_title: GAMs
kernelspec:
  name: python3
  display_name: Python 3
---
# ➕ Generalized Additive Models

Generalized Additive Models (GAMs) extend linear models by allowing **non-linear relationships** between each predictor and the outcome. Instead of the linear model

$$ y = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_p x_p + \epsilon $$

a GAM can be written as

$$ y = \beta_0 + f_1(x_1) + f_2(x_2) + \dots + f_p(x_p) + \epsilon = \beta_0 + \sum_{j=1}^{p} f_j(x_j) + \epsilon $$

Each linear term $\beta_j x_j$ is replaced by a flexible function $f_j(x_j)$. In the previous session on flexible regression models, we used such functions to predict $y$ from a single predictor $x$. GAMs combine several of them, one for each predictor, and add up their contributions.

The functions $f_j$ can be built from any of the basis functions you know from the previous session: usually splines, but also polynomials or step functions. Different predictors can use different functions, and some can simply stay linear. For a categorical predictor, $f_j$ is a separate constant for each level, which is exactly what dummy variables do.

The model remains *additive*: the effects of the predictors are simply added up. This makes GAMs easy to interpret, because we can look at each function $f_j$ on its own, while the other predictors are held constant. The price is that a GAM does not model interactions between predictors, unless we add them explicitly.

## Today's data: The Diabetes dataset

For today's practical demonstration, we will work with the `Diabetes` dataset from `scikit-learn`, which you already know from the PCA session. This dataset contains medical information collected from 442 diabetes patients, including:

- Features: 10 baseline measures from the beginning of the study: age, sex, Body Mass Index (BMI), average blood pressure, as well as six blood serum measurements (e.g. cholesterol, blood sugar, etc.). All features are already centered and scaled.
- Target: A quantitative measure of disease progression one year after the baseline measurements were taken.

You can find more information [here](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html).


```{code-cell} ipython3
from sklearn import datasets
from sklearn.model_selection import train_test_split

# Get data
diabetes = datasets.load_diabetes(as_frame=True)
X = diabetes.data
y = diabetes.target

# Split the data into training and test set
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
```

To explore the relationships between each feature and the target, we plot each predictor against the disease progression outcome. These scatter plots with simple linear regressions help us to visually assess whether the relationship between a feature and the target is linear or if we need a more flexible model approach:

```{code-cell} ipython3
:tags: [remove-input]

import matplotlib.pyplot as plt
import seaborn as sns

# Combine into a single DataFrame for easy plotting
df = X.copy()
df['target'] = y

features_to_plot = X.columns

# Set up the plot grid
num_features = len(features_to_plot)
cols = 3
rows = (num_features + cols - 1) // cols

fig, axes = plt.subplots(rows, cols, figsize=(15, 4 * rows))
axes = axes.flatten()

# Plot each feature against the target
for i, col in enumerate(features_to_plot):
    sns.regplot(x=col, y='target', data=df, ax=axes[i], scatter_kws={'s': 10}, line_kws={'color': 'red'})
    axes[i].set_title(f"{col} vs target")

# Hide any unused subplots
for j in range(i + 1, len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.show()
```

Most relationships look roughly linear (or are categorical), but we cannot rule out some curvature. Let's see whether a more flexible model helps.


## GAMs in Python

There are multiple options for implementing GAMs. We will here use `statsmodels`, as you are already familiar with it from the previous sessions. If you need more information than provided in this session, check out the [documentation](https://www.statsmodels.org/dev/gam.html).

Our workflow will be the following:

1. Separate smooth (continuous) and categorical features
2. Create spline basis functions for the continuous features using B-splines
3. Fit the GAM with the smooth terms, the categorical predictors, and an intercept

We leave out `s1` (total cholesterol). It is almost completely determined by the other serum measurements: a linear regression of `s1` on `s2` to `s5` reaches an $R^2$ of 0.98. This makes sense, as total cholesterol is largely the sum of the other cholesterol measures. With flexible functions, such nearly redundant predictors can cancel each other out, and their estimated effects become huge and meaningless (just like the correlated predictors in the regularization session).

```{code-cell} ipython3
import statsmodels.api as sm
from statsmodels.gam.api import GLMGam, BSplines

smooth_features = ['age', 'bmi', 'bp', 's2', 's3', 's4', 's5', 's6']
categorical_features = ['sex']

# Place the outer knots at the range of the full data, so that we can later also
# predict test observations that lie outside the range of the training data
knot_kwds = [dict(lower_bound=X[f].min(), upper_bound=X[f].max()) for f in smooth_features]

# Create smoother for continuous variables
bs = BSplines(
    X_train[smooth_features],
    df=[6]*len(smooth_features), 
    degree=[3]*len(smooth_features),
    knot_kwds=knot_kwds,
    constraints='center'  # center each smooth function around zero (see below)
)

# Fit GAM with the smoother, and sex + intercept as linear terms
gam = GLMGam(y_train, exog=sm.add_constant(X_train[categorical_features]), smoother=bs)
res = gam.fit()

print(res.summary())
```

```{margin}
Remember: B-splines are a series of piecewise polynomial functions that are joined smoothly at certain points called knots.
```

For the B-splines we choose:

- `df=[6]*len(smooth_features)` -> 6 basis functions per feature
- `degree=[3]*len(smooth_features)` -> cubic splines (degree 3)
- `constraints='center'` -> each smooth function has an average of zero over the data. Without such a constraint, we could shift any function up or down and the intercept down or up, without changing the predictions. The constraint removes one parameter, so each feature gets 5 coefficients (e.g. `bmi_s0` to `bmi_s4` in the summary)

The `coef` column shows the estimated coefficients for the intercept, `sex`, and all spline basis functions. `sex` is a categorical predictor, so its function is simply one constant per level, estimated as a normal regression coefficient. The coefficients of the individual basis functions are not interpreted directly. Instead, we look at the function they form together. Due to the additive structure of GAMs, we can plot the effect of each smooth term on its own, while all other predictors are held constant:

```{code-cell} ipython3
fig, ax = plt.subplots(3, 3, figsize=(10, 9))

for i, feature in enumerate(smooth_features):
    res.plot_partial(i, plot_se=True, cpr=True, include_constant=False, ax=ax.flat[i])
    ax.flat[i].set_title(f"Partial Effect: {feature}")

ax.flat[-1].axis("off")  # we only have 8 smooth terms
plt.tight_layout()
```

Each subplot shows the estimated contribution of one predictor to the predictions of the model.

- `plot_se=True` adds a confidence interval for the estimated function. It is narrow where there are many observations and wider towards the edges, where there are only a few
- `cpr=True` adds a component-plus-residual plot (a scatterplot of partial residuals)

Because the functions are centered, a value of 0 means an average contribution to the prediction, and positive or negative values show how much higher or lower the predicted disease progression is compared to this average.

Disease progression clearly increases with `bmi` (slightly more steeply for high values) and with blood pressure (`bp`), and it decreases with `s3` (HDL, the "good" cholesterol). The other functions bend and wiggle a little, but their confidence intervals are wide, so these curves may mostly reflect noise.

## How flexible should a GAM be?

The GAM above is much more flexible than a linear model, and it also has many more parameters: 42 instead of 10. Several choices determine how flexible a GAM is:

- the **number of basis functions** (or knots) per predictor (`df`)
- the **degree** of the polynomial pieces (`degree`)
- the **type of function** for each predictor: a spline, a polynomial, local regression, or simply a linear term
- a **smoothing penalty**, which shrinks the functions towards smoother curves (the `alpha` argument of `GLMGam`)
- whether **interactions** between predictors are added

All of these are hyperparameters, so we choose them with cross-validation, just like the degree of a polynomial or the $\lambda$ of a Ridge model. Here, we use a 5-fold cross-validation on the training data to compare GAMs with different numbers of basis functions (4 is the smallest number for cubic splines) and a linear regression:

```{code-cell} ipython3
import numpy as np
from sklearn.model_selection import KFold
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

def fit_gam(X_fit, y_fit, n_basis, family=None):
    """Fit a GAM with n_basis basis functions for every smooth term."""
    bs = BSplines(X_fit[smooth_features], df=[n_basis]*len(smooth_features), degree=[3]*len(smooth_features),
                  knot_kwds=knot_kwds, constraints='center')
    return GLMGam(y_fit, exog=sm.add_constant(X_fit[categorical_features]), smoother=bs, family=family).fit()

def predict_gam(res, X_new):
    """Predict new observations with a fitted GAM."""
    return res.predict(exog=sm.add_constant(X_new[categorical_features], has_constant="add"),
                       exog_smooth=X_new[smooth_features])

cv = KFold(n_splits=5, shuffle=True, random_state=42)
features = smooth_features + categorical_features
n_basis_values = [4, 5, 6, 7, 8]
cv_mse = {n: [] for n in n_basis_values}
cv_mse_linear = []

for train_idx, val_idx in cv.split(X_train):
    X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
    y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

    for n in n_basis_values:
        res_cv = fit_gam(X_tr, y_tr, n)
        cv_mse[n].append(mean_squared_error(y_val, predict_gam(res_cv, X_val)))

    lr = LinearRegression().fit(X_tr[features], y_tr)
    cv_mse_linear.append(mean_squared_error(y_val, lr.predict(X_val[features])))

fig, ax = plt.subplots()
ax.plot(n_basis_values, [np.mean(cv_mse[n]) for n in n_basis_values], marker="o", label="GAM")
ax.axhline(np.mean(cv_mse_linear), color="gray", linestyle="--", label="Linear regression")
ax.set(xlabel="Number of basis functions per predictor (df)", ylabel="Cross-validated MSE", xticks=n_basis_values)
ax.legend();
```

The cross-validated error increases with every additional basis function, and the linear regression has the lowest error of all. For this dataset, the extra flexibility does not pay off. This fits the partial effects above: most relationships are close to linear, so a GAM mainly adds variance. GAMs are useful when the relationships are clearly non-linear. You will see such an example in the exercise, where wages first rise and then fall with age.

## GAMs for classification

Just like logistic regression, GAMs can also be used for a binary outcome. As an example, we predict whether a patient's disease progression is fast ($Y = 1$, above the median of the training data) or slow ($Y = 0$).

The model predicts the probability of a fast progression, given the patient's predictor values $X = (x_1, \dots, x_p)$:

$$ p(X) = P(Y = 1 \mid X) $$

As in logistic regression, we do not model this probability directly, but its log-odds. The only difference is that the log-odds are now a sum of flexible functions instead of linear terms:

$$ \log\left(\frac{p(X)}{1 - p(X)}\right) = \beta_0 + f_1(x_1) + f_2(x_2) + \dots + f_p(x_p) $$

In `statsmodels`, we only need to set the `family` to `Binomial`:

```{code-cell} ipython3
from sklearn.linear_model import LogisticRegression

# Binary outcome: disease progression above the median of the training data
threshold = y_train.median()
high_train = (y_train > threshold).astype(int)
high_test = (y_test > threshold).astype(int)

# Logistic GAM
gam_logit = fit_gam(X_train, high_train, 4, family=sm.families.Binomial())
prob_test = predict_gam(gam_logit, X_test)  # predicted probabilities
print(f"Logistic GAM test accuracy:        {np.mean((prob_test > 0.5) == high_test):.3f}")

# Logistic regression for comparison
logreg = LogisticRegression().fit(X_train[features], high_train)
print(f"Logistic regression test accuracy: {logreg.score(X_test[features], high_test):.3f}")

# Partial effect of BMI on the log-odds
fig, ax = plt.subplots()
gam_logit.plot_partial(smooth_features.index('bmi'), plot_se=True, include_constant=False, ax=ax)
ax.set(title="Partial effect of BMI", xlabel="bmi", ylabel="Effect on the log-odds");
```

Both models classify about 80% of the test patients correctly. The partial effects are interpreted as before, but on the log-odds scale: the higher the BMI, the higher the odds of a fast disease progression. For very high BMI values, the confidence band becomes wide, as there are only a few patients in this range.

## Summary

- GAMs replace the linear terms of a regression model with flexible functions, usually splines. They can be used for continuous outcomes and, by modelling the log-odds, for classification.
- **Pros:** Non-linear relationships are modelled automatically, so we do not have to try out transformations for each predictor by hand. The flexible functions can lead to more accurate predictions than a linear model. Thanks to the additive structure, we can still examine the effect of each predictor while the other predictors are held constant.
- **Cons:** Like a linear model, a GAM is additive, so interactions between predictors are missed unless we add them manually. More flexible methods, such as the tree-based methods later in the course, find interactions automatically.
- The flexibility of a GAM (number of basis functions, degree, smoothing penalty, ...) is chosen with cross-validation. More flexibility is not always better.

```{code-cell} ipython3
:tags: [remove-input]
import sys; sys.path.append("..")
from quizpager import display_quiz_paged
display_quiz_paged('quiz/GAM.json')
```

**Now it's your turn:** head to the [exercise section](Exercises.ipynb) for Exercise 8, in which you will explore the flexibility of GAMs and model wages with several predictors.
