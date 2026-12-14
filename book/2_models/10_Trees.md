---
short_title: Trees & random forests
kernelspec:
  name: python3
  display_name: Python 3
---
# 🌳 Decision Trees and Random Forests

Tree-based methods divide the predictor space into a number of simple regions and make the same prediction for all observations in a region. The rules that define the regions can be summarized in a tree, which is why these methods are called *decision trees*. 

A tree is simply a set of nested if-else rules. They are easy to interpret, but their predictions are usually not very accurate. In the second part of this session, we will see how combining many trees (bagging and random forests) leads to much better predictions.


## Regression Trees

### A first example

We predict the (log) salary of baseball players from the number of years they have played in the major league (`Years`) and the number of hits they made in the previous year (`Hits`). You already know the Hitters data from the regularization session:

```{code-cell} ipython3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ISLP import load_data
from sklearn.tree import DecisionTreeRegressor, plot_tree

# Load the data and remove players without salary information
hitters = load_data('Hitters').dropna()
y_hitters = np.log(hitters['Salary'])  # log salary

# A small tree with three leaves
small_tree = DecisionTreeRegressor(max_leaf_nodes=3, random_state=0)
small_tree.fit(hitters[['Years', 'Hits']], y_hitters)

fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# Left: the tree
plot_tree(small_tree, feature_names=['Years', 'Hits'], filled=True, rounded=True, impurity=False, ax=ax[0])
ax[0].set_title("Regression tree")

# Right: the regions it creates in the predictor space
points = ax[1].scatter(hitters['Years'], hitters['Hits'], c=y_hitters, cmap='viridis', s=20)
ax[1].axvline(4.5, color='black')
ax[1].plot([4.5, hitters['Years'].max() + 1], [117.5, 117.5], color='black')
for x, y, label in [(2, 225, '$R_1$'), (15, 50, '$R_2$'), (15, 225, '$R_3$')]:
    ax[1].text(x, y, label, fontsize=14)
ax[1].set(xlabel='Years', ylabel='Hits', title="Regions in the predictor space")
fig.colorbar(points, ax=ax[1], label='log(Salary)')
plt.tight_layout()
```

Each path from the top of the tree (the *root node*) to a leaf (a *terminal node*) is one rule, in which all conditions are combined with AND:

- IF `Years` < 4.5 THEN predict 5.11 (region $R_1$)
- IF `Years` ≥ 4.5 AND `Hits` < 117.5 THEN predict 6.00 (region $R_2$)
- IF `Years` ≥ 4.5 AND `Hits` ≥ 117.5 THEN predict 6.74 (region $R_3$)

The rules are mutually exclusive, so every player falls into exactly one region. The prediction in each region is the mean log salary of the training players in it. A new player with 6 years and 150 hits ends up in $R_3$, so the predicted log salary is 6.74, or about $e^{6.74} \approx 845$ thousand dollars:

```{code-cell} ipython3
new_player = pd.DataFrame({'Years': [6], 'Hits': [150]})
log_salary = small_tree.predict(new_player)[0]
print(f"Predicted log salary: {log_salary:.2f}, i.e. about {np.exp(log_salary):.0f} thousand dollars")
```

The tree is easy to interpret: `Years` is the most important predictor, and less experienced players earn less. For them, the number of hits plays no role. Only among experienced players do more hits lead to a higher salary. This is an *interaction* between `Years` and `Hits`, and the tree found it without being told, unlike the additive GAMs from the previous session.

Since every prediction is a mean of training values, a tree can never predict values outside the range of the training data. Unlike linear regression, it cannot extrapolate.

### Trees as basis functions

A tree is again a basis function model, as in the previous sessions. The basis functions are indicator functions, which are 1 if an observation lies in region $R_j$ and 0 otherwise:

$$
\hat{f}(x) = \sum_{j=1}^{J} c_j \, I(x \in R_j)
$$

This looks just like the step functions from the session on flexible regression. The difference is that the cut points of a step function are fixed in advance, whereas a tree learns the regions $R_j$ from the data. Within each region, $c_j$ is chosen to minimize $\sum_{i \in R_j}(y_i - c_j)^2$, and the solution is simply the mean $\hat{y}_{R_j}$ of the training observations in the region.

### How the splits are found

The goal is to find regions (high-dimensional boxes) $R_1, \dots, R_J$ that minimize the residual sum of squares:

$$
\text{RSS} = \sum_{j=1}^{J}\sum_{i \in R_j}(y_i - \hat{y}_{R_j})^2
$$

Trying all possible partitions is computationally infeasible, so trees use *recursive binary splitting*:

* **Top-down:** start with all observations in a single region and split it into two.
* **Greedy:** at each step, choose the split with the largest reduction in RSS right now, without looking ahead. Earlier splits are never revised.
* **Recursive:** each of the two new regions is treated like a new, smaller dataset and split in the same way, until a stopping criterion is reached (e.g. fewer than five observations per region).

Each split consists of a single predictor $X_j$ and a cutpoint $s$. To find the best cutpoint, we only need to try the values between neighbouring observations. Let's reproduce the small example from the lecture, with the hours of training ($x$) and a performance score ($y$) of six people:

```{code-cell} ipython3
x = np.array([1, 2, 3, 4, 5, 6])
y = np.array([2, 3, 2, 7, 8, 9])

def rss(values):
    return np.sum((values - values.mean())**2)

print(f"RSS without any split: {rss(y):.2f}\n")

rows = []
for s in [1.5, 2.5, 3.5, 4.5, 5.5]:
    left, right = y[x < s], y[x >= s]
    rows.append([s, left.mean(), rss(left), right.mean(), rss(right), rss(left) + rss(right)])

pd.DataFrame(rows, columns=["cutpoint", "mean left", "RSS left", "mean right", "RSS right", "total RSS"]).round(2)
```

The best split is $x < 3.5$, which reduces the RSS from 50.83 to 2.67. With $p$ predictors, the algorithm does the same for every predictor and picks the best of all candidate splits. In scikit-learn, the default `criterion="squared_error"` uses the mean squared error instead of the RSS, which leads to the same splits.

:::{admonition} Learning break
:class: tip
Why can't every possible partition of the predictor space come from recursive binary splitting?
:::

:::{dropdown} Show solution
Every split divides one existing region into two along a single predictor. The result is always a set of nested, axis-aligned rectangles. Partitions with diagonal boundaries, or rectangles that are not nested in this way, cannot be created.
:::

### Overfitting

To see how the depth of a tree affects its predictions, we simulate some noisy data with a single predictor:

```{code-cell} ipython3
from sklearn.model_selection import train_test_split

rng = np.random.RandomState(1)
X = np.sort(5 * rng.rand(100, 1), axis=0)
y = np.sin(X).ravel()
y[::5] += 3 * (0.5 - rng.rand(20))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)
```

With a single predictor, every split is on $x$, and each region can be split again at a new cutpoint. The tree is therefore a step function, whose steps are learned from the data. **Drag the slider** to grow the tree one level at a time:

```{code-cell} ipython3
:tags: [hide-input]

import plotly.graph_objects as go
import plotly.io as pio
from sklearn.metrics import r2_score

tpl = pio.templates["plotly_white"]
tpl.layout.paper_bgcolor = "rgba(0,0,0,0)"
tpl.layout.plot_bgcolor = "rgba(128,128,128,0.08)"
tpl.layout.font.color = "#888888"
pio.templates["psy300"] = tpl
pio.templates.default = "psy300"

depths = list(range(1, 13))
grid = np.arange(0.0, 5.0, 0.01)[:, np.newaxis]

traces, captions = [], []
for d in depths:
    tree = DecisionTreeRegressor(max_depth=d, random_state=0).fit(X_train, y_train)
    traces.append(go.Scatter(x=grid.ravel(), y=tree.predict(grid), mode="lines",
                             visible=False, line=dict(width=3, color="#55a868")))
    captions.append(
        f"max_depth = {d}   |   leaves = {tree.get_n_leaves()}   |   "
        f"train R² = {r2_score(y_train, tree.predict(X_train)):.3f}   |   "
        f"test R² = {r2_score(y_test, tree.predict(X_test)):.3f}"
    )
traces[0].visible = True

points = go.Scatter(x=X.ravel(), y=y, mode="markers", name="data",
                    marker=dict(size=8, color="darkorange", opacity=0.5))

slider_steps = []
for i, d in enumerate(depths):
    vis = [True] + [False] * len(traces)
    vis[i + 1] = True
    slider_steps.append(dict(method="update", label=str(d),
                             args=[{"visible": vis},
                                   {"annotations": [dict(x=0.5, y=1.12, xref="paper", yref="paper",
                                                         text=captions[i], showarrow=False,
                                                         font=dict(size=13), xanchor="center")]}]))

fig = go.Figure(data=[points] + traces)
fig.update_layout(
    sliders=[dict(active=0, currentvalue={"prefix": "Tree depth: "}, pad={"t": 40},
                  steps=slider_steps)],
    annotations=[dict(x=0.5, y=1.12, xref="paper", yref="paper", text=captions[0],
                      showarrow=False, font=dict(size=13), xanchor="center")],
    xaxis_title="x", yaxis_title="y", showlegend=False,
    margin=dict(l=10, r=10, t=80, b=20), height=480,
)
fig
```

With a depth of 1 or 2, the tree underfits and misses the shape of the curve. With larger depths, it follows single noisy points and overfits. The train R² keeps climbing towards 1 as the tree memorizes individual points, while the test R² reaches its maximum early and then decreases. A small tree has high bias but low variance, a large tree low bias but high variance.

## Pruning

How can we find a tree of the right size? An obvious idea would be to stop growing the tree as soon as no split reduces the RSS by much. This is short-sighted, because a seemingly useless split can be followed by a very useful one. Imagine two predictors with a checkerboard pattern: the outcome is high if both are positive or both are negative, and low otherwise. A single split on either predictor leaves both halves equally mixed and does not reduce the RSS at all. Only the second split separates the four quadrants perfectly.

A better strategy is therefore to grow a very large tree $T_0$ and then *prune* it back. *Cost complexity pruning* considers subtrees $T$ of $T_0$ and chooses the one that minimizes

$$
\sum_{j=1}^{|T|}\sum_{i \in R_j}(y_i - \hat{y}_{R_j})^2 + \alpha |T|
$$

where $|T|$ is the number of leaves of the subtree. You already know this idea from the Lasso: fit plus a penalty for complexity.

| | Lasso | Cost complexity pruning |
|---|---|---|
| Criterion | RSS + $\lambda \sum_j \lvert\beta_j\rvert$ | RSS + $\alpha \lvert T\rvert$ |
| Complexity | Size of the coefficients | Number of leaves |
| Penalty = 0 | Ordinary least squares | Full tree $T_0$ |
| Larger penalty | Fewer predictors | Fewer leaves |
| Chosen by | Cross-validation | Cross-validation |

As $\alpha$ increases, branches are removed step by step, starting with the "weakest link": the split whose removal increases the RSS the least. In scikit-learn, $\alpha$ is called `ccp_alpha`, and `cost_complexity_pruning_path()` returns all values of $\alpha$ at which the tree changes. We now use all predictors of the Hitters data, grow a full tree, and choose $\alpha$ with cross-validation:

```{code-cell} ipython3
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# All predictors; the three categorical ones are one-hot encoded
X_hitters = pd.get_dummies(hitters.drop(columns=['Salary']), drop_first=True, dtype=float)
X_train, X_test, y_train, y_test = train_test_split(X_hitters, y_hitters, test_size=0.3, random_state=0)

# 1. Grow a full tree
full_tree = DecisionTreeRegressor(random_state=0).fit(X_train, y_train)

# Plot only its structure (the text in the nodes would be unreadable)
fig, ax = plt.subplots(figsize=(16, 6))
plot_tree(full_tree, filled=True, ax=ax)
for t in ax.texts:
    t.set_text("")
ax.set_title(f"Full tree: {full_tree.get_n_leaves()} leaves, depth {full_tree.get_depth()}");
```

Without any restrictions, the tree keeps splitting until almost every leaf contains a single player. Such a tree describes the training data perfectly, but it is impossible to interpret, and as we will see, it does not predict new players well. Let's prune it:

```{code-cell} ipython3
# 2. Get the sequence of alphas at which the tree is pruned
alphas = full_tree.cost_complexity_pruning_path(X_train, y_train).ccp_alphas[:-1]  # the last alpha leaves only the root

# 3. Choose alpha with 5-fold cross-validation
cv = KFold(n_splits=5, shuffle=True, random_state=0)
search = GridSearchCV(DecisionTreeRegressor(random_state=0), {'ccp_alpha': alphas},
                      cv=cv, scoring='neg_mean_squared_error')
search.fit(X_train, y_train)
pruned_tree = search.best_estimator_

# Compare with the full tree and a linear regression
lr = LinearRegression().fit(X_train, y_train)
results = pd.DataFrame({
    "Leaves": [full_tree.get_n_leaves(), pruned_tree.get_n_leaves(), np.nan],
    "Train MSE": [mean_squared_error(y_train, m.predict(X_train)) for m in [full_tree, pruned_tree, lr]],
    "Test MSE": [mean_squared_error(y_test, m.predict(X_test)) for m in [full_tree, pruned_tree, lr]],
}, index=["Full tree", "Pruned tree", "Linear regression"])
results.round(3)
```

The full tree has one leaf for almost every training player and a training error of 0, but its test error is much higher. Pruning reduces it to a handful of leaves and a lower test error. Both trees beat the linear regression here. Let's look at the pruned tree:

```{code-cell} ipython3
plt.figure(figsize=(14, 6))
plot_tree(pruned_tree, feature_names=X_hitters.columns, filled=True, rounded=True, impurity=False, fontsize=10);
```

The pruned tree mainly splits on `CAtBat` (the number of times at bat during the whole career), which is closely related to how long a player has been in the league. Two of its leaves contain only a single player each, so even the pruned tree still reacts to individual unusual players. This is a sign of the high variance of single trees. Instead of cost complexity pruning, you can also limit the growth of a tree directly, e.g. with `max_depth`, `min_samples_leaf`, or `max_leaf_nodes`. These are hyperparameters as well, and should also be chosen with cross-validation.

## Classification Trees

Classification trees work in the same way, but they predict a categorical outcome. Each observation is assigned to the most common class among the training observations in its region.

Instead of the RSS, the splits are chosen to make the regions as *pure* as possible, usually measured with the Gini index $G = \sum_{k=1}^{K} \hat{p}_{mk}(1-\hat{p}_{mk})$, where $\hat{p}_{mk}$ is the proportion of training observations in region $m$ that belong to class $k$: it is 0 if a region contains only one class, and largest if the classes are equally mixed.

Here is a classification tree for the Iris dataset, which uses the Gini index (scikit-learn's default):

```{code-cell} ipython3
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_iris

iris = load_iris()
X, y = iris.data, iris.target

clf = DecisionTreeClassifier(max_depth=3, random_state=0)
clf.fit(X, y)

plt.figure(figsize=(12, 8))
plot_tree(clf, feature_names=iris.feature_names, class_names=iris.target_names,
          filled=True, rounded=True, fontsize=12);
```

The plot of the tree contains the following information:

- **Decision nodes** contain a splitting rule (e.g. `petal length (cm) <= 2.45`). Observations for which the rule is true go to the left.
- **Leaf nodes** have no further split and show the predicted `class`.
- **gini** is the Gini index of the node, `samples` the number of training observations in it, and `value` the number of observations per class.
- **Color:** the color shows the majority class, and its intensity the purity of the node.

For two features at a time, we can also plot the decision boundaries:

```{code-cell} ipython3
:tags: [hide-input]
from sklearn.inspection import DecisionBoundaryDisplay

pairs      = [(0,1), (0,2), (0,3), (1,2), (1,3), (2,3)]
n_classes  = len(iris.target_names)
colors     = ["r", "g", "b"]
fig, axes  = plt.subplots(2, 3, figsize=(12, 8))
axes       = axes.ravel()

for ax, (i, j) in zip(axes, pairs):
    X_sub = X[:, [i, j]]
    clf = DecisionTreeClassifier(max_depth=4, random_state=0)
    clf.fit(X_sub, y)

    # Plot decision surface
    DecisionBoundaryDisplay.from_estimator(
        clf, X_sub, cmap=plt.cm.RdYlBu, response_method="predict",
        ax=ax, xlabel=iris.feature_names[i], ylabel=iris.feature_names[j])

    # Overlay training points
    for class_idx, color in zip(range(n_classes), colors):
        mask = (y == class_idx)
        ax.scatter(X_sub[mask, 0], X_sub[mask, 1], c=color, label=iris.target_names[class_idx], edgecolor="k", s=25)

    ax.set_title(f"{iris.feature_names[i]} vs {iris.feature_names[j]}")

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=n_classes, frameon=False)
fig.suptitle("Decision Surfaces")
plt.tight_layout();
```

All boundaries are parallel to the axes, because every split uses a single feature. A diagonal boundary can therefore only be approximated by a staircase of many splits, where a linear model would need a single line.

## Advantages and Disadvantages of Trees

**Advantages**

- Trees are very easy to explain, even to non-experts, and small trees can be displayed graphically.
- **No standardization needed:** a split only asks whether $X_j < s$, so it depends on the order of the values, not on their scale.
- **Interactions are captured automatically**, as we saw with `Years` and `Hits`.
- In principle, trees can split categorical predictors directly into groups of categories. Note that scikit-learn still requires numerical input, so we one-hot encoded them above.

**Disadvantages**

- Single trees are usually less accurate than other methods, especially if the true relationship is linear.
- Trees have **high variance**. They are unstable: a small change in the training data can lead to a very different tree, because if the first split changes, everything below it changes too.

## Bagging

*Bagging* (bootstrap aggregation) reduces the variance of a method by averaging. You know the underlying idea from introductory statistics: if $Z_1, \dots, Z_B$ are independent, each with variance $\sigma^2$, their mean has the variance

$$
\text{Var}(\bar{Z}) = \frac{\sigma^2}{B}
$$

If we had many training sets, we could grow a deep tree on each (low bias, high variance) and average their predictions. Since we only have one training set, we use bootstrap samples of it instead:

1. Draw $B$ bootstrap samples from the training data
2. Grow a deep, unpruned tree $\hat{f}^{*b}$ on each sample
3. Average the predictions: $\hat{f}_{\text{bag}}(x) = \frac{1}{B}\sum_{b=1}^{B} \hat{f}^{*b}(x)$

For classification, averaging labels makes no sense, so each tree votes for a class and the majority wins.

**Out-of-bag (OOB) error:** A bootstrap sample draws $n$ times with replacement from $n$ observations. The probability that a specific observation is never drawn is $(1 - \frac{1}{n})^n$, which approaches $e^{-1} \approx 0.368$ for large $n$. Each tree is therefore grown on about two thirds of the observations, and the remaining third is *out-of-bag*. We can predict each observation using only the trees for which it was out-of-bag, which gives an estimate of the test error without any cross-validation.

```{code-cell} ipython3
from sklearn.ensemble import BaggingRegressor

bag = BaggingRegressor(DecisionTreeRegressor(), n_estimators=500, oob_score=True, random_state=0)
bag.fit(X_train, y_train)

print(f"OOB R²:        {bag.oob_score_:.3f}")
print(f"Test MSE:      {mean_squared_error(y_test, bag.predict(X_test)):.3f}")
```

Bagging reduces the test MSE from 0.22 (pruned tree) to 0.14.

## Random Forests

The trees in bagging are not independent: they are grown on bootstrap samples of the same data. If there is one strong predictor, almost every tree uses it for the first split, so the trees look similar and make similar errors. If the predictions of $B$ trees each have the variance $\sigma^2$ and a pairwise correlation $\rho$, the variance of their average is

$$
\text{Var}\left(\frac{1}{B}\sum_{b=1}^{B}\hat{f}^{*b}(x)\right) = \rho\sigma^2 + \frac{1-\rho}{B}\sigma^2
$$

The second term disappears with many trees, but the first term $\rho\sigma^2$ remains, no matter how many trees we add.

*Random forests* reduce this correlation with a small change: at each split, only a random subset of $m$ predictors is considered as split candidates, and a fresh subset is drawn at every split. Typically, $m \approx \sqrt{p}$, so with 13 predictors, only 3 or 4 are considered at each split. In many splits, the strong predictor is not among the candidates, so other predictors get a chance. With $m = p$, a random forest is identical to bagging.

In scikit-learn, $m$ is set with `max_features`, and the number of trees with `n_estimators`. As in the lecture, we compare bagging and a random forest for a growing number of trees:

```{code-cell} ipython3
from sklearn.ensemble import RandomForestRegressor

n_trees = np.arange(10, 501, 10)
settings = {"Bagging (m = p)": 1.0, "Random forest (m = √p)": "sqrt"}

fig, ax = plt.subplots()
for label, m in settings.items():
    forest = RandomForestRegressor(max_features=m, warm_start=True, random_state=0)
    test_mse = []
    for n in n_trees:
        forest.set_params(n_estimators=n)
        forest.fit(X_train, y_train)  # with warm_start=True, only the new trees are added
        test_mse.append(mean_squared_error(y_test, forest.predict(X_test)))
    ax.plot(n_trees, test_mse, label=label)

ax.axhline(mean_squared_error(y_test, pruned_tree.predict(X_test)), color="gray", linestyle="--", label="Pruned tree")
ax.set(xlabel="Number of trees", ylabel="Test MSE")
ax.legend();
```

Both ensembles are far better than the single pruned tree, and the error stabilizes after about 100 trees. Adding more trees does not lead to overfitting. The random forest is slightly better than bagging, as in the lecture example.

### Variable importance

With hundreds of trees, we lose the easy interpretation of a single tree. *Variable importance* measures give us at least an overview of which predictors matter. For each predictor, we add up how much the RSS (or the Gini index, for classification) decreases in all splits on this predictor, and average this over all trees:

```{code-cell} ipython3
# The random forest with 500 trees from above
importance = pd.Series(forest.feature_importances_, index=X_hitters.columns).sort_values()
importance.plot.barh(figsize=(6, 6), title="Variable importance (mean decrease in RSS)");
```

The career statistics (e.g. `CAtBat`, `CHits`, `CRuns`), which reflect how long and how successfully a player has played, are the most important predictors. Note that these importance values only tell us *how much* a predictor is used, not in which direction it affects the outcome. They also tend to favor predictors with many possible split points, and correlated predictors share their importance. An alternative is the *permutation importance* (`sklearn.inspection.permutation_importance`), which measures how much the test error increases when the values of one predictor are randomly shuffled.

## Outlook: Boosting

Bagging and random forests grow many deep trees independently and average them to reduce variance. *Boosting* takes a different approach: it grows small trees one after another, and each new tree focuses on the errors of the previous ones. This is the topic of the next session.

## Summary

| Method | Idea | Pros | Cons |
|---|---|---|---|
| **Decision tree** | Split the predictor space with simple rules; predict the mean or the majority class in each region | Easy to interpret; no scaling needed; finds interactions | High variance; usually not very accurate |
| **Bagging** | Average many deep trees grown on bootstrap samples | Much lower variance; OOB error for free | Loses the interpretability of a single tree |
| **Random forest** | Bagging, but only $m \approx \sqrt{p}$ random predictors per split | Decorrelated trees, often even lower error | Loses the interpretability of a single tree |

```{code-cell} ipython3
:tags: [remove-input]
import sys; sys.path.append("..")
from quizpager import display_quiz_paged
display_quiz_paged('quiz/Trees.json')
```

**Now it's your turn:** head to the [exercise section](Exercises.ipynb) for Exercise 9, in which you will predict diabetes with trees and random forests.
