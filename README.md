# When does gradient descent finish fitting a linear model?

Fit a linear predictor to the diabetes dataset, track the error as the weights move, and ask how much the answer depends on the split. The dataset has 442 observations, ten standardized features and a numerical disease-progression target. There are two distinct questions here. Does the optimizer reach the least-squares solution? How well does that solution predict an observation excluded from the fit?

The original investigation progressed from the full dataset to one 80/20 split, then compared mean and minimum error curves across ten splits. The runnable comparison fixes those ten splits and varies the learning rate, with a direct least-squares solution as a reference for each split.

![Ten splits, a shared training matrix feeding iterative and direct solvers, and one held-out scoring set for each pair](assets/architecture.svg)

## What one iteration measures

For training matrix A and targets b, minimize **‖Aw − b‖²**. Cache the small Gram matrix AᵀA and vector Aᵀb once per split. Starting at zero, compute **r = AᵀAw − Aᵀb** and update **w ← w − 2ηr**. Stop when **2‖r‖² ≤ 10⁻⁵**. This residual measures stationarity in parameter space. Held-out MSE instead averages squared prediction errors in target units squared.

![Training and held-out mean squared error in the first hundred updates of an original split](assets/learning-curve.png)

In the historical ten-split comparison, mean training and test MSE were roughly 26,000 and 27,000. One split reached a training MSE near 25,000 while its test MSE was near 31,000. Looking only at the best training curve hides that gap.

## Step size changes the cost of reaching the solution

| Learning rate η | Mean updates | Mean held-out MSE | Direct-solver held-out MSE |
| ---: | ---: | ---: | ---: |
| 0.01 | 53,327.6 | 27,039.73 | 27,039.76 |
| 0.10 | 5,329.9 | 27,039.73 | 27,039.76 |
| 0.20 | 2,663.3 | 27,039.73 | 27,039.76 |

Each row averages results for seeds 0 through 9. At η = 0.20, descent takes about one twentieth as many updates as at 0.01, with the same held-out MSE to two decimal places. A finite stopping tolerance permits a small difference from the direct solution. The training objective chooses the weights, so exact minimization need not give the smallest *held-out* error.

Why is the error so large? The model goes through the origin. Its features are centered across the dataset, while the target mean is about 152.1. As a separate diagnostic, fitting a direct linear model **with an intercept** on the same ten splits gives a mean held-out MSE of **2,971.44**. That change in specification has a much larger effect than further refinement of the original weights. The [runner](src/experiment.py) reproduces the three through-origin rows above.

## Run

```bash
python -m pip install -r requirements.txt
python src/experiment.py
```

The dataset ships with scikit-learn.
