# When does gradient descent finish fitting a linear model?

## The problem

Fit a linear predictor to the diabetes dataset, track the error as the weights move, and ask how much the answer depends on the split. The dataset has 442 observations, ten standardized features and a numerical disease-progression target. There are two distinct questions here. Does the optimizer reach the least-squares solution? How well does that solution predict an observation excluded from the fit?

The original investigation progressed from the full dataset to one 80/20 split, then compared mean and minimum error curves across ten splits. The runnable comparison fixes those ten splits and varies the learning rate, with a direct least-squares solution as a reference for each split.

One record supplies ten numbers and a target. The model assigns one coefficient to each feature and predicts the dot product. The training objective is the sum of squared residuals for this through-origin model. A first success criterion is numerical agreement with a direct fit of precisely that model. A second is small average prediction error on the unseen rows. It is possible to meet the first criterion to high precision while performing poorly on the second.

The quantity varied in the experiment is the step size. A larger step can reduce the cost of solving one split but can also destabilize an iterative method. A different random split can change both the difficulty of prediction and the shape of the training objective. Reusing the same ten splits for all three step sizes separates the effect of the update rule from the accident of which records ended up in the test set.

## Experiment design and solver architecture

![Ten splits, a shared training matrix feeding iterative and direct solvers, and one held-out scoring set for each pair](assets/architecture.svg)

## What one iteration measures

For training matrix A and targets b, minimize **‖Aw − b‖²**. Cache the small Gram matrix AᵀA and vector Aᵀb once per split. Starting at zero, compute **r = AᵀAw − Aᵀb** and update **w ← w − 2ηr**. Stop when **2‖r‖² ≤ 10⁻⁵**. This residual measures stationarity in parameter space. Held-out MSE instead averages squared prediction errors in target units squared.

![Training and held-out mean squared error in the first hundred updates of an original split](assets/learning-curve.png)

In the historical ten-split comparison, mean training and test MSE were roughly 26,000 and 27,000. One split reached a training MSE near 25,000 while its test MSE was near 31,000. Looking only at the best training curve hides that gap.

### Anatomy of a split

For seed zero, the split gives 353 training rows and 89 test rows. The training matrix is therefore 353 × 10. Its Gram matrix is only 10 × 10, its right-hand side has ten elements and every update changes ten coefficients. The dataset can be reduced to those two training quantities for the duration of descent. The test matrix stays out of the updates and is used afterward to score the returned coefficient vector.

To understand the role of the step size, consider a single eigenvector of the Gram matrix with positive eigenvalue λ. The weight error along that direction is multiplied by **1 − 2ηλ** at each update. If its magnitude is below one, the component contracts. If it is close to one, convergence along that direction is slow. On seed zero the extreme eigenvalues are approximately 0.00741 and 3.37609. The stability ceiling for this update on that split is therefore η < 1/3.37609, about **0.2962**. All three tested values lie below it. The much smaller eigenvalue explains why the gradient criterion can still take thousands of updates to satisfy.

The direct solver calls NumPy least squares on the training design matrix itself. It provides a useful check on a handwritten update derived from the normal equations. A training loss curve that appears flat over a few hundred iterations can still conceal a slowly shrinking coefficient error. Agreement with the reference prediction error and a precisely stated stopping test make the numerical conclusion easier to evaluate.

## Step size changes the cost of reaching the solution

| Learning rate η | Mean updates | Mean held-out MSE | Direct-solver held-out MSE |
| ---: | ---: | ---: | ---: |
| 0.01 | 53,327.6 | 27,039.73 | 27,039.76 |
| 0.10 | 5,329.9 | 27,039.73 | 27,039.76 |
| 0.20 | 2,663.3 | 27,039.73 | 27,039.76 |

Each row averages results for seeds 0 through 9. At η = 0.20, descent takes about one twentieth as many updates as at 0.01, with the same held-out MSE to two decimal places. A finite stopping tolerance permits a small difference from the direct solution. The training objective chooses the weights, so exact minimization need not give the smallest *held-out* error.

Why is the error so large? The model goes through the origin. Its features are centered across the dataset, while the target mean is about 152.1. As a separate diagnostic, fitting a direct linear model **with an intercept** on the same ten splits gives a mean held-out MSE of **2,971.44**. That change in specification has a much larger effect than further refinement of the original weights. The [runner](src/experiment.py) reproduces the three through-origin rows above.

### How large is the modeling effect relative to split variation?

Across the ten paired splits, the direct through-origin solution's held-out MSE ranged from **24,069.13 to 29,127.90**. Even the low end of that range is substantially above the error of a simple reference that predicts each split's training-target mean for every test row. That constant reference averages **5,543.92** across the same ten splits. It has no feature-dependent slopes and only needs the training targets to make its prediction.

The comparison identifies a specific issue with this specification. Since the feature columns are centered across the full dataset, the fitted through-origin predictions average essentially zero on the full design for *any* coefficient vector. The target has a large positive mean. Changing η affects how quickly the weights approach the optimum allowed by this design. Adding an intercept gives the model an independent way to represent the target level. The intercept diagnostic and constant reference both use information available on the training part of each split. The corresponding test errors give a scale on which to interpret the relatively tiny numerical difference between descent and the direct fit.

## Run

```bash
python -m pip install -r requirements.txt
python src/experiment.py
```

The dataset ships with scikit-learn.
