# Least squares across ten data splits

How much does a larger step size buy once a linear model is close to its optimum? This NumPy experiment fits a linear predictor to the ten standardized features of the scikit-learn diabetes dataset. It follows the original through-origin specification. With centered features and an uncentered target, that specification limits predictive performance even when the solver converges.

![Training and held-out MSE over the first hundred iterations in the original experiment](assets/learning-curve.png)

## Method and results

Each step subtracts twice the learning rate times the normal-equation residual. The stopping rule uses the squared norm of that residual. A direct SVD-based least-squares solution provides an independent reference on each split. The runner uses ten seeded 80/20 splits and reports unweighted means across them.

| Step size | Mean updates | Held-out MSE | Direct solver MSE |
| ---: | ---: | ---: | ---: |
| 0.01 | 53,327.6 | 27,039.73 | 27,039.76 |
| 0.10 | 5,329.9 | 27,039.73 | 27,039.76 |
| 0.20 | 2,663.3 | 27,039.73 | 27,039.76 |

The largest step took about one twentieth as many updates as the smallest. Both reached the same held-out error to two decimal places. The figure records the original experiment, and the table comes from the seeded runner.

## Run

```bash
python -m pip install -r requirements.txt
python src/experiment.py
```

The dataset ships with scikit-learn.
