"""Compare gradient descent on squared residuals against direct least squares."""
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split


def descent(x, y, rate):
    gram, rhs = x.T @ x, x.T @ y
    weights = np.zeros(x.shape[1])
    for iteration in range(100_000):
        residual = gram @ weights - rhs
        if 2 * (residual @ residual) <= 1e-5:
            return weights, iteration
        weights -= 2 * rate * residual
    raise RuntimeError("Gradient stopping tolerance was not reached")


def main():
    features, target = load_diabetes(return_X_y=True)
    for rate in [0.01, 0.1, 0.2]:
        rows = []
        for seed in range(10):
            x, xt, y, yt = train_test_split(features, target, test_size=0.2, random_state=seed)
            weights, steps = descent(x, y, rate)
            direct = np.linalg.lstsq(x, y, rcond=None)[0]
            rows.append([steps, np.mean((xt @ weights - yt)**2), np.mean((xt @ direct - yt)**2)])
        steps, mse, reference = np.mean(rows, axis=0)
        print(f'{rate:.2f} | {steps:.1f} | {mse:.2f} | {reference:.2f}')


if __name__ == '__main__':
    main()
