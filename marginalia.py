"""How the kernel, C and gamma change a support vector machine, on the Wine data."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from sklearn.datasets import load_wine
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

KERNELS = {"linear": "Linear", "rbf": "RBF", "poly": "Polynomial", "sigmoid": "Sigmoid"}
LIGHT, DARK = ListedColormap(["#c6dff0", "#fde3bd", "#c9e8dc"]), ListedColormap(["#0072b2", "#d97706", "#007a5a"])
wine = load_wine()
two, everything, y = wine.data[:, :2], wine.data, wine.target
folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=42)


def svm(**settings):
    return make_pipeline(StandardScaler(), SVC(**settings))


def draw(ax, title, **settings):
    # Scale once for the picture; the scores below rescale inside every fold.
    points = StandardScaler().fit_transform(two)
    model = SVC(**settings).fit(points, y)
    (x0, y0), (x1, y1) = points.min(axis=0) - 0.6, points.max(axis=0) + 0.6
    gx, gy = np.meshgrid(np.linspace(x0, x1, 300), np.linspace(y0, y1, 300))
    ax.pcolormesh(gx, gy, model.predict(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape), cmap=LIGHT, vmin=0, vmax=2)
    ax.scatter(*points.T, c=y, cmap=DARK, s=16, edgecolors="white", linewidths=0.4)
    ax.set(title=title, xlabel="Alcohol (scaled)", ylabel="Malic acid (scaled)")


if __name__ == "__main__":
    rows = {}
    for kernel, name in KERNELS.items():
        rows[name] = {
            label: f"{100 * s.mean():.1f} ± {100 * s.std():.1f}"
            for label, s in (("2 measurements", cross_val_score(svm(kernel=kernel), two, y, cv=folds)),
                             ("all 13", cross_val_score(svm(kernel=kernel), everything, y, cv=folds)))
        }
    print(pd.DataFrame(rows).T.to_string(), "\n")

    fig, axes = plt.subplots(2, 2, figsize=(10, 8.6))
    for ax, (kernel, name) in zip(axes.flat, KERNELS.items()):
        draw(ax, f"{name}: {rows[name]['2 measurements'].split()[0]}%", kernel=kernel)
    fig.tight_layout()
    fig.savefig("kernels.png", dpi=130)

    fig, axes = plt.subplots(2, 4, figsize=(15, 7.6))
    for row, setting, values in ((axes[0], "C", (0.01, 1, 100, 10_000)), (axes[1], "gamma", (0.01, 0.5, 10, 100))):
        for ax, value in zip(row, values):
            score = cross_val_score(svm(kernel="rbf", **{setting: value}), two, y, cv=folds).mean()
            print(f"{setting} = {value}: {score:.1%}")
            draw(ax, f"{setting} = {value:g}: {score:.1%}", kernel="rbf", **{setting: value})
    fig.tight_layout()
    fig.savefig("c-and-gamma.png", dpi=130)
