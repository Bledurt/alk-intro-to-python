"""w01_group6_data_hunger - Card 6: More data or a bigger network?

The board's question: our digit-reading network makes mistakes. Should we collect MORE handwritten
order numbers, or buy a BIGGER network (more neurons)?

Our method: a grid of experiments. The test images are fixed ONCE (the exam never changes);
for every training size (50, 100, ... images) and every network size (4, 16, ... neurons) we train
a fresh network on the first n training images and measure train and test accuracy.

    hunger = DataHunger(load_digits_table()).fit()
    hunger.table()                       # test accuracy: rows = training images, columns = neurons
    hunger.compare(200, 16)              # now / with twice the data / with 4x the neurons
"""
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

from ml_base import PIXELS, Analysis


class DataHunger(Analysis):
    """Learning curves of neural networks: test accuracy for every (training size, network size) pair.

    data:      a table like load_digits_table() - the 64 pixel columns p0 ... p63 (0-16) + `digit`
    sizes:     how many training images to use (None = all training images)
    neurons:   network sizes - one hidden layer with that many neurons
    test_size: share of ALL images kept aside as the exam (the same exam for every experiment)
    seed:      random_state for the split, the order of the images and the networks

    After fit(), self.results_ is a DataFrame with one row per experiment and the columns
    train_images, neurons, train_acc, test_acc, seconds.
    """
    required_columns = PIXELS + ["digit"]

    def __init__(self, data, sizes=(50, 100, 200, 400, 800, None), neurons=(4, 16, 64, 256),
                 test_size=0.25, seed=0):
        super().__init__(data)
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1")
        if len(neurons) == 0 or any(int(n) < 1 for n in neurons):
            raise ValueError("neurons must be a non-empty list of numbers >= 1")
        n_train = len(self.data) - int(np.ceil(len(self.data) * test_size))       # what train_test_split keeps
        sizes = sorted({n_train if s is None else int(s) for s in sizes})
        if len(sizes) == 0 or sizes[0] < 20 or sizes[-1] > n_train:
            raise ValueError(f"every training size must be between 20 and {n_train} (None = all)")
        self.sizes = sizes
        self.neurons = sorted(int(n) for n in neurons)
        self.test_size = test_size
        self.seed = seed

    def fit(self):
        X = self.data[PIXELS].to_numpy() / 16                    # pixels 0-16 -> 0-1, like in class
        y = self.data["digit"].to_numpy()
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.seed, stratify=y)
        # one fixed shuffled order: 100 images = the first 100 of it, 200 = the same 100 + 100 more
        order = np.random.default_rng(self.seed).permutation(len(X_train))

        rows = []
        for n in self.sizes:
            Xn, yn = X_train[order[:n]], y_train[order[:n]]
            for h in self.neurons:
                start = time.time()
                with warnings.catch_warnings():                  # tiny nets on tiny data may stop early - fine here
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    net = MLPClassifier(hidden_layer_sizes=(h,), max_iter=1000,
                                        random_state=self.seed).fit(Xn, yn)
                rows.append({"train_images": n, "neurons": h,
                             "train_acc": net.score(Xn, yn), "test_acc": net.score(X_test, y_test),
                             "seconds": time.time() - start})
        self.results_ = pd.DataFrame(rows)
        self.n_test_ = len(X_test)
        self.X_train_, self.y_train_ = X_train[order], y_train[order]    # in the fixed order: [:n] = the first n
        self.X_test_, self.y_test_ = X_test, y_test
        return self

    def images_needed(self, target=0.95, neurons=64):
        """The smallest number of training images whose test accuracy is >= target, or None.

        neurons: which network size to look at (must be one of self.neurons).
        Raises ValueError if target is not between 0 and 1 or `neurons` was not trained.
        """
        self.check_fitted()
        if not 0 < target <= 1:
            raise ValueError("target must be between 0 and 1, e.g. 0.95")
        if neurons not in self.neurons:
            raise ValueError(f"neurons must be one of {self.neurons}")
        column = self.table()[neurons]
        good = column[column >= target]
        return int(good.index[0]) if len(good) else None

    def bigger_network(self, n_train, hidden=(256, 256)):
        """Test accuracy of a BIGGER network (default two layers of 256) trained on the first n_train images.

        Trains a new network on every call (a few seconds) - cache it on a page.
        Raises ValueError if n_train is not between 10 and the number of training images.
        """
        self.check_fitted()
        if not isinstance(n_train, (int, np.integer)) or not 10 <= n_train <= len(self.X_train_):
            raise ValueError(f"n_train must be a whole number between 10 and {len(self.X_train_)}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            net = MLPClassifier(hidden_layer_sizes=tuple(hidden), max_iter=1000,
                                random_state=self.seed).fit(self.X_train_[:n_train], self.y_train_[:n_train])
        return round(float(net.score(self.X_test_, self.y_test_)), 3)

    def plot(self, ax=None):
        """The learning curves: test accuracy over training images (log x axis), one line per network size.

        Returns the matplotlib Axes.
        """
        self.check_fitted()
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4))
        self.table().rename(columns=lambda h: f"{h} neurons").plot(ax=ax, marker="o", logx=True)
        ax.set_xlabel("training images (log scale)")
        ax.set_ylabel("test accuracy")
        ax.set_title("More data or a bigger network?")
        ax.grid(alpha=0.3)
        return ax

    def table(self, metric="test_acc"):
        """The results as a grid: rows = training images, columns = neurons, values = `metric`."""
        self.check_fitted()
        if metric not in ["train_acc", "test_acc", "seconds"]:
            raise ValueError("metric must be 'train_acc', 'test_acc' or 'seconds'")
        return self.results_.pivot(index="train_images", columns="neurons", values=metric)

    def accuracy(self, train_images, neurons):
        """Test accuracy of ONE experiment (must be one of the sizes we trained)."""
        grid = self.table()
        if train_images not in grid.index or neurons not in grid.columns:
            raise ValueError(f"no experiment with {train_images} images and {neurons} neurons")
        return float(grid.loc[train_images, neurons])

    def compare(self, train_images, neurons):
        """The board's question for ONE starting point: what helps more, the next bigger data or the next bigger net?

        Returns a dict: now, more_data (the next training size, same net), bigger_net (the next network size,
        same data), next_images, next_neurons, and winner ("more data" / "bigger network" / "tie" /
        "nothing to try" when both are already the largest).
        more_data / bigger_net are None if we are already at the largest size.
        """
        now = self.accuracy(train_images, neurons)
        i, j = self.sizes.index(train_images), self.neurons.index(neurons)
        next_n = self.sizes[i + 1] if i + 1 < len(self.sizes) else None
        next_h = self.neurons[j + 1] if j + 1 < len(self.neurons) else None
        more_data = self.accuracy(next_n, neurons) if next_n else None
        bigger_net = self.accuracy(train_images, next_h) if next_h else None

        one_image = 1 / self.n_test_                      # smaller differences are just noise
        gain_data = (more_data - now) if more_data is not None else -1.0
        gain_net = (bigger_net - now) if bigger_net is not None else -1.0
        if more_data is None and bigger_net is None:
            winner = "nothing to try"
        elif abs(gain_data - gain_net) <= one_image:
            winner = "tie"
        else:
            winner = "more data" if gain_data > gain_net else "bigger network"
        return {"now": now, "more_data": more_data, "bigger_net": bigger_net,
                "next_images": next_n, "next_neurons": next_h, "winner": winner}
