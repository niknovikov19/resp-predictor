"""Fit a scalar toy model with python io_fit/code/toy_example.py. """

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from numpy.polynomial import Polynomial

from base import Experiment, IOPredictor, Model


class ToyModel(Model):
    """Use a sine function as the reference model. """

    def simulate(self,
                 x: xr.DataArray,
                 s: Optional[xr.Dataset] = None
                 ) -> xr.DataArray:
        """Evaluate the reference function at x. """
        return np.sin(x)


class CubicPredictor(IOPredictor):
    """Fit a cubic polynomial to the reference outputs. """

    def __init__(self):
        """Start with no fitted polynomial. """
        self.poly = None

    def fit(self,
            x: xr.DataArray,
            y: xr.DataArray,
            s: Optional[xr.Dataset] = None
            ) -> None:
        """Fit a cubic to paired scalar inputs and outputs. """
        x, y = xr.align(x, y, join='exact')
        self.poly = Polynomial.fit(x.values, y.values, deg=3)

    def predict(self,
                x: xr.DataArray,
                s: Optional[xr.Dataset] = None
                ) -> xr.DataArray:
        """Evaluate the fitted cubic at x and preserve the input coordinates. """
        if self.poly is None:
            raise RuntimeError('Fit the predictor before predicting.')
        return x.copy(data=self.poly(x.values))


class ToyExperiment(Experiment):
    """Fit the predictor and compare it to the model on held-out inputs. """

    def run(self) -> None:
        """Report held-out error and plot the fitted curve. """
        model = ToyModel()
        predictor = CubicPredictor()

        # Fit on alternating inputs
        grid = np.linspace(-2, 2, 21)
        x = xr.DataArray(grid, dims='x', coords={'x': grid})
        x_train = x[::2]
        x_test = x[1::2]
        y_train = model.simulate(x_train)
        predictor.fit(x_train, y_train)

        # Score predictions on the held-out inputs
        y_test = model.simulate(x_test)
        y_pred = predictor.predict(x_test)
        mse = ((y_pred - y_test) ** 2).mean()
        print(f'Held-out RMSE: {float(np.sqrt(mse)):.4f}')

        # Plot the fit and held-out reference points
        y_fit = predictor.predict(x)
        _, ax = plt.subplots()
        ax.plot(x, y_fit, label='Cubic fit')
        ax.scatter(x_test, y_test, label='Held-out reference')
        ax.set(xlabel='Input x', ylabel='Output y')
        ax.legend()
        plt.show()


if __name__ == '__main__':
    ToyExperiment().run()
