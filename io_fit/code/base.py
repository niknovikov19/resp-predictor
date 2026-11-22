"""Abstract interfaces for input-output prediction. """

from abc import ABC, abstractmethod
from typing import Optional

import xarray as xr


class Model(ABC):
    """Generate reference outputs. """

    @abstractmethod
    def simulate(self,
                 x: xr.DataArray,
                 s: Optional[xr.Dataset] = None
                 ) -> xr.DataArray:
        """Return the reference output for inputs x and model parameters s. """
        raise NotImplementedError


class IOPredictor(ABC):
    """Approximate a model's input-output relation. """

    def fit(self,
            x: xr.DataArray,
            y: xr.DataArray,
            s: Optional[xr.Dataset] = None
            ) -> None:
        """Fit to reference outputs if the predictor requires training. """
        pass

    @abstractmethod
    def predict(self,
                x: xr.DataArray,
                s: Optional[xr.Dataset] = None
                ) -> xr.DataArray:
        """Return point predictions for inputs x and model parameters s. """
        raise NotImplementedError


class Experiment(ABC):
    """Define and run a prediction comparison. """

    @abstractmethod
    def run(self) -> None:
        """Run the experiment and report its results. """
        raise NotImplementedError
