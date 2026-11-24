"""Direct evaluation of a sum of input-weight terms followed by a nonlinearity. """

from typing import Optional

import numpy as np
import xarray as xr
from scipy.special import expit, logit

from ..base import Model


class AnalytWXSumNonlinModel(Model):
    """Sum channel contributions and apply a sigmoid centered at zero. """

    def __init__(self, gain: float = 1):
        """Set the slope parameter of the sigmoid. """
        self.gain = gain

    def _terms(self, x: xr.DataArray, w: xr.DataArray) -> xr.DataArray:
        """Evaluate the contribution of each input-weight pair. """
        x, w = xr.align(x, w, join='exact')
        return x * w

    def simulate(self,
                 x: xr.DataArray,
                 s: Optional[xr.Dataset] = None
                 ) -> xr.DataArray:
        """Return the sigmoid response in [0, 10] for weights supplied as s.w. """
        if s is None:
            raise ValueError('Supply weights as s.w.')
        drive = self._terms(x, s['w']).sum('channel')
        return (10 * xr.apply_ufunc(expit, self.gain * drive)).rename('y')

    def solve_weight(self,
                     x: xr.DataArray,
                     w: xr.DataArray,
                     target: xr.DataArray,
                     index: int
                     ) -> xr.DataArray:
        """Solve for the weight at index for an interior target and nonzero input. """
        drive = xr.apply_ufunc(logit, target / 10) / self.gain
        other_indices = np.delete(np.arange(x.sizes['channel']), index)
        other_drive = self._terms(x, w).isel(channel=other_indices).sum('channel')
        x_at_index = x.isel(channel=index, drop=True)
        drive, other_drive, x_at_index = xr.align(drive, other_drive, x_at_index, join='exact')
        return (drive - other_drive) / x_at_index
