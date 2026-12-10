
# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Values that are expressed as linear ratios of one another.
  Primarily intended for transfer functions.
"""
import numpy as np

from .TransferFunc import TransferFunc
from HERON.src.input_spec.raven_compat import to_raven
from HERON.src.input_spec.transfer_funcs import RATIO

# class for custom dynamically-evaluated quantities
class Ratio(TransferFunc):
  """
    Represents a TransferFunc that uses a linear balance of resources, such as 3a + 7b -> 2c.
    This means the ratios of the resources must be maintained, NOT 3a + 7b = 2c!
  """

  @classmethod
  def get_input_specs(cls):
    """
      Input specification for this class.
      @ In, None
      @ Out, spec, InputData, value-based spec
    """
    return to_raven(RATIO)

  def __init__(self, coefficients=None):
    """
      Constructor.
      @ In, coefficients, dict, optional, {resource: rate}; signs are fixed up by set_io_signs
      @ Out, None
    """
    super().__init__()
    self._coefficients = coefficients # ratios, stored in a dict as key: value

  def get_resources(self):
    """
      Provides the resources used in this transfer function.
      @ In, None
      @ Out, resources, set, set of resources used
    """
    return set(self._coefficients.keys())

  def get_coefficients(self):
    """
      Returns linear coefficients.
      @ In, None
      @ Out, coeffs, dict, coefficient mapping
    """
    return self._coefficients

  def set_io_signs(self, consumed, produced):
    """
      Fix up input/output signs, if interpretable
      @ In, consumed, list, list of resources consumed in the transfer
      @ In, produced, list, list of resources produced in the transfer
      @ Out, None
    """
    for res, coef in self.get_coefficients().items():
      if res in consumed:
        self._coefficients[res] = - np.abs(coef)
      elif res in produced:
        self._coefficients[res] = np.abs(coef)
      else:
        # should not be able to get here after IO gets checked!
        raise RuntimeError('While checking transfer coefficient, resource "{res}" was neither consumed nor produced!')
