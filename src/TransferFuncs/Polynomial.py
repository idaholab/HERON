
# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Transfer fucntions that are expressed as a polynomial relationship.
  For example, ax^2 + bxy + cy^2 + dx + ey = fm^2 + gmn + hn^2 + im + jn + k
"""
from collections import defaultdict

from .TransferFunc import TransferFunc
from HERON.src.input_spec.raven_compat import to_raven
from HERON.src.input_spec.transfer_funcs import POLY

class Polynomial(TransferFunc):
  """
    Represents a ValuedParam that is a polynomial relationship.
  """

  @classmethod
  def get_input_specs(cls):
    """
      Define parameters for a polynomial transfer function.
      @ In, None
      @ Out, spec, InputData, value-based spec
    """
    return to_raven(POLY)

  def __init__(self, coefficients=None):
    """
      Constructor.
      @ In, coefficients, dict, optional, {(resources): {(orders): coefficient}}
      @ Out, None
    """
    super().__init__()
    # coeffs, stored as { (resources): { (order): coeff, }, }
    # e.g., {(water, flour): {(1,1): 42, (1,2): 3.14},
    #        (water): {(1): 1.61} }
    self._coefficients = defaultdict(dict)
    for resources, orders in (coefficients or {}).items():
      self._coefficients[tuple(resources)].update(orders)

  def get_resources(self):
    """
      Provides the resources used in this transfer function.
      @ In, None
      @ Out, resources, set, set of resources used
    """
    res_set = set()
    for res_tup, ord_dict in self._coefficients.items():
      res_set = res_set.union(set(res_tup))
    return res_set

  def get_coefficients(self):
    """
      Returns linear coefficients.
      @ In, None
      @ Out, coeffs, dict, coefficient mapping
    """
    return self._coefficients
