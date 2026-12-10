# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  The probability distributions HERON supports in the <uncertainty> ValuedParam. They are declared in
  HERON.src.input_spec.distributions; this module keeps the names code outside the input specs uses.
"""
from HERON.src.input_spec.distributions import SUPPORTED
from HERON.src.input_spec.raven_compat import to_raven

def make_spec(dist):
  """
    Builds the RAVEN input specification for one supported distribution.
    @ In, dist, HERON.src.input_spec.Node, the distribution declaration, from SUPPORTED
    @ Out, spec, InputData.ParameterInput, input specification for the distribution node
  """
  return to_raven(dist)

__all__ = ['SUPPORTED', 'make_spec']
