
# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Values that are swept, optimized, or fixed in the "outer" workflow,
  so end up being constants in the "inner" workflow.
"""
from .ValuedParam import ValuedParam
from HERON.src.input_spec.raven_compat import to_raven
from HERON.src.input_spec.valued_params import PARAMETRIC, FIXED_VALUE, OPT_BOUNDS, SWEEP_VALUES

# class for custom dynamically-evaluated quantities
class Parametric(ValuedParam):
  """
    Represents a ValuedParam that takes fixed values from parametrization in the outer.
  """

  @classmethod
  def get_input_specs(cls):
    """
      Template for parameters that can take a value determined by the outer workflow, constant
      in the inner workflow.
      @ In, None
      @ Out, spec, InputData, value-based spec
    """
    return to_raven(PARAMETRIC)

  def __init__(self):
    """
      Constructor.
      @ In, None
      @ Out, None
    """
    super().__init__()
    self._parametric = None  # (low, high) for opt, sweep values for sweep, or fixed value for fixed
    self._debug_value = None # value to use if in debug mode (if desired by user)
    # NOTE that _parametric gets FIXED in the inner runs, becoming a constant
    # NOTE I think "_parametric" may only be set in the DispatchManager currently, and possibly
    #  only for Capacities. Perhaps we need a registry for valued params that keeps track
    #  of them for setting purposes.

  def read(self, comp_name, spec, mode, alias_dict=None):
    """
      Used to read valued param from XML input
      @ In, comp_name, str, name of component that this valued param will be attached to; only used for print messages
      @ In, spec, InputData params, input specifications
      @ In, mode, type of simulation calculation
      @ In, alias_dict, dict, optional, aliases to use for variable naming
      @ Out, needs, list, signals needed to evaluate this ValuedParam at runtime
    """
    super().read(comp_name, spec, mode, alias_dict=None)
    self._parametric = spec.value
    self._debug_value = spec.parameterValues.get('debug_value', None)
    return []

  def get_value(self, debug=False):
    """
      Get the value for this parametric source.
      @ In, debug, bool, optional if True then give debug value (if any)
      @ Out, value, None, value
    """
    if debug and self._debug_value is not None:
      return self._debug_value
    else:
      return self._parametric

  def set_value(self, value):
    """
      Set the value for this parametric source.
      Usually done in the Inner to fix a sampled property
      @ In, value, float, value
      @ Out, None
    """
    self._parametric = value

  def evaluate(self, inputs, target_var=None, aliases=None, custom_input=None):
    """
      Evaluate this ValuedParam, wherever it gets its data from
      @ In, inputs, dict, stuff from RAVEN, particularly including the keys 'meta' and 'raven_vars'
      @ In, target_var, str, optional, requested outgoing variable name if not None
      @ In, aliases, dict, optional, alternate variable names for searching in variables
      @ In, custom_input, list, optional, additional input nodes from user input
      @ Out, value, dict, dictionary of resulting evaluation as {vars: vals}
      @ Out, meta, dict, dictionary of meta (possibly changed during evaluation)
    """
    data = {target_var: self._parametric}
    return data, inputs

######
# dummy classes, just for changing descriptions, but they act the same as parameteric
class FixedValue(Parametric):
  """ For inputs that have a singular fixed value. """
  @classmethod
  def get_input_specs(cls):
    """
      make specifications
      @ In, None
      @ Out, spec, InputData, value-based spec
    """
    return to_raven(FIXED_VALUE)

class OptBounds(Parametric):
  """ For inputs that are optimized between lower, upper bounds. """
  @classmethod
  def get_input_specs(cls):
    """
      make specifications
      @ In, None
      @ Out, spec, InputData, value-based spec
    """
    return to_raven(OPT_BOUNDS)

class SweepValues(Parametric):
  """ For inputs that are parametrically evaluated at several points. """
  @classmethod
  def get_input_specs(cls):
    """
      make specifications
      @ In, None
      @ Out, spec, InputData, value-based spec
    """
    return to_raven(SWEEP_VALUES)
