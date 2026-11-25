
# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Custom user-defined dynamically-evaluated quantities
"""
from .ValuedParam import ValuedParam
from HERON.src.input_spec.raven_compat import to_raven
from HERON.src.input_spec.valued_params import FUNCTION

# class for custom dynamically-evaluated quantities
class Function(ValuedParam):
  """
    Represents a ValuedParam that takes values from a custom user-defined Python method.
  """

  @classmethod
  def get_input_specs(cls):
    """
      Template for parameters that can take output of a custom Python method.
      @ In, None
      @ Out, spec, InputData, value-based spec
    """
    return to_raven(FUNCTION)

  def __init__(self, source=None, method=None):
    """
      Constructor.
      @ In, source, str, optional, name of the Function in <DataGenerators>
      @ In, method, str, optional, name of the method in its module that gives the value
      @ Out, None
    """
    super().__init__()
    self._method_name = method # name of the method within the module
    self._source_kind = 'Function'
    self._source_name = source

  def get_signals(self):
    """
      Provides the variables needed to evaluate the value at run time
      @ In, None
      @ Out, signals, list, the method name
    """
    return [self._method_name]

  def evaluate(self, inputs, target_var=None, aliases=None, custom_input=None):
    """
      Evaluate this ValuedParam, wherever it gets its data from
      @ In, inputs, dict, stuff from RAVEN, particularly including the keys 'meta' and 'raven_vars'
      @ In, target_var, str, optional, requested outgoing variable name if not None
      @ In, aliases, dict, optional, alternate variable names for searching in variables
      @ In, custom_input, list, optional, additional input nodes from user input
      @ Out, data, dict, dictionary of resulting evaluation as {vars: vals}
      @ Out, meta, dict, dictionary of meta (possibly changed during evaluation)
    """
    if aliases is None:
      aliases = {}
    if custom_input is not None:
      inputs['HERON']['custom_input'] = custom_input
    # TODO how to handle aliases for functions?
    # the "request" is what we're asking for from the function, the first argument given.
    # -> note it can be None if the function is not a transfer-type function
    request = inputs.pop('request', None)
    data, meta = self._target_obj.evaluate(self._method_name, request, inputs)
    return data, meta
