
# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Defines the ValuedParam entity StaticHistory.
  These are objects that need to return values, but come from
  a wide variety of different sources.
"""
from .ValuedParam import ValuedParam
from HERON.src.input_spec.raven_compat import to_raven
from HERON.src.input_spec.valued_params import CSV

# class for potentially dynamically-evaluated quantities
class StaticHistory(ValuedParam):
  """
    Represents a ValuedParam that takes values directly from a static CSV file.
  """

  @classmethod
  def get_input_specs(cls):
    """
      Template for parameters that can take a variable from a CSV file.
      @ In, None
      @ Out, spec, InputData, value-based spec
    """
    return to_raven(CSV)

  def __init__(self, source=None, variable=None):
    """
      Constructor.
      @ In, source, str, optional, name of the static history CSV in <DataGenerators>
      @ In, variable, str, optional, name of the variable it provides
      @ Out, None
    """
    super().__init__()
    self._var_name = variable # name of the variable within the static hist
    self._source_kind = 'CSV'
    self._source_name = source

  def get_signals(self):
    """
      Provides the variables needed to evaluate the value at run time
      @ In, None
      @ Out, signals, list, the CSV variable
    """
    return [self._var_name]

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
    aliases = {} if aliases is None else aliases
    # set the outgoing name for the evaluation results
    key = self._var_name if not target_var else target_var
    # allow aliasing of complex variable names
    var_name = aliases.get(self._var_name, self._var_name)
    # the year/cluster indices have already been handled by the Dispatch Manager
    # -> we just need to know the time index
    t = inputs['HERON']['time_index']
    try:
      value = inputs['HERON']['RAVEN_vars'][var_name][t]
    except KeyError:
      self.raiseAnError(
        RuntimeError,
        f'variable "{var_name}" was not found among the RAVEN variables!' +
        f'Please check to ensure the provided CSV file contains "{var_name}" as a header'
      )
    except IndexError:
      val = inputs['HERON']['RAVEN_vars'][var_name]
      self.raiseAnError(
        RuntimeError,
        f'Attempted to access variable "{var_name}" beyond the end of its length! ' +
        f'Requested index {t} but max index is {len(val)-1}'
      )
    else:
      return {key: value}, inputs
