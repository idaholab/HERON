
# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Defines the ValuedParam entity.
  These are objects that need to return values, but come from
  a wide variety of different sources.
"""
from .ValuedParam import ValuedParam
from HERON.src.input_spec.raven_compat import to_raven
from HERON.src.input_spec.valued_params import ARMA

# class for potentially dynamically-evaluated quantities
class SyntheticHistory(ValuedParam):
  """
    Represents a ValuedParam that takes values directly from synthetic histories
    sampled in RAVEN.
  """
  # these types represent values that do not need to be evaluated at run time, as they are determined.
  @classmethod
  def get_input_specs(cls):
    """
      Template for parameters that can take a synthetic history generated from RAVEN-trained ARMA
      or SyntheticHistory reduced order model.
      @ In, None
      @ Out, spec, InputData, value-based spec
    """
    return to_raven(ARMA)

  def __init__(self, source=None, variable=None):
    """
      Constructor.
      @ In, source, str, optional, name of the synthetic history generator in <DataGenerators>
      @ In, variable, str, optional, name of the variable it provides
      @ Out, None
    """
    super().__init__()
    self._var_name = variable # name of the variable within the synth hist
    self._source_kind = 'ARMA'
    self._source_name = source

  def get_signals(self):
    """
      Provides the variables needed to evaluate the value at run time
      @ In, None
      @ Out, signals, list, the synthetic history variable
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
    if aliases is None:
      aliases = {}
    # set the outgoing name for the evaluation results
    key = self._var_name if not target_var else target_var
    # allow aliasing of complex variable names
    var_name = aliases.get(self._var_name, self._var_name)
    # the year/cluster indices have already been handled by the Dispatch Manager
    # -> we just need to know the time index
    t = inputs['HERON']['time_index']
    try:
      value = inputs['HERON']['RAVEN_vars'][var_name][t]
    except KeyError as e:
      self.raiseAnError(RuntimeError, f'variable "{var_name}" was not found among the RAVEN variables!')
    except IndexError as e:
      val = inputs['HERON']['RAVEN_vars'][var_name]
      self.raiseAnError(RuntimeError, f'Attempted to access variable "{var_name}" beyond the end of its length! ' +
                        f'Requested index {t} but max index is {len(val)-1}')
    return {key: value}, inputs
