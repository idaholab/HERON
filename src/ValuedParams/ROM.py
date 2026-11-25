
# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Defines the ValuedParam entity.
  These are objects that need to return values, but come from
  a wide variety of different sources.
"""
import numpy as np
from .ValuedParam import ValuedParam
from HERON.src.input_spec.raven_compat import to_raven
from HERON.src.input_spec.valued_params import ROM as ROM_SPEC


class ROM(ValuedParam):
  """
    Represents a ValuedParam that takes values from RAVEN ReducedOrderModel instances.
    The evaluation involves sending in expected inputs and receiving outputs.
  """
  # these types represent values that do not need to be evaluated at run time, as they are determined.
  @classmethod
  def get_input_specs(cls):
    """
      Template for parameters that can take values evaluated from a RAVEN ROM.
      @ In, None
      @ Out, spec, InputData, value-based spec
    """
    return to_raven(ROM_SPEC)

  def __init__(self, rom=None, variable=None, inputs=None):
    """
      Constructor.
      @ In, rom, str, optional, name of the ROM in <DataGenerators>
      @ In, variable, str, optional, name of the ROM output that gives the value
      @ In, inputs, dict, optional, {ROM input name: ValuedParamHandler} giving each ROM input
      @ Out, None
    """
    super().__init__()
    self._source_kind = 'ROM'
    self._source_name = rom    # name of source ROM
    self._inputs = {}          # map of {name: VP} for all input sources to ROM
    self._output = variable    # name of output that should be used
    for name, vp in (inputs or {}).items():
      self.add_input(name, vp)

  def add_input(self, name, vp):
    """
      Sets where one input of the ROM comes from
      @ In, name, str, name of the ROM input
      @ In, vp, ValuedParamHandler, gives the input's value
      @ Out, None
    """
    self._inputs[name] = {'vp': vp, 'signals': [vp.get_signals()]}

  def get_signals(self):
    """
      Provides the variables needed to evaluate the value at run time
      @ In, None
      @ Out, signals, list, the ROM's name, then the signals of each input
    """
    signals = [self._source_name]
    for info in self._inputs.values():
      signals.extend(info['vp'].get_signals())
    return signals

  def evaluate(self, inputs, target_var=None, aliases=None, custom_input=None):
    """
      Evaluate this ValuedParam, wherever it gets its data from
      @ In, inputs, dict, run information from RAVEN, including meta and other run info
      @ In, target_var, str, optional, requested outgoing variable name if not None
      @ In, aliases, dict, optional, alternate variable names for searching in variables
      @ In, custom_input, list, optional, additional input nodes from user input
      @ Out, value, dict, dictionary of resulting evaluation as {vars: vals}
      @ Out, inputs, dict, possibly-modified dictionary of run information
    """
    if aliases is None:
      aliases = {}
    # set the outgoing name for the evaluation results
    key = self._var_name if not target_var else target_var
    # allow aliasing of complex variable names
    var_name = aliases.get(self._output, self._output)
    # the year/cluster indices have already been handled by the Dispatch Manager
    rlz = {}
    ## get the inputs from the input VPs
    for inp_name, inp_info in self._inputs.items():
      vp = inp_info['vp']
      res, _ = vp.evaluate(inputs, target_var=inp_name, aliases=aliases)
      rlz[inp_name] = np.atleast_1d(res[inp_name])
    ## run ROM
    res = self._target_obj.evaluate(rlz)[var_name]
    # NOTE assuming always at least 1d, which is true for RAVEN ROMs I think?
    # TODO can we check this using something more robust?
    if len(res) > 1:
      t = inputs['HERON']['time_index']
      res = res[t]
    else:
      res = res[0]
    return {key: res}, inputs
