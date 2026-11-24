
# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED

from HERON.src.input_spec.raven_compat import to_raven
from HERON.src.input_spec.valued_params import value_node, ALLOWED
from HERON.src.entity_factory import EntityFactory

from .SyntheticHistory import SyntheticHistory
from .StaticHistory import StaticHistory
from .ROM import ROM
from .Function import Function
from .Parametric import FixedValue, OptBounds, SweepValues
from .Variable import Variable
from .Activity import Activity
from .RandomVariable import RandomVariable

class ValuedParamFactory(EntityFactory):
  """
    Factory for ValuedParams
  """
  def __init__(self, *args):
    """
      Instantiate
      @ In, args, list, positional arguments
      @ Out, None
    """
    super().__init__(*args)
    # TODO registered_entities = [] # for filling in values

  def make_input_specs(self, name, descr=None, allowed=None, kind='singular'):
    """
      Fill input specs for the provided name and description.
      @ In, name, str, name of new spec
      @ In, descr, str, optional, description of spec
      @ In, allowed, list, optional, string list of allowable types of ValuedParam. Overrides "kind".
      @ In, kind, str, optional, kind of ValuedParam grouping (default)
      @ Out, spec, InputData, specification
    """
    # declared in input_spec.valued_params; the value sources are listed in registration order
    return to_raven(value_node(name, descr=descr, allowed=allowed, kind=kind))

factory = ValuedParamFactory('ValuedParam')

# fixed in inner
factory.registerType('fixed_value', FixedValue)
factory.registerType('sweep_values', SweepValues)
factory.registerType('opt_bounds', OptBounds)
factory.registerType('variable', Variable)
# frequent revaluation
factory.registerType('CSV', StaticHistory)
factory.registerType('ARMA', SyntheticHistory)
factory.registerType('ROM', ROM)
factory.registerType('Function', Function)
factory.registerType('activity', Activity)
factory.registerType('uncertainty', RandomVariable)

# map of "kinds" of ValuedParams to the default acceptable ValuedParam types; declared with the input
# specs, and kept here under its old name
allowable = ALLOWED
