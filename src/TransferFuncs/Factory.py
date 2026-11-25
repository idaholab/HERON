
# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED

from HERON.src.input_spec.raven_compat import to_raven
from HERON.src.input_spec.transfer_funcs import transfer_node
from HERON.src.entity_factory import EntityFactory

from .Ratio import Ratio
from .Polynomial import Polynomial

class TransferFuncFactory(EntityFactory):
  """
    Factory for Transfer Functions
  """
  def make_input_specs(self, name, descr=None):
    """
      Fill input specs for the provided name and description.
      @ In, name, str, name of new spec
      @ In, descr, str, optional, description of spec
      @ Out, spec, InputData, specification
    """
    # declared in input_spec.transfer_funcs, with the transfer functions in registration order
    return to_raven(transfer_node(name, descr=descr))

factory = TransferFuncFactory('TransferFunc')

# fixed in inner
factory.registerType('ratio', Ratio)
factory.registerType('linear', Ratio)
factory.registerType('poly', Polynomial)
