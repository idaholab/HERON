
# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Defines the TransferFunc entity.
  These define the transfer functions for generating Components.
"""
from HERON.src.base import Base

from HERON.src.input_spec import Node
from HERON.src.input_spec.raven_compat import to_raven

# class for potentially dynamically-evaluated quantities
class TransferFunc(Base):
  """
    These define the transfer functions for generating Components.
  """

  @classmethod
  def get_input_specs(cls, name):
    """
      Define inputs for this VP.
      @ In, name, string, name for spec (tag)
      @ Out, spec, InputData, value-based spec
    """
    return to_raven(Node(name))

  def __init__(self):
    """
      Constructor.
      @ In, None
      @ Out, None
    """
    super().__init__()
    self.type = self.__class__.__name__ # class type, for easy checking

  def __repr__(self) -> str:
    """
      Return Object Representation String
      @ In, None
      @ Out, None
    """
    return "<HERON TransferFunc>"

  def read(self, comp_name, spec):
    """
      Used to read transfer function from XML input: sets this transfer function up again from the values
      in the input, through its constructor, so input and Python-built transfer functions are the same.
      @ In, comp_name, str, name of component that this transfer function is describing
      @ In, spec, ParsedNode, parsed <transfer> node; RAVEN's parsed nodes also work
      @ Out, None
    """
    from HERON.src.input_builders.transfer_funcs import transfer_kwargs # pylint: disable=import-outside-toplevel
    self.__init__(**transfer_kwargs(self.type, spec, comp_name, self)) # pylint: disable=unnecessary-dunder-call

  def check_io(self, inputs, outputs, comp_name):
    """
      Checks that the transfer function uses all and only the resources used by the component.
      @ In, inputs, list, list of input resources to check against.
      @ In, outputs, list, list of output resources to check against.
      @ In, comp_name, str, name of component that this transfer function is describing
      @ Out, None
    """
    used = self.get_resources()
    inps = set(inputs)
    outs = set(outputs)
    excess_inputs = inps - used
    excess_outputs = outs - used
    unrecog = used - inps.union(outs)
    if excess_inputs or excess_outputs or unrecog:
      msg = f'Transfer function for Component "{comp_name}" has a mismatch with consumed and produced!'
      msg += f'\n... All Consumed: {inps}'
      msg += f'\n... All Produced: {outs}'
      msg += f'\n... All in Transfer Function: {used}'
      if excess_inputs:
        msg += f'\n... Consumed but not used in transfer: {excess_inputs}'
      if excess_outputs:
        msg += f'\n... Produced but not used in transfer: {excess_outputs}'
      if unrecog:
        msg += f'\n... In transfer but not consumed or produced: {unrecog}'
      self.raiseAnError(IOError, msg)

  def set_io_signs(self, consumed, produced):
    """
      Fix up input/output signs, if interpretable
      @ In, consumed, list, list of resources consumed in the transfer
      @ In, produced, list, list of resources produced in the transfer
      @ Out, None
    """
    # nothing to do by default
