# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Builds a component and its interaction (<produces>, <stores>, or <demands>) from their parsed input.
"""
from typing import Any

from ..input_spec import ParsedNode
from .fields import CONTENT, Field, present_values
from .valued_params import build_value

# attributes and text every interaction has
COMMON_FIELDS: 'tuple[Field, ...]' = (
  Field('dispatch', 'dispatch'),
)
# plain-valued child nodes -> constructor argument, for each interaction tag
FIELDS: 'dict[str, dict[str, str]]' = {
  'produces': {'consumes': 'consumes', 'ramp_limit': 'ramp_limit', 'ramp_freq': 'ramp_freq'},
  'stores': {'periodic_level': 'periodic_level', 'RTE': 'rte', 'max_charge_rate': 'max_charge_rate',
             'max_discharge_rate': 'max_discharge_rate'},
  'demands': {},
}
# child nodes whose value comes from a ValuedParam -> constructor argument
VALUE_NODES: 'dict[str, str]' = {
  'capacity': 'capacity', 'capacity_factor': 'capacity_factor', 'minimum': 'minimum',
  'initial_stored': 'initial_stored', 'strategy': 'strategy',
}

def transfer_function(parsed: ParsedNode, comp_name: str) -> Any:
  """
    Builds the transfer function in a <transfer> node
    @ In, parsed, ParsedNode, parsed <transfer>; RAVEN's parsed nodes also work
    @ In, comp_name, str, name of the component, for messages
    @ Out, transfer, TransferFunc or None, the transfer function; None if the node holds none
  """
  from ..TransferFuncs import factory # pylint: disable=import-outside-toplevel
  known = factory.knownTypes()
  transfer = None
  for sub in parsed.subparts:
    if sub.getName() in known:
      if transfer is not None:
        raise IOError(f'Component "{comp_name}": received multiple transfer functions in <transfer>!')
      transfer = factory.returnInstance(sub.getName())
      transfer.read(comp_name, parsed)
  return transfer

def interaction_kwargs(parsed: ParsedNode, comp_name: str | None) -> dict[str, Any]:
  """
    Constructor arguments for an interaction, from its parsed input. Only values the user wrote are given.
    @ In, parsed, ParsedNode, parsed <produces>, <stores>, or <demands>; RAVEN's parsed nodes also work
    @ In, comp_name, str, name of the component the interaction belongs to, for messages
    @ Out, kwargs, dict, keyword arguments for the interaction constructor (without messageHandler)
  """
  from ..ValuedParamHandler import ValuedParamHandler # pylint: disable=import-outside-toplevel
  tag = parsed.getName()
  name = '' if comp_name is None else comp_name # for messages
  kwargs: dict[str, Any] = {'comp_name': comp_name, 'resource': parsed.parameterValues['resource']}
  kwargs.update(present_values(parsed, COMMON_FIELDS))
  if 'dispatch' not in kwargs:
    raise IOError(f'Component "{comp_name}": <{tag}> needs a "dispatch" attribute (fixed, independent, or dependent)!')
  plain = FIELDS[tag]
  for sub in parsed.subparts:
    sub_tag = sub.getName()
    if sub_tag in VALUE_NODES:
      # a repeated node replaces the earlier one, as it always has
      kwargs[VALUE_NODES[sub_tag]] = build_value(ValuedParamHandler(f'_{sub_tag}'), sub, name)
      if sub_tag == 'capacity' and 'resource' in sub.parameterValues:
        kwargs['capacity_var'] = sub.parameterValues['resource']
    elif sub_tag == 'transfer':
      transfer = transfer_function(sub, name)
      if transfer is not None:
        kwargs['transfer'] = transfer
    elif sub_tag in plain:
      kwargs[plain[sub_tag]] = sub.value
  return kwargs

def build_interaction(parsed: ParsedNode, comp_name: str, messageHandler: Any = None) -> Any:
  """
    Constructs an interaction from its parsed input
    @ In, parsed, ParsedNode, parsed <produces>, <stores>, or <demands>; RAVEN's parsed nodes also work
    @ In, comp_name, str, name of the component the interaction belongs to
    @ In, messageHandler, object, optional, message backend for the interaction
    @ Out, interaction, Interaction, the interaction
  """
  from .. import Components # pylint: disable=import-outside-toplevel
  classes = {'produces': Components.Producer, 'stores': Components.Storage, 'demands': Components.Demand}
  return classes[parsed.getName()](messageHandler=messageHandler, **interaction_kwargs(parsed, comp_name))

def build_component(parsed: ParsedNode, component: Any = None) -> Any:
  """
    Constructs a component from its parsed input. The interaction is built first and the economics
    after it, since the cash flows refer to the component's interaction.
    @ In, parsed, ParsedNode, parsed <Component>; RAVEN's parsed nodes also work
    @ In, component, Component, optional, component to set up instead of making a new one
    @ Out, component, Component, the component
  """
  from ..Components import Component # pylint: disable=import-outside-toplevel
  from .economics import cash_flow_group_kwargs # pylint: disable=import-outside-toplevel
  from ..Economics import CashFlowGroup # pylint: disable=import-outside-toplevel
  name = parsed.parameterValues['name']
  handler = None if component is None else component.messageHandler
  interactions = [sub for sub in parsed.subparts if sub.getName() in FIELDS]
  if len(interactions) > 1:
    raise NotImplementedError(f'Currently each Component can only have one interaction (produces, stores, demands)! Check Component "{name}"')
  if not interactions:
    raise IOError(f'Component "{name}" needs one interaction: <produces>, <stores>, or <demands>!')
  econ_nodes = [sub for sub in parsed.subparts if sub.getName() == 'economics']
  if not econ_nodes:
    raise IOError(f'<economics> node missing from component "{name}"!')
  if len(econ_nodes) > 1:
    raise IOError(f'Component "{name}" has more than one <economics> node!')
  try:
    interaction = build_interaction(interactions[0], name, handler)
  except IOError:
    # the readers named the component here before passing the error on
    (component or Component()).raiseAWarning(f'Errors while reading component "{name}"!')
    raise
  if component is None:
    component = Component(name, interaction, messageHandler=handler)
  else:
    component.__init__(name, interaction, messageHandler=handler) # pylint: disable=unnecessary-dunder-call
  # economics last: the cash flows refer to the component
  component.set_economics(CashFlowGroup(component, **cash_flow_group_kwargs(econ_nodes[0], component)))
  return component
