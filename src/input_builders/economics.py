# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Builds a component's economics (CashFlowGroup) and its cash flows from their parsed input.
"""
from typing import Any

from .fields import Field, present_values
from .valued_params import build_value, value_node_parts

# parsed <CashFlow> attribute -> CashFlow constructor argument
CASH_FLOW_FIELDS: 'tuple[Field, ...]' = (
  Field('name', 'name'),
  Field('type', 'cf_type'),
  Field('taxable', 'taxable'),
  Field('inflation', 'inflation'),
  Field('period', 'period'),
  Field('npv_exempt', 'npv_exempt'),
  # mult_target is deprecated and ignored; <levelized_cost/> sets the CashFlow's multiplication target
)
# CashFlow value nodes -> CashFlow constructor argument
VALUE_NODES = {'driver': 'driver', 'reference_driver': 'reference', 'scaling_factor_x': 'scale'}

def _value(name: str, parsed: Any, cf_name: str) -> Any:
  """
    Builds the ValuedParamHandler for one CashFlow value node
    @ In, name, str, name of the CashFlow member the value is for (e.g. '_driver')
    @ In, parsed, ParsedNode, parsed value node (e.g. <driver>); RAVEN's parsed nodes also work
    @ In, cf_name, str, name of the CashFlow, for messages
    @ Out, vp, ValuedParamHandler, the value
  """
  from ..ValuedParamHandler import ValuedParamHandler # pylint: disable=import-outside-toplevel
  return build_value(ValuedParamHandler(name), parsed, f'CashFlow \'{cf_name}\'')

def reference_price(parsed: Any, cf_name: str) -> 'tuple[Any, bool]':
  """
    Reads <reference_price>, whose value source may be left out when <levelized_cost/> is given: HERON
    then solves for the price, starting from 1.
    @ In, parsed, ParsedNode, parsed <reference_price>; RAVEN's parsed nodes also work
    @ In, cf_name, str, name of the CashFlow, for messages
    @ Out, alpha, ValuedParamHandler or None, the price, or None if HERON solves for it from 1
    @ Out, levelized, bool, True if <levelized_cost/> was given
  """
  levelized = any(sub.getName() == 'levelized_cost' for sub in parsed.subparts)
  sources, _, _ = value_node_parts(parsed)
  if not sources:
    if levelized:
      return None, True
    raise IOError(f'No <reference_price> node provided for CashFlow {cf_name}!')
  try:
    return _value('_alpha', parsed, cf_name), levelized
  except AttributeError as err:
    # Kept: an error inside the value source that surfaced as AttributeError (e.g. a ROM <input> with no
    # value source) has always fallen back to solving for the price when <levelized_cost/> is given.
    if levelized:
      return None, True
    raise IOError(f'No <reference_price> node provided for CashFlow {cf_name}!') from err

def cash_flow_kwargs(parsed: Any) -> dict[str, Any]:
  """
    Constructor arguments for a CashFlow, from its parsed input. Only values the user wrote are given.
    @ In, parsed, ParsedNode, parsed <CashFlow>; RAVEN's parsed nodes also work
    @ Out, kwargs, dict, keyword arguments for the CashFlow constructor (without component)
  """
  # required attributes are checked when parsing; they are read first so messages can name the CashFlow
  kwargs = present_values(parsed, CASH_FLOW_FIELDS)
  cf_name = kwargs['name']
  for sub in parsed.subparts:
    tag = sub.getName()
    if tag in VALUE_NODES:
      kwargs[VALUE_NODES[tag]] = _value(f'_{VALUE_NODES[tag]}', sub, cf_name)
    elif tag == 'reference_price':
      kwargs['alpha'], kwargs['levelized'] = reference_price(sub, cf_name)
    elif tag == 'depreciate':
      kwargs['depreciate'] = sub.value
    else:
      raise IOError(f'Unrecognized "CashFlow" node: {tag}')
  if 'levelized' not in kwargs:
    # A CashFlow without <reference_price> has always failed (formerly with an opaque UnboundLocalError)
    raise IOError(f'No <reference_price> node provided for CashFlow {cf_name}!')
  return kwargs

def cash_flow_group_kwargs(parsed: Any, component: Any) -> dict[str, Any]:
  """
    Constructor arguments for a CashFlowGroup, from a parsed <economics>
    @ In, parsed, ParsedNode, parsed <economics>; RAVEN's parsed nodes also work
    @ In, component, CashFlowUser, component the cash flows belong to
    @ Out, kwargs, dict, keyword arguments for the CashFlowGroup constructor (without component)
  """
  from ..Economics import CashFlow # pylint: disable=import-outside-toplevel
  kwargs: dict[str, Any] = {'cash_flows': []}
  for sub in parsed.subparts:
    if sub.getName() == 'lifetime':
      kwargs['lifetime'] = sub.value
    elif sub.getName() == 'CashFlow':
      kwargs['cash_flows'].append(CashFlow(component, **cash_flow_kwargs(sub)))
  return kwargs
