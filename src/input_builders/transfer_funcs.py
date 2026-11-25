# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Builds transfer functions from their parsed input: the <transfer> node of a component's interaction.
"""
from collections import defaultdict
from typing import Any

def ratio_kwargs(parsed: Any) -> dict[str, Any]:
  """
    Constructor arguments for a Ratio, from its parsed input
    @ In, parsed, ParsedNode, parsed <ratio> or <linear>; RAVEN's parsed nodes also work
    @ Out, kwargs, dict, keyword arguments for the Ratio constructor
  """
  return {'coefficients': {rate.parameterValues['resource']: rate.value for rate in parsed.findAll('rate')}}

def polynomial_kwargs(parsed: Any) -> dict[str, Any]:
  """
    Constructor arguments for a Polynomial, from its parsed input
    @ In, parsed, ParsedNode, parsed <poly>; RAVEN's parsed nodes also work
    @ Out, kwargs, dict, keyword arguments for the Polynomial constructor
  """
  coefficients: dict[tuple[str, ...], dict[tuple[int, ...], float]] = defaultdict(dict)
  for coeff in parsed.findAll('coeff'):
    resource = coeff.parameterValues['resource']
    order = coeff.parameterValues['order']
    coefficients[tuple(resource)][tuple(order)] = coeff.value
  return {'coefficients': coefficients}

def transfer_kwargs(kind: str, transfer: Any, comp_name: str, messenger: Any) -> dict[str, Any]:
  """
    Constructor arguments for a transfer function, from the <transfer> node that holds it
    @ In, kind, str, class name of the transfer function, 'Ratio' or 'Polynomial'
    @ In, transfer, ParsedNode, parsed <transfer>; RAVEN's parsed nodes also work
    @ In, comp_name, str, name of the component, for messages
    @ In, messenger, object, object whose raiseAnError and raiseAWarning report input problems
    @ Out, kwargs, dict, keyword arguments for the transfer function constructor
  """
  if kind == 'Polynomial':
    return polynomial_kwargs(transfer.findFirst('poly'))
  node = transfer.findFirst('ratio')
  # ALIAS SUPPORT
  if node is None:
    node = transfer.findFirst('linear')
    if node is None:
      messenger.raiseAnError(IOError, f'Unrecognized transfer function for component "{comp_name}": "{transfer.name}"')
    messenger.raiseAWarning('"linear" has been deprecated and will be removed in the future; see "ratio" transfer function!')
  return ratio_kwargs(node)
