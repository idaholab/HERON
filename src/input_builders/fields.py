# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Field tables: which parts of a parsed input node become which constructor arguments.
"""
from dataclasses import dataclass
from typing import Any

from ..input_spec import ParsedNode

# marks the element text (rather than an attribute) in a field table
CONTENT = '#content'

@dataclass(frozen=True)
class Field:
  """
    One entry of a field table: a part of the input node and the constructor argument it is passed as.
  """
  spec: str      # attribute name, or CONTENT for the element text
  argument: str  # constructor keyword argument

def present_values(parsed: ParsedNode, table: 'tuple[Field, ...]') -> dict[str, Any]:
  """
    Collects the values the user wrote, as constructor keyword arguments. The element text is always
    passed (None for an empty element); attributes only when present.
    @ In, parsed, ParsedNode, parsed input node
    @ In, table, tuple(Field), field table for this kind of node
    @ Out, kwargs, dict, {constructor argument: value}
  """
  kwargs: dict[str, Any] = {}
  for field in table:
    if field.spec == CONTENT:
      kwargs[field.argument] = parsed.value
    elif field.spec in parsed.parameterValues:
      kwargs[field.argument] = parsed.parameterValues[field.spec]
  return kwargs
