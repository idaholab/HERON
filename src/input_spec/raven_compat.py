# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Conversion between HERON declarations (Node) and RAVEN InputData specifications.

  to_raven lets a part of the input that is still declared with RAVEN InputData include a part already
  declared in HERON, while the input sections move to HERON one at a time. from_raven reads a RAVEN
  specification from outside HERON (e.g. a FARM validator's) as a Node. Only to_raven needs RAVEN, and it
  imports RAVEN when called, so importing this module does not.
"""
import importlib
from dataclasses import replace
from typing import Any

from .spec import Attr, Node
from .value_types import ValueType

# RAVEN InputTypes class for each HERON value type that is not an enumeration
_RAVEN_TYPES = {
  'string': 'StringType',
  'string_list': 'StringListType',
  'float': 'FloatType',
  'float_list': 'FloatListType',
  'integer': 'IntegerType',
  'integer_list': 'IntegerListType',
  'float_or_string': 'FloatOrStringType',
  'bool': 'BoolType',
}

# RAVEN InputData.Quantity member names for occurrences (minimum, maximum or None)
_QUANTITIES: dict[tuple[int, int | None], str] = {
  (0, None): 'zero_to_infinity',
  (0, 1): 'zero_to_one',
  (1, 1): 'one',
  (1, None): 'one_to_infinity',
}

def to_raven(node: Node) -> Any:
  """
    Builds a RAVEN InputData specification equivalent to a declaration. Every call builds new spec
    classes, since RAVEN's specs are mutable (popSub, addSub, addParam change the class) and each place a
    shared declaration is used must not see changes made in another.
    @ In, node, Node, declaration
    @ Out, spec, type, subclass of RAVEN's InputData.ParameterInput
  """
  input_data = importlib.import_module('ravenframework.utils.InputData')
  input_types = importlib.import_module('ravenframework.utils.InputTypes')
  return _to_raven(node, input_data, input_types)

def _raven_type(value_type: ValueType | None, input_types: Any) -> Any:
  """
    Finds the RAVEN InputTypes type matching a value type
    @ In, value_type, ValueType or None, HERON value type
    @ In, input_types, module, RAVEN's InputTypes
    @ Out, raven_type, type or None, RAVEN type
  """
  if value_type is None:
    return None
  if value_type.name in _RAVEN_TYPES:
    return getattr(input_types, _RAVEN_TYPES[value_type.name])
  if value_type.choices is not None:
    return input_types.makeEnumType(value_type.name, value_type.xml_type, list(value_type.choices))
  raise TypeError(f'No RAVEN InputTypes type matches value type "{value_type.name}"')

def _to_raven(node: Node, input_data: Any, input_types: Any) -> Any:
  """
    Builds the RAVEN specification for a declaration and everything below it
    @ In, node, Node, declaration
    @ In, input_data, module, RAVEN's InputData
    @ In, input_types, module, RAVEN's InputTypes
    @ Out, spec, type, subclass of RAVEN's InputData.ParameterInput
  """
  spec = input_data.parameterInputFactory(node.name, ordered=node.ordered, strictMode=node.strict,
                                          contentType=_raven_type(node.content, input_types),
                                          descr=node.descr, default=node.default)
  for attr in node.attrs:
    spec.addParam(attr.name, param_type=_raven_type(attr.value_type, input_types), required=attr.required,
                  default=attr.default, descr=attr.descr)
  for child in node.children:
    quantity = getattr(input_data.Quantity, _QUANTITIES[child.occurs])
    spec.addSub(_to_raven(child, input_data, input_types), quantity=quantity)
  if node.manual_ref is not None:
    spec.generateLatex = staticmethod(_latex_reference(node, input_data))
  return spec

def _latex_reference(node: Node, input_data: Any) -> Any:
  """
    Makes the generateLatex replacement for a node documented in its own manual section (manual_ref),
    writing what latex.node_latex writes for it
    @ In, node, Node, declaration
    @ In, input_data, module, RAVEN's InputData
    @ Out, generate, function, replacement with the arguments of InputData's generateLatex
  """
  def generate(recDepth: int = 0, sectionLevel: int = 1) -> str: # pylint: disable=invalid-name,unused-argument
    """
      Writes the user manual entry for the node as a reference to its own section
      @ In, recDepth, int, optional, recursion depth (indentation level) of this node
      @ In, sectionLevel, int, optional, unused; kept to match InputData's generateLatex
      @ Out, msg, str, LaTeX for this node
    """
    return str(input_data.doDent(recDepth) + f'\\item \\xmlNode{{{node.name}}}:\n' +
            input_data.wrapText(f'{node.descr} {node.manual_ref}', indent=input_data.doDent(recDepth, 1)) + '\n')
  return generate

def from_raven(spec: Any) -> Node:
  """
    Reads a RAVEN InputData specification as a declaration. The value types call RAVEN's own
    conversions, so the declaration parses as RAVEN does. Only the specification's attributes are used,
    so RAVEN is not imported.
    @ In, spec, type, subclass of RAVEN's InputData.ParameterInput
    @ Out, node, Node, equivalent declaration
  """
  ordered = spec.subOrder is not None
  occurs: dict[Any, tuple[int, int | None]] = {}
  if ordered:
    for sub, quantity in spec.subOrder:
      low, high = quantity.value
      occurs[sub] = (low, None if high == 2 else high) # RAVEN uses 2 for "no limit"
  children = [_with_occurs(from_raven(sub), occurs.get(sub)) for sub in spec.subs]
  attrs = [Attr(name, _from_raven_attr_type(info['type']), info['required'], info['description'], info['default'])
           for name, info in spec.parameters.items()]
  return Node(spec.getName(), descr=spec.description, content=_from_raven_type(spec.contentType),
              attrs=attrs, children=children, strict=spec.strictMode, default=spec.default, ordered=ordered)

def _with_occurs(node: Node, occurs: tuple[int, int | None] | None) -> Node:
  """
    Sets the occurrences of a child read from an ordered RAVEN specification
    @ In, node, Node, child declaration
    @ In, occurs, tuple(int, int or None) or None, occurrences; None keeps the default
    @ Out, node, Node, declaration with the occurrences
  """
  if occurs is None:
    return node
  return replace(node, occurs=occurs)

def _from_raven_attr_type(raven_type: Any) -> ValueType:
  """
    Wraps the RAVEN InputTypes type of an attribute, which always has one, as a value type
    @ In, raven_type, type, RAVEN type
    @ Out, value_type, ValueType, value type that converts with the RAVEN type
  """
  value_type = _from_raven_type(raven_type)
  if value_type is None:
    raise TypeError('RAVEN attribute specifications must have a type')
  return value_type

def _from_raven_type(raven_type: Any) -> ValueType | None:
  """
    Wraps a RAVEN InputTypes type as a value type
    @ In, raven_type, type or None, RAVEN type
    @ Out, value_type, ValueType or None, value type that converts with the RAVEN type
  """
  if raven_type is None:
    return None
  enum_list = getattr(raven_type, 'enumList', None)
  choices = tuple(enum_list) if enum_list else None
  return ValueType(raven_type.getName(), raven_type.convert, raven_type.generateLatexType(),
                   raven_type.getXMLType(), choices)

__all__ = ['to_raven', 'from_raven']
