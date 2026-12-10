# Copyright 2022, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Writes the WASP-formatted input definition (heron --definition, for the NEAMS Workbench) of an input
  specification. The layout matches what input_definition.emitDefinition writes for RAVEN InputData
  specifications, so the definition is unchanged as specifications move to HERON.
"""
from .spec import Node, ONE, ONE_TO_INFINITY
from .value_types import ValueType

# WASP value types for the XSD types of element text; xsd:string is the default and is not written
_VAL_TYPES: dict[str, str] = {'xsd:double': 'Real', 'xsd:integer': 'Int'}

def _indent(level: int) -> str:
  """
    Indentation for a nesting level
    @ In, level, int, nesting level
    @ Out, indent, str, two spaces per level
  """
  return ' ' * level * 2

def _line(*parts: object) -> str:
  """
    One line of the definition, with its parts joined by single spaces, as print() does
    @ In, parts, tuple, parts of the line
    @ Out, line, str, the line, ending in a newline
  """
  return ' '.join(str(p) for p in parts) + '\n'

def _description(text: str) -> str:
  """
    Puts a description on one line, as the WASP format requires
    @ In, text, str, description
    @ Out, text, str, one-line description
  """
  return text.replace('\n', ' ').replace(' ' * 15, ' ').replace('"', "'").replace(' ' * 9, '')

def _child_occurs(child: Node) -> tuple[str, str] | None:
  """
    Occurrences written for a child of a node whose children are ordered. As input_definition does for
    RAVEN specifications, a child that may occur at most once gets no occurrences written (so the
    default, any number, applies).
    @ In, child, Node, declaration of the child
    @ Out, occurs, tuple(str, str), minimum and maximum occurrences; None for the default
  """
  if child.occurs == ONE:
    return ('1', '1')
  if child.occurs == ONE_TO_INFINITY:
    return ('1', 'NoLimit')
  return None # ZERO_TO_INFINITY, and ZERO_TO_ONE as noted above

def _val_enums(value_type: ValueType, level: int) -> str:
  """
    Writes the allowed values of an enumeration or boolean
    @ In, value_type, ValueType, type with choices
    @ In, level, int, nesting level
    @ Out, text, str, the ValEnums line
  """
  return _line(_indent(level), 'ValEnums[', ' '.join(value_type.choices or ()), ']')

def node_definition(node: Node, level: int = 0, occurs: tuple[str, str] | None = None) -> str:
  """
    Writes the definition of a node and everything below it
    @ In, node, Node, declaration
    @ In, level, int, optional, nesting level
    @ In, occurs, tuple(str, str), optional, minimum and maximum occurrences; None for the default (0, NoLimit)
    @ Out, text, str, definition
  """
  text = _line(_indent(level), node.name, '{')
  if node.descr:
    text += _line(_indent(level + 1), f'Description="{_description(node.descr)}"')
  if occurs is not None:
    text += _line(_indent(level), 'MinOccurs=', occurs[0], ' MaxOccurs=', occurs[1])
  if node.children:
    for child in node.children:
      text += node_definition(child, level + 1, _child_occurs(child) if node.ordered else None)
  elif node.content is not None:
    xml_type = node.content.xml_type
    text += _line(_indent(level + 2), 'value{')
    if not xml_type.startswith('xsd:'):
      # enumerations and booleans have their own XSD types; their values are listed instead
      text += _val_enums(node.content, level + 3)
    elif xml_type != 'xsd:string':
      text += _line(_indent(level + 3), 'ValType=', _VAL_TYPES[xml_type])
    text += _line(_indent(level + 3), 'MinOccurs=0 MaxOccurs=NoLimit')
    text += _line(_indent(level + 2), '}')
  for attr in node.attrs:
    text += _line(_indent(level + 1), attr.name, '{')
    if attr.name == 'name':
      # the name attribute is the first value of a named element
      text += _line(_indent(level + 2), 'InputAliases["_0"]')
    elif attr.value_type.choices is not None:
      text += _line(_indent(level + 2), 'value{MinOccurs=1 MaxOccurs=1')
      text += _val_enums(attr.value_type, level + 3)
      text += _line(_indent(level + 2), '}')
    if attr.required:
      text += _line(_indent(level + 2), 'MinOccurs=1 MaxOccurs=1')
    else:
      text += _line(_indent(level + 3), 'MaxOccurs=1')
    text += _line(_indent(level + 2), "InputTmpl='attribute'")
    text += _line(_indent(level + 1), '} % end of attribute ', attr.name)
  if not node.children:
    text += _line(_indent(level + 1), "InputTmpl='leaf-element'")
  elif any(attr.name == 'name' for attr in node.attrs):
    text += _line(_indent(level + 1), "InputTmpl='named-element'")
  else:
    # without a name attribute, a value directly in the element is not allowed
    text += _line(_indent(level + 1), "InputTmpl='element'")
    text += _line(_indent(level + 1), 'value(UNKNOWN){}')
  text += _line(_indent(level), '} % end of element ', node.name)
  return text
