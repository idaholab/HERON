# Copyright 2022, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Writes the WASP-formatted input definition (heron --definition, for the NEAMS Workbench) of an input
  specification. The layout matches what input_definition.emitDefinition writes for RAVEN InputData
  specifications, so the definition is unchanged as specifications move to HERON.
"""
from .spec import Node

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
      text += node_definition(child, level + 1)
  elif node.content is not None:
    text += _line(_indent(level + 2), 'value{')
    if node.content.xml_type != 'xsd:string':
      text += _line(_indent(level + 3), 'ValType=', _VAL_TYPES[node.content.xml_type])
    text += _line(_indent(level + 3), 'MinOccurs=0 MaxOccurs=NoLimit')
    text += _line(_indent(level + 2), '}')
  for attr in node.attrs:
    text += _line(_indent(level + 1), attr.name, '{')
    if attr.name == 'name':
      # the name attribute is the first value of a named element
      text += _line(_indent(level + 2), 'InputAliases["_0"]')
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
