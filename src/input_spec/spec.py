# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Declarations of XML input nodes (Node, Attr) and the parser that reads XML with them.

  A Node is plain, immutable data, so one declaration can be shared wherever that node is allowed and
  read by any number of generators (parser, user manual, input definition). Parsing produces
  ParsedNode objects, whose attribute and method names match RAVEN's parsed InputData nodes so the code
  that reads them does not change.
"""
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from .value_types import ValueType, STRING

# RAVEN InputData's text for undocumented nodes and attributes; kept so the manual reads the same
NO_DESCRIPTION = '-- no description yet --'
# RAVEN InputData's marker for "no default"; defaults are only documented, never filled in when parsing
NO_DEFAULT = 'no-default'
# allowed occurrences of a child node, as (minimum, maximum), with None for no maximum; these are the
# four RAVEN InputData.Quantity values
ZERO_TO_INFINITY: tuple[int, int | None] = (0, None)
ZERO_TO_ONE: tuple[int, int | None] = (0, 1)
ONE: tuple[int, int | None] = (1, 1)
ONE_TO_INFINITY: tuple[int, int | None] = (1, None)
_OCCURRENCES = (ZERO_TO_INFINITY, ZERO_TO_ONE, ONE, ONE_TO_INFINITY)

@dataclass(frozen=True)
class Attr:
  """
    Declaration of an XML attribute.
  """
  name: str
  value_type: ValueType = STRING
  required: bool = False
  descr: str = NO_DESCRIPTION
  default: object = NO_DEFAULT # shown in the user manual only; not filled in when parsing

  def __post_init__(self) -> None:
    """
      Checks that a required attribute has no default, as RAVEN InputData does
      @ In, None
      @ Out, None
    """
    if self.required and self.default != NO_DEFAULT:
      raise ValueError(f'Attribute "{self.name}" is required, so it cannot have a default')

@dataclass(frozen=True, eq=False)
class Node:
  """
    Declaration of an XML element: its text, attributes, and allowed child elements. Children of a
    strict node must be declared; a non-strict node keeps undeclared children, unparsed, in
    ParsedNode.additionalInput and ignores undeclared attributes.

    The fields after "strict" only change the documentation, as in RAVEN InputData: defaults are not
    filled in, and neither the order of children nor how often each occurs is checked when parsing.
  """
  name: str
  descr: str = NO_DESCRIPTION
  content: ValueType | None = None  # type of the element text; None keeps the raw text
  attrs: Sequence[Attr] = ()         # stored as a tuple
  children: Sequence['Node'] = ()    # stored as a tuple
  strict: bool = True
  default: object = NO_DEFAULT       # default of the element text, shown in the user manual
  # True if the children are documented as having to appear in the declared order; the input
  # definition then gives how often each child may occur (see "occurs")
  ordered: bool = False
  # how often this node may occur in a parent with ordered children, as (minimum, maximum or None)
  occurs: tuple[int, int | None] = ZERO_TO_INFINITY
  # if not None, the user manual documents this node in its own section, so where the node is allowed
  # the manual gives only its description followed by this text (e.g. a reference to that section),
  # without its attributes and children. The input definition still lists everything.
  manual_ref: str | None = None

  def __post_init__(self) -> None:
    """
      Stores attrs and children as tuples and checks that their names are unique
      @ In, None
      @ Out, None
    """
    object.__setattr__(self, 'attrs', tuple(self.attrs))
    object.__setattr__(self, 'children', tuple(self.children))
    if self.occurs not in _OCCURRENCES:
      raise ValueError(f'Node "{self.name}" occurrences {self.occurs} are not one of {_OCCURRENCES}')
    for kind, items in (('attribute', self.attrs), ('child node', self.children)):
      names = [item.name for item in items]
      duplicates = sorted({n for n in names if names.count(n) > 1})
      if duplicates:
        raise ValueError(f'Node "{self.name}" declares {kind}s more than once: {duplicates}')

  def child(self, name: str) -> 'Node | None':
    """
      Finds a declared child node by tag
      @ In, name, str, tag of the child
      @ Out, child, Node or None, declaration of the child, or None if not declared
    """
    return next((c for c in self.children if c.name == name), None)

  def with_attrs(self, *attrs: Attr, **changes: Any) -> 'Node':
    """
      Copies this declaration with more attributes, after the existing ones, for extending a shared
      declaration in one place it is used
      @ In, attrs, tuple(Attr), attributes to add
      @ In, changes, dict, other fields to change in the copy (e.g. descr)
      @ Out, node, Node, the copy
    """
    return replace(self, attrs=tuple(self.attrs) + attrs, **changes)

  def with_children(self, *children: 'Node', **changes: Any) -> 'Node':
    """
      Copies this declaration with more child nodes, after the existing ones, for extending a shared
      declaration in one place it is used
      @ In, children, tuple(Node), children to add
      @ In, changes, dict, other fields to change in the copy (e.g. descr)
      @ Out, node, Node, the copy
    """
    return replace(self, children=tuple(self.children) + children, **changes)

  def parse(self, xml: ET.Element) -> 'ParsedNode':
    """
      Reads an XML element according to this declaration. All problems found are reported together.
      @ In, xml, xml.etree.ElementTree.Element, element to read
      @ Out, parsed, ParsedNode, values read from the element
    """
    errors: list[str] = []
    parsed = _parse(self, xml, [self.name], errors)
    if errors:
      raise IOError('\n'.join(errors))
    return parsed

class ParsedNode:
  """
    Values read from one XML element. Attribute and method names (value, parameterValues, subparts,
    additionalInput, getName, findFirst, findAll) match RAVEN's parsed InputData nodes, so code written
    for those reads these unchanged.
  """
  def __init__(self, spec: Node) -> None:
    """
      Constructor
      @ In, spec, Node, declaration the element is read with
      @ Out, None
    """
    self.spec: Node = spec
    self.name: str = spec.name
    self.value: Any = None                       # converted element text
    self.parameterValues: dict[str, Any] = {}    # converted attributes, only those present in the XML
    self.subparts: list[ParsedNode] = []         # ParsedNode for each declared child, in XML order
    self.additionalInput: list[ET.Element] = []  # undeclared children of a non-strict node, as XML elements

  def getName(self) -> str:
    """
      Provides the tag of this node
      @ In, None
      @ Out, name, str, tag
    """
    return self.name

  def findFirst(self, name: str) -> 'ParsedNode | None':
    """
      Finds the first child node with a tag
      @ In, name, str, tag to find
      @ Out, sub, ParsedNode or None, first child with that tag, or None if there is none
    """
    return next((s for s in self.subparts if s.name == name), None)

  def findAll(self, name: str) -> 'list[ParsedNode]':
    """
      Finds all child nodes with a tag
      @ In, name, str, tag to find
      @ Out, subs, list(ParsedNode), children with that tag, in XML order
    """
    return [s for s in self.subparts if s.name == name]

  def popSub(self, name: str) -> None:
    """
      Does nothing. RAVEN's popSub removes a child from the declaration (the spec class), not from the
      parsed values, so it changes only later parses made with that same class. HERON code calls it on
      parsed nodes after parsing (Economics.CashFlow.set_reference_price). Declarations here are
      immutable and shared, so nothing is removed; code that relied on the removal must not use this.
      @ In, name, str, tag of the child declaration RAVEN would remove
      @ Out, None
    """

def _parse(spec: Node, xml: ET.Element, path: list[str], errors: list[str]) -> ParsedNode:
  """
    Reads an XML element and its children according to a declaration
    @ In, spec, Node, declaration
    @ In, xml, xml.etree.ElementTree.Element, element to read
    @ In, path, list(str), tags from the outermost parsed node down to this one, for messages
    @ In, errors, list(str), problems found; this function appends to it
    @ Out, parsed, ParsedNode, values read from the element
  """
  where = '.'.join(path)
  parsed = ParsedNode(spec)
  if spec.content is None:
    parsed.value = xml.text
  else:
    try:
      parsed.value = spec.content.convert(xml.text)
    except Exception as err: # any conversion failure is an input error
      errors.append(f'{where}: {err}')
  for attr in spec.attrs:
    if attr.name in xml.attrib:
      try:
        parsed.parameterValues[attr.name] = attr.value_type.convert(xml.attrib[attr.name])
      except Exception as err: # any conversion failure is an input error
        errors.append(f'{where}: attribute "{attr.name}": {err}')
    elif attr.required:
      errors.append(f'{where}: Required attribute "{attr.name}" not in "{xml.tag}"')
  if spec.strict:
    known = {attr.name for attr in spec.attrs}
    for key in xml.attrib:
      if key not in known:
        errors.append(f'{where}: "{key}" not in node attributes and strict mode on in "{xml.tag}"')
  for xml_child in xml:
    child_spec = spec.child(xml_child.tag)
    if child_spec is not None:
      parsed.subparts.append(_parse(child_spec, xml_child, path + [xml_child.tag], errors))
    elif spec.strict:
      allowed = ', '.join(c.name for c in spec.children)
      errors.append(f'{where}: Unrecognized input node "{xml_child.tag}"! Allowed: [{allowed}]')
    else:
      parsed.additionalInput.append(xml_child)
  return parsed
