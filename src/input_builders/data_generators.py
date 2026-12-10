# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Builds the data sources under <DataGenerators> (Placeholders) from their parsed input.
"""
import xml.etree.ElementTree as ET
from typing import Any

from .. import Placeholders
from ..input_spec import ParsedNode
from .fields import CONTENT, Field, present_values

# data source class for each <DataGenerators> child tag
CLASSES: dict[str, Any] = {
  'CSV': Placeholders.CSV,
  'ARMA': Placeholders.ARMA,
  'Function': Placeholders.Function,
  'ROM': Placeholders.ROM,
}

# input node part -> constructor argument, for each data source tag
FIELDS: 'dict[str, tuple[Field, ...]]' = {
  'CSV': (Field(CONTENT, 'source'), Field('name', 'name'), Field('variable', 'variables')),
  'ARMA': (Field(CONTENT, 'source'), Field('name', 'name'), Field('variable', 'variables'),
           Field('evalMode', 'eval_mode')),
  'Function': (Field(CONTENT, 'source'), Field('name', 'name')),
  'ROM': (Field(CONTENT, 'source'), Field('name', 'name')),
}

def data_generator_kwargs(parsed: ParsedNode) -> dict[str, Any]:
  """
    Constructor arguments for a data source, from its parsed input. Only values the user wrote are given.
    @ In, parsed, ParsedNode, parsed <DataGenerators> child (e.g. <CSV>)
    @ Out, kwargs, dict, keyword arguments for the data source constructor (without loc and messageHandler)
  """
  return present_values(parsed, FIELDS[parsed.getName()])

def build_data_generator(xml: ET.Element, loc: str, messageHandler: Any = None) -> Any:
  """
    Reads one <DataGenerators> child and constructs its data source, which finds and loads the source file.
    @ In, xml, xml.etree.ElementTree.Element, the <DataGenerators> child (e.g. <CSV>)
    @ In, loc, str, directory of the HERON input file; relative sources are found from here
    @ In, messageHandler, object, optional, message backend for the data source
    @ Out, source, Placeholders.Placeholder, the constructed data source
  """
  cls = CLASSES.get(xml.tag)
  if cls is None:
    raise IOError(f'Unrecognized DataGenerator: {xml.tag}')
  return build_parsed_data_generator(cls.get_input_specs().parse(xml), loc, messageHandler)

def build_parsed_data_generator(parsed: ParsedNode, loc: str, messageHandler: Any = None) -> Any:
  """
    Constructs a data source from its parsed input, which finds and loads the source file.
    @ In, parsed, ParsedNode, parsed <DataGenerators> child (e.g. <CSV>)
    @ In, loc, str, directory of the HERON input file; relative sources are found from here
    @ In, messageHandler, object, optional, message backend for the data source
    @ Out, source, Placeholders.Placeholder, the constructed data source
  """
  cls = CLASSES[parsed.getName()]
  return cls(loc=loc, messageHandler=messageHandler, **data_generator_kwargs(parsed))
