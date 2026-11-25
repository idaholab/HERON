# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Builds ValuedParams, and the ValuedParamHandlers that hold them, from their parsed input: a node such
  as <capacity> whose value is taken from one of the value sources (<fixed_value>, <ARMA>, ...).
"""
from typing import Any

from ..input_spec import ParsedNode
from ..xml_utils import new_node
from .fields import CONTENT, Field, present_values

# parsed input -> constructor argument, for each value source whose arguments are attributes or text
FIELDS: 'dict[str, tuple[Field, ...]]' = {
  'fixed_value': (Field(CONTENT, 'value'), Field('debug_value', 'debug_value')),
  'sweep_values': (Field(CONTENT, 'value'), Field('debug_value', 'debug_value')),
  'opt_bounds': (Field(CONTENT, 'value'), Field('debug_value', 'debug_value')),
  'variable': (Field(CONTENT, 'variable'),),
  # "variable" and "method" are optional in the input spec, but have always been needed
  'CSV': (Field(CONTENT, 'source'), Field('variable', 'variable', required=True)),
  'ARMA': (Field(CONTENT, 'source'), Field('variable', 'variable', required=True)),
  'Function': (Field(CONTENT, 'source'), Field('method', 'method', required=True)),
  'activity': (Field(CONTENT, 'resource'), Field('tracking', 'tracking')),
  'ROM': (Field('rom', 'rom'), Field('variable', 'variable')),
}
def value_source_kwargs(parsed: ParsedNode, comp_name: str, messenger: Any) -> dict[str, Any]:
  """
    Constructor arguments for a value source, from its parsed input. Only values the user wrote are given.
    @ In, parsed, ParsedNode, parsed value source (e.g. <fixed_value>); RAVEN's parsed nodes also work
    @ In, comp_name, str, name of the component the value belongs to, for messages
    @ In, messenger, object, object whose raiseAnError reports input errors (the ValuedParam being built)
    @ Out, kwargs, dict, keyword arguments for the ValuedParam constructor
  """
  tag = parsed.getName()
  kwargs = present_values(parsed, FIELDS.get(tag, ()))
  if tag == 'ROM':
    kwargs['inputs'] = rom_inputs(parsed, comp_name)
  elif tag == 'uncertainty':
    if not parsed.subparts:
      messenger.raiseAnError(RuntimeError, 'RandomVariable ValuedParam was requested but no distribution found in HERON XML input.')
    # one distribution is expected; any after the first are ignored, as before
    kwargs['distribution'] = distribution_xml(parsed.subparts[0])
  return kwargs

def rom_inputs(parsed: ParsedNode, comp_name: str) -> dict[str, Any]:
  """
    Builds the ValuedParamHandler for each input of a <ROM> value source
    @ In, parsed, ParsedNode, parsed <ROM>
    @ In, comp_name, str, name of the component the value belongs to, for messages
    @ Out, inputs, dict, {ROM input name: ValuedParamHandler}, in input order
  """
  # Kept from ROM.make_sub_vp: the handlers come from the module imported by its top-level name, as before,
  # so saved objects (heron.lib) name the same class. HERON's src directory is on sys.path when this runs.
  from ValuedParamHandler import ValuedParamHandler # type: ignore[import-not-found] # pylint: disable=import-outside-toplevel,import-error
  inputs: dict[str, Any] = {}
  for node in parsed.findAll('input'):
    name = node.parameterValues['name']
    inputs[name] = build_value(ValuedParamHandler(name), node, comp_name)
  return inputs

def distribution_xml(parsed: Any) -> Any:
  """
    Writes a parsed distribution back to XML, to be placed in the RAVEN workflow. Values are the
    converted values (e.g. attribute outcome="9" is 9.0) and element text is their str(), so empty text
    is "None"; this is what RAVEN's parsed nodes have always given.
    @ In, parsed, ParsedNode, parsed distribution node (e.g. <Normal>); RAVEN's parsed nodes also work
    @ Out, xml, xml.etree.ElementTree.Element, distribution node
  """
  xml = new_node(parsed.name)
  if parsed.parameterValues:
    xml.attrib = parsed.parameterValues
  if parsed.value != '':
    xml.text = str(parsed.value)
  for sub in parsed.subparts:
    xml.append(distribution_xml(sub))
  return xml

def build_value_source(parsed: ParsedNode, comp_name: str) -> Any:
  """
    Constructs the ValuedParam for a parsed value source
    @ In, parsed, ParsedNode, parsed value source (e.g. <fixed_value>); RAVEN's parsed nodes also work
    @ In, comp_name, str, name of the component the value belongs to, for messages
    @ Out, vp, ValuedParams.ValuedParam, the ValuedParam
  """
  from ..ValuedParams import factory # pylint: disable=import-outside-toplevel
  vp = factory.returnInstance(parsed.getName())
  vp.read(comp_name, parsed, None)
  return vp

def value_node_parts(parsed: Any) -> 'tuple[list[Any], Any, Any]':
  """
    Splits a parsed value node (e.g. <capacity>) into its value sources and add-ons
    @ In, parsed, ParsedNode, parsed value node; RAVEN's parsed nodes also work
    @ Out, sources, list, parsed value sources, in input order (one is expected)
    @ Out, multiplier, float or None, value of <multiplier>, or None if not given (the last one if repeated)
    @ Out, custom_input, list or None, unchecked children of <AdditionalInfo>, or None if not given
  """
  from ..ValuedParams import factory # pylint: disable=import-outside-toplevel
  known = factory.knownTypes()
  sources: list[Any] = []
  multiplier = None
  custom_input = None
  for sub in parsed.subparts:
    name = sub.getName()
    if name in known:
      sources.append(sub)
    elif name == 'multiplier':
      multiplier = sub.value
    elif name == 'AdditionalInfo':
      custom_input = sub.additionalInput
  return sources, multiplier, custom_input

def build_value(handler: Any, parsed: Any, comp_name: str) -> Any:
  """
    Fills a ValuedParamHandler from a parsed value node, as ValuedParamHandler.read does. Errors are
    raised in the order the reader raised them: the first value source is built before a second is
    rejected.
    @ In, handler, ValuedParamHandler, handler to fill; its name names the value
    @ In, parsed, ParsedNode, parsed value node (e.g. <capacity>); RAVEN's parsed nodes also work
    @ In, comp_name, str, name of the component the value belongs to, for messages
    @ Out, handler, ValuedParamHandler, the same handler
  """
  from ..ValuedParams import factory # pylint: disable=import-outside-toplevel
  sources, multiplier, custom_input = value_node_parts(parsed)
  if sources:
    handler.set_vp(build_value_source(sources[0], comp_name), multiplier=multiplier, custom_input=custom_input)
  if len(sources) > 1:
    handler.raiseAnError(IOError, 'Only one ValuedParam type can be used per node; received ' +
                         f'multiple for comp "{comp_name}" node <{parsed.getName()}>!')
  if not sources:
    # NOTE the handler names itself in this message using its ValuedParam, which it does not have, so
    # this raises AttributeError, not IOError. CashFlow relies on that (see input_builders.economics),
    # so it is kept until the message is fixed together with that use.
    handler.raiseAnError(IOError, f'Component "{comp_name}" node <{parsed.getName()}> expected a ValuedParam ' +
                         f'to define its value source, but none was found! Options include: {factory.knownTypes()}')
  return handler
