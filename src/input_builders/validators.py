# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Builds the validator in <validator> from its parsed input.
"""
from typing import Any

from ..input_spec import ParsedNode

# plain-valued child nodes of <Example> -> constructor argument
EXAMPLE_FIELDS: 'dict[str, str]' = {'delta': 'delta', 'tolerance': 'tolerance'}

def example_kwargs(parsed: ParsedNode) -> dict[str, Any]:
  """
    Constructor arguments for the Example validator, from its parsed input. Only values the user wrote are given.
    @ In, parsed, ParsedNode, parsed <Example> node; RAVEN's parsed nodes also work
    @ Out, kwargs, dict, keyword arguments for the Example constructor
  """
  kwargs: dict[str, Any] = {}
  for node_name, argument in EXAMPLE_FIELDS.items():
    node = parsed.findFirst(node_name)
    if node is not None:
      kwargs[argument] = node.value
  return kwargs

def build_validator(parsed: ParsedNode, messenger: Any) -> Any:
  """
    Constructs the validator a <validator> node asks for and reads its settings. If the node holds more
    than one validator the first is used, as it always has been. Validators that HERON provides are read
    from the parsed node. Any other, from the FARM plugin, is read with the RAVEN specification it
    declares, so RAVEN is used only then.
    @ In, parsed, ParsedNode, parsed <validator> node; RAVEN's parsed nodes also work
    @ In, messenger, Base, object the warning about extra validators goes through
    @ Out, validator, Validator, the validator
  """
  from ..validators.Factory import get_class, provided_names # pylint: disable=import-outside-toplevel
  # validators the specification does not declare are not parsed, but kept as XML
  entries = [(sub.getName(), sub) for sub in parsed.subparts] + [(xml.tag, xml) for xml in parsed.additionalInput]
  if not entries:
    raise IOError(f'<validator> needs a validator: one of <{">, <".join(provided_names())}>!')
  name, node = entries[0]
  typ = get_class(name)
  if typ is None:
    raise IOError(f'Unrecognized validator <{name}>! HERON provides <{">, <".join(provided_names())}>; '
                  'FARM_SISO and FARM_MIMO need the FARM plugin installed.')
  if len(entries) > 1:
    ignored = ', '.join(f'<{other}>' for other, _ in entries[1:])
    messenger.raiseAWarning(f'<validator> holds more than one validator; only <{name}> is used, and {ignored} will be ignored.')
  validator = typ()
  if hasattr(node, 'getName'):
    validator.read_input(node)
  else:
    # a FARM validator: it declares its input with a RAVEN specification, which is imported with it
    spec = typ.get_input_specs()()
    spec.parseNode(node)
    validator.read_input(spec)
  return validator
