# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Builds the dispatcher in <dispatcher> from its parsed input.
"""
from typing import Any

from ..input_spec import ParsedNode

def custom_kwargs(parsed: ParsedNode) -> dict[str, Any]:
  """
    Constructor arguments for the custom dispatcher, from its parsed input
    @ In, parsed, ParsedNode, parsed <custom> node; RAVEN's parsed nodes also work
    @ Out, kwargs, dict, keyword arguments for the Custom constructor (without messageHandler)
  """
  location = parsed.findFirst('location')
  if location is None:
    raise RuntimeError('No <location> provided for <custom> dispatch strategy in <Case>!')
  if location.value is None:
    raise RuntimeError('The <location> of the <custom> dispatch strategy in <Case> is empty!')
  return {'location': location.value}

def build_dispatcher(parsed: ParsedNode, messenger: Any) -> Any:
  """
    Constructs the dispatcher a <dispatcher> node asks for and reads its settings. If the node holds more
    than one dispatch strategy the first is used, as it always has been.
    @ In, parsed, ParsedNode, parsed <dispatcher> node; RAVEN's parsed nodes also work
    @ In, messenger, Base, object the dispatcher's messages and the warning about extra strategies go through
    @ Out, dispatcher, Dispatcher, the dispatcher
  """
  from ..dispatch.Factory import known # pylint: disable=import-outside-toplevel
  if not parsed.subparts:
    raise IOError(f'<dispatcher> needs a dispatch strategy: one of <{">, <".join(known)}>!')
  strategy = parsed.subparts[0]
  dispatcher = known[strategy.getName()]()
  if messenger.messageHandler is not None:
    dispatcher.messageHandler = messenger.messageHandler
  if len(parsed.subparts) > 1:
    ignored = ', '.join(f'<{sub.getName()}>' for sub in parsed.subparts[1:])
    messenger.raiseAWarning(f'<dispatcher> holds more than one dispatch strategy; only <{strategy.getName()}> is '
                            f'used, and {ignored} will be ignored.')
  dispatcher.read_input(strategy)
  return dispatcher
