# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Parses an input file, returning the objects therein.

  Reading an input has three steps: parse (check the XML against the input specification), build (construct
  the case, components, and data sources from the parsed input), and link (connect the components to the
  data sources they name, and initialize the case). A case, components, and data sources constructed from
  Python values instead of XML are linked with the same link function.
"""
import sys
import itertools as it
from collections import Counter
import xml.etree.ElementTree as ET

from . import Cases
from . import Components
from .input_spec import root
from .input_builders.case import build_case
from .input_builders.components import build_component
from .input_builders.data_generators import build_parsed_data_generator

# kinds of value source that refer to a data source (<DataGenerators> child) by name
SOURCE_KINDS = ('Function', 'ARMA', 'ROM', 'CSV')

def load(name):
  """
    Loads file into XML format
    @ In, name, str, name of file to read from
    @ Out, xml, ET.element, input as xml
  """
  return ET.parse(name).getroot()

def parse(xml, loc, messageHandler):
  """
    Read XML and produce object instances
    @ In, xml, ET.element, to read from
    @ In, loc, str, location of input xml
    @ In, messageHandler, RAVEN messageHandler, handler of messages
    @ Out, parse, dict, constructed entities
  """
  sections = parse_sections(xml)
  objects = build(sections, loc, messageHandler)
  link(objects['case'], objects['components'], objects['sources'])
  return objects

def parse_sections(xml):
  """
    Checks the sections of a HERON input (<Case>, <Components>, <DataGenerators>, <TestInfo>) against the
    input specification. All problems found are reported together. As always, only the first node of each
    section is read, other top-level nodes are ignored, and the tag of the root node is not checked.
    @ In, xml, ET.element, root node of the input
    @ Out, sections, dict, {section tag: ParsedNode}, for the sections present
  """
  for name in root.REQUIRED_SECTIONS:
    if xml.find(name) is None:
      raise IOError(f'<{name}> node is missing from HERON input file!')
  sections = {}
  errors = []
  for name in root.SECTIONS:
    node = xml.find(name)
    if node is None:
      continue
    try:
      sections[name] = root.HERON.child(name).parse(node)
    except IOError as err:
      errors.append(str(err))
  if errors:
    raise IOError('\n'.join(errors))
  if not sections['Components'].subparts:
    raise IOError('No <Component> nodes were found in the <Components> section!')
  return sections

def build(sections, loc, messageHandler):
  """
    Constructs the case, components, and data sources from the parsed sections of an input. The case is
    built first, as it always has been. <TestInfo> is only checked; HERON does not use its values.
    @ In, sections, dict, {section tag: ParsedNode}, from parse_sections
    @ In, loc, str, location of input xml
    @ In, messageHandler, object, handler of messages
    @ Out, objects, dict, {'case': Case, 'components': list(Component), 'sources': list(Placeholder)}
  """
  case = Cases.Case(loc, messageHandler=messageHandler)
  build_case(sections['Case'], loc, case=case)
  components = []
  for parsed in sections['Components'].subparts:
    comp = Components.Component(messageHandler=messageHandler)
    build_component(parsed, component=comp)
    components.append(comp)
  # TODO only load the generators we need?? it'd be a good idea ...
  sources = [build_parsed_data_generator(parsed, loc, messageHandler) for parsed in sections['DataGenerators'].subparts]
  return {'case': case,
          'components': components,
          'sources': sources,
         }

def link(case, components, sources):
  """
    Connects the components to the data sources they use, and initializes the case for writing workflows.
    Used both for inputs read from XML and for objects constructed from Python values.
    @ In, case, Cases.Case, the case, finalized
    @ In, components, list(Components.Component), the components
    @ In, sources, list(Placeholders.Placeholder), the data sources
    @ Out, None
  """
  check_source_variables(sources)
  link_sources(components, sources)
  # then do pre-writing initialization
  case.initialize(components, sources)

def check_source_variables(sources):
  """
    Checks that no variable is provided by more than one data source
    @ In, sources, list(Placeholders.Placeholder), the data sources
    @ Out, None
  """
  source_var_names = {source.name: source.get_variable() or [] for source in sources}
  name_counts = Counter(it.chain.from_iterable(source_var_names.values()))
  if duplicated := dict(filter(lambda x: x[1] > 1, name_counts.items())):
    raise ValueError(f"Multiple sources in <DataGenerators> node specify values for variables {list(duplicated.keys())}")

def link_sources(components, sources):
  """
    Gives each component the data sources its values name (e.g. the ARMA named in a <capacity>)
    @ In, components, list(Components.Component), the components
    @ In, sources, list(Placeholders.Placeholder), the data sources
    @ Out, None
  """
  for comp in components:
    found = {}
    for obj, info in comp.get_crossrefs().items():
      found[obj] = {}
      for attr, info in info.items():
        kind, name = info.get_source()
        # if not looking for a DataGenerator placeholder, then nothing more to do
        # if using "activity", also nothing to do
        if kind not in SOURCE_KINDS:
          continue
        # find it
        for source in sources:
          if source.is_type(kind) and source.name == name:
            found[obj][attr] = source
            break
        else:
          raise IOError(f'Requested source "{name}" for component "{comp.name}" was not found!')
    comp.set_crossrefs(found)

if __name__ == "__main__":
  inp = load(sys.argv[1])
  objects = parse(inp, None, None)
  for k, v in objects.items():
    print('  ', k, v)
