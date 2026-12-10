# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Unit tests for the specification of a whole HERON input (src/input_spec/root.py), the input loader
  (src/input_loader.py: parse, build, link), building a study from Python values, and the input
  documentation (user manual, input definition) being made without RAVEN. Runs without RAVEN.
"""
import ast
import contextlib
import io
import os
import sys
import tempfile
import unittest
import uuid
import xml.etree.ElementTree as ET

import pytest

# Load HERON tools
HERON_LOC = os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir]*4))
sys.path.append(HERON_LOC)
from HERON.src import input_loader
from HERON.src import input_definition
from HERON.src.input_spec import root, ParsedNode
from HERON.src.input_spec import case as case_specs, components as component_specs
from HERON.src.input_spec import data_generators as data_generator_specs, test_info as test_info_specs
from HERON.src.Cases import Case
from HERON.src.Components import Component, Demand
from HERON.src.Economics import CashFlow, CashFlowGroup
from HERON.src.Placeholders import Function
from HERON.src.dispatch.CustomDispatcher import Custom
from HERON.src.ValuedParams import factory as vp_factory
from HERON.src.ValuedParamHandler import ValuedParamHandler
sys.path.pop()

from test_values_economics import BuilderTest, state # pylint: disable=wrong-import-order

pytestmark = pytest.mark.raven_free

# the HERON source directory: src/ in this checkout
SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir]*3, 'src'))

CASE = ('<Case name="c"><mode>sweep</mode>'
        '<time_discretization><end_time>10</end_time><num_steps>10</num_steps></time_discretization>'
        '<economics><ProjectTime>30</ProjectTime><DiscountRate>0.08</DiscountRate></economics>'
        '<dispatcher><custom><location>my_dispatch.py</location></custom></dispatcher></Case>')
COMPONENT = ('<Component name="load"><demands resource="e" dispatch="fixed">'
             '<capacity><Function method="demand">funcs</Function></capacity></demands>'
             '<economics><lifetime>20</lifetime>'
             '<CashFlow name="sales" type="repeating" taxable="True" inflation="none">'
             '<driver><fixed_value>1</fixed_value></driver>'
             '<reference_price><fixed_value>-5</fixed_value></reference_price></CashFlow></economics></Component>')

def heron_xml(case=CASE, components=f'<Components>{COMPONENT}</Components>', generators=None, extra=''):
  """
    Makes a HERON input
    @ In, case, str, optional, the <Case> node
    @ In, components, str, optional, the <Components> node
    @ In, generators, str, optional, the <DataGenerators> node; one Function data source if None
    @ In, extra, str, optional, other top-level nodes
    @ Out, xml, ET.Element, the root node
  """
  if generators is None:
    generators = '<DataGenerators><Function name="funcs">{module}.py</Function></DataGenerators>'
  return f'<HERON>{case}{components}{generators}{extra}</HERON>'

class TestRootSpec(unittest.TestCase):
  """ The specification of a whole HERON input """

  def test_sections(self):
    """
      The root holds the four sections, which are the declarations used to read each one
      @ In, None
      @ Out, None
    """
    self.assertEqual(root.SECTIONS, ('Case', 'Components', 'DataGenerators', 'TestInfo'))
    self.assertIs(root.HERON.child('Case'), case_specs.CASE)
    self.assertIs(root.HERON.child('TestInfo'), test_info_specs.TEST_INFO)
    self.assertEqual(root.COMPONENTS.children, (component_specs.COMPONENT,))
    self.assertEqual([c.name for c in root.DATA_GENERATORS.children], ['CSV', 'ARMA', 'Function', 'ROM'])
    self.assertIs(root.DATA_GENERATORS.child('ARMA'), data_generator_specs.ARMA)
    self.assertTrue(set(root.REQUIRED_SECTIONS) < set(root.SECTIONS))

  def test_root_not_strict(self):
    """
      Other top-level nodes are kept unread, and the root tag is not checked
      @ In, None
      @ Out, None
    """
    parsed = root.HERON.parse(ET.fromstring('<anything><Notes>text</Notes></anything>'))
    self.assertEqual([e.tag for e in parsed.additionalInput], ['Notes'])

  def test_sections_strict(self):
    """
      <Components> accepts only <Component> nodes, and <DataGenerators> only the four data sources
      @ In, None
      @ Out, None
    """
    with self.assertRaisesRegex(IOError, 'Components: Unrecognized input node "component"! Allowed: \\[Component\\]'):
      root.COMPONENTS.parse(ET.fromstring('<Components><component name="x"/></Components>'))
    with self.assertRaisesRegex(IOError, 'Unrecognized input node "HDF5"! Allowed: \\[CSV, ARMA, Function, ROM\\]'):
      root.DATA_GENERATORS.parse(ET.fromstring('<DataGenerators><HDF5 name="h">a.h5</HDF5></DataGenerators>'))

class TestDocumentationWithoutRaven(unittest.TestCase):
  """ The input definition and user manual come from HERON's own input specifications """

  def test_input_definition(self):
    """
      The input definition lists every section, with the components and data sources inside their sections
      @ In, None
      @ Out, None
    """
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
      input_definition.print_input_definition()
    lines = out.getvalue().splitlines()
    self.assertEqual(lines[0], '%-START-SON-DEFINITION-%')
    self.assertEqual(lines[-1], '%-END-SON-DEFINITION-%')
    self.assertIn(' Case {', lines)
    self.assertIn('Components{ MinOccurs=1 InputTmpl=element', lines)
    self.assertIn(' Component {', lines)
    self.assertIn('DataGenerators{ MinOccurs=1 InputTmpl=element', lines)
    self.assertIn('   ROM {', lines)
    self.assertIn(' TestInfo {', lines)
    self.assertEqual(lines[-2], ' value(UNKNOWN){}')
    self.assertNotIn('INPUT SPEC ERROR', out.getvalue())

  def test_no_raven_input_data(self):
    """
      The input specification, builders, loader, and documentation writers import nothing from RAVEN, and
      the objects they build do not import RAVEN's InputData or InputTypes. Only the RAVEN compatibility
      module (for FARM validators) may.
      @ In, None
      @ Out, None
    """
    no_raven = [os.path.join(SRC_DIR, 'input_loader.py'), os.path.join(SRC_DIR, 'input_definition.py'),
                os.path.join(SRC_DIR, os.pardir, 'doc', 'user_manual', 'script', 'collect_tex.py')]
    for package in ('input_spec', 'input_builders'):
      directory = os.path.join(SRC_DIR, package)
      no_raven += [os.path.join(directory, f) for f in sorted(os.listdir(directory)) if f.endswith('.py')]
    no_raven.remove(os.path.join(SRC_DIR, 'input_spec', 'raven_compat.py'))
    # these import other parts of RAVEN only where needed (e.g. Placeholders loads a ROM with RAVEN)
    no_input_data = [os.path.join(SRC_DIR, f) for f in ('Cases.py', 'Components.py', 'Placeholders.py')]
    for path in no_raven + no_input_data:
      with self.subTest(file=os.path.relpath(path, SRC_DIR)):
        found = {n for n in self._imports(path) if 'InputData' in n or 'InputTypes' in n}
        if path in no_raven:
          found |= {n for n in self._imports(path) if n.split('.')[0] in ('ravenframework', 'TEAL', 'FARM')}
        self.assertFalse(found)

  @staticmethod
  def _imports(path):
    """
      Names a Python file imports, anywhere in it (including inside functions)
      @ In, path, str, the file
      @ Out, names, set(str), imported modules, and module.name for each name imported from a module
    """
    with open(path, encoding='utf-8') as f:
      tree = ast.parse(f.read())
    names = set()
    for node in ast.walk(tree):
      if isinstance(node, ast.Import):
        names.update(alias.name for alias in node.names)
      elif isinstance(node, ast.ImportFrom):
        names.add(node.module or '')
        names.update(f'{node.module}.{alias.name}' for alias in node.names)
    return names

class LoaderTest(BuilderTest):
  """ Makes a directory with a Function data source module and a custom dispatcher """

  def setUp(self):
    """
      Writes the files an input refers to
      @ In, None
      @ Out, None
    """
    super().setUp()
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.loc = tmp.name
    # a unique module name, so modules imported by different tests do not collide in sys.modules
    self.module = f'heron_test_loader_{uuid.uuid4().hex}'
    with open(os.path.join(self.loc, f'{self.module}.py'), 'w', encoding='utf-8') as f:
      f.write('def demand(request, meta):\n  return {"e": -1.0}, meta\n')
    with open(os.path.join(self.loc, 'my_dispatch.py'), 'w', encoding='utf-8') as f:
      f.write('def dispatch(meta, state):\n  return state\n')
    self.addCleanup(self._unload)
    # relative paths in the input (the custom dispatcher) are found from the current directory
    cwd = os.getcwd()
    os.chdir(self.loc)
    self.addCleanup(os.chdir, cwd)

  def _unload(self):
    """
      Undoes the imports the Function data source and custom dispatcher make
      @ In, None
      @ Out, None
    """
    for name in (self.module, 'my_dispatch'):
      sys.modules.pop(name, None)
    while self.loc in sys.path:
      sys.path.remove(self.loc)
    python_path = os.environ.get('PYTHONPATH', '').split(os.pathsep)
    if self.loc in python_path:
      os.environ['PYTHONPATH'] = os.pathsep.join(p for p in python_path if p != self.loc)

  def load(self, text):
    """
      Reads an input as HERON does
      @ In, text, str, the input, with "{module}" for the name of the Function module
      @ Out, objects, dict, the case, components, and sources
    """
    return input_loader.parse(ET.fromstring(text.replace('{module}', self.module)), self.loc, self.backend)

class TestLoader(LoaderTest):
  """ Reading a whole input: parse, build, link """

  def test_load(self):
    """
      A small input is read and linked: the component's capacity uses the Function data source
      @ In, None
      @ Out, None
    """
    objects = self.load(heron_xml(extra='<TestInfo><name>x</name></TestInfo><Notes>ignored</Notes>'))
    case, (comp,), (source,) = objects['case'], objects['components'], objects['sources']
    self.assertEqual((case.name, case.get_mode(), comp.name, source.name), ('c', 'sweep', 'load', 'funcs'))
    capacity = comp.get_capacity(None, raw=True)
    self.assertIs(capacity._vp._target_obj, source)
    self.assertFalse(case.use_levelized_inner)

  def test_missing_sections(self):
    """
      Each required section is reported when missing, before anything is read
      @ In, None
      @ Out, None
    """
    with self.assertRaisesRegex(IOError, '<Case> node is missing from HERON input file!'):
      self.load(heron_xml(case=''))
    with self.assertRaisesRegex(IOError, '<Components> node is missing from HERON input file!'):
      self.load(heron_xml(components=''))
    with self.assertRaisesRegex(IOError, '<DataGenerators> node is missing from HERON input file!'):
      self.load(heron_xml(generators=''))
    with self.assertRaisesRegex(IOError, 'No <Component> nodes were found in the <Components> section!'):
      self.load(heron_xml(components='<Components/>'))

  def test_errors_reported_together(self):
    """
      Parse errors in different sections are reported together, before any object is built
      @ In, None
      @ Out, None
    """
    text = heron_xml(case=CASE.replace('<mode>', '<nope/><mode>'),
                     components=f'<Components>{COMPONENT}<Comp name="x"/></Components>',
                     generators='<DataGenerators><HDF5 name="h">a.h5</HDF5></DataGenerators>',
                     extra='<TestInfo><bad/></TestInfo>')
    with self.assertRaises(IOError) as cm:
      self.load(text)
    msg = str(cm.exception)
    for expected in ['Case: Unrecognized input node "nope"', 'Components: Unrecognized input node "Comp"',
                     'DataGenerators: Unrecognized input node "HDF5"', 'TestInfo: Unrecognized input node "bad"']:
      self.assertIn(expected, msg)
    # the custom dispatcher would have been loaded while building
    self.assertNotIn('my_dispatch', sys.modules)

  def test_link_errors(self):
    """
      A missing data source and a variable given by two data sources are reported
      @ In, None
      @ Out, None
    """
    with self.assertRaisesRegex(IOError, 'Requested source "funcs" for component "load" was not found!'):
      self.load(heron_xml(generators='<DataGenerators/>'))
    with open(os.path.join(self.loc, 'p.csv'), 'w', encoding='utf-8') as f:
      f.write('RAVEN_sample_ID,price\n0,1.0\n')
    generators = ('<DataGenerators><Function name="funcs">{module}.py</Function><CSV name="a" variable="price">p.csv</CSV>'
                  '<CSV name="b" variable="price">p.csv</CSV></DataGenerators>')
    with self.assertRaisesRegex(ValueError, r"Multiple sources in <DataGenerators> node specify values for variables \['price'\]"):
      self.load(heron_xml(generators=generators))

  def test_parse_sections(self):
    """
      Parsing gives one parsed node per section present; the first of a repeated section is read
      @ In, None
      @ Out, None
    """
    text = heron_xml(extra='<Case name="second"/>').replace('{module}', self.module)
    sections = input_loader.parse_sections(ET.fromstring(text))
    self.assertEqual(sorted(sections), ['Case', 'Components', 'DataGenerators'])
    self.assertTrue(all(isinstance(p, ParsedNode) for p in sections.values()))
    self.assertEqual(sections['Case'].parameterValues['name'], 'c')

class TestLibraryUse(LoaderTest):
  """ A study built from Python values, without XML, equals the same study read from input """

  def build(self):
    """
      Constructs the objects of the small input from Python values, then links them
      @ In, None
      @ Out, objects, dict, the case, components, and sources
    """
    capacity = ValuedParamHandler('_capacity', vp_factory.returnInstance('Function', source='funcs', method='demand'))
    load = Component('load', Demand(resource='e', dispatch='fixed', capacity=capacity, comp_name='load'),
                     messageHandler=self.backend)
    fixed = lambda name, value: ValuedParamHandler(name, vp_factory.returnInstance('fixed_value', value=value))
    sales = CashFlow(load, name='sales', cf_type='repeating', taxable=True, inflation='none',
                     driver=fixed('_driver', 1.0), alpha=fixed('_alpha', -5.0))
    load.set_economics(CashFlowGroup(load, lifetime=20, cash_flows=[sales]))
    funcs = Function('funcs', f'{self.module}.py', loc=self.loc, messageHandler=self.backend)
    # reading <economics> without metrics asks for the NPV, so that is given here
    case = Case(self.loc, name='c', mode='sweep', time_discretization=(0.0, 10.0, 10),
                global_econ={'ProjectTime': 30.0, 'DiscountRate': 0.08}, econ_metrics=['NPV'],
                dispatcher=Custom(location='my_dispatch.py'), messageHandler=self.backend)
    case.finalize()
    input_loader.link(case, [load], [funcs])
    return {'case': case, 'components': [load], 'sources': [funcs]}

  @staticmethod
  def view(objects):
    """
      Comparable view of a study. Imported modules are compared by name, since each Function and custom
      dispatcher imports its module again.
      @ In, objects, dict, the case, components, and sources
      @ Out, view, object, nested lists and plain values
    """
    # message backends are left out: the messages sent depend on the order objects are made in
    skip = ('messageHandler', '_module', '_module_methods', '_crossrefs', '_target_obj', '_component')
    comp = objects['components'][0]
    source = objects['sources'][0]
    return [state(objects['case'], skip=skip),
            state(comp.get_interaction(), skip=skip),
            [state(cf, skip=skip) for cf in comp.get_cashflows()],
            comp.get_economics().get_lifetime(),
            state(source, skip=skip), sorted(source._module_methods), source._module.__name__,
            comp.get_capacity(None, raw=True)._vp._target_obj is source]

  @classmethod
  def strip_messages(cls, view):
    """
      Removes message backends from a view (also those inside state() of nested objects)
      @ In, view, object, nested lists, tuples, dicts and plain values
      @ Out, view, object, the same without 'messageHandler' entries
    """
    if isinstance(view, dict):
      return {k: cls.strip_messages(v) for k, v in view.items() if k != 'messageHandler'}
    if isinstance(view, (list, tuple)):
      return type(view)(cls.strip_messages(v) for v in view)
    return view

  def test_built_equals_read(self):
    """
      Building from Python values and linking gives the same study as reading the input
      @ In, None
      @ Out, None
    """
    read = self.strip_messages(self.view(self.load(heron_xml())))
    built = self.strip_messages(self.view(self.build()))
    self.assertEqual(read, built)
    self.assertTrue(built[-1])

if __name__ == '__main__':
  unittest.main()
