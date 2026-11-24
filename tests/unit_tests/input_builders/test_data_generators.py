# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Unit tests for building data sources (src/input_builders/data_generators.py) and for the data source
  constructors in src/Placeholders.py. Runs without RAVEN, so ROMs are not loaded.
"""
import inspect
import os
import sys
import tempfile
import unittest
import uuid
import xml.etree.ElementTree as ET
from unittest import mock

import pytest

# Load HERON tools
HERON_LOC = os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir]*4))
sys.path.append(HERON_LOC)
from HERON.src import Placeholders
from HERON.src import _utils as hutils
from HERON.src.input_spec import NO_DEFAULT, data_generators as specs
from HERON.src.input_builders import data_generators as builders
from HERON.src.input_builders.fields import CONTENT
sys.path.pop()

pytestmark = pytest.mark.raven_free

# input spec for each data source tag
SPECS = {'CSV': specs.CSV, 'ARMA': specs.ARMA, 'Function': specs.FUNCTION, 'ROM': specs.ROM}

class RecordingBackend:
  """
    Message backend that records messages and raises errors without printing them or changing
    sys.tracebacklimit, as HeronMessageHandler does.
  """
  def __init__(self):
    """
      Constructor
      @ In, None
      @ Out, None
    """
    self.messages = []

  def message(self, caller, message, tag, verbosity, color=None, forcePrint=False):
    """
      Records a message
      @ In, caller, object, the object sending the message
      @ In, message, str, message text
      @ In, tag, str, message label
      @ In, verbosity, str, priority of the message
      @ In, color, str, optional, ignored
      @ In, forcePrint, bool, optional, ignored
      @ Out, None
    """
    self.messages.append((str(caller), tag, message))

  def error(self, caller, etype, message, tag='ERROR', verbosity='silent', color=None):
    """
      Records an error message, then raises the error
      @ In, caller, object, the object sending the message
      @ In, etype, type, Exception class to raise
      @ In, message, str, error text
      @ In, tag, str, optional, message label
      @ In, verbosity, str, optional, ignored
      @ In, color, str, optional, ignored
      @ Out, None
    """
    self.messages.append((str(caller), tag, message))
    raise etype(message)


class DataSourceFiles(unittest.TestCase):
  """ Creates a CSV file, a Python module, and a stand-in serialized ROM in a temporary directory """

  def setUp(self):
    """
      Writes the source files and makes a message backend
      @ In, None
      @ Out, None
    """
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.loc = tmp.name
    self.backend = RecordingBackend()
    with open(os.path.join(self.loc, 'prices.csv'), 'w', encoding='utf-8') as f:
      f.write('RAVEN_sample_ID,price,load\n0,1.0,2.0\n')
    # a stand-in for a serialized ARMA; ARMA only checks that the file exists until checkValid
    with open(os.path.join(self.loc, 'arma.pk'), 'wb') as f:
      f.write(b'not a real ROM')
    # a unique module name, so modules imported by different tests do not collide in sys.modules
    self.module_name = f'heron_test_funcs_{uuid.uuid4().hex}'
    with open(os.path.join(self.loc, f'{self.module_name}.py'), 'w', encoding='utf-8') as f:
      f.write('def price(request, meta):\n  return {"price": 1.0}, meta\n')
    self.addCleanup(self._unload_module)

  def _unload_module(self):
    """
      Undoes the imports Function makes: the module, and its directory on sys.path and PYTHONPATH
      @ In, None
      @ Out, None
    """
    sys.modules.pop(self.module_name, None)
    if self.loc in sys.path:
      sys.path.remove(self.loc)
    python_path = os.environ.get('PYTHONPATH', '').split(os.pathsep)
    if self.loc in python_path:
      python_path.remove(self.loc)
      os.environ['PYTHONPATH'] = os.pathsep.join(python_path)

  def xml_inputs(self):
    """
      Example input for each data source, with the matching constructor arguments
      @ In, None
      @ Out, inputs, list(tuple(str, dict)), (XML text, constructor keyword arguments)
    """
    return [
      ('<CSV name="prices" variable="price,load">prices.csv</CSV>',
       {'name': 'prices', 'source': 'prices.csv', 'variables': ['price', 'load']}),
      ('<ARMA name="synth" variable="price">arma.pk</ARMA>',
       {'name': 'synth', 'source': 'arma.pk', 'variables': ['price']}),
      ('<ARMA name="synth" variable="price, load" evalMode="full">arma.pk</ARMA>',
       {'name': 'synth', 'source': 'arma.pk', 'variables': ['price', 'load'], 'eval_mode': 'full'}),
      (f'<Function name="funcs">{self.module_name}.py</Function>',
       {'name': 'funcs', 'source': f'{self.module_name}.py'}),
    ]

  @staticmethod
  def state(source):
    """
      Object state to compare, in attribute order. The imported module and its callables are compared by
      name, since a module is imported again each time a Function is built.
      @ In, source, Placeholders.Placeholder, data source
      @ Out, state, list, (attribute, value) pairs
    """
    state = []
    for key, value in source.__dict__.items():
      if key == '_module':
        value = None if value is None else value.__name__
      elif key == '_module_methods':
        value = sorted(value)
      state.append((key, value))
    return state


class TestDefaults(unittest.TestCase):
  """ The defaults in the input spec match the constructors' defaults """

  def test_field_tables_cover_specs(self):
    """
      Every attribute and the element text of each data source spec is in its field table, and the table
      names nothing that is not in the spec or the constructor
      @ In, None
      @ Out, None
    """
    self.assertEqual(set(builders.FIELDS), set(SPECS))
    self.assertEqual(set(builders.CLASSES), set(SPECS))
    for tag, spec in SPECS.items():
      with self.subTest(tag=tag):
        table = builders.FIELDS[tag]
        expected = {attr.name for attr in spec.attrs}
        if spec.content is not None:
          expected.add(CONTENT)
        self.assertEqual({field.spec for field in table}, expected)
        params = inspect.signature(builders.CLASSES[tag]).parameters
        for field in table:
          self.assertIn(field.argument, params)

  def test_spec_defaults_match_constructors(self):
    """
      For every field table entry, the default shown in the user manual is the constructor's default, and
      an input without a default is required or defaults to None in the constructor
      @ In, None
      @ Out, None
    """
    for tag, table in builders.FIELDS.items():
      attrs = {attr.name: attr for attr in SPECS[tag].attrs}
      params = inspect.signature(builders.CLASSES[tag]).parameters
      for field in table:
        with self.subTest(tag=tag, field=field.spec):
          spec_default = SPECS[tag].default if field.spec == CONTENT else attrs[field.spec].default
          code_default = params[field.argument].default
          if spec_default == NO_DEFAULT:
            self.assertIsNone(code_default)
          else:
            self.assertEqual(spec_default, code_default)

  def test_eval_mode_default(self):
    """
      The ARMA evalMode default is in the spec, and parsing does not fill it in
      @ In, None
      @ Out, None
    """
    attrs = {attr.name: attr for attr in specs.ARMA.attrs}
    self.assertEqual(attrs['evalMode'].default, 'clustered')
    parsed = specs.ARMA.parse(ET.fromstring('<ARMA name="a" variable="x">a.pk</ARMA>'))
    self.assertNotIn('evalMode', parsed.parameterValues)
    self.assertNotIn('eval_mode', builders.data_generator_kwargs(parsed))


class TestBuild(DataSourceFiles):
  """ Building data sources from XML and from Python values """

  def test_kwargs_only_written_values(self):
    """
      The builder passes the element text and only the attributes the user wrote
      @ In, None
      @ Out, None
    """
    for text, kwargs in self.xml_inputs():
      with self.subTest(xml=text):
        xml = ET.fromstring(text)
        parsed = SPECS[xml.tag].parse(xml)
        self.assertEqual(builders.data_generator_kwargs(parsed), kwargs)

  def test_rom_kwargs(self):
    """
      ROM arguments are read without loading the ROM, which needs RAVEN
      @ In, None
      @ Out, None
    """
    parsed = specs.ROM.parse(ET.fromstring('<ROM name="linear">rom.pk</ROM>'))
    self.assertEqual(builders.data_generator_kwargs(parsed), {'name': 'linear', 'source': 'rom.pk'})

  def test_three_ways_match(self):
    """
      The builder, read_input, and the constructor with Python values give the same object
      @ In, None
      @ Out, None
    """
    for text, kwargs in self.xml_inputs():
      with self.subTest(xml=text):
        xml = ET.fromstring(text)
        cls = builders.CLASSES[xml.tag]
        built = builders.build_data_generator(xml, self.loc, self.backend)
        read = cls(loc=self.loc, messageHandler=self.backend)
        read.read_input(xml)
        constructed = cls(loc=self.loc, messageHandler=self.backend, **kwargs)
        self.assertIs(type(built), cls)
        self.assertEqual(self.state(built), self.state(read))
        self.assertEqual(self.state(built), self.state(constructed))

  def test_constructed_values(self):
    """
      Constructed data sources hold the given values and the resolved source file
      @ In, None
      @ Out, None
    """
    csv = Placeholders.CSV('prices', 'prices.csv', ['price'], loc=self.loc, messageHandler=self.backend)
    self.assertEqual(csv.name, 'prices')
    self.assertEqual(csv.get_variable(), ['price'])
    self.assertEqual(csv._target_file, os.path.join(self.loc, 'prices.csv'))
    self.assertTrue(csv.is_type('CSV'))
    arma = Placeholders.ARMA('synth', 'arma.pk', ['price'], loc=self.loc, messageHandler=self.backend)
    self.assertEqual(arma.eval_mode, 'clustered')
    func = Placeholders.Function('funcs', f'{self.module_name}.py', loc=self.loc, messageHandler=self.backend)
    self.assertIn('price', func._module_methods)
    self.assertEqual(func.evaluate('price', {}, {'a': 1}), ({'price': 1.0}, {'a': 1}))

  def test_empty_construction(self):
    """
      Without a source, nothing is loaded, so the object can be filled in by read_input as before
      @ In, None
      @ Out, None
    """
    for tag, cls in builders.CLASSES.items():
      with self.subTest(tag=tag):
        source = cls(loc=self.loc, messageHandler=self.backend)
        self.assertIsNone(source.name)
        self.assertIsNone(source._target_file)
        self.assertEqual(source.type, tag)

  def test_loc_required(self):
    """
      The input file directory must be given
      @ In, None
      @ Out, None
    """
    with self.assertRaises(TypeError):
      Placeholders.CSV('prices', 'prices.csv', ['price'])

  def test_unknown_tag(self):
    """
      An unknown data source is rejected before it is parsed
      @ In, None
      @ Out, None
    """
    with self.assertRaisesRegex(IOError, 'Unrecognized DataGenerator: HDF5'):
      builders.build_data_generator(ET.fromstring('<HDF5 name="h">a.h5</HDF5>'), self.loc, self.backend)

  def test_parse_errors(self):
    """
      Input errors are reported by the spec, as before
      @ In, None
      @ Out, None
    """
    with self.assertRaises(IOError):
      builders.build_data_generator(ET.fromstring('<CSV variable="price">prices.csv</CSV>'), self.loc, self.backend)

  def test_missing_file(self):
    """
      A source file that is not found is an IOError naming where it was looked for
      @ In, None
      @ Out, None
    """
    with self.assertRaisesRegex(IOError, 'File not found for <DataGenerator><CSV> named "prices"'):
      Placeholders.CSV('prices', 'missing.csv', ['price'], loc=self.loc, messageHandler=self.backend)
    self.assertIn(os.path.join(self.loc, 'missing.csv'), self.backend.messages[-1][2])

  def test_missing_variables(self):
    """
      CSV and ARMA built in Python need variables; the spec requires them in XML
      @ In, None
      @ Out, None
    """
    with self.assertRaisesRegex(ValueError, 'No variables given'):
      Placeholders.CSV('prices', 'prices.csv', loc=self.loc, messageHandler=self.backend)
    with self.assertRaisesRegex(ValueError, 'No variables given'):
      Placeholders.ARMA('synth', 'arma.pk', loc=self.loc, messageHandler=self.backend)

  def test_csv_variable_not_in_header(self):
    """
      A CSV variable missing from the file header is a KeyError
      @ In, None
      @ Out, None
    """
    with self.assertRaisesRegex(KeyError, 'Variable "demand" requested for "prices"'):
      Placeholders.CSV('prices', 'prices.csv', ['demand'], loc=self.loc, messageHandler=self.backend)

  def test_messages_name_the_data_source(self):
    """
      Errors are sent with the data source as the caller
      @ In, None
      @ Out, None
    """
    with self.assertRaises(IOError):
      Placeholders.ARMA('synth', 'missing.pk', ['price'], loc=self.loc, messageHandler=self.backend)
    self.assertEqual(self.backend.messages[-1][0], '<HERON ARMA>')


class TestResolveSource(DataSourceFiles):
  """ Finding data source files """

  def resolve(self, source, loc=None):
    """
      Resolves a source with the test backend
      @ In, source, str, source as written by the user
      @ In, loc, str, optional, input file directory; defaults to the test directory
      @ Out, target_file, str, resolved path
    """
    caller = Placeholders.CSV(loc=self.loc, messageHandler=self.backend)
    return Placeholders.resolve_source(source, self.loc if loc is None else loc, caller.message_handler)

  def test_relative_to_input(self):
    """
      A relative path is found from the input file directory
      @ In, None
      @ Out, None
    """
    self.assertEqual(self.resolve('prices.csv'), os.path.join(self.loc, 'prices.csv'))

  def test_absolute(self):
    """
      An absolute path is used as given
      @ In, None
      @ Out, None
    """
    target = os.path.join(self.loc, 'prices.csv')
    self.assertEqual(self.resolve(target, loc=os.path.join(self.loc, 'elsewhere')), target)

  def test_not_found(self):
    """
      A path found neither way is returned relative to the input file directory
      @ In, None
      @ Out, None
    """
    self.assertEqual(self.resolve('nothing.csv'), os.path.join(self.loc, 'nothing.csv'))

  def test_heron(self):
    """
      %HERON% is the HERON directory
      @ In, None
      @ Out, None
    """
    expected = os.path.abspath(os.path.join(hutils.get_heron_loc(), 'data', 'x.csv'))
    self.assertEqual(self.resolve('%HERON%/data/x.csv'), expected)

  def test_heron_data_environment(self):
    """
      %HERON_DATA% is the HERON_DATA environment variable when it is set
      @ In, None
      @ Out, None
    """
    with mock.patch.dict(os.environ, {'HERON_DATA': self.loc}):
      self.assertEqual(self.resolve('%HERON_DATA%/prices.csv'), os.path.join(self.loc, 'prices.csv'))

  def test_heron_data_environment_missing(self):
    """
      A HERON_DATA environment variable naming a missing directory is an IOError
      @ In, None
      @ Out, None
    """
    missing = os.path.join(self.loc, 'no_such_dir')
    with mock.patch.dict(os.environ, {'HERON_DATA': missing}):
      with self.assertRaisesRegex(IOError, 'found in HERON_DATA environment variable does not seem to exist'):
        self.resolve('%HERON_DATA%/prices.csv')

  def test_heron_data_default(self):
    """
      Without the environment variable, %HERON_DATA% is HERON's data directory
      @ In, None
      @ Out, None
    """
    environ = {k: v for k, v in os.environ.items() if k != 'HERON_DATA'}
    with mock.patch.dict(os.environ, environ, clear=True):
      expected = os.path.abspath(os.path.join(hutils.get_heron_loc(), 'data', 'x.csv'))
      self.assertEqual(self.resolve('%HERON_DATA%/x.csv'), expected)

  def test_heron_data_not_found(self):
    """
      Without the environment variable or a data directory, %HERON_DATA% is an IOError
      @ In, None
      @ Out, None
    """
    environ = {k: v for k, v in os.environ.items() if k != 'HERON_DATA'}
    with mock.patch.dict(os.environ, environ, clear=True), \
         mock.patch.object(hutils, 'get_heron_loc', return_value=os.path.join(self.loc, 'no_heron')):
      with self.assertRaisesRegex(IOError, 'ERROR trying to find %HERON_DATA%'):
        self.resolve('%HERON_DATA%/x.csv')


if __name__ == '__main__':
  unittest.main()
