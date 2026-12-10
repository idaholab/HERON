# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Unit tests for the <dispatcher> and <validator> nodes of <Case>: their input specifications
  (src/input_spec/dispatchers.py, validators.py), the builders (src/input_builders/dispatchers.py,
  validators.py), and the constructors of the Custom dispatcher and the Example validator. Runs without RAVEN.
"""
import inspect
import json
import os
import subprocess
import sys
import textwrap
import unittest
import xml.etree.ElementTree as ET
from unittest import mock

import pytest

# Load HERON tools
HERON_LOC = os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir]*4))
sys.path.append(HERON_LOC)
from HERON.src.base import Base
from HERON.src.input_spec import NO_DEFAULT, dispatchers as dispatcher_specs, validators as validator_specs
from HERON.src.input_builders import dispatchers as dispatcher_builders
from HERON.src.input_builders import validators as validator_builders
from HERON.src.validators import Factory as validator_factory
from HERON.src.validators.ExampleValidator import Example
from HERON.src.dispatch.Dispatcher import Dispatcher
from HERON.src.dispatch.CustomDispatcher import Custom
sys.path.pop()

from test_values_economics import BuilderTest # pylint: disable=wrong-import-order

pytestmark = pytest.mark.raven_free

TESTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir]*2))

def parse(spec, text):
  """
    Parses XML with a declaration
    @ In, spec, Node, declaration
    @ In, text, str, the XML
    @ Out, parsed, ParsedNode, parsed node
  """
  return spec.parse(ET.fromstring(text))

def build_dispatcher(text, messenger=None):
  """
    Builds a dispatcher from a <dispatcher> node, with the Pyomo solver check replaced since which solvers
    are installed does not matter here
    @ In, text, str, the <dispatcher> node
    @ In, messenger, Base, optional, object the messages go through
    @ Out, dispatcher, Dispatcher, the dispatcher
  """
  with mock.patch('HERON.src.dispatch.putils.check_solver_availability', side_effect=lambda solver: solver or 'cbc'):
    return dispatcher_builders.build_dispatcher(parse(dispatcher_specs.DISPATCHER, text), messenger or Base())

def build_validator(text, messenger=None):
  """
    Builds a validator from a <validator> node
    @ In, text, str, the <validator> node
    @ In, messenger, Base, optional, object the messages go through
    @ Out, validator, Validator, the validator
  """
  return validator_builders.build_validator(parse(validator_specs.VALIDATOR, text), messenger or Base())

class TestSpecs(unittest.TestCase):
  """ The input specifications for the dispatcher and validator nodes """

  def test_dispatcher_strategies(self):
    """
      The classes of the dispatch strategies are declared by the specifications
      @ In, None
      @ Out, None
    """
    from HERON.src.dispatch.Factory import known # pylint: disable=import-outside-toplevel
    self.assertEqual(list(known), list(dispatcher_specs.STRATEGIES))
    for tag, cls in known.items():
      self.assertIs(cls.get_input_specs(), dispatcher_specs.STRATEGIES[tag])
    self.assertEqual([child.name for child in dispatcher_specs.DISPATCHER.children], list(known))

  def test_validators(self):
    """
      The validators HERON provides are declared, and the node accepts others for the FARM plugin
      @ In, None
      @ Out, None
    """
    self.assertEqual(list(validator_factory.known), list(validator_specs.PROVIDED))
    self.assertIs(Example.get_input_specs(), validator_specs.EXAMPLE)
    self.assertFalse(validator_specs.VALIDATOR.strict)

  def test_dispatcher_is_strict(self):
    """
      A dispatch strategy that does not exist is an input error
      @ In, None
      @ Out, None
    """
    with self.assertRaises(IOError):
      parse(dispatcher_specs.DISPATCHER, '<dispatcher><nonexistent/></dispatcher>')
    with self.assertRaises(IOError):
      parse(dispatcher_specs.DISPATCHER, '<dispatcher><pyomo><nonexistent/></pyomo></dispatcher>')

  def test_unknown_validator_kept(self):
    """
      A validator the specification does not declare is kept as XML, not rejected, for the FARM plugin
      @ In, None
      @ Out, None
    """
    parsed = parse(validator_specs.VALIDATOR, '<validator><FARM_SISO><anything/></FARM_SISO></validator>')
    self.assertEqual([xml.tag for xml in parsed.additionalInput], ['FARM_SISO'])
    self.assertEqual(parsed.subparts, [])
    with self.assertRaises(IOError):
      parse(validator_specs.VALIDATOR, '<validator><Example><nonexistent/></Example></validator>')

  def test_defaults(self):
    """
      The defaults the manual gives for the Example validator are those of its constructor, and the
      Pyomo dispatcher, which keeps its own reader, still has the defaults the manual gives in prose
      @ In, None
      @ Out, None
    """
    params = inspect.signature(Example).parameters
    for node_name, argument in validator_builders.EXAMPLE_FIELDS.items():
      with self.subTest(node=node_name):
        self.assertEqual(validator_specs.EXAMPLE.child(node_name).default, params[argument].default)
    # every child of <Custom> is passed on, and is required
    self.assertIn('location', inspect.signature(Custom).parameters)
    self.assertEqual(dispatcher_specs.CUSTOM.child('location').default, NO_DEFAULT)
    pyomo = dispatcher_specs.PYOMO
    self.assertEqual([child.name for child in pyomo.children], ['rolling_window_length', 'debug_mode', 'solver', 'tol'])
    self.assertTrue(all(child.default == NO_DEFAULT for child in pyomo.children))
    self.assertIn(r'\default{24}', pyomo.child('rolling_window_length').descr)

class TestCustom(BuilderTest):
  """ The custom dispatcher """

  def test_constructor(self):
    """
      The module path is made absolute, with the extension added if the user left it off
      @ In, None
      @ Out, None
    """
    self.assertIsNone(Custom()._usr_loc)
    self.assertEqual(Custom(location='dir/mod')._usr_loc, os.path.abspath('dir/mod.py'))
    self.assertEqual(Custom(location='dir/mod.py')._usr_loc, os.path.abspath('dir/mod.py'))
    self.assertEqual(Custom(location='~/mod')._usr_loc, os.path.expanduser('~/mod.py'))

  def test_read(self):
    """
      Reading <custom> is the same as constructing, and the parsed node is not changed
      @ In, None
      @ Out, None
    """
    parsed = parse(dispatcher_specs.CUSTOM, '<custom><location>dir/mod</location></custom>')
    read = Custom()
    read.read_input(parsed)
    self.assertEqual(read._usr_loc, Custom(location='dir/mod')._usr_loc)
    self.assertEqual(parsed.findFirst('location').value, 'dir/mod')
    self.assertEqual(read.name, 'CustomDispatcher')

  def test_location_errors(self):
    """
      A missing or empty location is an error
      @ In, None
      @ Out, None
    """
    with self.assertRaisesRegex(RuntimeError, 'No <location>'):
      build_dispatcher('<dispatcher><custom/></dispatcher>')
    with self.assertRaisesRegex(RuntimeError, 'empty'):
      build_dispatcher('<dispatcher><custom><location/></custom></dispatcher>')

  def test_load_module(self):
    """
      The user's module is imported, from any directory, and its dispatch method is found
      @ In, None
      @ Out, None
    """
    import tempfile # pylint: disable=import-outside-toplevel
    with tempfile.TemporaryDirectory() as tmp:
      with open(os.path.join(tmp, 'a4_user_dispatch.py'), 'w') as f:
        f.write('MARK = 7\ndef dispatch(meta, state):\n  return MARK\n')
      case = mock.Mock(run_dir=tmp)
      dispatcher = Custom(location=os.path.join(tmp, 'a4_user_dispatch'))
      self.addCleanup(sys.modules.pop, 'a4_user_dispatch', None)
      self.addCleanup(lambda: sys.path.remove(tmp) if tmp in sys.path else None)
      dispatcher.initialize(case, [], [])
      self.assertEqual(dispatcher._file, os.path.join(tmp, 'a4_user_dispatch.py'))
      self.assertEqual(dispatcher._load_module().MARK, 7)
      with open(os.path.join(tmp, 'a4_no_dispatch.py'), 'w') as f:
        f.write('X = 1\n')
      self.addCleanup(sys.modules.pop, 'a4_no_dispatch', None)
      with self.assertRaisesRegex(IOError, 'does not have a "dispatch" method'):
        Custom(location=os.path.join(tmp, 'a4_no_dispatch')).initialize(case, [], [])
      with self.assertRaisesRegex(IOError, 'not found'):
        Custom(location=os.path.join(tmp, 'absent')).initialize(case, [], [])

  def test_broken_module(self):
    """
      A module that fails to import is reported as an import error naming the file
      @ In, None
      @ Out, None
    """
    import tempfile # pylint: disable=import-outside-toplevel
    with tempfile.TemporaryDirectory() as tmp:
      with open(os.path.join(tmp, 'a4_broken.py'), 'w') as f:
        f.write('raise ValueError("boom")\n')
      self.addCleanup(lambda: sys.path.remove(tmp) if tmp in sys.path else None)
      with self.assertRaisesRegex(ImportError, 'a4_broken.py.*boom'):
        Custom(location=os.path.join(tmp, 'a4_broken')).initialize(mock.Mock(run_dir=tmp), [], [])
      self.assertNotIn('a4_broken', sys.modules)

class TestExample(unittest.TestCase):
  """ The Example validator """

  def test_defaults(self):
    """
      Without input the validator keeps its defaults
      @ In, None
      @ Out, None
    """
    for validator in [Example(), build_validator('<validator><Example/></validator>')]:
      self.assertEqual((validator._allowable, validator._tolerance), (0.5, 1e-14))

  def test_values(self):
    """
      Each setting given is used, and the others keep their defaults
      @ In, None
      @ Out, None
    """
    both = build_validator('<validator><Example><delta>0.2</delta><tolerance>1e-6</tolerance></Example></validator>')
    self.assertEqual((both._allowable, both._tolerance), (0.2, 1e-6))
    self.assertEqual(vars(both), vars(Example(delta=0.2, tolerance=1e-6)))
    only_delta = build_validator('<validator><Example><delta>2</delta></Example></validator>')
    self.assertEqual((only_delta._allowable, only_delta._tolerance), (2.0, 1e-14))
    only_tol = build_validator('<validator><Example><tolerance>0.1</tolerance></Example></validator>')
    self.assertEqual((only_tol._allowable, only_tol._tolerance), (0.5, 0.1))

  def test_zero_delta(self):
    """
      A delta of zero is a value, not a missing setting
      @ In, None
      @ Out, None
    """
    self.assertEqual(build_validator('<validator><Example><delta>0</delta></Example></validator>')._allowable, 0.0)

  def test_bad_value(self):
    """
      Text that is not a number is an input error
      @ In, None
      @ Out, None
    """
    with self.assertRaises(IOError):
      build_validator('<validator><Example><delta>wide</delta></Example></validator>')

class TestBuildDispatcher(BuilderTest):
  """ Building the dispatcher a <dispatcher> node asks for """

  def test_pyomo(self):
    """
      The Pyomo dispatcher reads its settings
      @ In, None
      @ Out, None
    """
    dispatcher = build_dispatcher('<dispatcher><pyomo><rolling_window_length>12</rolling_window_length>'
                                  '<debug_mode>True</debug_mode><solver>cbc</solver><tol>1e-5</tol></pyomo></dispatcher>')
    self.assertEqual(type(dispatcher).__name__, 'Pyomo')
    self.assertEqual((dispatcher._window_len, dispatcher.debug_mode, dispatcher._solver), (12, True, 'cbc'))
    self.assertEqual(dispatcher.solve_options, {'primalTolerance': 1e-5})
    default = build_dispatcher('<dispatcher><pyomo/></dispatcher>')
    self.assertEqual((default._window_len, default.debug_mode, default.solve_options), (24, False, {}))

  def test_custom(self):
    """
      The custom dispatcher is built from the node
      @ In, None
      @ Out, None
    """
    dispatcher = build_dispatcher('<dispatcher><custom><location>mod</location></custom></dispatcher>')
    self.assertIsInstance(dispatcher, Custom)
    self.assertEqual(dispatcher._usr_loc, os.path.abspath('mod.py'))

  def test_empty(self):
    """
      A <dispatcher> without a strategy is an input error that says what is allowed
      @ In, None
      @ Out, None
    """
    with self.assertRaisesRegex(IOError, 'needs a dispatch strategy.*pyomo.*custom'):
      build_dispatcher('<dispatcher/>')

  def test_first_strategy_used(self):
    """
      With more than one strategy the first is used, as it always has been, and the user is told
      @ In, None
      @ Out, None
    """
    dispatcher = build_dispatcher('<dispatcher><custom><location>mod</location></custom><pyomo/></dispatcher>')
    self.assertIsInstance(dispatcher, Custom)
    warnings = [text for tag, text in self.backend.messages if tag == 'Warning']
    self.assertEqual(len(warnings), 1)
    self.assertIn('<pyomo> will be ignored', warnings[0])

  def test_message_handler(self):
    """
      The dispatcher sends its messages where the case sends its own
      @ In, None
      @ Out, None
    """
    backend = type(self.backend)()
    dispatcher = build_dispatcher('<dispatcher><custom><location>mod</location></custom></dispatcher>', Base(messageHandler=backend))
    self.assertIs(dispatcher.messageHandler, backend)
    pyomo = build_dispatcher('<dispatcher><pyomo/></dispatcher>', Base(messageHandler=backend))
    self.assertIs(pyomo.messageHandler, backend)
    self.assertIsNone(build_dispatcher('<dispatcher><pyomo/></dispatcher>').messageHandler)

  def test_base_class(self):
    """
      Dispatchers are HERON objects, not RAVEN ones
      @ In, None
      @ Out, None
    """
    self.assertTrue(issubclass(Dispatcher, Base))
    self.assertEqual([cls.__module__.split('.')[0] for cls in Dispatcher.__mro__ if cls is not object], ['HERON'] * 2)

class TestBuildValidator(BuilderTest):
  """ Building the validator a <validator> node asks for """

  def test_example(self):
    """
      A validator HERON provides is built from the parsed node
      @ In, None
      @ Out, None
    """
    validator = build_validator('<validator><Example><delta>0.3</delta></Example></validator>')
    self.assertIsInstance(validator, Example)
    self.assertEqual(validator._allowable, 0.3)

  def test_empty(self):
    """
      A <validator> without a validator is an input error that says what is allowed
      @ In, None
      @ Out, None
    """
    with self.assertRaisesRegex(IOError, 'needs a validator.*Example'):
      build_validator('<validator/>')

  def test_unrecognized(self):
    """
      A validator that does not exist is an input error naming it, with the reason FARM ones may be missing
      @ In, None
      @ Out, None
    """
    with self.assertRaisesRegex(IOError, 'Unrecognized validator <Nope>.*Example'):
      build_validator('<validator><Nope/></validator>')
    with mock.patch.object(validator_factory, '_load_farm'):
      with self.assertRaisesRegex(IOError, 'Unrecognized validator <FARM_SISO>.*need the FARM plugin'):
        build_validator('<validator><FARM_SISO/></validator>')

  def test_first_validator_used(self):
    """
      With more than one validator the first is used, as it always has been, and the user is told
      @ In, None
      @ Out, None
    """
    validator = build_validator('<validator><Example><delta>0.3</delta></Example><Nope/></validator>')
    self.assertEqual(validator._allowable, 0.3)
    warnings = [text for tag, text in self.backend.messages if tag == 'Warning']
    self.assertEqual(len(warnings), 1)
    self.assertIn('<Nope> will be ignored', warnings[0])

  def test_plugin_validator(self):
    """
      A validator from the FARM plugin is read with the RAVEN specification it declares
      @ In, None
      @ Out, None
    """
    seen = {}

    class FakeSpec:
      """ Stands in for a RAVEN parsed node """
      def parseNode(self, xml): # pylint: disable=invalid-name
        """
          Records the node
          @ In, xml, xml.etree.ElementTree.Element, the validator's node
          @ Out, None
        """
        seen['xml'] = xml

    class FakeFarm(Example):
      """ Stands in for a FARM validator """
      @classmethod
      def get_input_specs(cls):
        """
          Provides the RAVEN specification
          @ In, None
          @ Out, spec, type, class whose instances parse a node
        """
        return FakeSpec

      def read_input(self, inputs):
        """
          Records what it was given
          @ In, inputs, FakeSpec, the parsed node
          @ Out, None
        """
        seen['inputs'] = inputs

    with mock.patch.dict(validator_factory.known, {'FARM_SISO': FakeFarm}), \
         mock.patch.object(validator_factory, '_load_farm') as load:
      validator = build_validator('<validator><FARM_SISO><setting>1</setting></FARM_SISO></validator>')
    load.assert_called_once()
    self.assertIsInstance(validator, FakeFarm)
    self.assertEqual(seen['xml'].tag, 'FARM_SISO')
    self.assertIsInstance(seen['inputs'], FakeSpec)

class TestFarmLookup(unittest.TestCase):
  """ The FARM plugin is looked for only when a FARM validator is asked for """

  def setUp(self):
    """
      Restores the factory's state afterwards
      @ In, None
      @ Out, None
    """
    self.addCleanup(setattr, validator_factory, '_farm_checked', validator_factory._farm_checked)
    self.addCleanup(validator_factory.known.pop, 'FARM_SISO', None)
    self.addCleanup(validator_factory.known.pop, 'FARM_MIMO', None)
    validator_factory._farm_checked = False

  def test_not_needed(self):
    """
      Looking up HERON's own validators, or one that does not exist, does not look for FARM
      @ In, None
      @ Out, None
    """
    with mock.patch.object(validator_factory, '_load_farm') as load:
      self.assertIs(validator_factory.get_class('Example'), Example)
      self.assertIsNone(validator_factory.get_class('Nope'))
    load.assert_not_called()

  def test_looked_for_once(self):
    """
      Asking for a FARM validator looks for the plugin once; without it there is no such validator
      @ In, None
      @ Out, None
    """
    from HERON.src import _utils as hutils # pylint: disable=import-outside-toplevel
    with mock.patch.object(hutils, 'get_raven_loc', side_effect=ModuleNotFoundError) as found:
      self.assertIsNone(validator_factory.get_class('FARM_SISO'))
      self.assertIsNone(validator_factory.get_class('FARM_MIMO'))
    found.assert_called_once()

class TestWithoutRaven(unittest.TestCase):
  """ Reading these inputs needs nothing from RAVEN, even where RAVEN is installed """

  def test_import_and_read(self):
    """
      In a process where RAVEN, TEAL, and FARM cannot be imported, the dispatchers and validators import and
      read their input, and the FARM plugin is not looked for
      @ In, None
      @ Out, None
    """
    code = textwrap.dedent("""
      import raven_blocker
      raven_blocker.block_raven()
      import json, sys
      import xml.etree.ElementTree as ET
      from unittest import mock
      from HERON.src.base import Base
      from HERON.src.input_spec import dispatchers, validators
      from HERON.src.input_builders.dispatchers import build_dispatcher
      from HERON.src.input_builders.validators import build_validator
      from HERON.src.validators import Factory
      with mock.patch('HERON.src.dispatch.putils.check_solver_availability', side_effect=lambda s: s or 'cbc'):
        d = build_dispatcher(dispatchers.DISPATCHER.parse(ET.fromstring(
            '<dispatcher><pyomo><rolling_window_length>8</rolling_window_length></pyomo></dispatcher>')), Base())
      v = build_validator(validators.VALIDATOR.parse(ET.fromstring(
          '<validator><Example><delta>0.1</delta></Example></validator>')), Base())
      print(json.dumps({'window': d._window_len, 'delta': v._allowable, 'farm_checked': Factory._farm_checked,
                        'raven': [m for m in sys.modules if m.split('.')[0] in ('ravenframework', 'TEAL', 'FARM')]}))
    """)
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join([TESTS_DIR, HERON_LOC, env.get('PYTHONPATH', '')])
    proc = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, check=False)
    self.assertEqual(proc.returncode, 0, proc.stderr)
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    self.assertEqual(result, {'window': 8, 'delta': 0.1, 'farm_checked': False, 'raven': []})

if __name__ == '__main__':
  unittest.main()
