# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Unit tests for building ValuedParams, transfer functions, and cash flows (src/input_builders/
  valued_params.py, transfer_funcs.py, economics.py) and for their value constructors. Runs without RAVEN.
"""
import inspect
import os
import sys
import unittest
import xml.etree.ElementTree as ET

import pytest

# Load HERON tools
HERON_LOC = os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir]*4))
sys.path.append(HERON_LOC)
from HERON.src import messages
from HERON.src.input_spec import NO_DEFAULT
from HERON.src.input_spec import valued_params as vp_specs
from HERON.src.input_spec import economics as econ_specs
from HERON.src.input_spec import transfer_funcs as tf_specs
from HERON.src.input_builders import valued_params as vp_builders
from HERON.src.input_builders import economics as econ_builders
from HERON.src.input_builders.fields import CONTENT
from HERON.src.ValuedParams import factory as vp_factory
from HERON.src.ValuedParamHandler import ValuedParamHandler
from HERON.src.Economics import CashFlow, CashFlowGroup
from HERON.src.TransferFuncs import Ratio, Polynomial
sys.path.pop()
# ROM inputs are built with the ValuedParamHandler module imported from HERON's src directory, as when
# HERON runs
SRC_LOC = os.path.join(HERON_LOC, 'HERON', 'src') if os.path.isdir(os.path.join(HERON_LOC, 'HERON')) \
  else os.path.join(os.path.dirname(HERON_LOC), 'src')

pytestmark = pytest.mark.raven_free

class RecordingBackend:
  """
    Message backend that records messages and raises errors without printing them.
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
    self.messages.append((tag, message))
    str(caller) # names the caller, as HeronMessageHandler does

  def error(self, caller, etype, message, tag='ERROR', verbosity='silent', color=None):
    """
      Records an error, then raises it
      @ In, caller, object, the object sending the message
      @ In, etype, type, Exception class to raise
      @ In, message, str, error text
      @ In, tag, str, optional, message label
      @ In, verbosity, str, optional, ignored
      @ In, color, str, optional, ignored
      @ Out, None
    """
    self.messages.append((tag, message))
    str(caller) # names the caller, as HeronMessageHandler does
    raise etype(message)

class FakeComponent:
  """ Stands in for the component a cash flow belongs to """
  name = 'comp'

def state(obj, skip=()):
  """
    Comparable view of an object's state: ValuedParams and handlers as their type and state
    @ In, obj, object, object to describe
    @ In, skip, tuple(str), optional, attributes to leave out
    @ Out, state, object, nested lists and plain values
  """
  if isinstance(obj, (list, tuple)):
    return [state(o) for o in obj]
  if isinstance(obj, dict):
    return {k: state(v) for k, v in obj.items()}
  if isinstance(obj, ET.Element):
    return ET.tostring(obj, encoding='unicode') if all(isinstance(v, str) for v in obj.attrib.values()) else \
      (obj.tag, dict(obj.attrib), obj.text, [state(c) for c in obj])
  if isinstance(obj, FakeComponent):
    return id(obj)
  if hasattr(obj, '__dict__'):
    return (type(obj).__name__, {k: state(v) for k, v in vars(obj).items() if k not in skip})
  return obj

class BuilderTest(unittest.TestCase):
  """ Sends messages to a recording backend, and puts HERON's src directory on the path """

  def setUp(self):
    """
      Installs the recording backend
      @ In, None
      @ Out, None
    """
    self.backend = RecordingBackend()
    messages.set_default_backend(self.backend)
    self.addCleanup(messages.set_default_backend, None)
    if SRC_LOC not in sys.path:
      sys.path.append(SRC_LOC)
      self.addCleanup(sys.path.remove, SRC_LOC)

def parse_value(text, kind='post-dispatch'):
  """
    Parses a value node with its HERON declaration
    @ In, text, str, the value node
    @ In, kind, str, optional, kind of value, see input_spec.valued_params.ALLOWED
    @ Out, parsed, ParsedNode, parsed node
  """
  xml = ET.fromstring(text)
  return vp_specs.value_node(xml.tag, kind=kind).parse(xml)

def read_value(text):
  """
    Reads a value node the way components and cash flows do
    @ In, text, str, the value node
    @ Out, vp, ValuedParamHandler, the value
    @ Out, signals, list, variables needed to evaluate it
  """
  vp = ValuedParamHandler('value')
  signals = vp.read('comp', parse_value(text), 'sweep')
  return vp, signals

class TestDefaults(unittest.TestCase):
  """ Defaults in the input specs match the constructors """

  def test_value_source_fields(self):
    """
      Each value source field names a constructor argument; its spec default, if any, is the constructor's
      @ In, None
      @ Out, None
    """
    for tag, table in vp_builders.FIELDS.items():
      spec = vp_specs.source(tag)
      attrs = {attr.name: attr for attr in spec.attrs}
      params = inspect.signature(vp_factory.returnClass(tag)).parameters
      for field in table:
        with self.subTest(tag=tag, field=field.spec):
          self.assertIn(field.argument, params)
          spec_default = spec.default if field.spec == CONTENT else attrs[field.spec].default
          code_default = params[field.argument].default
          self.assertEqual(code_default if spec_default == NO_DEFAULT else spec_default, code_default)
          if spec_default == NO_DEFAULT:
            self.assertIsNone(code_default)

  def test_value_source_fields_cover_specs(self):
    """
      Every attribute of each value source is in its field table
      @ In, None
      @ Out, None
    """
    for tag, table in vp_builders.FIELDS.items():
      with self.subTest(tag=tag):
        self.assertEqual({a.name for a in vp_specs.source(tag).attrs}, {f.spec for f in table} - {CONTENT})

  def test_cash_flow_fields(self):
    """
      CashFlow attributes map to constructor arguments with matching defaults; mult_target is deprecated
      and has none
      @ In, None
      @ Out, None
    """
    attrs = {attr.name: attr for attr in econ_specs.CASH_FLOW.attrs}
    params = inspect.signature(CashFlow).parameters
    self.assertEqual(set(attrs) - {f.spec for f in econ_builders.CASH_FLOW_FIELDS}, {'mult_target'})
    for field in econ_builders.CASH_FLOW_FIELDS:
      with self.subTest(field=field.spec):
        spec_default = attrs[field.spec].default
        code_default = params[field.argument].default
        if spec_default == NO_DEFAULT:
          self.assertIsNone(code_default)
        else:
          self.assertEqual(spec_default, code_default)
    self.assertEqual(attrs['period'].default, 'hour')

  def test_multiplier_default(self):
    """
      The documented multiplier default (1) is what no multiplier does
      @ In, None
      @ Out, None
    """
    self.assertEqual(vp_specs.MULTIPLIER.default, 1)
    vp = ValuedParamHandler('x', vp_factory.returnInstance('fixed_value', value=3.0))
    self.assertEqual(vp.evaluate({}, target_var='x')[0], {'x': 3.0})

class TestValuedParams(BuilderTest):
  """ Building ValuedParams from input and from Python values """

  def test_constructed_equals_read(self):
    """
      Each value source read from input equals the one constructed from the same values
      @ In, None
      @ Out, None
    """
    cases = [
      ('<v><fixed_value debug_value="2">3</fixed_value></v>', 'fixed_value', {'value': 3.0, 'debug_value': 2.0}, []),
      ('<v><sweep_values>1, 2</sweep_values></v>', 'sweep_values', {'value': [1.0, 2.0]}, []),
      ('<v><opt_bounds>1, 5</opt_bounds></v>', 'opt_bounds', {'value': [1.0, 5.0]}, []),
      ('<v><variable>x</variable></v>', 'variable', {'variable': 'x'}, ['x']),
      ('<v><CSV variable="price">prices</CSV></v>', 'CSV', {'source': 'prices', 'variable': 'price'}, ['price']),
      ('<v><ARMA variable="price">synth</ARMA></v>', 'ARMA', {'source': 'synth', 'variable': 'price'}, ['price']),
      ('<v><Function method="m">funcs</Function></v>', 'Function', {'source': 'funcs', 'method': 'm'}, ['m']),
      ('<v><activity tracking="production">elec</activity></v>', 'activity', {'resource': 'elec', 'tracking': 'production'}, []),
    ]
    for text, tag, kwargs, signals in cases:
      with self.subTest(tag=tag):
        read, read_signals = read_value(text)
        built = ValuedParamHandler('value', vp_factory.returnInstance(tag, **kwargs))
        self.assertEqual(state(read), state(built))
        self.assertEqual(read_signals, signals)
        self.assertEqual(built.get_signals(), signals)

  def test_rom(self):
    """
      A ROM's inputs are values; its signals are the ROM, then each input's
      @ In, None
      @ Out, None
    """
    read, signals = read_value('<v><ROM rom="r" variable="y"><input name="a"><fixed_value>1</fixed_value></input>'
                               '<input name="b"><ARMA variable="p">s</ARMA></input></ROM></v>')
    self.assertEqual(signals, ['r', 'p'])
    rom = read._vp
    self.assertEqual((rom._source_name, rom._output, list(rom._inputs)), ('r', 'y', ['a', 'b']))
    self.assertEqual(rom._inputs['b']['signals'], [['p']])
    inp = ValuedParamHandler('a', vp_factory.returnInstance('fixed_value', value=1.0))
    built = vp_factory.returnInstance('ROM', rom='r', variable='y', inputs={'a': inp})
    self.assertEqual(built.get_signals(), ['r'])

  def test_uncertainty(self):
    """
      The distribution is passed on as XML, from input or as given
      @ In, None
      @ Out, None
    """
    read, signals = read_value('<v><uncertainty><Normal name="n"><mean>1</mean><sigma>2</sigma></Normal></uncertainty></v>')
    self.assertEqual(signals, [])
    dist = read._vp.get_distribution()
    self.assertEqual([(s.tag, s.text) for s in dist], [('mean', '1.0'), ('sigma', '2.0')])
    with self.assertRaisesRegex(RuntimeError, 'no distribution found'):
      read_value('<v><uncertainty/></v>')

  def test_multiplier_and_additional_info(self):
    """
      The multiplier scales evaluated values; additional input is kept for custom evaluations
      @ In, None
      @ Out, None
    """
    read, _ = read_value('<v><fixed_value>3</fixed_value><multiplier>-2</multiplier>'
                         '<AdditionalInfo><x a="1"/></AdditionalInfo></v>')
    self.assertEqual(read.evaluate({}, target_var='v')[0], {'v': -6.0})
    self.assertEqual([e.tag for e in read._custom_input], ['x'])

  def test_source_errors(self):
    """
      No source or more than one is an input error; attributes the readers needed are still needed
      @ In, None
      @ Out, None
    """
    with self.assertRaisesRegex(IOError, 'Only one ValuedParam type'):
      read_value('<v><fixed_value>1</fixed_value><variable>x</variable></v>')
    # Kept: naming the handler in this message fails first (see input_builders.valued_params.build_value)
    with self.assertRaises(AttributeError):
      read_value('<v><multiplier>2</multiplier></v>')
    for text in ('<v><CSV>p</CSV></v>', '<v><ARMA>s</ARMA></v>', '<v><Function>f</Function></v>'):
      with self.subTest(xml=text):
        with self.assertRaises(KeyError):
          read_value(text)

class TestTransferFuncs(BuilderTest):
  """ Building transfer functions """

  def read(self, cls, text):
    """
      Reads a transfer function from a <transfer> node
      @ In, cls, type, transfer function class
      @ In, text, str, the <transfer> node
      @ Out, func, TransferFunc, the transfer function
    """
    func = cls()
    func.read('comp', tf_specs.transfer_node('transfer').parse(ET.fromstring(text)))
    return func

  def test_ratio(self):
    """
      Ratio read from <ratio> or the deprecated <linear> equals one constructed from its rates
      @ In, None
      @ Out, None
    """
    built = Ratio(coefficients={'a': 1.0, 'b': -2.0})
    read = self.read(Ratio, '<transfer><ratio><rate resource="a">1</rate><rate resource="b">-2</rate></ratio></transfer>')
    self.assertEqual(state(read), state(built))
    self.assertEqual(self.backend.messages, [])
    self.read(Ratio, '<transfer><linear><rate resource="a">1</rate><rate resource="b">-2</rate></linear></transfer>')
    self.assertIn('deprecated', self.backend.messages[-1][1])

  def test_polynomial(self):
    """
      Polynomial coefficients are grouped by resources, then orders
      @ In, None
      @ Out, None
    """
    read = self.read(Polynomial, '<transfer><poly><coeff resource="a,b" order="1,2">3</coeff>'
                                 '<coeff resource="a" order="2">1</coeff><coeff resource="a,b" order="2,2">4</coeff>'
                                 '</poly></transfer>')
    expected = {('a', 'b'): {(1, 2): 3.0, (2, 2): 4.0}, ('a',): {(2,): 1.0}}
    self.assertEqual(dict(read.get_coefficients()), expected)
    self.assertEqual(state(read), state(Polynomial(coefficients=expected)))

class TestCashFlows(BuilderTest):
  """ Building cash flows """

  CF = '<CashFlow name="c" type="repeating" taxable="True" inflation="none" {a}>{b}</CashFlow>'
  DRIVER = '<driver><fixed_value>2</fixed_value></driver>'

  def read(self, text):
    """
      Reads a cash flow from a <CashFlow> node
      @ In, text, str, the <CashFlow> node
      @ Out, cf, CashFlow, the cash flow
    """
    cf = CashFlow(FakeComponent())
    cf.read_input(econ_specs.CASH_FLOW.parse(ET.fromstring(text)))
    return cf

  def test_constructed_equals_read(self):
    """
      A cash flow read from input equals one constructed from the same values, defaults included
      @ In, None
      @ Out, None
    """
    component = FakeComponent()
    read = CashFlow(component)
    read.read_input(econ_specs.CASH_FLOW.parse(ET.fromstring(
      self.CF.format(a='', b=self.DRIVER + '<reference_price><fixed_value>-5</fixed_value></reference_price>'))))
    fixed = lambda name, v: ValuedParamHandler(name, vp_factory.returnInstance('fixed_value', value=v))
    built = CashFlow(component, name='c', cf_type='repeating', taxable=True, inflation='none',
                     driver=fixed('_driver', 2.0), alpha=fixed('_alpha', -5.0), levelized=False)
    self.assertEqual(state(read, skip=('_reference', '_scale', '_crossrefs')),
                     state(built, skip=('_reference', '_scale', '_crossrefs')))
    for cf in (read, built):
      self.assertEqual(cf.get_period(), 'hour')
      self.assertEqual(cf._npv_exempt, False)
      self.assertEqual(cf._reference.get_value(), 1)
      self.assertEqual(cf._scale.get_value(), 1)

  def test_attributes(self):
    """
      Optional attributes and <depreciate> are read; values link in input order
      @ In, None
      @ Out, None
    """
    cf = self.read(self.CF.format(a='period="year" npv_exempt="True"',
                                  b='<reference_price><fixed_value>1</fixed_value></reference_price>' + self.DRIVER +
                                    '<depreciate>7</depreciate>'))
    self.assertEqual((cf.get_period(), cf._npv_exempt, cf._depreciate), ('year', True, 7))
    self.assertEqual(list(cf.get_crossrefs()), ['_alpha', '_driver'])

  def test_levelized_cost(self):
    """
      <levelized_cost/> without a value source solves for the price from 1; with one, it starts there
      @ In, None
      @ Out, None
    """
    for price, alpha in (('<levelized_cost/>', 1), ('<levelized_cost/><multiplier>2</multiplier>', 1),
                         ('<fixed_value>3</fixed_value><levelized_cost/>', 3.0)):
      with self.subTest(price=price):
        cf = self.read(self.CF.format(a='', b=self.DRIVER + f'<reference_price>{price}</reference_price>'))
        self.assertTrue(cf._mult_target)
        self.assertEqual(cf._alpha.get_value(), alpha)
    built = CashFlow(FakeComponent(), name='c', cf_type='one-time', taxable=True, inflation='none',
                     driver=ValuedParamHandler('_driver', vp_factory.returnInstance('fixed_value', value=1.0)),
                     levelized=True)
    self.assertEqual((built._mult_target, built._alpha.get_value()), (True, 1))

  def test_errors(self):
    """
      Missing values are reported as before
      @ In, None
      @ Out, None
    """
    with self.assertRaisesRegex(IOError, 'No <reference_price> node provided for CashFlow c'):
      self.read(self.CF.format(a='', b=self.DRIVER + '<reference_price><multiplier>2</multiplier></reference_price>'))
    with self.assertRaisesRegex(IOError, 'No <driver> node provided for CashFlow c'):
      self.read(self.CF.format(a='', b='<reference_price><fixed_value>1</fixed_value></reference_price>'))
    # a cash flow without <reference_price> fails with a clear message (formerly an UnboundLocalError)
    with self.assertRaisesRegex(IOError, 'No <reference_price> node provided for CashFlow c'):
      self.read(self.CF.format(a='', b=self.DRIVER))

  def test_group(self):
    """
      <economics> gives the lifetime and the cash flows, in order
      @ In, None
      @ Out, None
    """
    group = CashFlowGroup(FakeComponent())
    text = ('<economics><lifetime>20</lifetime>' +
            self.CF.format(a='', b=self.DRIVER + '<reference_price><levelized_cost/></reference_price>') +
            self.CF.format(a='', b=self.DRIVER + '<reference_price><fixed_value>1</fixed_value></reference_price>').replace('"c"', '"d"') +
            '</economics>')
    group.read_input(econ_specs.ECONOMICS.parse(ET.fromstring(text)))
    self.assertEqual(group.get_lifetime(), 20)
    self.assertEqual([cf.name for cf in group.get_cashflows()], ['c', 'd'])

if __name__ == '__main__':
  unittest.main()
