# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Unit tests for the input specifications of ValuedParams, <uncertainty>, transfer functions, and
  economics (src/input_spec/valued_params.py, distributions.py, transfer_funcs.py, economics.py), and
  for reading <uncertainty> parsed with them. Runs without RAVEN.
"""
import os
import sys
import unittest
import xml.etree.ElementTree as ET

import pytest

# Load HERON tools
HERON_LOC = os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir]*4))
sys.path.append(HERON_LOC)
from HERON.src import messages
from HERON.src.input_spec.spec import NO_DESCRIPTION
from HERON.src.input_spec import valued_params as vp_specs
from HERON.src.input_spec import distributions as dist_specs
from HERON.src.input_spec import transfer_funcs as tf_specs
from HERON.src.input_spec import economics as econ_specs
from HERON.src.input_spec.latex import node_latex
from HERON.src.ValuedParams import factory as vp_factory
from HERON.src.ValuedParams import Factory as vp_factory_module
from HERON.src.ValuedParams.RandomVariable import RandomVariable
sys.path.pop()

pytestmark = pytest.mark.raven_free

def child_names(node):
  """
    Tags of a declaration's children, in order
    @ In, node, Node, declaration
    @ Out, names, list(str), child tags
  """
  return [child.name for child in node.children]

class QuietBackend:
  """
    Message backend that ignores messages and raises errors without printing them.
  """
  def message(self, caller, message, tag, verbosity, color=None, forcePrint=False):
    """
      Ignores a message
      @ In, caller, object, object sending the message
      @ In, message, str, message text
      @ In, tag, str, message label
      @ In, verbosity, str, priority of the message
      @ In, color, str, optional, ignored
      @ In, forcePrint, bool, optional, ignored
      @ Out, None
    """

  def error(self, caller, etype, message, tag='ERROR', verbosity='silent', color=None):
    """
      Raises the error
      @ In, caller, object, object raising the error
      @ In, etype, type, exception type to raise
      @ In, message, str, error text
      @ In, tag, str, optional, ignored
      @ In, verbosity, str, optional, ignored
      @ In, color, str, optional, ignored
      @ Out, None
    """
    raise etype(message)

class TestValueNode(unittest.TestCase):
  """ Declaring a node whose value is taken from one of the value sources """

  def test_sources_match_factory(self):
    """
      Every registered ValuedParam has a declaration, listed in registration order
      @ In, None
      @ Out, None
    """
    self.assertEqual(list(vp_factory.knownTypes()), list(vp_specs.SOURCE_ORDER))
    for tag in vp_specs.SOURCE_ORDER:
      with self.subTest(tag=tag):
        self.assertEqual(vp_specs.source(tag).name, tag)
    self.assertIs(vp_factory_module.allowable, vp_specs.ALLOWED)

  def test_allowed_by_kind(self):
    """
      Each kind of value allows its sources, in registration order, and lists them in the description
      @ In, None
      @ Out, None
    """
    addons = ['multiplier', 'AdditionalInfo']
    for kind, allowed in vp_specs.ALLOWED.items():
      with self.subTest(kind=kind):
        node = vp_specs.value_node('price', descr='the price.', kind=kind)
        expected = [tag for tag in vp_specs.SOURCE_ORDER if tag in allowed]
        self.assertEqual(child_names(node), expected + addons)
        listed = ', '.join(f'\\xmlNode{{{tag}}}' for tag in allowed)
        self.assertTrue(node.descr.startswith('the price.\\\\ \\\\'))
        self.assertTrue(node.descr.endswith(f'(described below): {listed}.'))
    self.assertEqual(vp_specs.ALLOWED['post-dispatch'], vp_specs.ALLOWED['singular'] + ['activity'])
    self.assertNotIn('activity', vp_specs.ALLOWED['singular'])

  def test_allowed_explicit(self):
    """
      Explicitly allowed sources override the kind and are not listed in the description
      @ In, None
      @ Out, None
    """
    node = vp_specs.value_node('capacity_factor', descr='a factor.', allowed=['CSV', 'ARMA'])
    self.assertEqual(child_names(node), ['CSV', 'ARMA', 'multiplier', 'AdditionalInfo'])
    self.assertEqual(node.descr, 'a factor.\\\\ \\\\')
    self.assertEqual(vp_specs.value_node('x', allowed=['Function']).descr, '')

  def test_parse(self):
    """
      A value node reads its source, multiplier, and unchecked additional input
      @ In, None
      @ Out, None
    """
    node = vp_specs.value_node('capacity')
    parsed = node.parse(ET.fromstring('<capacity><sweep_values debug_value="2">1, 2, 3</sweep_values>'
                                      '<multiplier>-1</multiplier>'
                                      '<AdditionalInfo><anything a="b"/></AdditionalInfo></capacity>'))
    sweep, mult, info = parsed.subparts
    self.assertEqual((sweep.value, sweep.parameterValues), ([1.0, 2.0, 3.0], {'debug_value': 2.0}))
    self.assertEqual(mult.value, -1.0)
    self.assertEqual([e.tag for e in info.additionalInput], ['anything'])
    with self.assertRaisesRegex(IOError, 'Unrecognized input node "activity"'):
      node.parse(ET.fromstring('<capacity><activity>electricity</activity></capacity>'))

  def test_rom_inputs(self):
    """
      ROM inputs are values from a limited set of sources, and need a name
      @ In, None
      @ Out, None
    """
    inp = vp_specs.ROM.child('input')
    self.assertEqual(child_names(inp), ['fixed_value', 'sweep_values', 'opt_bounds', 'variable', 'ARMA',
                                        'Function', 'multiplier', 'AdditionalInfo'])
    self.assertEqual([(a.name, a.required) for a in inp.attrs], [('name', True)])
    parsed = vp_specs.ROM.parse(ET.fromstring('<ROM rom="r" variable="y"><input name="x">'
                                              '<fixed_value>3</fixed_value></input></ROM>'))
    self.assertEqual(parsed.findFirst('input').subparts[0].value, 3.0)
    with self.assertRaisesRegex(IOError, 'Required attribute "rom"'):
      vp_specs.ROM.parse(ET.fromstring('<ROM variable="y"/>'))

  def test_parametric_variants(self):
    """
      The parametric sources share the debug_value attribute and differ in their value types
      @ In, None
      @ Out, None
    """
    for node, value in ((vp_specs.FIXED_VALUE, 1.5), (vp_specs.SWEEP_VALUES, [1.0, 2.0]),
                        (vp_specs.OPT_BOUNDS, [1.0, 2.0])):
      with self.subTest(tag=node.name):
        text = '1.5' if value == 1.5 else '1, 2'
        self.assertEqual(node.parse(ET.fromstring(f'<{node.name}>{text}</{node.name}>')).value, value)
        self.assertEqual(node.attrs, vp_specs.PARAMETRIC.attrs)

class TestUncertainty(unittest.TestCase):
  """ <uncertainty> parsed natively and read by RandomVariable """

  def setUp(self):
    """
      Sends HERON messages to a quiet backend
      @ In, None
      @ Out, None
    """
    messages.set_default_backend(QuietBackend())
    self.addCleanup(messages.set_default_backend, None)

  def read(self, text):
    """
      Reads <uncertainty> parsed with the HERON declaration
      @ In, text, str, the <uncertainty> node
      @ Out, dist, xml.etree.ElementTree.Element, distribution passed on to the RAVEN workflow
    """
    vp = RandomVariable()
    vp.read('component', dist_specs.UNCERTAINTY.parse(ET.fromstring(text)), 'sweep')
    return vp.get_distribution()

  def test_children_kept(self):
    """
      Parameter nodes of the distribution are passed on, with their converted values
      @ In, None
      @ Out, None
    """
    dist = self.read('<uncertainty><Normal name="p" verbosity="quiet"><mean>10</mean><sigma>2</sigma>'
                     '</Normal></uncertainty>')
    self.assertEqual((dist.tag, dist.attrib), ('Normal', {'name': 'p', 'verbosity': 'quiet'}))
    self.assertEqual([(sub.tag, sub.text) for sub in dist], [('mean', '10.0'), ('sigma', '2.0')])

  def test_nested_attributes_kept(self):
    """
      Attributes of parameter nodes are passed on as converted values, as RAVEN's parsed nodes give them
      @ In, None
      @ Out, None
    """
    dist = self.read('<uncertainty><MarkovCategorical name="m"><state outcome="9" index="1"/>'
                     '<state outcome="11" index="2"/><transition>-1 1 1 -1</transition>'
                     '</MarkovCategorical></uncertainty>')
    self.assertEqual([(sub.tag, sub.attrib) for sub in dist],
                     [('state', {'outcome': 9.0, 'index': 1}), ('state', {'outcome': 11.0, 'index': 2}),
                      ('transition', {})])
    self.assertEqual(dist.find('transition').text, '-1 1 1 -1')

  def test_untyped_text(self):
    """
      An element without text is written with the text "None", as when RAVEN parses it
      @ In, None
      @ Out, None
    """
    dist = self.read('<uncertainty><Bernoulli name="b"><p>0.4</p></Bernoulli></uncertainty>')
    self.assertEqual(dist.text, 'None')

  def test_only_supported(self):
    """
      Every supported distribution, and only those, is accepted
      @ In, None
      @ Out, None
    """
    self.assertEqual(dist_specs.UNCERTAINTY.children, dist_specs.SUPPORTED)
    with self.assertRaisesRegex(IOError, 'Unrecognized input node "MultivariateNormal"'):
      self.read('<uncertainty><MultivariateNormal name="d"/></uncertainty>')

  def test_manual_reference(self):
    """
      Where <uncertainty> is allowed, the manual refers to the section on distributions
      @ In, None
      @ Out, None
    """
    tex = node_latex(vp_specs.value_node('price'), 0)
    self.assertIn(f'\\ref{{{dist_specs.MANUAL_LABEL}}}', tex)
    for dist in dist_specs.SUPPORTED:
      self.assertNotIn(f'\\xmlNode{{{dist.name}}}', tex)

class TestTransferFuncs(unittest.TestCase):
  """ Transfer function declarations """

  def test_transfer_node(self):
    """
      A transfer node allows each transfer function; <linear> is <ratio> under another name
      @ In, None
      @ Out, None
    """
    node = tf_specs.transfer_node('transfer', descr='the balance.')
    self.assertEqual(child_names(node), ['ratio', 'linear', 'poly'])
    self.assertEqual(node.descr, 'the balance.\\\\ \\\\')
    self.assertEqual(tf_specs.transfer_node('transfer').descr, '')
    self.assertEqual((tf_specs.LINEAR.descr, tf_specs.LINEAR.children), (tf_specs.RATIO.descr, tf_specs.RATIO.children))

  def test_parse(self):
    """
      Ratio rates and polynomial coefficients read their resources
      @ In, None
      @ Out, None
    """
    node = tf_specs.transfer_node('transfer')
    parsed = node.parse(ET.fromstring('<transfer><linear><rate resource="a">-1</rate><rate resource="b">2</rate>'
                                      '</linear></transfer>'))
    self.assertEqual([(r.parameterValues, r.value) for r in parsed.subparts[0].subparts],
                     [({'resource': 'a'}, -1.0), ({'resource': 'b'}, 2.0)])
    parsed = node.parse(ET.fromstring('<transfer><poly><coeff resource="a, b" order="2, 1">3</coeff></poly>'
                                      '</transfer>'))
    coeff = parsed.subparts[0].subparts[0]
    self.assertEqual(coeff.parameterValues, {'resource': ['a', 'b'], 'order': [2, 1]})

class TestEconomics(unittest.TestCase):
  """ <economics> and <CashFlow> declarations """

  CF = ('<CashFlow name="capex" type="one-time" taxable="True" inflation="none">'
        '<driver><variable>capacity</variable></driver>'
        '<reference_price><fixed_value>-10</fixed_value></reference_price>'
        '<depreciate>15</depreciate></CashFlow>')

  def test_children(self):
    """
      Cash flows have their value nodes, and only <reference_price> allows <levelized_cost>
      @ In, None
      @ Out, None
    """
    self.assertEqual(child_names(econ_specs.ECONOMICS), ['lifetime', 'CashFlow'])
    cf = econ_specs.CASH_FLOW
    self.assertEqual(child_names(cf), ['driver', 'reference_price', 'reference_driver', 'scaling_factor_x',
                                       'depreciate'])
    for name in ('driver', 'reference_driver', 'scaling_factor_x'):
      with self.subTest(name=name):
        self.assertIn('activity', child_names(cf.child(name)))
        self.assertNotIn('levelized_cost', child_names(cf.child(name)))
    self.assertEqual(child_names(cf.child('reference_price'))[-1], 'levelized_cost')

  def test_parse(self):
    """
      A cash flow reads its attributes and values; defaults are not filled in
      @ In, None
      @ Out, None
    """
    parsed = econ_specs.ECONOMICS.parse(ET.fromstring(f'<economics><lifetime>30</lifetime>{self.CF}</economics>'))
    lifetime, cf = parsed.subparts
    self.assertEqual(lifetime.value, 30)
    self.assertEqual(cf.parameterValues, {'name': 'capex', 'type': 'one-time', 'taxable': True, 'inflation': 'none'})
    self.assertEqual(cf.findFirst('depreciate').value, 15)
    self.assertEqual(cf.findFirst('reference_price').subparts[0].value, -10.0)

  def test_levelized_cost(self):
    """
      <levelized_cost/> is accepted alone or with a value source, and must be empty of attributes
      @ In, None
      @ Out, None
    """
    price = econ_specs.CASH_FLOW.child('reference_price')
    for text in ('<reference_price><levelized_cost/></reference_price>',
                 '<reference_price><multiplier>2</multiplier><levelized_cost/></reference_price>',
                 '<reference_price><fixed_value>1</fixed_value><levelized_cost/></reference_price>'):
      with self.subTest(xml=text):
        self.assertIn('levelized_cost', [s.name for s in price.parse(ET.fromstring(text)).subparts])
    with self.assertRaisesRegex(IOError, 'strict mode'):
      price.parse(ET.fromstring('<reference_price><levelized_cost x="1"/></reference_price>'))

  def test_attribute_errors(self):
    """
      Required attributes and the cash flow type and period choices are checked
      @ In, None
      @ Out, None
    """
    with self.assertRaisesRegex(IOError, 'Required attribute "taxable"'):
      econ_specs.CASH_FLOW.parse(ET.fromstring('<CashFlow name="c" type="one-time" inflation="none"/>'))
    with self.assertRaisesRegex(IOError, 'unrecognized'):
      econ_specs.CASH_FLOW.parse(ET.fromstring('<CashFlow name="c" type="once" taxable="1" inflation="none"/>'))
    with self.assertRaisesRegex(IOError, 'unrecognized'):
      econ_specs.CASH_FLOW.parse(ET.fromstring('<CashFlow name="c" type="repeating" taxable="1" inflation="none" '
                                               'period="day"/>'))

  def test_documented_defaults(self):
    """
      CashFlow documents its defaults (npv_exempt False, period hour), the multiplier its default of 1,
      and <depreciate> has its description
      @ In, None
      @ Out, None
    """
    attrs = {attr.name: attr for attr in econ_specs.CASH_FLOW.attrs}
    self.assertIs(attrs['npv_exempt'].default, False)
    self.assertEqual(attrs['period'].default, 'hour')
    self.assertEqual(vp_specs.MULTIPLIER.default, 1)
    self.assertNotEqual(econ_specs.DEPRECIATE.descr, NO_DESCRIPTION)

if __name__ == '__main__':
  unittest.main()
