# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Unit tests for building components and their interactions (src/input_builders/components.py) and for
  their value constructors. Runs without RAVEN.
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
from HERON.src.input_spec import NO_DEFAULT, components as component_specs
from HERON.src.input_builders import components as component_builders
from HERON.src.Components import Component, Producer, Storage, Demand, factory
from HERON.src.ValuedParams import factory as vp_factory
from HERON.src.ValuedParamHandler import ValuedParamHandler
sys.path.pop()

from test_values_economics import BuilderTest, state # pylint: disable=wrong-import-order

pytestmark = pytest.mark.raven_free

ECON = ('<economics><lifetime>20</lifetime><CashFlow name="c" type="one-time" taxable="True" inflation="none">'
        '<driver><fixed_value>1</fixed_value></driver><reference_price><fixed_value>-5</fixed_value></reference_price>'
        '</CashFlow></economics>')
CAP = '<capacity><fixed_value>5</fixed_value></capacity>'

def component_xml(interaction, economics=ECON):
  """
    Wraps an interaction and economics in a component
    @ In, interaction, str, <produces>, <stores>, or <demands> node
    @ In, economics, str, optional, <economics> node
    @ Out, text, str, the <Component> node
  """
  return f'<Component name="comp">{interaction}{economics}</Component>'

def read(text):
  """
    Reads a component from XML as the input loader does
    @ In, text, str, the <Component> node
    @ Out, comp, Component, the component
  """
  comp = Component()
  comp.read_input(ET.fromstring(text))
  return comp

class TestDefaults(unittest.TestCase):
  """ Defaults in the input specs match the constructors """

  def test_plain_fields(self):
    """
      Each plain-valued child node names a constructor argument; where the manual gives a default it is
      the constructor's, and nodes with no default are not given by default
      @ In, None
      @ Out, None
    """
    nodes = {'produces': component_specs.PRODUCES, 'stores': component_specs.STORES}
    classes = {'produces': Producer, 'stores': Storage}
    # defaults the manual gives in prose (\default{}) because the constructors compute them: no ramp limit
    # (documented as 1.0), no ramp frequency limit (0), and no charge or discharge limit (1.0)
    computed = {'ramp_limit', 'ramp_freq', 'max_charge_rate', 'max_discharge_rate'}
    for tag, fields in component_builders.FIELDS.items():
      for node_name, argument in fields.items():
        if tag not in nodes:
          continue
        with self.subTest(tag=tag, node=node_name):
          params = inspect.signature(classes[tag]).parameters
          self.assertIn(argument, params)
          spec = nodes[tag].child(node_name)
          if node_name in computed:
            self.assertEqual(spec.default, NO_DEFAULT)
            self.assertIsNone(params[argument].default)
          elif spec.default == NO_DEFAULT:
            self.assertIsNone(params[argument].default)
          else:
            self.assertEqual(spec.default, params[argument].default)
    # these two nodes' literal defaults are documented
    self.assertEqual(component_specs.STORES.child('periodic_level').default, True)
    self.assertEqual(component_specs.STORES.child('RTE').default, 1.0)

class TestBuild(BuilderTest):
  """ Building components from input and from Python values """

  def test_producer_read_equals_constructed(self):
    """
      A producer read from input equals one constructed from the same values
      @ In, None
      @ Out, None
    """
    comp = read(component_xml(f'<produces resource="e" dispatch="independent">{CAP}'
                              '<ramp_limit>0.5</ramp_limit><ramp_freq>2</ramp_freq></produces>'))
    cap = ValuedParamHandler('_capacity', vp_factory.returnInstance('fixed_value', value=5.0))
    built = Producer(resource=['e'], capacity=cap, dispatch='independent', ramp_limit=0.5, ramp_freq=2, comp_name='comp')
    self.assertEqual(state(comp.get_interaction(), skip=('messageHandler',)), state(built, skip=('messageHandler',)))
    self.assertEqual(comp.get_capacity_var(), 'e')
    self.assertEqual(comp.get_inputs(), set())
    self.assertEqual(comp.get_outputs(), {'e'})

  def test_producer_with_transfer(self):
    """
      A transfer function is checked against the resources and its signs are fixed
      @ In, None
      @ Out, None
    """
    comp = read(component_xml('<produces resource="e" dispatch="fixed"><capacity resource="e"><fixed_value>1</fixed_value></capacity>'
                              '<consumes>g</consumes><transfer><ratio><rate resource="g">2</rate><rate resource="e">1</rate></ratio></transfer>'
                              '</produces>'))
    self.assertEqual(comp.get_interaction().get_transfer().get_coefficients(), {'g': -2.0, 'e': 1.0})
    with self.assertRaisesRegex(IOError, 'must have a transfer function'):
      read(component_xml('<produces resource="e" dispatch="fixed"><capacity resource="e"><fixed_value>1</fixed_value></capacity>'
                         '<consumes>g</consumes></produces>'))

  def test_producer_capacity_resource(self):
    """
      The capacity resource is found when there is one resource and required when there are several
      @ In, None
      @ Out, None
    """
    with self.assertRaisesRegex(IOError, 'requires a "resource" specified'):
      read(component_xml(f'<produces resource="a,b" dispatch="fixed">{CAP}</produces>'))
    self.assertEqual(read(component_xml(f'<produces resource="a,b" dispatch="fixed"><capacity resource="b"><fixed_value>1</fixed_value></capacity></produces>')).get_capacity_var(), 'b')

  def test_ramp_limit_range(self):
    """
      The ramp limit must be in (0, 1]
      @ In, None
      @ Out, None
    """
    with self.assertRaisesRegex(IOError, r'ramp limit must be \(0, 1\]'):
      read(component_xml(f'<produces resource="e" dispatch="fixed">{CAP}<ramp_limit>1.5</ramp_limit></produces>'))

  def test_storage(self):
    """
      Storage defaults to empty at the start and to a round-trip efficiency of 1; its capacity is in the stored resource
      @ In, None
      @ Out, None
    """
    comp = read(component_xml(f'<stores resource="e" dispatch="fixed">{CAP}</stores>'))
    store = comp.get_interaction()
    self.assertEqual((store.get_resource(), store.get_capacity_var(), store.get_sqrt_RTE()), ('e', 'e', 1.0))
    self.assertTrue(store.apply_periodic_level)
    self.assertEqual(store._initial_stored.get_value(), 0.0)
    self.assertTrue(any('Defaulting to 0%' in text for _, text in self.backend.messages))
    full = read(component_xml(f'<stores resource="e" dispatch="fixed">{CAP}<RTE>0.81</RTE><periodic_level>False</periodic_level>'
                              '<max_charge_rate>0.5</max_charge_rate><max_discharge_rate>0</max_discharge_rate>'
                              '<initial_stored><fixed_value>0.2</fixed_value></initial_stored></stores>')).get_interaction()
    self.assertAlmostEqual(full.get_sqrt_RTE(), 0.9)
    self.assertFalse(full.apply_periodic_level)
    self.assertEqual((full._max_charge_rate, full._max_discharge_rate), (0.5, 0))

  def test_storage_errors(self):
    """
      Storage takes one resource and keeps its rates in range
      @ In, None
      @ Out, None
    """
    with self.assertRaisesRegex(IOError, 'only one resource'):
      read(component_xml(f'<stores resource="e,f" dispatch="fixed">{CAP}</stores>'))
    with self.assertRaisesRegex(ValueError, 'max_charge_rate'):
      read(component_xml(f'<stores resource="e" dispatch="fixed">{CAP}<max_charge_rate>0</max_charge_rate></stores>'))
    with self.assertRaisesRegex(ValueError, 'max_discharge_rate'):
      read(component_xml(f'<stores resource="e" dispatch="fixed">{CAP}<max_discharge_rate>2</max_discharge_rate></stores>'))

  def test_demand(self):
    """
      A demand's resource is its input
      @ In, None
      @ Out, None
    """
    comp = read(component_xml(f'<demands resource="e" dispatch="fixed">{CAP}</demands>'))
    self.assertEqual((comp.get_inputs(), comp.get_outputs(), comp.is_dispatchable()), ({'e'}, set(), 'fixed'))

  def test_component(self):
    """
      A component has a name, one interaction, and its cash flows
      @ In, None
      @ Out, None
    """
    comp = read(component_xml(f'<demands resource="e" dispatch="fixed">{CAP}</demands>'))
    self.assertEqual(comp.name, 'comp')
    self.assertEqual(comp.get_economics().get_lifetime(), 20)
    self.assertEqual([cf.name for cf in comp.get_cashflows()], ['c'])
    self.assertIs(comp.get_economics().get_component(), comp)
    again = factory(ET.fromstring(component_xml(f'<demands resource="e" dispatch="fixed">{CAP}</demands>')))
    self.assertEqual((again.name, again.get_inputs(), again.get_economics().get_lifetime()), ('comp', {'e'}, 20))
    built = Component('comp', Demand(resource='e', dispatch='fixed', comp_name='comp'))
    self.assertEqual((built.name, built.get_inputs(), built.get_economics()), ('comp', {'e'}, None))

  def test_errors(self):
    """
      Missing parts are reported with a message naming the component
      @ In, None
      @ Out, None
    """
    with self.assertRaisesRegex(IOError, '<economics> node missing from component "comp"'):
      read(component_xml(f'<demands resource="e" dispatch="fixed">{CAP}</demands>', economics=''))
    with self.assertRaisesRegex(IOError, 'Component "comp" needs one interaction'):
      read(component_xml('', economics=ECON))
    with self.assertRaisesRegex(IOError, '"dispatch" attribute'):
      read(component_xml(f'<demands resource="e">{CAP}</demands>'))
    with self.assertRaisesRegex(NotImplementedError, 'only have one interaction'):
      read(component_xml(f'<demands resource="e" dispatch="fixed">{CAP}</demands><stores resource="e" dispatch="fixed">{CAP}</stores>'))
    with self.assertRaisesRegex(IOError, 'more than one <economics>'):
      read(component_xml(f'<demands resource="e" dispatch="fixed">{CAP}</demands>', economics=ECON + ECON))

  def test_spec_rejects_unknown(self):
    """
      Unknown nodes and attributes are rejected when parsing
      @ In, None
      @ Out, None
    """
    with self.assertRaisesRegex(IOError, 'Unrecognized input node "nope"'):
      Component.get_input_specs().parse(ET.fromstring('<Component name="c"><nope/></Component>'))
    with self.assertRaisesRegex(IOError, 'Required attribute "name"'):
      Component.get_input_specs().parse(ET.fromstring('<Component/>'))

if __name__ == '__main__':
  unittest.main()
