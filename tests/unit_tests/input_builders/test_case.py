# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Unit tests for building a case (src/input_builders/case.py), the Case value constructor, and
  Case.finalize. Runs without RAVEN.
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
from HERON.src import metrics
from HERON.src.input_spec import NO_DEFAULT
from HERON.src.input_spec import case as case_specs
from HERON.src.input_builders import case as case_builders
from HERON.src.Cases import Case
from HERON.src.dispatch.CustomDispatcher import Custom
from HERON.src.ValuedParams import factory as vp_factory
from HERON.src.ValuedParamHandler import ValuedParamHandler
sys.path.pop()

from test_values_economics import BuilderTest, state # pylint: disable=wrong-import-order

pytestmark = pytest.mark.raven_free

TIME = '<time_discretization><end_time>10</end_time><num_steps>10</num_steps></time_discretization>'
# the custom dispatcher needs no optional packages; its module is only loaded when it dispatches
DISPATCH = '<dispatcher><custom><location>my_dispatch.py</location></custom></dispatcher>'
ECON = '<economics><ProjectTime>30</ProjectTime><DiscountRate>0.08</DiscountRate></economics>'

def case_xml(body, mode='sweep'):
  """
    Wraps child nodes in a <Case>
    @ In, body, str, child nodes
    @ In, mode, str, optional, analysis mode; no <mode> node if None
    @ Out, text, str, the <Case> node
  """
  mode_node = '' if mode is None else f'<mode>{mode}</mode>'
  return f'<Case name="c">{mode_node}{body}</Case>'

def read(text, run_dir='.'):
  """
    Reads a case from XML as the input loader does
    @ In, text, str, the <Case> node
    @ In, run_dir, str, optional, directory of the input file
    @ Out, case, Case, the case
  """
  case = Case(run_dir)
  case.read_input(ET.fromstring(text))
  return case

def case_state(case):
  """
    Comparable view of a case: its settings, with the dispatcher as its type and settings
    @ In, case, Case, the case
    @ Out, state, object, nested lists and plain values
  """
  return state(case, skip=('messageHandler',))

class TestDefaults(unittest.TestCase):
  """ Defaults in the input spec match the Case constructor """

  def test_plain_fields(self):
    """
      Each plain-valued node in the field tables names a constructor argument, and where the manual gives
      a default it is the constructor's
      @ In, None
      @ Out, None
    """
    params = inspect.signature(Case.__init__).parameters
    tables = [
      (case_specs.CASE, case_builders.FIELDS),
      (case_specs.DEBUG, case_builders.DEBUG_FIELDS),
      (case_specs.PARALLEL, case_builders.PARALLEL_FIELDS),
      (case_specs.TIME_DISCRETIZATION, case_builders.TIME_FIELDS),
      (case_specs.DATA_HANDLING, case_builders.DATA_HANDLING_FIELDS),
    ]
    # documented as computed from other settings, so the constructor's default is a marker (0)
    computed = {'outer', 'inner'}
    for spec, table in tables:
      for node_name, argument in table.items():
        with self.subTest(node=node_name):
          self.assertIn(argument, params)
          node = spec.child(node_name)
          self.assertIsNotNone(node)
          if node_name in computed:
            self.assertEqual(node.default, NO_DEFAULT)
            self.assertEqual(params[argument].default, 0)
          elif node.default == NO_DEFAULT:
            self.assertIsNone(params[argument].default)
          else:
            self.assertEqual(node.default, params[argument].default)

  def test_other_defaults(self):
    """
      Defaults documented on nodes outside the field tables are the constructor's
      @ In, None
      @ Out, None
    """
    params = inspect.signature(Case.__init__).parameters
    attribute = case_specs.DEBUG.child('dispatch_plot').attrs[0]
    self.assertEqual(attribute.name, case_builders.DISPATCH_PLOT_ATTRIBUTE[0])
    self.assertEqual(attribute.default, params[case_builders.DISPATCH_PLOT_ATTRIBUTE[1]].default)
    algorithm = case_specs.OPTIMIZATION_SETTINGS.child('algorithm')
    self.assertEqual(algorithm.default, params['optimization_strategy'].default)
    self.assertEqual(case_builders.constructor_default('optimization_strategy'), 'BayesianOpt')

  def test_constructed_defaults(self):
    """
      A case constructed without arguments has the settings a minimal input gives
      @ In, None
      @ Out, None
    """
    case = Case('.')
    self.assertEqual(case.get_verbosity(), 'all')
    self.assertEqual(case._workflow, 'standard')
    self.assertEqual(case.get_num_samples(), 1)
    self.assertEqual(case.get_time_name(), 'time')
    self.assertEqual(case.get_year_name(), 'Year')
    self.assertEqual(case.data_handling, {'inner_to_outer': 'netcdf'})
    self.assertEqual(case.debug, {'enabled': False, 'inner_samples': 1, 'macro_steps': 1, 'dispatch_plot': True,
                                  'disp_plot_sep': False, 'cashflow_plot': True})
    self.assertEqual(case.get_result_statistics(), {'sigma': None, 'expectedValue': None, 'median': None})
    self.assertEqual(case.get_opt_strategy(), 'BayesianOpt')
    self.assertEqual(case.get_econ_metrics(), [])

class TestBuild(BuilderTest):
  """ Building a case from input and from Python values """

  def test_read_equals_constructed(self):
    """
      A case read from input equals one constructed from the same values
      @ In, None
      @ Out, None
    """
    text = case_xml('<label name="state">Idaho</label><verbosity>quiet</verbosity><num_arma_samples>3</num_arma_samples>'
                    '<parallel><outer>2</outer><runinfo><memory>10gb</memory></runinfo></parallel>'
                    '<data_handling><inner_to_outer>csv</inner_to_outer></data_handling>'
                    '<time_discretization><time_variable>t</time_variable><end_time>10</end_time>'
                    '<time_interval>2</time_interval></time_discretization>' + DISPATCH + ECON +
                    '<result_statistics><percentile percent="10"/></result_statistics>')
    read_case = read(text)
    built = Case('.', name='c', mode='sweep', labels={'state': 'Idaho'}, verbosity='quiet', num_samples=3,
                 parallel=True, outer_parallel=2, parallel_run_info={'memory': '10gb'}, inner_to_outer='csv',
                 time_variable='t', time_discretization=(0.0, 10.0, 5),
                 global_econ={'ProjectTime': 30.0, 'DiscountRate': 0.08}, econ_metrics=['NPV'],
                 dispatcher=Custom(location=os.path.abspath('my_dispatch.py')),
                 result_statistics={'percentile': '10'})
    built.finalize()
    self.assertEqual(case_state(read_case), case_state(built))
    # inner parallel runs default to the number of samples
    self.assertEqual(built.innerParallel, 3)

  def test_build_case(self):
    """
      build_case makes a finalized case from a parsed <Case>
      @ In, None
      @ Out, None
    """
    parsed = case_specs.CASE.parse(ET.fromstring(case_xml(TIME + DISPATCH)))
    case = case_builders.build_case(parsed, '.')
    self.assertEqual(case.name, 'c')
    self.assertEqual(case.dispatcher._time_discretization, (0.0, 10.0, 10))
    self.assertEqual(case_state(case), case_state(read(case_xml(TIME + DISPATCH))))

  def test_only_present_values(self):
    """
      Only the values the user wrote become constructor arguments
      @ In, None
      @ Out, None
    """
    parsed = case_specs.CASE.parse(ET.fromstring(case_xml('<debug/>' + TIME)))
    kwargs = case_builders.case_kwargs(parsed, Case('.'))
    self.assertEqual(kwargs, {'name': 'c', 'mode': 'sweep', 'debug': True, 'time_discretization': (0.0, 10.0, 10)})

  def test_time_discretization(self):
    """
      Any two of the end time, number of steps, and interval give the discretization
      @ In, None
      @ Out, None
    """
    for body, expected in [
        ('<end_time>10</end_time><num_steps>4</num_steps>', (0.0, 10.0, 4)),
        ('<start_time>1</start_time><end_time>10</end_time><time_interval>3</time_interval>', (1.0, 10.0, 3)),
        ('<start_time>1</start_time><time_interval>2</time_interval><num_steps>4</num_steps>', (1.0, 9.0, 4))]:
      with self.subTest(body=body):
        case = read(case_xml(f'<time_discretization>{body}</time_discretization>' + DISPATCH))
        self.assertEqual(case._time_discretization, expected)
    with self.assertRaisesRegex(IOError, 'Invalid time discretization'):
      read(case_xml('<time_discretization><end_time>10</end_time></time_discretization>' + DISPATCH))

  def test_debug_order(self):
    """
      <debug> sets the project time to the macro steps only for an <economics> that comes after it
      @ In, None
      @ Out, None
    """
    debug = '<debug><macro_steps>3</macro_steps><inner_samples>2</inner_samples></debug>'
    before = read(case_xml(debug + TIME + DISPATCH + ECON))
    after = read(case_xml(TIME + DISPATCH + ECON + debug))
    self.assertEqual(before._global_econ['ProjectTime'], 3)
    self.assertEqual(after._global_econ['ProjectTime'], 30)
    self.assertEqual(before.get_num_samples(), 2)
    self.assertEqual(after.debug['macro_steps'], 3)

  def test_dispatch_plot_attribute(self):
    """
      Separating dispatch figures belongs to the <dispatch_plot> node that asks for it
      @ In, None
      @ Out, None
    """
    plot = '<dispatch_plot sep_by_resource="True">True</dispatch_plot>'
    self.assertTrue(read(case_xml(f'<debug>{plot}</debug>' + TIME + DISPATCH)).debug['disp_plot_sep'])
    later = read(case_xml(f'<debug>{plot}<dispatch_plot>True</dispatch_plot></debug>' + TIME + DISPATCH))
    self.assertFalse(later.debug['disp_plot_sep'])

  def test_economics(self):
    """
      The metrics node lists the economic metrics, NPV if it is missing or empty; levelized cost has a target
      @ In, None
      @ Out, None
    """
    for metrics_node, expected, target in [('', ['NPV'], None), ('<EconMetrics/>', ['NPV'], None),
                                           ('<EconMetrics><IRR/><NPV/></EconMetrics>', ['IRR', 'NPV'], None),
                                           ('<EconMetrics><LC target="5"/></EconMetrics>', ['LC'], 5.0),
                                           ('<EconMetrics><LC/></EconMetrics>', ['LC'], 0)]:
      with self.subTest(metrics=metrics_node):
        case = read(case_xml(TIME + DISPATCH + f'<economics><ProjectTime>3</ProjectTime>{metrics_node}</economics>'))
        self.assertEqual(list(case._econ_metrics), expected)
        self.assertEqual(case.npv_target, target)
        self.assertEqual(case._global_econ, {'ProjectTime': 3})

  def test_optimization_settings(self):
    """
      Optimization settings fill in the metric, statistic, and direction; the algorithm decides what a
      convergence <objective> means (convergence values are kept as written)
      @ In, None
      @ Out, None
    """
    case = read(case_xml(TIME + DISPATCH + ECON + '<optimization_settings><convergence><objective>1e-5</objective>'
                         '</convergence></optimization_settings>', mode='opt'))
    settings = case.get_optimization_settings()
    self.assertEqual(settings['opt_metric'], 'NPV')
    self.assertEqual(settings['stats_metric'], {'name': 'expectedValue', 'tol': 1e-4})
    self.assertEqual(settings['type'], 'max')
    self.assertEqual(settings['convergence'], {'acquisition': '1e-5'})
    # opt mode puts the optimization metric first among the economic metrics
    self.assertEqual(case.get_econ_metrics(), ['NPV'])
    case = read(case_xml(TIME + DISPATCH + ECON + '<optimization_settings><opt_metric>NPV</opt_metric>'
                         '<algorithm><GradientDescent/></algorithm><convergence><objective>1e-5</objective>'
                         '</convergence></optimization_settings>', mode='opt'))
    self.assertEqual(case.get_opt_strategy(), 'GradientDescent')
    self.assertEqual(case.get_optimization_settings()['convergence'], {'objective': '1e-5'})
    self.assertEqual(case.get_optimization_settings()['algorithm'], {'GradientDescent': {}})

  def test_result_statistics(self):
    """
      Statistics asked for more than once become a list of their parameters, which are kept as written
      @ In, None
      @ Out, None
    """
    case = read(case_xml(TIME + DISPATCH + '<result_statistics><percentile percent="5"/><percentile percent="95"/>'
                         '<percentile percent="5"/><valueAtRisk/><variance/></result_statistics>'))
    stats = case.get_result_statistics()
    self.assertEqual(stats['percentile'], ['5', '95'])
    self.assertEqual(stats['valueAtRisk'], metrics.STATS_METRICS_META['valueAtRisk']['threshold'])
    self.assertIsNone(stats['variance'])
    self.assertIn('sigma', stats)

  def test_dispatch_vars(self):
    """
      Dispatch variables are built as valued parameters
      @ In, None
      @ Out, None
    """
    case = read(case_xml(TIME + DISPATCH + '<dispatch_vars><variable name="x"><fixed_value>3</fixed_value>'
                         '</variable></dispatch_vars>'))
    expected = ValuedParamHandler('x', vp_factory.returnInstance('fixed_value', value=3.0))
    self.assertEqual(state(case.get_dispatch_var('x')), state(expected))

class TestFinalize(BuilderTest):
  """ Checks made once the case is set up """

  def test_required(self):
    """
      A case needs a mode, a dispatcher, and a time discretization
      @ In, None
      @ Out, None
    """
    with self.assertRaisesRegex(ValueError, 'No <mode> node'):
      read(case_xml(TIME + DISPATCH, mode=None))
    with self.assertRaisesRegex(ValueError, 'No <dispatch> node'):
      read(case_xml(TIME))
    with self.assertRaisesRegex(ValueError, '<time_discretization> node was not provided'):
      read(case_xml(DISPATCH))
    with self.assertRaisesRegex(ValueError, 'No <mode> node'):
      Case('.').finalize()

  def test_dispatcher_settings(self):
    """
      Finalizing passes the time discretization and validator to the dispatcher
      @ In, None
      @ Out, None
    """
    dispatcher = Custom(location='x.py')
    case = Case('.', mode='sweep', dispatcher=dispatcher, time_discretization=(0, 5, 6))
    case.finalize()
    self.assertEqual(dispatcher._time_discretization, (0, 5, 6))
    self.assertIsNone(dispatcher._validator)

  def test_overloaded_warning(self):
    """
      Asking for more parallel processes than are available warns
      @ In, None
      @ Out, None
    """
    cores = os.cpu_count()
    case = Case('.', mode='sweep', dispatcher=Custom(location='x.py'), time_discretization=(0, 5, 6),
                parallel=True, outer_parallel=cores, inner_parallel=cores)
    case.finalize()
    self.assertTrue(any('System may be overloaded' in str(message) for _, message in self.backend.messages))

  def test_unknown_metric(self):
    """
      The constructor rejects an unknown economic metric
      @ In, None
      @ Out, None
    """
    with self.assertRaisesRegex(ValueError, 'Unknown economic metric "XYZ"'):
      Case('.', econ_metrics=['XYZ'])

if __name__ == '__main__':
  unittest.main()
