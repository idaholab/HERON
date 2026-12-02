# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Builds a case from its parsed <Case> input. The nodes are read in the order the user wrote them, since
  that order matters in a few places (see case_kwargs); the checks that need the whole case are made by
  Case.finalize.
"""
import inspect
from typing import Any

import numpy as np

from .. import metrics
from ..input_spec import ParsedNode
from .dispatchers import build_dispatcher
from .validators import build_validator
from .valued_params import build_value

# plain-valued child nodes of <Case> -> constructor argument
FIELDS: 'dict[str, str]' = {
  'mode': 'mode',
  'verbosity': 'verbosity',
  'workflow': 'workflow',
  'num_arma_samples': 'num_samples',
}
# plain-valued child nodes of <debug> -> constructor argument
DEBUG_FIELDS: 'dict[str, str]' = {
  'inner_samples': 'debug_inner_samples',
  'macro_steps': 'debug_macro_steps',
  'dispatch_plot': 'debug_dispatch_plot',
  'cashflow_plot': 'debug_cashflow_plot',
}
# the attribute of <dispatch_plot> -> constructor argument
DISPATCH_PLOT_ATTRIBUTE = ('sep_by_resource', 'debug_dispatch_plot_by_resource')
# plain-valued child nodes of <parallel> -> constructor argument
PARALLEL_FIELDS: 'dict[str, str]' = {'outer': 'outer_parallel', 'inner': 'inner_parallel'}
# names in <time_discretization> -> constructor argument
TIME_FIELDS: 'dict[str, str]' = {'time_variable': 'time_variable', 'year_variable': 'year_variable'}
# plain-valued child nodes of <data_handling> -> constructor argument
DATA_HANDLING_FIELDS: 'dict[str, str]' = {'inner_to_outer': 'inner_to_outer'}

def constructor_default(argument: str) -> Any:
  """
    The value a Case constructor argument has when it is not given
    @ In, argument, str, name of the argument
    @ Out, default, object, its default
  """
  from ..Cases import Case # pylint: disable=import-outside-toplevel
  return inspect.signature(Case.__init__).parameters[argument].default

def time_discretization(parsed: ParsedNode, messenger: Any) -> 'tuple[dict[str, Any], tuple[float, float, int]]':
  """
    Reads <time_discretization>: the names of the time and year variables, and (start, end, number of steps)
    from any two of the end time, the number of steps, and the interval
    @ In, parsed, ParsedNode, parsed <time_discretization>; RAVEN's parsed nodes also work
    @ In, messenger, Base, object the error is sent through
    @ Out, names, dict, constructor arguments for the variable names the user gave
    @ Out, discretization, tuple, (start, end, number of steps), the arguments of numpy.linspace
  """
  names: dict[str, Any] = {}
  for tag, argument in TIME_FIELDS.items():
    sub = parsed.findFirst(tag)
    if sub is not None:
      names[argument] = sub.value
  start_node = parsed.findFirst('start_time')
  start = 0.0 if start_node is None else start_node.value
  end_node = parsed.findFirst('end_time')
  dt_node = parsed.findFirst('time_interval')
  num_node = parsed.findFirst('num_steps')
  if end_node is not None and num_node is not None:
    end = end_node.value
    num = num_node.value
  elif end_node is not None and dt_node is not None:
    end = end_node.value
    num = int(np.floor((end - start) / dt_node.value))
  elif dt_node is not None and num_node is not None:
    num = num_node.value
    end = dt_node.value * num + start
  else:
    message = ('Invalid time discretization choices! Must specify any of the following pairs: ' +
               '(<end_time> and <num_steps>) or (<end_time> and <time_interval>) or ' +
               '(<num_steps> and <time_interval>.)')
    messenger.raiseAnError(IOError, message)
    raise IOError(message) # raiseAnError raises; this is for type checkers
  return names, (start, end, num)

def economics(parsed: ParsedNode, debug: bool, macro_steps: int) -> 'tuple[dict[str, Any], list[str], Any]':
  """
    Reads <economics>. Only the first <EconMetrics> is the list of metrics; any other node, including a
    second <EconMetrics>, is a setting passed on as it is. In debug mode the project time is the number of
    macro steps.
    @ In, parsed, ParsedNode, parsed <economics>; RAVEN's parsed nodes also work
    @ In, debug, bool, whether debug mode has been turned on by a <debug> node read before this one
    @ In, macro_steps, int, number of macro steps in debug mode, as set by the <debug> nodes read so far
    @ Out, global_econ, dict, {node tag: value} for the settings
    @ Out, metric_names, list(str), the economic metrics to return; NPV if none are asked for
    @ Out, npv_target, float or None, target of the levelized cost metric (0 if it has none), None if it is not asked for
  """
  subs = list(parsed.subparts)
  metric_names: list[str] = []
  npv_target = None
  metrics_node = parsed.findFirst('EconMetrics')
  # a metrics node with nothing in it is the same as none
  if metrics_node is None or not metrics_node.subparts:
    metric_names.append(metrics.DEFAULT_ECON_METRIC)
  else:
    for sub in metrics_node.subparts:
      metric_names.append(sub.getName())
      if sub.getName() == 'LC':
        # no target is the break-even cost
        npv_target = sub.parameterValues.get('target', 0)
  if metrics_node is not None:
    subs.remove(metrics_node)
  global_econ: dict[str, Any] = {}
  for sub in subs:
    global_econ[sub.getName()] = sub.value
    if debug and sub.getName() == 'ProjectTime':
      global_econ[sub.getName()] = macro_steps
  return global_econ, metric_names, npv_target

def optimization_settings(parsed: ParsedNode, strategy: str, messenger: Any) -> 'tuple[dict[str, Any], str]':
  """
    Reads <optimization_settings> into the dictionary the workflow templates use, filling in the metric,
    the statistic, and whether to minimize or maximize if the user did not say
    @ In, parsed, ParsedNode, parsed <optimization_settings>; RAVEN's parsed nodes also work
    @ In, strategy, str, optimization algorithm in use before this node, which decides what <objective> means
    @ In, messenger, Base, object the warning about extra algorithms is sent through
    @ Out, settings, dict, optimization settings
    @ Out, strategy, str, optimization algorithm in use after this node
  """
  settings: dict[str, Any] = {}
  # 1. an optimization metric, NPV if none is given
  opt_metric = parsed.findFirst('opt_metric')
  if opt_metric is None:
    settings['opt_metric'] = metrics.DEFAULT_ECON_METRIC
  elif opt_metric.value == 'LC':
    settings['npv_target'] = opt_metric.parameterValues.get('target', 0)
  # 2. the algorithm, before <convergence> since what <objective> means depends on it
  subparts = list(parsed.subparts)
  algo_head_node = parsed.findFirst('algorithm')
  if algo_head_node is not None:
    settings['algorithm'] = {}
    if algo_head_node.subparts:
      algo = algo_head_node.subparts[0]
      algo_dict: dict[str, Any] = {}
      # if the user gives more than one only the first is used; none means the defaults
      if len(algo_head_node.subparts) > 1:
        messenger.raiseAWarning('Multiple optimization algorithms found, only first algorithm ' +
                                f'provided--{algo.getName()}--will be used.')
      for sub_algo in algo.subparts:
        sub_name = sub_algo.getName()
        if sub_name == 'modelSelection':
          algo_dict[sub_name] = {}
          for ssub in sub_algo.subparts:
            algo_dict[sub_name][ssub.getName()] = ssub.value
        else:
          algo_dict[sub_name] = sub_algo.value
      settings['algorithm'][algo.getName()] = algo_dict
      strategy = algo.getName()
      subparts.remove(algo_head_node)
  # 3. the rest
  for sub in subparts:
    sub_name = sub.getName()
    if sub_name == 'stats_metric':
      stats_metric_name = sub.value
      settings[sub_name] = {'name': stats_metric_name}
      # some statistics have a parameter
      if stats_metric_name == 'percentile':
        settings[sub_name]['percent'] = sub.parameterValues.get('percent', 5)
      elif stats_metric_name in ['sortinoRatio', 'gainLossRatio']:
        settings[sub_name]['threshold'] = sub.parameterValues.get('threshold', 'zero')
      elif stats_metric_name in ['expectedShortfall', 'valueAtRisk']:
        settings[sub_name]['threshold'] = sub.parameterValues.get('threshold', 0.05)
    elif sub_name == 'convergence':
      settings[sub_name] = {}
      for ssub in sub.subparts:
        if ssub.getName() == 'objective' and strategy == 'BayesianOpt':
          # "objective" means something special to Bayesian optimization
          settings[sub_name]['acquisition'] = ssub.value
          continue
        settings[sub_name][ssub.getName()] = ssub.value
    else:
      settings[sub_name] = sub.value
  if 'stats_metric' not in settings:
    settings['stats_metric'] = {'name': metrics.DEFAULT_STATS_METRIC, 'tol': 1e-4}
  # minimize or maximize as the economic metric and statistic usually are, if not said
  if 'type' not in settings:
    stats_map = metrics.ECONOMIC_METRICS_META[settings['opt_metric']]['stats_map']
    settings['type'] = stats_map[settings['stats_metric']['name']]['optimization_default']
  return settings, strategy

def result_statistics(parsed: ParsedNode) -> dict[str, Any]:
  """
    Reads <result_statistics>: the statistics to return besides those always returned, with the percentiles or
    thresholds they are asked for at
    @ In, parsed, ParsedNode, parsed <result_statistics>; RAVEN's parsed nodes also work
    @ Out, statistics, dict, {statistic: percent, threshold, list of them, or None}
  """
  statistics: dict[str, Any] = {}
  meta = metrics.STATS_METRICS_META
  for sub in parsed.subparts:
    sub_name = sub.getName()
    if sub_name in ['percentile', 'expectedShortfall', 'valueAtRisk']:
      attribute = 'percent' if sub_name == 'percentile' else 'threshold'
      if attribute in sub.parameterValues:
        value = sub.parameterValues[attribute]
        # asked for more than once: a list of the values
        if sub_name in statistics:
          if isinstance(statistics[sub_name], list):
            if value not in statistics[sub_name]:
              statistics[sub_name].append(value)
          else:
            statistics[sub_name] = [statistics[sub_name], value]
        else:
          statistics[sub_name] = value
      else:
        statistics[sub_name] = meta[sub_name][attribute]
    elif sub_name in ['sortinoRatio', 'gainLossRatio']:
      statistics[sub_name] = sub.parameterValues.get('threshold', meta[sub_name]['threshold'])
    else:
      statistics[sub_name] = None
  return statistics

def case_kwargs(parsed: ParsedNode, messenger: Any) -> dict[str, Any]:
  """
    Constructor arguments for a case, from its parsed input. Only values the user wrote are given. The nodes
    are read in the order they were written, as the readers did, which shows in these ways: errors are those
    of the first node that has one, <debug> turns debug mode on for the <economics> after it only (so the
    project time is the number of macro steps only if <debug> comes first), and a node that appears twice
    replaces or adds to the earlier one as noted in its reader.
    @ In, parsed, ParsedNode, parsed <Case>; RAVEN's parsed nodes also work
    @ In, messenger, Base, object that warnings and errors are sent through
    @ Out, kwargs, dict, keyword arguments for the Case constructor (without run_dir and messageHandler)
  """
  from ..ValuedParamHandler import ValuedParamHandler # pylint: disable=import-outside-toplevel
  kwargs: dict[str, Any] = {'name': parsed.parameterValues['name']}
  labels: dict[str, Any] = {}
  parallel_run_info: dict[str, str] = {}
  statistics: dict[str, Any] = {}
  dispatch_vars: dict[str, Any] = {}
  npv_target = None
  strategy = constructor_default('optimization_strategy')
  macro_steps_default = constructor_default('debug_macro_steps')
  for item in parsed.subparts:
    tag = item.getName()
    if tag in FIELDS:
      kwargs[FIELDS[tag]] = item.value
    elif tag == 'debug':
      kwargs['debug'] = True
      for node in item.subparts:
        kwargs[DEBUG_FIELDS[node.getName()]] = node.value
        if node.getName() == 'dispatch_plot':
          # separating the figures belongs to this node: a later <dispatch_plot> without it does not keep it
          attribute, argument = DISPATCH_PLOT_ATTRIBUTE
          if attribute in node.parameterValues:
            kwargs[argument] = node.parameterValues[attribute]
          else:
            kwargs.pop(argument, None)
    elif tag == 'label':
      labels[item.parameterValues['name']] = item.value
    elif tag == 'parallel':
      kwargs['parallel'] = True
      for sub in item.subparts:
        if sub.getName() in PARALLEL_FIELDS:
          kwargs[PARALLEL_FIELDS[sub.getName()]] = sub.value
        elif sub.getName() == 'runinfo':
          for subsub in sub.subparts:
            parallel_run_info[subsub.getName()] = str(subsub.value)
    elif tag == 'time_discretization':
      names, kwargs['time_discretization'] = time_discretization(item, messenger)
      kwargs.update(names)
    elif tag == 'economics':
      kwargs['global_econ'], kwargs['econ_metrics'], target = economics(
        item, kwargs.get('debug', False), kwargs.get('debug_macro_steps', macro_steps_default))
      if target is not None:
        npv_target = target
    elif tag == 'dispatcher':
      kwargs['dispatcher'] = build_dispatcher(item, messenger)
    elif tag == 'validator':
      kwargs['validator'] = build_validator(item, messenger)
    elif tag == 'optimization_settings':
      kwargs['optimization_settings'], strategy = optimization_settings(item, strategy, messenger)
    elif tag == 'dispatch_vars':
      for node in item.subparts:
        var_name = node.parameterValues['name']
        dispatch_vars[var_name] = build_value(ValuedParamHandler(var_name), node, var_name)
    elif tag == 'data_handling':
      # a <data_handling> node replaces the earlier one, so nothing is kept from it
      kwargs.pop('inner_to_outer', None)
      for sub in item.subparts:
        if sub.getName() in DATA_HANDLING_FIELDS:
          kwargs[DATA_HANDLING_FIELDS[sub.getName()]] = sub.value
    elif tag == 'result_statistics':
      statistics.update(result_statistics(item))
  if strategy != constructor_default('optimization_strategy'):
    kwargs['optimization_strategy'] = strategy
  for argument, values in (('labels', labels), ('parallel_run_info', parallel_run_info),
                           ('result_statistics', statistics), ('dispatch_vars', dispatch_vars)):
    if values:
      kwargs[argument] = values
  if npv_target is not None:
    kwargs['npv_target'] = npv_target
  return kwargs

def build_case(parsed: ParsedNode, run_dir: str, messageHandler: Any = None, case: Any = None) -> Any:
  """
    Constructs a case from its parsed input, and finalizes it
    @ In, parsed, ParsedNode, parsed <Case>; RAVEN's parsed nodes also work
    @ In, run_dir, str, directory of the HERON input file, which paths in the input are relative to
    @ In, messageHandler, object, optional, message backend for the case; the case's own if one is given
    @ In, case, Case, optional, case to set up instead of making a new one
    @ Out, case, Case, the case
  """
  from ..Cases import Case # pylint: disable=import-outside-toplevel
  if case is None:
    # messages made while reading are sent through the case, as they have always been
    case = Case(run_dir, messageHandler=messageHandler)
  kwargs = case_kwargs(parsed, case)
  case.__init__(case.run_dir, messageHandler=case.messageHandler, **kwargs) # pylint: disable=unnecessary-dunder-call
  case.finalize()
  return case
