
# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Defines the Cases entity.
"""
import os
import sys
import importlib
from collections import OrderedDict

from HERON.src import metrics
from HERON.src.base import Base
from HERON.src.input_spec.case import CASE
# imported for its side effect of putting HERON's src directory on the path, which ROM inputs need
from HERON.src.ValuedParamHandler import ValuedParamHandler # pylint: disable=unused-import

class Case(Base):
  """
    Produces something, often as the cost of something else
    TODO this case is for "sweep-opt", need to make a superclass for generic
  """
  # economic and statistical metrics, which are in HERON.src.metrics so the input specification can use
  # them without this class; these names are kept for the code that reads them from the case
  stats_metrics_meta = metrics.STATS_METRICS_META
  flipped_stats_metrics_meta = metrics.FLIPPED_STATS_METRICS_META
  economic_metrics_meta = metrics.ECONOMIC_METRICS_META
  economic_metrics_input_names = metrics.ECONOMIC_METRICS_INPUT_NAMES

  #### INPUT SPECIFICATION ####
  @classmethod
  def get_input_specs(cls):
    """
      Collects input specifications for this class.
      @ In, None
      @ Out, input_specs, Node, specs
    """
    # declared in input_spec.case
    return CASE

  #### INITIALIZATION ####
  def __init__(self, run_dir, *, name=None, mode=None, verbosity='all', workflow='standard', num_samples=1,
               debug=False, debug_inner_samples=1, debug_macro_steps=1, debug_dispatch_plot=True,
               debug_dispatch_plot_by_resource=False, debug_cashflow_plot=True, labels=None,
               parallel=False, outer_parallel=0, inner_parallel=0, parallel_run_info=None,
               time_discretization=None, time_variable='time', year_variable='Year',
               global_econ=None, econ_metrics=None, npv_target=None, dispatcher=None, validator=None,
               optimization_settings=None, optimization_strategy='BayesianOpt', dispatch_vars=None,
               inner_to_outer='netcdf', result_statistics=None, messageHandler=None):
    """
      Constructor. Call finalize once the case is set up, to check it and pass its settings to the dispatcher.
      Cases read from a HERON input are made by input_builders.case.build_case, which does both.
      @ In, run_dir, str, directory of the HERON input file, which paths in the input are relative to
      @ In, name, str, optional, name of the case
      @ In, mode, str, optional, 'opt' or 'sweep'; required before finalize
      @ In, verbosity, str, optional, verbosity of the RAVEN runs: 'silent', 'quiet', 'all', or 'debug'
      @ In, workflow, str, optional, 'standard', 'MOPED', 'combined', or 'DISPATCHES'
      @ In, num_samples, int, optional, number of synthetic histories (denoisings) per system configuration
      @ In, debug, bool, optional, whether to run in debug mode
      @ In, debug_inner_samples, int, optional, number of inner realizations in debug mode
      @ In, debug_macro_steps, int, optional, number of macro steps (e.g. years) in debug mode
      @ In, debug_dispatch_plot, bool, optional, whether to plot the dispatch in debug mode
      @ In, debug_dispatch_plot_by_resource, bool, optional, whether the dispatch plot has one figure per resource
      @ In, debug_cashflow_plot, bool, optional, whether to plot the cash flows in debug mode
      @ In, labels, dict, optional, {label name: value} passed along to the results
      @ In, parallel, bool, optional, whether to run in parallel
      @ In, outer_parallel, int, optional, number of parallel outer runs; 0 lets the workflow decide
      @ In, inner_parallel, int, optional, number of parallel inner runs; 0 is the number of samples
      @ In, parallel_run_info, dict, optional, {RunInfo node: text} for parallel runs
      @ In, time_discretization, tuple, optional, (start, end, number of steps) for the inner dispatch, as
        numpy.linspace takes them; required before finalize
      @ In, time_variable, str, optional, name of the time variable
      @ In, year_variable, str, optional, name of the year (macro) variable
      @ In, global_econ, dict, optional, global economic settings ({setting: value}), passed on as they are
      @ In, econ_metrics, list(str), optional, economic metrics to calculate (see metrics.ECONOMIC_METRICS_META)
      @ In, npv_target, float, optional, target NPV of the levelized cost metric
      @ In, dispatcher, Dispatcher, optional, the dispatcher; required before finalize
      @ In, validator, Validator, optional, the dispatch validator
      @ In, optimization_settings, dict, optional, settings of the outer optimization
      @ In, optimization_strategy, str, optional, RAVEN optimization algorithm of the outer optimization
      @ In, dispatch_vars, dict, optional, {name: ValuedParamHandler} for optimization variables that do
        not belong to a component
      @ In, inner_to_outer, str, optional, format results are passed from inner to outer runs in: 'csv' or 'netcdf'
      @ In, result_statistics, dict, optional, {statistic: percent, threshold, list of them, or None} to
        return besides the mean, standard deviation, and median
      @ In, messageHandler, object, optional, message backend, see HERON.src.messages
      @ Out, None
    """
    Base.__init__(self, messageHandler=messageHandler)
    self.name = name                   # case name
    self._mode = mode                  # extrema to find: opt, sweep
    self._econ_metrics = OrderedDict() # dict of economic metrics to return to user, return_statistics applied to each
    for metric in econ_metrics or []:
      if metric not in self.economic_metrics_meta:
        raise ValueError(f'Unknown economic metric "{metric}"; known: {self.economic_metrics_input_names}')
      self._econ_metrics[metric] = self.economic_metrics_meta[metric]
    self._npv_target = npv_target
    self.use_levelized_inner = False
    self._default_econ_metric = metrics.DEFAULT_ECON_METRIC     # default metric for both opt and sweep
    self._default_stats_metric = metrics.DEFAULT_STATS_METRIC   # default stats metric for opt/sweep metric
    self.run_dir = run_dir             # location of HERON input file
    self._verbosity = verbosity        # verbosity for RAVEN inner/outer

    self.dispatch_name = None          # name of dispatcher to use
    self.dispatcher = dispatcher       # type of dispatcher to use
    self.validator_name = None         # name of dispatch validation to use
    self.validator = validator         # type of dispatch validation to use
    self.dispatch_vars = {} if dispatch_vars is None else dispatch_vars # non-component optimization ValuedParams

    self.useParallel = parallel        # parallel tag specified?
    self.parallelRunInfo = {} if parallel_run_info is None else parallel_run_info # parallel run info dictionary
    self.outerParallel = outer_parallel # number of outer parallel runs to use
    self.innerParallel = inner_parallel # number of inner parallel runs to use

    self._diff_study = None            # is this only a differential study? (not implemented)
    self._num_samples = num_samples    # number of ARMA stochastic samples to use ("denoises")
    self._hist_interval = None         # time step interval, time between production points
    self._hist_len = None              # total history length, in same units as _hist_interval
    self._num_hist = None              # number of history steps, hist_len / hist_interval
    self._global_econ = {} if global_econ is None else global_econ # global economics settings, as a pass-through
    self._increments = {}              # stepwise increments for resource balancing
    self._time_varname = time_variable # name of the time-variable throughout simulation
    self._year_varname = year_variable # name of the year-variable throughout simulation
    self._labels = {} if labels is None else labels # extra information pertaining to current case
    self.debug = {                     # debug options
        'enabled': debug,              # whether to enable debug mode
        'inner_samples': debug_inner_samples, # how many inner realizations to sample
        'macro_steps': debug_macro_steps,     # how many "years" for inner realizations
        'dispatch_plot': debug_dispatch_plot, # whether to output a dispatch plot in debug mode
        'disp_plot_sep': debug_dispatch_plot_by_resource, # whether to separate dispatch plots into one figure per resource
        'cashflow_plot': debug_cashflow_plot  # whether to output a cashflow plot in debug mode
    }

    self.data_handling = {             # data handling options
      'inner_to_outer': inner_to_outer, # how to pass inner data to outer (csv, netcdf)
    }

    self._time_discretization = time_discretization # (start, end, number) for constructing time discretization, same as argument to np.linspace
    self._Resample_T = None            # user-set increments for resources
    self._optimization_settings = optimization_settings # optimization settings dictionary for outer optimization loop
    self._optimization_strategy = optimization_strategy # RAVEN optimization algorithm to use for standard HERON workflow
    self._workflow = workflow          # setting for how to run HERON, default is through raven workflow
    self._result_statistics = {        # desired result statistics (keys) dictionary with attributes (values)
        'sigma': None,                 # user can specify additional result statistics
        'expectedValue': None,
        'median': None}
    if result_statistics is not None:
      self._result_statistics.update(result_statistics)

    self._python_command_for_raven = None # python command to use for raven executable

    # clean up location
    self.run_dir = os.path.abspath(os.path.expanduser(self.run_dir))

  def read_input(self, xml):
    """
      Sets settings from input file
      @ In, xml, xml.etree.ElementTree.Element, input from user
      @ Out, None
    """
    from HERON.src.input_builders.case import build_case # pylint: disable=import-outside-toplevel
    build_case(CASE.parse(xml), self.run_dir, case=self)

  def finalize(self):
    """
      Checks the case once it is set up, fills in the settings that depend on others, and passes the time
      discretization and validator to the dispatcher
      @ In, None
      @ Out, None
    """
    if self._mode is None:
      self.raiseAnError(ValueError, 'No <mode> node was provided in the <Case> node!')
    if self.dispatcher is None:
      self.raiseAnError(ValueError, 'No <dispatch> node was provided in the <Case> node!')
    if self._time_discretization is None:
      self.raiseAnError(ValueError, '<time_discretization> node was not provided in the <Case> node!')
    # check that opt metric is part of econ metrics for output
    if self.get_mode() == 'opt':
      opt_metric, _ = self.get_opt_metric()
      self._append_econ_metrics(opt_metric, first=True)
    if self.innerParallel == 0 and self.useParallel:
      #set default inner parallel to number of samples (denoises)
      self.innerParallel = self._num_samples
    #Note that if self.outerParallel == 0 and self.useParallel
    # then outerParallel will be set in template_driver _modify_outer_samplers
    cores_requested = self.innerParallel * self.outerParallel
    if cores_requested > 1:
      # check to see if the number of processes available can meet the request
      detected = os.cpu_count() - 1 # -1 to prevent machine OS locking up
      if detected < cores_requested:
        self.raiseAWarning('System may be overloaded and greatly increase run time! ' +
                           f'Number of available cores detected: {detected}; ' +
                           f'Number requested: {cores_requested} (inner: {self.innerParallel} * outer: {self.outerParallel}) ')

    self.dispatcher.set_time_discr(self._time_discretization)
    self.dispatcher.set_validator(self.validator)

    self.raiseADebug(f'Successfully initialized Case {self.name}.')

  def initialize(self, components, sources):
    """
      Called after all objects are created, allows post-input initialization
      @ In, components, list, HERON components
      @ In, sources, list, HERON sources (placeholders)
      @ Out, None
    """
    # check sources
    for src in sources:
      src.checkValid(self, components, sources)
    # dispatcher
    self.dispatcher.initialize(self, components, sources)
    # should we replace the inner objective function?
    #   from sum of marginal cashflows -> levelized cost of marginal cashflows
    self.use_levelized_inner = self.determine_inner_objective(components)

  def __repr__(self):
    """
      Determines how this class appears when printed.
      @ In, None
      @ Out, repr, str, string representation
    """
    return '<HERON Case>'

  def print_me(self, tabs=0, tab='  ', **kwargs):
    """
      Prints info about self
      @ In, tabs, int, number of tabs to insert before print
      @ In, tab, str, tab prefix
      @ Out, None
    """
    pre = tab*tabs
    self.raiseADebug(pre+'Case:')
    self.raiseADebug(pre+'  name:', self.name)
    self.raiseADebug(pre+'  mode:', self.get_mode())
    if self.get_mode() == 'opt':
      opt_metric,_ = self.get_opt_metric()
      self.raiseADebug(pre+'  opt_metric:', opt_metric)
    for metric in self.get_econ_metrics(nametype='TEAL_in'):
      self.raiseADebug(pre+'  metric:', metric)
    self.raiseADebug(pre+'  diff_study:', self._diff_study)

  def _append_econ_metrics(self, new_metric, first=False):
    """
      Appends new econ metric to running list
      @ In, new_metric, str, name of new metric to add to econ metrics
      @ In, first, bool, should we insert this at the front of the dictionary?
      @ Out, None
    """
    if new_metric == 'LC':
      # Levelized cost inner calculations don't play nicely with others (NPV, IRR, PI)...
      # Here, we choose LC over the existing defaults
      self.raiseADebug('Overriding existing economic metrics with Levelized Cost')
      self._econ_metrics = OrderedDict()
      self._econ_metrics[new_metric] = self.economic_metrics_meta[new_metric]
    else:
      # we are updating the stored economic metric dictionary with new entries via an ordered dict
      self._econ_metrics[new_metric] = self.economic_metrics_meta[new_metric]
      if first:
        self._econ_metrics.move_to_end(new_metric, last=False)  # last=False means move to beginning

  def determine_inner_objective(self, components):
    """
      Determines whether we should be using the standard inner objective function definition
      (sum of all marginal cashflows, i.e. Recurring Hourly) or if we should instead be using
      a levelized version (sum of all cashflows except the levelized one, divided by levelized
      one). This is determined if user wants a LC or NPV Target TEAL metric returned in the
      final CSV.
      @ In, components, list, HERON components
      @ Out, use_levelized_inner, bool, should we switch to levelized inner cost?
    """
    # if NPV target is None, means we don't care about levelized cost - proceed as normal
    # also only current supporting checks if user is using PyomoDispatch
    if any([self._npv_target is None,
            self.dispatcher.name != 'PyomoDispatcher']):
      return False

    # we have determined we require an NPV target - proceed with levelized cost calculation
    # now we must determine whether to switch the inner objective function...
    use_levelized_inner = False

    # collecting all cashflows marked with levelized cost
    # NOTE: we are allowing multiple cashflows at this time, unsure how common this will be?
    levelized_cfs = {comp: [cf for cf in comp.get_economics().get_cashflows() if cf.is_mult_target()]
                        for comp in components}
    levelized_cfs = {comp:cf for comp,cf in levelized_cfs.items() if cf} # trimming components w/o LC

    # 1. check first that there is a levelized cost CashFlow in any of available components
    if not levelized_cfs:
      self.raiseAnError(ValueError,
                        'Levelized Cost metric was selected, but no <levelized_cost> node was ' +
                        'found in component Cash Flows! \n' +
                        'The levelized cost subnode should be under the <reference_price> node')

    # 2. check what type of driver we are using in the cashflows
    if all(cf.get_driver().type !='Activity'
            for cfs_list in levelized_cfs.values()
              for cf in cfs_list):
      # this means that there is no driver that is a variable in the inner optimization,
      # so no need to use levelized objective in inner
      return False

    # 3. check the dispatchability of the components
    if all(comp.get_interaction().is_dispatchable() != 'independent'
            for comp in levelized_cfs.keys()):
      # means that all dispatches are static, so no decisions need to be made in the inner.
      # If this is the case, we can continue with default inner objective
      return False

    # by this point in the filter process, this is the only option.
    use_levelized_inner = True

    # 4. final check: are we using an appropriate nonlinear solver? assuming PyomoDispatcher
    # TODO: should compile a list of linear vs nonlinear solvers...
    if self.dispatcher.get_solver() in ['glpk', 'cbc']:
      appropriate_solvers = ['ipopt']
      self.raiseAnError(ValueError,
                        'Levelized Cost metric requires a nonlinear optimization in the inner' +
                        f' step, please use any of the following solvers: {appropriate_solvers}')

    # for all remaining levelized cash flows, get tracker and resource for related Activity (saving it to component)
    for comp, cfs in levelized_cfs.items():
      comp.set_levelized_cost_meta(cfs)
    return use_levelized_inner

  #### ACCESSORS ####
  def get_increments(self):
    """
      Accessor.
      @ In, None
      @ Out, self._increments, dict, increments for resource evaluation
    """
    return self._increments

  def get_working_dir(self, which):
    """
      Accessor.
      @ In, which, str, o or i, whether outer or inner working dir is needed
      @ Out, working_dir, str, relevant working dir
    """
    if which == 'outer':
      io = 'o'
    elif which == 'inner':
      io = 'i'
    else:
      raise NotImplementedError(f'Unrecognized working dir request: "{which}"')
    return f'{self.name}_{io}'

  def load_econ(self, components):
    """
      Loads active component cashflows
      @ In, components, list, list of HERON components
      @ Out, None
    """
    if 'active' not in self._global_econ:
      _, target = self.get_opt_metric()
      indic = {'name': self.get_econ_metrics(nametype='TEAL_in'), # can be a list of strings
               'target': target}
      indic['active'] = []
      for comp in components:
        comp_name = comp.name
        for cf in comp.get_cashflows():
          cf_name = cf.name
          indic['active'].append(f'{comp_name}|{cf_name}')
      self._global_econ['Indicator'] = indic

  def get_econ(self, components):
    """
      Accessor for economic settings for this case
      @ In, components, list, list of HERON components
      @ Out, get_econ, dict, dictionary of global economic settings
    """
    self.load_econ(components)
    return self._global_econ

  def get_labels(self):
    """
      Accessor
      @ In, None
      @ Out, _labels, dict, labels for this case
    """
    return self._labels

  def get_optimization_settings(self):
    """
      Accessor
      @ In, None
      @ Out, optimization_settings, dict, optimization settings for outer
    """
    return self._optimization_settings

  def get_opt_metric(self):
    """
      Accessor
      @ In, None
      @ Out, opt_metric, str, target economic metric for outer optimizaton in this case
             npv_target, float, target for NPV search if required
    """
    opt_settings = self.get_optimization_settings()
    if opt_settings:
      return opt_settings.get('opt_metric', None), opt_settings.get('npv_target', None)
    return self._default_econ_metric, self._npv_target

  def get_result_statistics(self):
    """
      Accessor
      @ In, None
      @ Out, result_statistics, dict, results statistics for economic metrics in outer
    """
    return self._result_statistics

  def get_econ_metrics(self, nametype='output'):
    """
      Accessor
      @ In, nametype, str, economic metric name to use (options: 'output' or 'TEAL')
      @ Out, econ_metrics, list, string list of indicators, such as NPV, IRR.
    """
    assert nametype in ['output', 'TEAL_in']
    name = f'{nametype}_name'
    econ_metrics = list(e[name] for _,e in self._econ_metrics.items())
    return econ_metrics

  def get_mode(self):
    """
      Accessor
      @ In, None
      @ Out, mode, str, mode of analysis for this case (sweep, opt, etc)
    """
    return self._mode

  def get_verbosity(self):
    """
      Accessor
      @ In, None
      @ Out, verbosity, str, level of vebosity for RAVEN inner/outer runs.
    """
    return self._verbosity

  def get_num_samples(self):
    """
      Accessor
      @ In, None
      @ Out, num_samples, int, number of dispatch realizations to consider
    """
    if self.debug['enabled']:
      return self.debug['inner_samples']
    else:
      return self._num_samples

  def get_num_timesteps(self):
    """
      Accessor
      @ In, None
      @ Out, num_timesteps, int, number of time steps for inner dispatch
    """
    return self._num_hist

  def get_time_name(self):
    """
      Provides the name of the time variable.
      @ In, None
      @ Out, time name, string, name of time variable
    """
    return self._time_varname

  def get_year_name(self):
    """
      Provides the name of the time variable.
      @ In, None
      @ Out, time name, string, name of time variable
    """
    return self._year_varname

  def get_Resample_T(self):
    """
      Accessor
      @ In, None
      @ Out, Resample_T, float, user-requested time deltas
    """
    return self._Resample_T

  def get_hist_interval(self):
    """
      Accessor
      @ In, None
      @ Out, hist_interval, float, user-requested time deltas
    """
    return self._hist_interval

  def get_hist_length(self):
    """
      Accessor
      @ In, None
      @ Out, hist_len, int, length of inner histories
    """
    return self._hist_len

  def get_dispatch_var(self, name):
    """
      Accessor
      @ In, name, str, the name of the dispatch_var
      @ Out, dispatch_var, ValuedParamHandler, a ValuedParam object.
    """
    return self.dispatch_vars[name]

  def get_opt_strategy(self):
    """
      Accessor
      @ In, None
      @ Out, opt_strategy, str, name of optimization algorithm/strategy
    """
    return self._optimization_strategy

  def get_py_cmd_for_raven(self):
    """
      Accessor
      @ In, None
      @ Out, py_cmd_for_raven, str, custom python command for running raven (if set)
    """
    return self._python_command_for_raven

  def set_py_cmd_for_raven(self, py_cmd):
    """
      Mutator
      @ In, py_cmd, str, custom python command for running raven
      @ Out, None
    """
    self._python_command_for_raven = py_cmd
    return

  @property
  def npv_target(self):
    """
      Accessor
      @ In, None
      @ Out, npv_target, float, target for NPV search (defaults to None)
    """
    return self._npv_target

  #### API ####
  def write_workflows(self, components, sources, dest_dir):
    """
      Writes workflows for this case to XMLs on disk.
      @ In, components, HERON components, components for the simulation
      @ In, sources, HERON sources, sources for the simulation
      @ In, dest_dir, str, directory in which to write files
      @ Out, None
    """
    # Load templates, create RAVEN workflows, and write those workflows using a TemplateDriver
    driver = self._make_template_driver()
    driver.create_workflow(self, components, sources)
    driver.write_workflow(dest_dir, self, components, sources)

  #### UTILITIES ####
  def _make_template_driver(self):
    """
      Loads template files for modification
      @ In, None
      @ Out, template_class, TemplateDriver, instantiated TemplateDriver class
    """
    src_dir = os.path.dirname(os.path.realpath(__file__))
    heron_dir = os.path.abspath(os.path.join(src_dir, ".."))
    # import template module
    sys.path.append(heron_dir)
    module = importlib.import_module("templates.template_driver", package="HERON")
    # load template, perform actions
    driver = module.TemplateDriver(messageHandler=self.messageHandler)
    return driver
