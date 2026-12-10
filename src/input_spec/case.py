# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Input specification for the <Case> node. The object that reads it is HERON.src.Cases.Case.

  The descriptions are written as they were when the specification was built with RAVEN's InputData (including
  the indentation inside them), since that is how the user manual shows them.
"""
from .spec import Attr, Node
from .value_types import STRING, FLOAT, INTEGER, BOOL, enum
from .valued_params import value_node
from .dispatchers import DISPATCHER
from .validators import VALIDATOR
from ..metrics import STATS_METRICS_META, ECONOMIC_METRICS_INPUT_NAMES

_MODE_OPTIONS = enum('ModeOptions', 'ModeOptionsType', ['opt', 'sweep'])
_VERBOSITY_OPTIONS = enum('VerbosityOptions', 'VerbosityOptionsType', ['silent', 'quiet', 'all', 'debug'])
_WORKFLOW_OPTIONS = enum('WorkflowOptions', 'WorkflowOptionsType', ['standard', 'MOPED', 'combined', 'DISPATCHES'])
_INNER_OUTER_DATA = enum('InnerOuterData', 'InnerOuterDataType', ['csv', 'netcdf'])
# the economic metrics and statistics that can be asked for are those in the metrics tables
_OPT_METRIC_OPTIONS = enum('OptMetricOptions', 'OptMetricOptionsType', ECONOMIC_METRICS_INPUT_NAMES)
_STATS_METRIC_OPTIONS = enum('StatsMetricOptions', 'StatsMetricOptionsType', list(STATS_METRICS_META))
_TYPE_OPTIONS = enum('TypeOptions', 'TypeOptionsType', ['min', 'max'])
# both of these were named "acquisition" in the RAVEN specification; only the choices differ
_ACQUISITION = enum('acquisition', 'acquisitionType', ['ExpectedImprovement', 'ProbabilityOfImprovement', 'LowerConfidenceBound'])
_MODEL_METHOD = enum('acquisition', 'acquisitionType', ['Internal', 'External', 'Average'])

LABEL = Node(
  'label',
  descr=r"""provides static label information to the model;
                                                  unused in computation. These data will be passed along through
                                                  the meta class and output in the simulation result files.
                                                  These data can also be accessed within user-defined transfer
                                                  functions by using \texttt{meta['HERON']['Case'].get_labels()}.""",
  attrs=[
    Attr('name', STRING, descr=r"""the generalized name of the identifier.
                         Example: ``$<$label name="state"$>$Idaho$<$/label$>$''"""),
  ],
)

MODE = Node(
  'mode',
  descr=r"""determines the mode of operation for the outer/inner RAVEN.
                        If ``sweep'' then parametrically sweep over distributed values.
                        If ``opt'' then search distributed values for economic metric optima.
                        """,
  content=_MODE_OPTIONS,
)

VERBOSITY = Node(
  'verbosity',
  descr=r"""determines the level of verbosity for the outer/inner RAVEN runs.
                             If ``silent'' only errors are displayed.
                             If ``quiet'' errors and warnings are displayed.
                             If ``all'' errors, warnings, and messages are displayed.
                             If ``debug'' errors, warnings, messages, and debug messages are displayed.""",
  content=_VERBOSITY_OPTIONS,
  default='all',
)

WORKFLOW = Node(
  'workflow',
  descr=r"""determines the desired workflow(s) for the HERON analysis.
                            If ``standard'' runs HERON as usual (writes outer/inner for RAVEN workflow).
                            If ``MOPED'' runs monolithic solver MOPED using the information in xml input.
                            If ``combined'' runs both workflows, setting up RAVEN workflow and solving with MOPED.
                            See Workflow Options section in user guide for more details""",
  content=_WORKFLOW_OPTIONS,
  default='standard',
)

DEBUG = Node(
  'debug',
  descr=r"""Including this node enables a reduced-size
        run with increased outputs for checking how the sampling, dispatching, and cashflow mechanics
        are working for a particular input. Various options for modifying how the debug mode operates
        are included for convenience; however, just including this node will result in a minimal run.""",
  children=[
    Node(
      'inner_samples',
      descr=r"""sets the number of inner realizations of the stochastic synthetic histories and dispatch
              optimization to run per outer sample. Overrides the \xmlNode{num_arma_steps} option while
              \xmlNode{debug} mode is enabled.""",
      content=INTEGER,
      default=1,
    ),
    Node(
      'macro_steps',
      descr=r"""sets the number of macro steps (e.g. years) the stochastic synthetic histories and dispatch
              optimization should include.""",
      content=INTEGER,
      default=1,
    ),
    Node(
      'dispatch_plot',
      descr=r"""provides a dispatch plot after running through \xmlNode{inner_samples} and
              \xmlNode{macro_steps} provided. To prevent plotting output during debug mode set to "False".""",
      content=BOOL,
      default=True,
      attrs=[
        Attr('sep_by_resource', BOOL, descr=r"""produce one figure per resource.""", default=False),
      ],
    ),
    Node(
      'cashflow_plot',
      descr=r"""provides a cashflow plot after running through \xmlNode{inner_samples} and
              \xmlNode{macro_steps} provided. To prevent plotting output during debug mode set to "False".""",
      content=BOOL,
      default=True,
    ),
  ],
)

PARALLEL = Node(
  'parallel',
  descr=r"""Describes how to parallelize this run. If not present defaults to no parallelization (1 outer, 1 inner)""",
  children=[
    Node(
      'outer',
      descr=r"""the number of parallel runs to use for the outer optimization run. The product of this
              number and \xmlNode{inner} should be at most the number of parallel process available on
              your computing device. This should also be at most the number of samples needed per outer iteration;
              for example, with 3 opt bound variables and using finite differencing, at most 4 parallel outer runs
              can be used. \default{number of variable sweeps + 1}""",
      content=INTEGER,
    ),
    Node(
      'inner',
      descr=r"""the number of parallel runs to use per inner sampling run. This should be at most the number
              of denoising samples, and at most the number of parallel processes available on your computing
              device. \default{number of denoising samples}""",
      content=INTEGER,
    ),
    Node(
      'runinfo',
      descr=r"""this is copied into the RAVEN runinfo block, and defaults are specified in RAVEN""",
      children=[
        Node(
          'expectedTime',
          descr=r"""the expected time for the run to take in hours, minutes, seconds (example 24:00:00 for 1 day) """,
          content=STRING,
        ),
        Node(
          'clusterParameters',
          descr=r"""Extra parameters needed by the cluster qsub command""",
          content=STRING,
        ),
        Node(
          'RemoteRunCommand',
          descr=r"""The shell command used to run remote commands""",
          content=STRING,
        ),
        Node(
          'memory',
          descr=r"""The amount of memory needed per core (example 4gb)""",
          content=STRING,
        ),
      ],
    ),
  ],
)

DATA_HANDLING = Node(
  'data_handling',
  descr=r"""Provides options for data handling within HERON operations.""",
  children=[
    Node(
      'inner_to_outer',
      descr=r"""which type of data format to transfer results from inner (stochastic dispatch optimization) runs to
                  the outer (capacity and meta-variable optimization) run. CSV is generally slower and not recommended,
                  but may be useful for debugging. NetCDF is more generally more efficient.""",
      content=_INNER_OUTER_DATA,
      default='netcdf',
    ),
  ],
)

NUM_ARMA_SAMPLES = Node(
  'num_arma_samples',
  descr=r"""provides the number of synthetic histories that should
                                                       be considered per system configuration in order to obtain a
                                                       reasonable representation of the economic metric. Sometimes
                                                       referred to as ``inner samples'' or ``denoisings''.""",
  content=INTEGER,
  default=1,
)

TIME_DISCRETIZATION = Node(
  'time_discretization',
  descr=r"""node that defines how within-cycle time discretization should
                                                 be handled for solving the dispatch.""",
  children=[
    Node(
      'time_variable',
      descr=r"""name for the \texttt{time} variable used in this
                                                      simulation.""",
      content=STRING,
      default='time',
    ),
    Node(
      'year_variable',
      descr=r"""name for the \texttt{year} or \texttt{macro} variable
                                                      used in this simulation.""",
      content=STRING,
      default='Year',
    ),
    Node(
      'start_time',
      descr=r"""value for \texttt{time} variable at which the inner
                                                      dispatch should begin.""",
      content=FLOAT,
      default=0,
    ),
    Node(
      'end_time',
      descr=r"""value for \texttt{time} variable at which the inner
                                                      dispatch should end. If not specified, both \xmlNode{time_interval}
                                                      and \xmlNode{num_timesteps} must be defined.""",
      content=FLOAT,
    ),
    Node(
      'num_steps',
      descr=r"""number of discrete time steps for the inner dispatch.
                                                      Either this node or \xmlNode{time_interval} must be defined.""",
      content=INTEGER,
    ),
    Node(
      'time_interval',
      descr=r"""length of a time step for the inner dispatch, in units of
                                                      the time variable (not indices). Either this node or
                                                      \xmlNode{num_timesteps} must be defined. Note that if an integer
                                                      number of intervals do not fit between \xmlNode{start_time} and
                                                      \xmlNode{end_time}, an error will be raised.""",
      content=FLOAT,
    ),
  ],
)

def _econ_metric_nodes() -> list[Node]:
  """
    Declares the economic metrics that can be asked for in <EconMetrics>
    @ In, None
    @ Out, nodes, list(Node), one node for each economic metric
  """
  nodes = []
  for econ_metric in ECONOMIC_METRICS_INPUT_NAMES:
    attrs = []
    if econ_metric == 'LC':
      attrs.append(Attr('target', FLOAT, descr=r"""requested target for NPV search. In the case of levelized cost,
                            the NPV target is 0 which results in the break-even cost.""", default=0))
    nodes.append(Node(econ_metric,
                      descr=rf"""{econ_metric} metric which will be calculated by TEAL and presented in the results output.""",
                      attrs=attrs))
  return nodes

ECONOMICS = Node(
  'economics',
  descr=r"""node containing general economic setting in which to perform
                                           HERON analysis.""",
  children=[
    Node(
      'ProjectTime',
      descr=r"""the number of cycles (usually years) for the HERON analysis
                                                to cover.""",
      content=FLOAT,
    ),
    Node(
      'DiscountRate',
      descr=r"""rate representing the time value of money to the firm used
                                                to discount cash flows in the multicycle economic analysis. Passed to
                                                the CashFlow module.""",
      content=FLOAT,
    ),
    Node(
      'tax',
      descr=r"""the taxation rate, a metric which represents the
                                                rate at which the firm is taxed. Passed to the CashFlow module.""",
      content=FLOAT,
    ),
    Node(
      'inflation',
      descr=r"""a metric which represents the rate at which the average
                                                price of goods and services in an economy increases over a cycle,
                                                usually a year. Passed to the CashFlow module.""",
      content=FLOAT,
    ),
    Node(
      'verbosity',
      descr=r"""the level of output to print from the CashFlow calculations.
                                                Passed to the CashFlow module.""",
      content=INTEGER,
    ),
    Node(
      'EconMetrics',
      descr=r"""additional economic metric(s) which will be calculated for each
                                                RAVEN Inner run, regardless of whether opt or sweep mode was specified.
                                                Not to be confused with the ``opt_metric`` which is used only in opt mode.
                                                \default{NPV}""",
      children=_econ_metric_nodes(),
    ),
  ],
)

OPTIMIZATION_SETTINGS = Node(
  'optimization_settings',
  descr=r"""This node defines the settings to be used for the optimizer in
                                                the ``outer'' run.""",
  children=[
    Node(
      'opt_metric',
      descr=rf"""Economic metric (currently from TEAL) which will be used as the optimization metric.
                        This will be calculated at every instance of the ``inner'' run. HERON will generate a
                        distribution of these economic metrics from all realizations. The ``outer'' run, since
                        the mode here is ``opt'', will optimize a statistic of this distribution (default is the
                        expected value). Current economic metrics are: {*ECONOMIC_METRICS_INPUT_NAMES,}. """,
      content=_OPT_METRIC_OPTIONS,
      attrs=[
        Attr('target', FLOAT, descr=r"""requested target for NPV search. In the case of levelized cost,
                            the NPV target is 0 which results in the break-even cost.""", default=0),
      ],
    ),
    Node(
      'stats_metric',
      descr=r"""determines the statistical metric (calculated by RAVEN BasicStatistics
                          or EconomicRatio PostProcessors) from the ``inner'' run to be used as the
                          objective in the ``outer'' optimization.
                          \begin{itemize}
                            \item For ``percentile'' the additional parameter \textit{percent=`X'}
                            is required where \textit{X} is the requested percentile (a floating
                            point value between 0.0 and 100.0).
                            \item For ``sortinoRatio'' and ``gainLossRatio'' the additional
                            parameter \textit{threshold=`X'} is required where \textit{X} is the
                            requested threshold (`median' or `zero').
                            \item For ``expectedShortfall'' and ``valueAtRisk'' the additional
                            parameter \textit{threshold=`X'} is required where \textit{X} is the
                            requested $\alpha$ value (a floating point value between 0.0 and 1.0).
                          \end{itemize}
                          """,
      content=_STATS_METRIC_OPTIONS,
      attrs=[
        Attr('percent', FLOAT, descr=r"""requested percentile (a floating point value between 0.0 and 100.0).
                              Required when \xmlNode{metric} is ``percentile.''""",
             default=5),
        Attr('threshold', STRING, descr=r"""\begin{itemize}
                                \item requested threshold (`median' or `zero'). Required when
                                \xmlNode{metric} is ``sortinoRatio'' or ``gainLossRatio.''
                                \default{`zero'}
                                \item requested $ \alpha $ value (a floating point value between 0.0
                                and 1.0). Required when \xmlNode{metric} is ``expectedShortfall'' or
                                ``valueAtRisk.'' \default{0.05}
                              \end{itemize}"""),
      ],
    ),
    Node(
      'type',
      descr=r"""determines whether the objective should be minimized or maximized.
                            \begin{itemize}
                              \item when metric is ``expectedValue,'' ``minimum,'' ``maximum,''
                              ``median,'' ``percentile,'' ``sharpeRatio,'' ``sortinoRatio,''
                              ``gainLossRatio'' \default{max}
                              \item when metric is ``variance,'' ``sigma,'' ``variationCoefficient,''
                              ``skewness,'' ``kurtosis,'' ``expectedShortfall,'' ``valueAtRisk''
                              \default{min}
                            \end{itemize}""",
      content=_TYPE_OPTIONS,
    ),
    Node(
      'algorithm',
      descr=r"""node detailing which RAVEN optimization
                                                   algorithm will solve the standard HERON TEA.""",
      default='BayesianOpt',
      children=[
        Node(
          'GradientDescent',
          descr=r"""Gradient Descent algorithm for solving
                                                        the outer optimization with RAVEN. Settings
                                                        specific to the GradientDescent algorithm can
                                                        be added within""",
          children=[
            Node(
              'growthFactor',
              descr=r"""specifies the rate at which the step size should
                                                grow if the gradient continues in same direction through
                                                multiple iterative steps. For example, a growth factor
                                                of 2 means that if the gradient is identical twice, the
                                                step size is doubled..""",
              content=FLOAT,
              default='2.0',
            ),
            Node(
              'shrinkFactor',
              descr=r"""specifies the rate at which the step size
                                                should shrink if the gradient changes direction through multiple
                                                iterative steps. For example, a shrink factor of 2 means
                                                that if the gradient completely flips direction, the step size is
                                                halved. Note that for stochastic surfaces or low-order gradient
                                                approximations such as SPSA, a small value for the shrink factor
                                                is recommended. If an optimization path appears to be converging
                                                early, increasing the shrink factor might improve the
                                                search.""",
              content=FLOAT,
              default='1.5',
            ),
            Node(
              'initialStepScale',
              descr=r"""specifies the scale of the initial step in the optimization,
                                                in percent of the size of the problem. The size of the problem
                                                is defined as the hyperdiagonal of the input space, composed of the
                                                input variables. A value of 1 indicates the first step can reach
                                                from the lowest value of all inputs to the highest point of all
                                                inputs, which is too large for all problems with more than one
                                                optimization variable. In general this should be smaller as the number
                                                of optimization variables increases, but large enough that the first
                                                step is meaningful for the problem. This scaling factor should always
                                                be less than $1/\sqrt{N}$, where $N$ is the number of optimization
                                                variables.""",
              content=FLOAT,
              default='0.2',
            ),
          ],
        ),
        Node(
          'BayesianOpt',
          descr=r"""Bayesian Optimization algorithm for solving
                                                        the outer optimization with RAVEN. Settings
                                                        specific to the BayesianOpt algorithm can
                                                        be added within""",
          children=[
            Node(
              'kernel',
              descr=r"""Defines custom kernel expression for GPR used in
                                                Bayesian Optimization. If Gradient Descent is used, then this
                                                node is ignored.""",
              content=STRING,
              default='Constant*Matern',
            ),
            Node(
              'acquisition',
              descr=r"""Node for selecting which acquisition function to use for the
                                                      Bayesian Optimizer.""",
              content=_ACQUISITION,
              default='ExpectedImprovement',
            ),
            Node(
              'seed',
              descr=r"""The seed for random number generator used
                                                for sampling the model within the Bayesian Optimizer.""",
              content=INTEGER,
              default='RAVEN-determined',
            ),
            Node(
              'modelSelection',
              descr=r"""Parent node for selecting details about how to
                                                     update the GPR during optimization for BO.""",
              children=[
                Node(
                  'duration',
                  descr=r"""Number of iterations between hyperparameter
                                                     selections.""",
                  content=INTEGER,
                  default='1',
                ),
                Node(
                  'method',
                  descr=r"""Determines method for selecting hyperparameters.
                                                   Internal uses the optimizer within RAVEN to maximize LML. External
                                                   uses Scikit-Learn's selection. Averaging samples several models
                                                   with MC and then takes a weighted sum.""",
                  content=_MODEL_METHOD,
                  default='Internal',
                ),
              ],
            ),
          ],
        ),
      ],
    ),
    Node(
      'persistence',
      descr=r"""provides the number of consecutive times convergence should be reached before a trajectory
                                                      is considered fully converged. This helps in preventing early false convergence.""",
      content=INTEGER,
    ),
    Node(
      'limit',
      descr=r"""Determines the maximum number of jobs that can submit
                                                for a HERON run. If the optimizer does not converge before this number
                                                of runs, the simulation will terminate. This is helpful to prevent
                                                timeouts.""",
      content=INTEGER,
    ),
    Node(
      'initialCount',
      descr=r"""Determines number of initial samples for Bayesian Optimization
                                                       and number of trajectories for Gradient Descent.""",
      content=INTEGER,
    ),
    Node(
      'convergence',
      descr=r"""defines the optimization convergence criteria.""",
      children=[
        Node(
          'gradient',
          descr=r"""termination criterion for the gradient
                                                              \default{1e-4}""",
        ),
        Node(
          'objective',
          descr=r"""termination criterion for the objective function
                                                              \default{1e-8}""",
        ),
        Node(
          'stepSize',
          descr=r"""termination criterion for the design space step size""",
        ),
      ],
    ),
  ],
)

DISPATCH_VARS = Node(
  'dispatch_vars',
  # the two strings were joined without a space, and the manual shows it so
  descr=r"This node defines a set containing additional variables"
        "to sample that are not associated with a specific component.",
  children=[
    value_node(
      'variable',
      descr=r"This node defines the single additional dispatch variable used in the case."
    ).with_attrs(
      Attr('name', STRING, descr=r"The unique name of the dispatch variable."),
    ),
  ],
)

def _statistic_nodes() -> list[Node]:
  """
    Declares the statistics that can be asked for in <result_statistics>: all but those always returned
    @ In, None
    @ Out, nodes, list(Node), one node for each statistic
  """
  nodes = []
  for stat, stat_info in STATS_METRICS_META.items():
    if stat in ['expectedValue', 'sigma', 'median']:
      continue
    attrs = []
    if stat == 'percentile':
      attrs.append(Attr('percent', STRING,
                        descr=r"""requested percentile (a floating point value between 0.0 and 100.0).
                            When no percent is given, returns both 5th and 95th percentiles."""))
    elif stat in ['sortinoRatio', 'gainLossRatio']:
      attrs.append(Attr('threshold', STRING, descr=r"""requested threshold (``median" or ``zero").""",
                        default='``median"'))
    elif stat in ['expectedShortfall', 'valueAtRisk']:
      attrs.append(Attr('threshold', STRING,
                        descr=r"""requested threshold (a floating point value between 0.0 and 1.0).""",
                        default='``0.05"'))
    nodes.append(Node(stat, descr=rf"""{stat} uses the prefix ``{stat_info['prefix']}'' in the result output.""",
                      attrs=attrs))
  return nodes

RESULT_STATISTICS = Node(
  'result_statistics',
  descr=r"""This node defines the additional statistics
                                                   to be returned with the results. The statistics
                                                   \texttt{expectedValue} (prefix ``mean''),
                                                   \texttt{sigma} (prefix ``std''), and \texttt{median}
                                                   (prefix ``med'') are always returned with the results.
                                                   Each subnode is the RAVEN-style name of the desired
                                                   return statistic.""",
  children=_statistic_nodes(),
)

CASE = Node(
  'Case',
  descr=r"""The \xmlNode{Case} node contains the general physics and
                                                  economics information required for a HERON workflow to be created
                                                  and solved.""",
  attrs=[
    Attr('name', STRING, required=True,
         descr=r"""the name by which this analysis should be referred within HERON."""),
  ],
  children=[
    LABEL, MODE, VERBOSITY, WORKFLOW, DEBUG, PARALLEL, DATA_HANDLING, NUM_ARMA_SAMPLES, TIME_DISCRETIZATION,
    ECONOMICS, DISPATCHER, VALIDATOR, OPTIMIZATION_SETTINGS, DISPATCH_VARS, RESULT_STATISTICS,
  ],
)
