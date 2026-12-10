# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Economic metrics and the statistics that can be applied to them. These tables are used by the <Case>
  input specification, by Case, and by the workflow templates.
"""
import copy
from typing import Any

# statistical metrics that can be applied to economic metrics within the optimization objective
#    or returned with results
# each metric contains a dictionary with the following keys:
#    > 'prefix' - printed result name
#    > 'optimization_default' - 'min' or 'max' for optimization
#    > 'percent' (only for percentile) - list of percentiles to return
#    > 'threshold' (only for sortinoRatio, gainLossRatio, expectedShortfall, valueAtRisk) - threshold value for calculation
STATS_METRICS_META: dict[str, dict[str, Any]] = {
  'expectedValue':        {'prefix': 'mean',     'optimization_default': 'max'},
  'minimum':              {'prefix': 'min',      'optimization_default': 'max'},
  'maximum':              {'prefix': 'max',      'optimization_default': 'max'},
  'median':               {'prefix': 'med',      'optimization_default': 'max'},
  'variance':             {'prefix': 'var',      'optimization_default': 'min'},
  'sigma':                {'prefix': 'std',      'optimization_default': 'min'},
  'percentile':           {'prefix': 'perc',     'optimization_default': 'max', 'percent': ['5', '95']},
  'variationCoefficient': {'prefix': 'varCoeff', 'optimization_default': 'min'},
  'skewness':             {'prefix': 'skew',     'optimization_default': 'min'},
  'kurtosis':             {'prefix': 'kurt',     'optimization_default': 'min'},
  'samples':              {'prefix': 'samp'},
  'sharpeRatio':          {'prefix': 'sharpe',   'optimization_default': 'max'},
  'sortinoRatio':         {'prefix': 'sortino',  'optimization_default': 'max', 'threshold': 'median'},
  'gainLossRatio':        {'prefix': 'glr',      'optimization_default': 'max', 'threshold': 'median'},
  'expectedShortfall':    {'prefix': 'es',       'optimization_default': 'min', 'threshold': ['0.05']},
  'valueAtRisk':          {'prefix': 'VaR',      'optimization_default': 'min', 'threshold': ['0.05']},
}

# creating a similar dictionary, this time with the optimization defaults flipped
#    (Levelized Cost does the opposite optimization for all of these stats)
FLIPPED_STATS_METRICS_META: dict[str, dict[str, Any]] = {}
for _stat, _stat_info in STATS_METRICS_META.items():
  # copying entries
  FLIPPED_STATS_METRICS_META[_stat] = copy.deepcopy(_stat_info)
  # here we flip optimization default
  if 'optimization_default' in _stat_info:
    _opt_default = FLIPPED_STATS_METRICS_META[_stat]['optimization_default']
    FLIPPED_STATS_METRICS_META[_stat]['optimization_default'] = 'max' if _opt_default == 'min' else 'min'

# economic metrics that can be returned by sweep results OR alongside optimization results
#    TODO: might be important to index the STATS_METRICS_META... does VaR of IRR make sense?
#    NOTE: the keys for this meta dictionary are the XML Input names
ECONOMIC_METRICS_META: dict[str, dict[str, Any]] = {
  'NPV': {'output_name':  'NPV',
          'TEAL_in_name':  'NPV',
          'TEAL_out_name': 'NPV',
          'stats_map': STATS_METRICS_META},
  'PI': {'output_name':   'PI',
         'TEAL_in_name':  'PI',
         'TEAL_out_name': 'PI',
         'stats_map': STATS_METRICS_META},
  'IRR': {'output_name':   'IRR',
          'TEAL_in_name':  'IRR',
          'TEAL_out_name': 'IRR',
          'stats_map': STATS_METRICS_META},
  'LC': {'output_name':   'LC_Mult',     #this is how it will appear in CSV
         'TEAL_in_name':  'NPV_search',  #this is how TEAL recognizes it
         'TEAL_out_name': 'NPV_mult',    #this is how TEAL outputs it (don't know why)
         'stats_map': FLIPPED_STATS_METRICS_META},
}
# the keys of the meta dictionary are the names used in XML input
ECONOMIC_METRICS_INPUT_NAMES: list[str] = list(ECONOMIC_METRICS_META)

# the economic metric and the statistic of it used when the input does not say
DEFAULT_ECON_METRIC = 'NPV'
DEFAULT_STATS_METRIC = 'expectedValue'
