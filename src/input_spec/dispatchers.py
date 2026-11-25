# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Input specifications for the <dispatcher> node of <Case> and the dispatch strategies it can hold. The
  objects that read them are in HERON.src.dispatch.
"""
from .spec import Node
from .value_types import STRING, INTEGER, FLOAT, BOOL

PYOMO = Node(
  'pyomo',
  descr=r"""The \texttt{pyomo} dispatcher uses analytic modeling and rolling
      windows to solve dispatch optimization with perfect information via the
      pyomo optimization library.""",
  children=[
    # the defaults of these four are in prose because the Pyomo dispatcher keeps its own reader
    Node('rolling_window_length', content=INTEGER,
         descr=r"""Sets the length of the rolling window that the Pyomo optimization
        algorithm uses to break down histories. Longer window lengths will minimize
        boundary effects, such as nonoptimal storage dispatch, at the cost of slower
        optimization solves. Note that if the rolling window results in a window
        of length 1 (such as at the end of a history), this can cause problems for pyomo.
        \default{24}"""),
    Node('debug_mode', content=BOOL,
         descr=r"""Enables additional printing in the pyomo dispatcher.
        Highly discouraged for production runs. \default{False}."""),
    Node('solver', content=STRING,
         descr=r"""Indicates which solver should be used by pyomo. Options depend
        on individual installation. \default{'glpk' for Windows, 'cbc' otherwise}."""),
    Node('tol', content=FLOAT,
         descr=r"""Relative tolerance for converging final optimal dispatch solutions.
        Specific implementation depends on the solver selected. Changing this value
        could have significant impacts on the dispatch optimization time and quality.
        \default{solver dependent, often 1e-6}."""),
  ],
)

CUSTOM = Node(
  'custom',
  children=[
    Node('location', content=STRING,
         descr=r"""The hard drive location of the custom dispatcher. Relative paths are taken with
              respect to the HERON run location. Custom dispatchers must implement
              a \texttt{dispatch} method that accepts the HERON case, components, and sources; this
              method must return the activity for each resource of each component."""),
  ],
)

# the dispatch strategies, by the tag of their node; the order is the order in the manual
STRATEGIES = {'pyomo': PYOMO, 'custom': CUSTOM}

DISPATCHER = Node(
  'dispatcher',
  descr=r"""This node defines the dispatch strategy and options to use in
                                               the ``inner'' run.""",
  children=list(STRATEGIES.values()),
)
