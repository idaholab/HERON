# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Input specifications for <Component> and its interactions (<produces>, <stores>, <demands>). The
  objects that read them are in HERON.src.Components.
"""
from .spec import Attr, Node
from .value_types import STRING, STRING_LIST, FLOAT, INTEGER, BOOL, enum
from .valued_params import value_node
from .transfer_funcs import transfer_node
from .economics import ECONOMICS

_DISPATCH_OPTS = enum('dispatch_opts', 'dispatch_opts', ['fixed', 'independent', 'dependent'])

def _interaction(tag: str, descr: str, resource_descr: str, *children: Node) -> Node:
  """
    Declares an interaction: the nodes every kind has, followed by those only this kind has
    @ In, tag, str, tag of the interaction ('produces', 'stores', or 'demands')
    @ In, descr, str, description of the interaction
    @ In, resource_descr, str, description of its resource attribute
    @ In, children, tuple(Node), nodes only this kind of interaction has
    @ Out, node, Node, declaration of the interaction
  """
  common = [
    value_node('capacity',
               descr=r"""the maximum value at which this component can act, in units corresponding to the indicated resource. """
               ).with_attrs(
      Attr('resource', STRING,
           descr=r"""indicates the resource that defines the capacity of this component's operation. For example,
              if a component consumes steam and electricity to produce hydrogen, the capacity of the component
              can be defined by the maximum steam consumable, maximum electricity consumable, or maximum
              hydrogen producable. Any choice should be nominally equivalent, but determines the units
              of the value of this node.""")),
    value_node('capacity_factor', allowed=['ARMA', 'CSV'],
               descr=r"""the actual value at which this component can act, as a unitless fraction of total rated capacity.
            Note that these factors are applied within the dispatch optimization; we assume that the capacity factor
            is not a variable in the outer optimization."""),
    value_node('minimum',
               descr=r"""provides the minimum value at which this component can act, as a percentage of the installed capacity. """),
  ]
  return Node(
    tag, descr=descr,
    attrs=[
      Attr('resource', STRING_LIST, required=True, descr=resource_descr),
      Attr('dispatch', _DISPATCH_OPTS,
           descr=r"""describes the way this component should be dispatched, or its flexibility.
              \texttt{fixed} indicates the component always fully dispatched at its maximum level.
              \texttt{independent} indicates the component is fully dispatchable by the dispatch optimization algorithm.
              \texttt{dependent} indicates that while this component is not directly controllable by the dispatch
              algorithm, it can however be flexibly dispatched in response to other units changing dispatch level.
              For example, when attempting to increase profitability, the \texttt{fixed} components are not adjustable,
              but the \texttt{independent} components can be adjusted to attempt to improve the economic metric.
              In response to the \texttt{independent} component adjustment, the \texttt{dependent} components
              may respond to balance the resource usage from the changing behavior of other components."""),
    ],
    children=common + list(children),
  )

PRODUCES = _interaction(
  'produces',
  r"""indicates that this component produces one or more resources by consuming other resources.""",
  r"""the resource produced by this component's activity.""",
  Node('consumes', content=STRING_LIST,
       descr=r"""The producer can either produce or consume a resource.
                  If the producer is a consumer it must be accompanied with a transfer function to
                  convert one source of energy to another. """),
  transfer_node('transfer',
                descr=r"""describes the balance between consumed and produced resources for this
                  component."""),
  Node('ramp_limit', content=FLOAT,
       descr=r"""Limits the rate at which production can change between consecutive time steps,
                  in either a positive or negative direction, as a percentage of this component's capacity.
                  For example, a generator with a ramp limit of 0.10 cannot increase or decrease their
                  generation rate by more than 10 percent of capacity in a single time interval.
                  \default{1.0}"""),
  Node('ramp_freq', content=INTEGER,
       descr=r"""Places a limit on the number of time steps between successive production level
                      ramping events. For example, if time steps are an hour long and the ramp frequency
                      is set to 4, then once this component has changed production levels, 4 hours must
                      pass before another production change can occur. Note this limit introduces binary
                      variables and may require selection of appropriate solvers. \default{0}"""),
)

STORES = _interaction(
  'stores',
  r"""indicates that this component stores one resource, potentially absorbing or providing that resource.""",
  r"""the resource stored by this component.""",
  value_node('initial_stored',
             descr=r"""indicates what percent of the storage unit is full at the start of each optimization sequence,
              from 0 to 1. Overwritten if using periodic level conditions, in which case the initial level is
              solved as part of the optimization, but the initial and final levels must match. \default{0.0}. """),
  Node('periodic_level', content=BOOL,
       descr=r"""indicates whether the level of the storage should be required to return to its initial level
              at the end of each modeling window. If True, replaces the \xmlNode{initial_stored} with an optimization
              variable. If False, this increases the flexibility of the storage at the cost of potentially
              violating conservation of resources. """,
       default=True),
  value_node('strategy', allowed=['Function'],
             descr=r"""control strategy for operating the storage. If not specified, uses a perfect foresight strategy. """),
  Node('RTE', content=FLOAT, default=1.0,
       descr=r"""round-trip efficiency for this component as a scalar multiplier."""),
  Node('max_charge_rate', content=FLOAT,
       descr=r"""maximum storage charge rate as a fraction of the storage capacity, from 0 to 1. \default{1.0}"""),
  Node('max_discharge_rate', content=FLOAT,
       descr=r"""maximum storage discharge rate as a fraction of the storage capacity, from 0 to 1. \default{1.0}"""),
)

DEMANDS = _interaction(
  'demands',
  r"""indicates that this component exclusively consumes a resource.""",
  r"""the resource consumed by this component.""",
)

COMPONENT = Node(
  'Component',
  descr=r"""defines a component as an element of the grid system. Components are defined by the action they
              perform such as \xmlNode{produces} or \xmlNode{consumes}; see details below.""",
  attrs=[
    Attr('name', STRING, required=True,
         descr=r"""identifier for the component. This identifier will be used to generate variables
              and relate signals to this component throughout the HERON analysis."""),
  ],
  # a component has one interaction and its economics
  children=[PRODUCES, STORES, DEMANDS, ECONOMICS],
)
