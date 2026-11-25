# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Input specifications for ValuedParams: the sources a value can be taken from (<fixed_value>, <ARMA>,
  <Function>, ...), and value_node, which declares a node that takes its value from one of them. The
  objects that read them are in HERON.src.ValuedParams.
"""
from collections.abc import Sequence
from dataclasses import replace

from .spec import Attr, Node
from .value_types import STRING, FLOAT, FLOAT_LIST
from .distributions import UNCERTAINTY

PARAMETRIC = Node(
  'Parametric',
  content=STRING,
  descr=r"""indicates this value should be parametrized (or fixed) in the outer run,
        but functionally act as a constant in the inner workflow.""",
  attrs=[
    Attr('debug_value', FLOAT,
         descr=r"""provides a value to use for this entry when in Case mode has "debug" enabled."""),
  ],
)

FIXED_VALUE = replace(PARAMETRIC, name='fixed_value', content=FLOAT,
  descr=r"""indicates this value should be fixed in the outer run,
                       and act as a constant in the inner workflow.""")

OPT_BOUNDS = replace(PARAMETRIC, name='opt_bounds', content=FLOAT_LIST,
  descr=r"""indicates this value should be optimized in the outer run,
        while acting as a constant in the inner workflow.""")

SWEEP_VALUES = replace(PARAMETRIC, name='sweep_values', content=FLOAT_LIST,
  descr=r"""indicates this value should be parametrically swept in the outer run,
        while acting as a constant in the inner workflow.""")

VARIABLE = Node(
  'variable',
  content=STRING,
  descr=r"""the name of the variable from inner RAVEN variables.""",
)

CSV = Node(
  'CSV',
  content=STRING,
  descr=r"""indicates that this value will be taken from a static CSV file signals,
              which will be provided to the dispatch at run time. The value
              of this node should be the name of a static history CSV generator found in the
              \xmlNode{DataGenerator} node.""",
  attrs=[
    Attr('variable', STRING,
         descr=r"""indicates which variable coming from static history CSV this value should be taken from."""),
  ],
)

ARMA = Node(
  'ARMA',
  content=STRING,
  descr=r"""indicates that this value will be taken from synthetically-generated signals,
              which will be provided to the dispatch at run time by RAVEN from trained models. The value
              of this node should be the name of a synthetic history generator in the
              \xmlNode{DataGenerator} node.""",
  attrs=[
    Attr('variable', STRING,
         descr=r"""indicates which variable coming from the synthetic histories this value should be taken from."""),
  ],
)

FUNCTION = Node(
  'Function',
  content=STRING,
  descr=r"""indicates this value should be taken from a Python function, as described
        in the \xmlNode{DataGenerators} node.""",
  attrs=[
    Attr('method', STRING,
         descr=r"""the name of the \xmlNode{DataGenerator} from which this value should be taken."""),
  ],
)

ACTIVITY = Node(
  'activity',
  content=STRING,
  descr=r"""indicates that this value will be taken from the dispatched activity of this component.
              The value of this node should be the name of a resource that this component
              either produces or consumes. Note the sign of the activity by default will be negative
              for consumed resources and positive for produced resources.""",
  attrs=[
    Attr('tracking', STRING,
         descr=r"""Some kinds of components have multiple tracking variables. This attribute specifies
               which tracking variable is desired. Options are only "production" for Production and Demand
               units, and [level, charge, discharge] for Storage units. Default is the first entry listed."""),
  ],
)

# value sources, by tag, in the order they are listed wherever a value can be taken from them; this is
# the order they are registered in HERON.src.ValuedParams.Factory. ROM is added below, since its inputs
# are themselves values.
_SOURCES: dict[str, Node] = {
  'fixed_value': FIXED_VALUE,
  'sweep_values': SWEEP_VALUES,
  'opt_bounds': OPT_BOUNDS,
  'variable': VARIABLE,
  'CSV': CSV,
  'ARMA': ARMA,
  'Function': FUNCTION,
  'activity': ACTIVITY,
  'uncertainty': UNCERTAINTY,
}
SOURCE_ORDER = ('fixed_value', 'sweep_values', 'opt_bounds', 'variable', 'CSV', 'ARMA', 'ROM', 'Function',
                'activity', 'uncertainty')

# value sources allowed for each kind of value, when not given explicitly
ALLOWED: dict[str, list[str]] = {}
# single evaluations, like cashflow prices and component capacities
ALLOWED['singular'] = ['fixed_value', 'sweep_values', 'opt_bounds', 'variable', 'ARMA', 'Function', 'ROM',
                       'CSV', 'uncertainty']
# evaluations available only after dispatch (e.g. for economics)
ALLOWED['post-dispatch'] = ALLOWED['singular'] + ['activity']
ALLOWED['all'] = list(SOURCE_ORDER)

MULTIPLIER = Node(
  'multiplier',
  content=FLOAT,
  descr=r"""Multiplies any value obtained by this parameter by the given value.""",
  default=1, # no multiplier given scales by 1 (ValuedParamHandler multiplier None)
)

ADDITIONAL_INFO = Node(
  'AdditionalInfo',
  strict=False,
  descr=r"""Additional arbitrary input information. For custom-defined parameters, such as \xmlNode{Function},
            the additional information will be passed as part of the `texttt{meta[``HERON''][``custom_input'']}
            passed to the user-supplied custom evaluation definition.
            In the case of the \xmlNode{Function}, this is passed to the method in the Python module indicated by
            the user, and will be unique for each use of the \xmlNode{Function} in the HERON input. Note that
            the custom input nodes are not checked in any way by the input parsing.""",
)

def value_node(name: str, descr: str | None = None, allowed: Sequence[str] | None = None,
               kind: str = 'singular') -> Node:
  """
    Declares a node whose value is taken from one of the value sources, given as a child node
    @ In, name, str, tag of the node
    @ In, descr, str, optional, description of the node
    @ In, allowed, Sequence(str), optional, tags of the allowed value sources; overrides kind, and is not
      listed in the description
    @ In, kind, str, optional, kind of value, a key of ALLOWED, giving the allowed value sources when
      "allowed" is not given; these are listed in the description
    @ Out, node, Node, declaration of the node
  """
  add_descr = ''
  if allowed is None:
    allowed = ALLOWED[kind]
    allowed_str = ', '.join([f'\\xmlNode{{{a}}}' for a in allowed])
    add_descr = rf"""This value can be taken from any \emph{{one}} of the sources as subnodes (described below): {allowed_str}."""
  if descr is None:
    description = add_descr
  else:
    description = descr + r"""\\ \\""" + add_descr
  sources = [_SOURCES[tag] for tag in SOURCE_ORDER if tag in allowed]
  return Node(name, descr=description, children=sources + [MULTIPLIER, ADDITIONAL_INFO])

ROM = Node(
  'ROM',
  content=STRING,
  descr=r"""indicates that this value will be taken from a RAVEN-trained ROM.""",
  attrs=[
    Attr('rom', STRING, required=True,
         descr=r"""indicates which DataGenerator ROM should be used for this value."""),
    Attr('variable', STRING, required=True,
         descr=r"""indicates the variable output of the ROM from which this value should be taken."""),
  ],
  children=[
    value_node('input', descr=r"""designates the source of one of the inputs to the ROM.""",
               allowed=['fixed_value', 'sweep_values', 'opt_bounds', 'variable', 'ARMA', 'Function']).with_attrs(
      Attr('name', STRING, required=True,
           descr=r"""name of the variable to pass into the ROM evaluation. Determined by the ROM training.""")),
  ],
)
_SOURCES['ROM'] = ROM

def source(tag: str) -> Node:
  """
    Provides the declaration of a value source
    @ In, tag, str, tag of the value source, one of SOURCE_ORDER
    @ Out, node, Node, its declaration
  """
  return _SOURCES[tag]
