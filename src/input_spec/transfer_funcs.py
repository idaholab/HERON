# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Input specifications for transfer functions, which give the balance between the resources a
  component consumes and produces, and transfer_node, which declares a node that takes one of them.
  The objects that read them are in HERON.src.TransferFuncs.
"""
from dataclasses import replace

from .spec import Attr, Node
from .value_types import STRING, STRING_LIST, FLOAT, INTEGER_LIST

RATIO = Node(
  'ratio',
  content=STRING,
  descr=r"""indicates this transfer function is a constant linear combination of resources. For example,
              a balance equation might be written as 3a + 7b -> 2c, implying that to make 2c, it always takes
              3 parts a and 7 parts b, or the balance ratio (3a, 7b, 2c). This means that the ratio of (3, 7, 2) must be
              maintained between (a, b, c) for all production levels. Note that the coefficient signs are automatically fixed
              internally to be negative for consumed quantities and positive for produced resources, regardless of signs used
              by the user. For an equation-based transfer function instead of balance ratio, see Polynomial.""",
  children=[
    Node('rate', content=FLOAT,
         descr=r"""linear coefficient for the indicated \xmlAttr{resource}.""",
         attrs=[
           Attr('resource', STRING,
                descr=r"""indicates the resource for which the linear transfer ratio is being provided in this node."""),
         ]),
  ],
)

# <linear> is accepted as another name for <ratio>
LINEAR = replace(RATIO, name='linear')

POLY = Node(
  'poly',
  content=STRING,
  descr=r"""indicates this transfer function is expressed by a polynomial relationship of arbitrary order.
                  Note the polynomial must be specified in weak form, with all terms on one side of the equation
                  set equal to zero. For instance, the equation $ax^2 + bx + c = dy^2 + fy + g$ should be reformulated
                  as $ax^2 + bx + (c-g) - dy^2 - fy = 0$.""",
  children=[
    Node('coeff', content=FLOAT,
         descr=r"""one coefficient for one poloynomial term of the specified \xmlAttr{resources}.
                  Care should be taken to assure the sign of the coefficient is working as expected,
                  as consumed resources have a negative sign while produced resources have a positive
                  sign, and the full equation should have the form 0 = ... .""",
         attrs=[
           Attr('resource', STRING_LIST,
                descr=r"""indicates the resource(s) for which the polynomial coefficient is being provided in this node.
                  Note that the order of the resources matters for specifying the polynomial \xmlAttr{order}."""),
           Attr('order', INTEGER_LIST,
                descr=r"""indicates the orders of the polynomial for each resource specified, in order.
                  For example, if \xmlAttr{resources} is ``x, y'', then order ``2,3'' would mean
                  the specified coefficient is for $x^{2}y^{3}$."""),
         ]),
  ],
)

# transfer functions, in the order they are registered in HERON.src.TransferFuncs.Factory
TRANSFER_FUNCS = (RATIO, LINEAR, POLY)

def transfer_node(name: str, descr: str | None = None) -> Node:
  """
    Declares a node that takes one of the transfer functions as a child node
    @ In, name, str, tag of the node
    @ In, descr, str, optional, description of the node
    @ Out, node, Node, declaration of the node
  """
  # the empty addition matches HERON's earlier RAVEN specification, so the manual is unchanged
  description = '' if descr is None else descr + r"""\\ \\"""
  return Node(name, descr=description, children=TRANSFER_FUNCS)
