# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Input specifications for the <validator> node of <Case> and the validators HERON provides. The
  objects that read them are in HERON.src.validators.

  Validators from the FARM plugin are not declared here; see VALIDATOR.
"""
from .spec import Node
from .value_types import FLOAT

EXAMPLE = Node(
  'Example',
  descr=r"""Uses a demonstration-only validator that constrains the change
          for any resource to a constant ``delta''.""",
  children=[
    Node('delta', content=FLOAT, default=0.5,
         descr=r"""the maximum absolute change in any resource between successive time steps."""),
    Node('tolerance', content=FLOAT, default=1e-14,
         descr=r"""the strictness with which the constraint should be enforced. Note that some small
              numerical exception is expected."""),
  ],
)

# the validators HERON provides, by the tag of their node
PROVIDED = {'Example': EXAMPLE}

# Not strict, since validators from the FARM plugin (FARM_SISO, FARM_MIMO) are read with FARM's own
# RAVEN specifications, and only when one is used; any other node is left in additionalInput for the
# reader of <validator> to report.
VALIDATOR = Node(
  'validator',
  descr=r"""This node defines the dispatch validation strategy and options
                                                to use in the ``inner'' run.""",
  strict=False,
  children=list(PROVIDED.values()),
)
