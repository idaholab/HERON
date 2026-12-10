# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Input specification for a whole HERON input file: the root <HERON> node and its sections <Case>,
  <Components>, <DataGenerators>, and <TestInfo>.
"""
from .spec import Node
from .case import CASE
from .components import COMPONENT
from .data_generators import CSV, ARMA, FUNCTION, ROM
from .test_info import TEST_INFO

COMPONENTS = Node(
  'Components',
  descr=r"""contains the components of the grid system, one \xmlNode{Component} node for each.""",
  children=[COMPONENT],
)

DATA_GENERATORS = Node(
  'DataGenerators',
  descr=r"""contains the data sources (synthetic histories, static histories, functions, and reduced order
              models) the components use.""",
  # in the order the input definition lists them
  children=[CSV, ARMA, FUNCTION, ROM],
)

# The root is not strict: other top-level nodes are ignored, as they always have been. The tag of the root
# is not checked when parsing (every known input uses <HERON>).
HERON = Node(
  'HERON',
  descr=r"""root node of a HERON input file.""",
  children=[
    CASE,
    COMPONENTS,
    DATA_GENERATORS,
    TEST_INFO,
  ],
  strict=False,
)

# the sections of the input, in the order HERON reads them
SECTIONS = tuple(child.name for child in HERON.children)
# sections an input must have
REQUIRED_SECTIONS = ('Case', 'Components', 'DataGenerators')

__all__ = ['HERON', 'COMPONENTS', 'DATA_GENERATORS', 'SECTIONS', 'REQUIRED_SECTIONS']
