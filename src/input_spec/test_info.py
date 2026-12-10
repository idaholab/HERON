# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Input specification for <TestInfo>, which describes a HERON regression test. HERON checks it when an
  input is loaded but does not use its values.
"""
from .spec import Node
from .value_types import STRING

TEST_INFO = Node(
  'TestInfo',
  descr=r"""This node is reserved for regression tests in HERON. It describes the purpose of the test
              and information about the test's implementation. It does not affect the analysis.""",
  children=[
    Node('name', content=STRING,
         descr=r"""path of the test in the HERON test system, for example
              ``HERON/tests/integration_tests/workflows/storage''."""),
    Node('author', content=STRING,
         descr=r"""user name of the author of the test."""),
    Node('created', content=STRING,
         descr=r"""date the test was created, in the format YYYY-MM-DD."""),
    Node('description', content=STRING,
         descr=r"""description of what the test checks."""),
    Node('classesTested', content=STRING,
         descr=r"""HERON classes or features the test exercises."""),
    Node('requirements', content=STRING,
         descr=r"""space-separated identifiers of the software requirements the test verifies."""),
  ],
)
