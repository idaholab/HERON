# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  HERON-native input specifications: declarations of the XML input nodes HERON accepts, the parser that
  reads them, and the user manual generator. These replace RAVEN's InputData/InputTypes one input
  section at a time, and do not import RAVEN.
"""
from .value_types import (ValueType, STRING, STRING_LIST, FLOAT, FLOAT_LIST, INTEGER, INTEGER_LIST,
                          FLOAT_OR_STRING, BOOL, enum)
from .spec import (Attr, Node, ParsedNode, NO_DEFAULT,
                   ZERO_TO_INFINITY, ZERO_TO_ONE, ONE, ONE_TO_INFINITY)

__all__ = ['ValueType', 'STRING', 'STRING_LIST', 'FLOAT', 'FLOAT_LIST', 'INTEGER', 'INTEGER_LIST',
           'FLOAT_OR_STRING', 'BOOL', 'enum',
           'Attr', 'Node', 'ParsedNode', 'NO_DEFAULT',
           'ZERO_TO_INFINITY', 'ZERO_TO_ONE', 'ONE', 'ONE_TO_INFINITY']
