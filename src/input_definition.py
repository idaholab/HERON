#
# Copyright 2022, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Load HERON input schematic and emit a WASP-formatted input definition
  for use with EDDI-formatted input in the NEAMS Workbench
"""
from .input_spec import root
from .input_spec.definition import node_definition

def print_input_definition():
  """
    Obtain object input specifications and print input definition to stdout
    @ In, None
    @ Out, None
  """
  print("%-START-SON-DEFINITION-%")
  print("% SON-DEFINITION is defined by rules documented at https://code.ornl.gov/neams-workbench/wasp/-/blob/master/wasphive/README.md")

  case, components, data_generators, test_info = (root.HERON.child(name) for name in root.SECTIONS)
  print(node_definition(case, level=0), end='')
  # the section nodes are written by hand, as they always have been
  print("Components{ MinOccurs=1 InputTmpl=element")
  for spec in components.children:
    print(node_definition(spec, level=0), end='')
  print("}")
  print("DataGenerators{ MinOccurs=1 InputTmpl=element")
  for spec in data_generators.children:
    print(node_definition(spec, level=1), end='')
  print("}")
  print(node_definition(test_info, level=0, occurs=('0', '1')), end='')
  # Ensure value nodes cannot exist at the root of the document
  print(" value(UNKNOWN){}")
  print("%-END-SON-DEFINITION-%")
