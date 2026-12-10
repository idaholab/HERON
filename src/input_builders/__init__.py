# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Builders: turn parsed input (input_spec.ParsedNode) into HERON objects by calling their constructors.
  This is the only code that knows both the shape of the parsed input and the constructors, so quirks of
  the XML input are handled here. Values the user did not write are not passed, so the constructors'
  defaults apply.
"""
