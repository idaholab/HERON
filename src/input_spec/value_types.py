# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Types for XML element text and attribute values. Each converts the raw text the same way the RAVEN
  InputTypes class of the same name does, so inputs parse to the same values.
"""
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

@dataclass(frozen=True)
class ValueType:
  """
    How to convert and document one kind of value.
  """
  # converts the raw text (None for an empty element); raises on invalid text
  convert: Callable[[str | None], Any]
  latex: str    # type name shown in the user manual
  xml_type: str # XSD type name, used by the NEAMS Workbench input definition

def _no_conversion(text: str | None) -> str | None:
  """
    Keeps text as given, as RAVEN's StringType does (an empty element stays None)
    @ In, text, str or None, raw text
    @ Out, text, str or None, the same text
  """
  return text

def _string_list(text: str | None) -> list[str]:
  """
    Splits on commas if there are any, otherwise on whitespace; drops empty entries, as RAVEN's
    StringListType does
    @ In, text, str or None, raw text; None (an empty element) is rejected
    @ Out, values, list(str), stripped entries
  """
  if text is None:
    raise ValueError('expected comma-separated strings, but no text was given')
  delim = ',' if ',' in text else None
  return [x.strip() for x in text.split(delim) if x.strip()]

STRING = ValueType(_no_conversion, 'string', 'xsd:string')
STRING_LIST = ValueType(_string_list, 'comma-separated strings', 'xsd:string')
