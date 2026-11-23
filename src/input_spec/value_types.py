# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Types for XML element text and attribute values. Each converts the raw text the same way the RAVEN
  InputTypes class of the same name does, so inputs parse to the same values.
"""
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

@dataclass(frozen=True)
class ValueType:
  """
    How to convert and document one kind of value.
  """
  name: str     # name of the matching RAVEN InputTypes type (e.g. 'float'), or of the enumeration
  # converts the raw text (None for an empty element); raises on invalid text
  convert: Callable[[str | None], Any]
  latex: str    # type name shown in the user manual
  xml_type: str # XSD type name, used by the NEAMS Workbench input definition
  # allowed values listed in the input definition (ValEnums), for enumerations and booleans
  choices: tuple[str, ...] | None = None

def _no_conversion(text: str | None) -> str | None:
  """
    Keeps text as given, as RAVEN's StringType does (an empty element stays None)
    @ In, text, str or None, raw text
    @ Out, text, str or None, the same text
  """
  return text

def _list_items(text: str | None) -> list[str]:
  """
    Splits on commas if there are any, otherwise on whitespace; drops empty entries, as RAVEN's list
    types do
    @ In, text, str or None, raw text; None (an empty element) is rejected
    @ Out, values, list(str), stripped entries
  """
  if text is None:
    raise ValueError('expected a comma-separated list, but no text was given')
  delim = ',' if ',' in text else None
  return [x.strip() for x in text.split(delim) if x.strip()]

def _string_list(text: str | None) -> list[str]:
  """
    Converts a list of strings, as RAVEN's StringListType does
    @ In, text, str or None, raw text; None (an empty element) is rejected
    @ Out, values, list(str), stripped entries
  """
  return _list_items(text)

def _float_list(text: str | None) -> list[float]:
  """
    Converts a list of floats, as RAVEN's FloatListType does
    @ In, text, str or None, raw text; None (an empty element) is rejected
    @ Out, values, list(float), converted entries
  """
  return [float(x) for x in _list_items(text)]

def _integer_list(text: str | None) -> list[int]:
  """
    Converts a list of integers, as RAVEN's IntegerListType does. Unlike INTEGER, entries such as
    '1.0' are rejected.
    @ In, text, str or None, raw text; None (an empty element) is rejected
    @ Out, values, list(int), converted entries
  """
  return [int(x) for x in _list_items(text)]

def _integer(text: str | None) -> int:
  """
    Converts an integer as RAVEN's IntegerType does: through float, so '3.7' is 3 and '1e3' is 1000
    @ In, text, str or None, raw text; None (an empty element) is rejected
    @ Out, value, int, converted value
  """
  if text is None:
    raise TypeError('expected an integer, but no text was given')
  return int(float(text))

def _float(text: str | None) -> float:
  """
    Converts a float as RAVEN's FloatType does (Python float(), so ' 3 ', 'inf', and 'nan' are accepted)
    @ In, text, str or None, raw text; None (an empty element) is rejected
    @ Out, value, float, converted value
  """
  if text is None:
    raise TypeError('expected a float, but no text was given')
  return float(text)

def _float_or_string(text: str | None) -> float | str:
  """
    Converts to a float if possible and otherwise keeps the text, as RAVEN's FloatOrStringType does
    @ In, text, str or None, raw text; None (an empty element) is rejected
    @ Out, value, float or str, converted value
  """
  if text is None:
    raise TypeError('expected a float or string, but no text was given')
  try:
    return float(text)
  except ValueError:
    return text

# RAVEN's spellings of true and false (utils.trueThingsFull, utils.falseThingsFull); only the first
# letter is checked, so 'yes', 'Tru', and '1.5' are all true
_TRUE_FULL = ('True', 'Yes', '1')
_FALSE_FULL = ('False', 'No', '0')
_TRUE_PREFIXES = tuple(x[0].lower() for x in _TRUE_FULL)
_FALSE_PREFIXES = tuple(x[0].lower() for x in _FALSE_FULL)

def _bool(text: str | None) -> bool:
  """
    Converts a boolean as RAVEN's BoolType does: by the first letter of the stripped, lowercased text.
    An empty element (None) reads as 'none', so it is False.
    @ In, text, str or None, raw text
    @ Out, value, bool, converted value
  """
  s = str(text).strip().lower()
  if s.startswith(_TRUE_PREFIXES):
    return True
  if s.startswith(_FALSE_PREFIXES):
    return False
  raise IOError(f'Unrecognized boolean value: "{text}"! Expected one of {_TRUE_FULL + _FALSE_FULL}')

def enum(name: str, xml_type: str, values: Sequence[str]) -> ValueType:
  """
    Makes a type that allows only the given strings, as RAVEN's makeEnumType does: the text must match
    exactly, with no whitespace stripped
    @ In, name, str, name of the enumeration (RAVEN's type name, shown nowhere in the manual)
    @ In, xml_type, str, XSD type name of the enumeration
    @ In, values, Sequence(str), allowed values, in the order they are documented
    @ Out, value_type, ValueType, the enumeration type
  """
  allowed = tuple(values)
  def convert(text: str | None) -> str:
    """
      Checks the text is one of the allowed values
      @ In, text, str or None, raw text
      @ Out, text, str, the same text
    """
    if text is None or text not in allowed:
      raise IOError(f'Value "{text}" unrecognized! Expected one of {list(allowed)}.')
    return text
  return ValueType(name, convert, f'[{", ".join(allowed)}]', xml_type, allowed)

STRING = ValueType('string', _no_conversion, 'string', 'xsd:string')
STRING_LIST = ValueType('string_list', _string_list, 'comma-separated strings', 'xsd:string')
FLOAT = ValueType('float', _float, 'float', 'xsd:double')
FLOAT_LIST = ValueType('float_list', _float_list, 'comma-separated floats', 'xsd:string')
INTEGER = ValueType('integer', _integer, 'integer', 'xsd:integer')
INTEGER_LIST = ValueType('integer_list', _integer_list, 'comma-separated integers', 'xsd:string')
FLOAT_OR_STRING = ValueType('float_or_string', _float_or_string, 'float or string', 'xsd:string')
# RAVEN documents booleans as an enumeration of its full spellings followed by the prefixes it checks
_BOOL_CHOICES = _TRUE_FULL + _FALSE_FULL + _TRUE_PREFIXES + _FALSE_PREFIXES
BOOL = ValueType('bool', _bool, f'[{", ".join(_BOOL_CHOICES)}]', 'boolType', _BOOL_CHOICES)
