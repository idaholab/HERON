# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Finds the validator classes. HERON's own are known at once; the FARM plugin's are looked for, which
  needs RAVEN, only when one of them is asked for.
"""
from .ExampleValidator import Example
import os
import sys

# default known validators
known = {
    'Example': Example,
    # ModelicaGoverner: TODO,
}

# validators of the FARM plugin, found when asked for
FARM_VALIDATORS = ('FARM_SISO', 'FARM_MIMO')

_farm_checked = False # whether the FARM plugin has been looked for

def provided_names():
  """
    Names of the validators that need nothing but HERON
    @ In, None
    @ Out, names, list(str), names of the validators HERON provides
  """
  return list(known)

def _load_farm():
  """
    Looks for the FARM plugin, once, and adds its validators to the known ones if it is there
    @ In, None
    @ Out, None
  """
  global _farm_checked
  if _farm_checked:
    return
  _farm_checked = True
  from HERON.src import _utils as hutils # pylint: disable=import-outside-toplevel
  try:
    raven_path = hutils.get_raven_loc()
    # set up path of farm
    farm_loc = hutils.get_farm_loc(raven_path=raven_path)
    if farm_loc is not None:
      sys.path.append(os.path.abspath(os.path.join(farm_loc)))
  except (ModuleNotFoundError, OSError):
    farm_loc = None
  if farm_loc is not None:
    from FARM.src.FARMValidatorsForHeron import FARM_SISO, FARM_MIMO # pylint: disable=import-outside-toplevel,import-error
    known['FARM_SISO'] = FARM_SISO
    known['FARM_MIMO'] = FARM_MIMO

def get_class(typ):
  """
    Returns the requested validator type.
    @ In, typ, str, name of one of the validators
    @ Out, class, object, class object; None if there is no such validator
  """
  if typ in FARM_VALIDATORS:
    _load_farm()
  return known.get(typ, None)
