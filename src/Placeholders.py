
# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Evaluated signal values for use in HERON
"""
import os
import sys
import abc
import copy
import functools
import importlib.util

import HERON.src._utils as hutils
from HERON.src.base import Base

from HERON.src.input_spec import data_generators


def resolve_source(source, loc, messenger):
  """
    Finds the file a data source names. A leading %HERON%, %FARM%, or %HERON_DATA% is replaced by that
    location; any other path is taken relative to the input file directory, then as given (absolute, or
    relative to the working directory). Does not check that the file exists; a relative path found neither way
    is returned relative to the input file directory, so the caller's error names that location.
    @ In, source, str, location as given by the user (the text of the data source node)
    @ In, loc, str, directory of the HERON input file
    @ In, messenger, Messenger, sends messages and errors (e.g. the data source's message_handler)
    @ Out, target_file, str, absolute path to the data source file
  """
  if source.startswith('%HERON%'):
    # magic word for "relative to HERON root"
    heron_path = hutils.get_heron_loc()
    target_file = os.path.abspath(source.replace('%HERON%', heron_path))
  elif source.startswith('%FARM%'):
    # magic word for "relative to FARM root"
    farm_path = hutils.get_farm_loc()
    target_file = os.path.abspath(source.replace('%FARM%', farm_path))
  elif source.startswith('%HERON_DATA%'):
    #magic word to try and find HERON data files
    #note that this first checks for a HERON_DATA environment variable
    heron_data = os.environ.get("HERON_DATA")
    if heron_data is None:
      heron_path = hutils.get_heron_loc()
      # Look in a few places for the data directory. The first location that exists is used.
      # The first option is within the HERON root directory. This should exist for a source
      # code installation of HERON. The second location is where the data directory is
      # expected to be in a standalone installation of FORCE.
      possible_paths = ["data", "../../examples/data"]
      for path in possible_paths:
        path = os.path.join(heron_path, path)
        if os.path.exists(path):
          heron_data = path
          break
      else:
        checked_paths = [os.path.join(heron_path, path) for path in possible_paths]
        messenger.raiseAnError(IOError,"ERROR trying to find %HERON_DATA% and not found at any of [", ", ".join(checked_paths), "] and no HERON_DATA environmental variable found")
    elif not os.path.exists(heron_data):
      messenger.raiseAnError(IOError, "ERROR path", heron_data, "found in HERON_DATA environment variable does not seem to exist")
    messenger.raiseADebug("HERON_DATA found at", os.path.abspath(heron_data))
    target_file = os.path.abspath(source.replace('%HERON_DATA%', heron_data))
  else:
    # check absolute path
    rel_interp = os.path.abspath(os.path.join(loc, source))
    if os.path.isfile(rel_interp):
      target_file = rel_interp
    else:
      # check absolute path
      abs_interp = os.path.abspath(source)
      if os.path.isfile(abs_interp):
        target_file = abs_interp
      else:
        # let relative path trigger the error
        target_file = rel_interp
  return target_file


class Placeholder(Base):
  """
    Objects that hold a place in the HERON workflow
    but don't hold value until converted into the RAVEN workflow.
  """
  def __init__(self, name=None, source=None, *, loc, **kwargs):
    """
      Constructor. Subclasses find and load the source when one is given; otherwise the object is empty
      until read_input is called.
      @ In, name, str, optional, identifier for this data source
      @ In, source, str, optional, location of the source file, as in the text of its input node
      @ In, loc, str, directory of the HERON input file; relative sources are found from here
      @ In, kwargs, dict, passthrough args (e.g. messageHandler)
      @ Out, None
    """
    Base.__init__(self, **kwargs)
    self.name = name         # identifier
    self._source = source    # name of file? the signal should come from
    self._var_names = None   # LIST of names of output variable from CSV or ARMA
    self._type = None        # source type, such as CSV, pickle, function ...
    self._target_file = None # source file to take data from
    self._workingDir = loc   # where is the HERON input file?

  @classmethod
  @abc.abstractmethod
  def get_input_specs(cls):
    """
      Collects input specifications for this class.
      @ In, None
      @ Out, specs, input_spec.Node, specs
    """
    pass

  def read_input(self, xml):
    """
      Sets settings from input file
      @ In, xml, xml.etree.ElementTree.Element, input from user
      @ Out, None
    """
    specs = self.get_input_specs().parse(xml)
    self.name = specs.parameterValues['name']
    self._source = specs.value
    self._read_specs(specs)
    self._configure()
    return specs

  def _read_specs(self, specs):
    """
      Sets the settings particular to this kind of data source from its parsed input. None by default.
      @ In, specs, input_spec.ParsedNode, parsed input for this data source
      @ Out, None
    """

  def _configure(self):
    """
      Finds the source file and checks that it exists. Subclasses extend this to load or check the source.
      Called by the constructor when a source is given, and by read_input.
      @ In, None
      @ Out, None
    """
    self._target_file = resolve_source(self._source, self._workingDir, self.message_handler)
    # check source
    if not os.path.isfile(self._target_file):
      self.raiseAnError(IOError, f'File not found for <DataGenerator><{self._type}> named "{self.name}".' +
                        f'\nLooked in: "{self._target_file}"' +
                        f'\nGiven location: "{self._source}"')

  def _check_variables_given(self):
    """
      Checks that the variables to take from the source were given; the input spec requires them, but a
      data source constructed in Python may omit them.
      @ In, None
      @ Out, None
    """
    if self._var_names is None:
      self.raiseAnError(ValueError, f'No variables given for <DataGenerator><{self._type}> named "{self.name}".')

  def checkValid(self, case, components, sources):
    """
      Check validity of placeholder given rest of system
      @ In, case, HERON.Case, case
      @ In, case, list(HERON.Component), components
      @ In, sources, list(HERON.Placeholder), sources
      @ Out, None
    """
    pass # overwrite to check

  def print_me(self, tabs=0, tab='  '):
    """
      Prints info about self
      @ In, tabs, int, number of tabs to prepend
      @ In, tab, str, format for tabs
      @ Out, None
    """
    pre = tab*tabs
    self.raiseADebug(pre+'DataGenerator:')
    self.raiseADebug(pre+'  name:', self.name)
    self.raiseADebug(pre+'  source:', self._source)
    self.raiseADebug(pre+'  variables:', self._var_names)

  def is_type(self, typ):
    """
      Checks for matching type
      @ In, typ, str, type to check against
      @ Out, is_type, bool, True if matching request
    """
    return self.type == typ

  @property
  def type(self) -> str:
    return self._type

  def get_variable(self):
    """
      Returns the variable(s) in use for this placeholder.
      @ In, None
      @ Out, var_names, list, variable names
    """
    return self._var_names





class ARMA(Placeholder):
  """
    Placeholder for signals coming from the ARMA
  """
  @classmethod
  def get_input_specs(cls):
    """
      Collects input specifications for this class.
      @ In, None
      @ Out, specs, input_spec.Node, specs
    """
    return data_generators.ARMA

  def __init__(self, name=None, source=None, variables=None, eval_mode='clustered', **kwargs):
    """
      Constructor. If a source is given, finds the serialized ROM and checks that it exists.
      @ In, name, str, optional, identifier for this data source
      @ In, source, str, optional, location of the serialized ARMA ROM, as in the text of its input node
      @ In, variables, list(str), optional, names of the synthetic history variables to use; needed with source
      @ In, eval_mode, str, optional, ARMA evaluation style (clustered, full, truncated)
      @ In, kwargs, dict, passthrough args (loc, messageHandler)
      @ Out, None
    """
    Placeholder.__init__(self, name, source, **kwargs)
    self._type = 'ARMA'
    self._var_names = variables # variables from the ARMA to use
    self.eval_mode = eval_mode # ARMA evaluation style (clustered, full, truncated)
    self.needs_multiyear = None # if not None, then this is a 1-year ARMA that needs multiyearing
    self.limit_interp = None # if not None, gives the years to limit this interpolated ROM to
    if source is not None:
      self._configure()

  def _read_specs(self, specs):
    """
      Sets the variables and evaluation mode from the parsed input.
      @ In, specs, input_spec.ParsedNode, parsed input for this data source
      @ Out, None
    """
    self._var_names = specs.parameterValues['variable']
    self.eval_mode = specs.parameterValues.get('evalMode', 'clustered')

  def _configure(self):
    """
      Finds the serialized ROM and checks that it exists.
      @ In, None
      @ Out, None
    """
    Placeholder._configure(self)
    self._check_variables_given()

  def checkValid(self, case, components, sources):
    """
      Check validity of placeholder given rest of system
      @ In, case, HERON.Case, case
      @ In, case, list(HERON.Component), components
      @ In, sources, list(HERON.Placeholder), sources
      @ Out, None
    """
    self.raiseAMessage(f'Checking ROM at "{self._target_file}"')
    structure = hutils.get_synthhist_structure(self._target_file)
    interpolated = 'macro' in structure
    clustered = bool(structure['clusters'])
    # segmented = bool(structure['segments']) # TODO
    self.raiseAMessage(
        f'For DataGenerator <{self._type}> "{self.name}", detected: {"" if interpolated else "NOT"} interpolated, ' +
        f'{"" if clustered else "NOT"} clustered.'
    )
    # expect that project life == num macro years
    project_life = hutils.get_project_lifetime(case, components) - 1 # one less for construction year
    if interpolated:
      # if interpolated, needs more checking
      interp_years = structure['macro']['num']
      if interp_years >= project_life:
        self.raiseADebug(
            f'"{self.name}" interpolates {interp_years} macro steps,' +
            f'and project life is {project_life}, so histories will be trunctated.'
        )
        self.limit_interp = project_life
      else:
        self.raiseAnError(
            RuntimeError, f'"{self.name}" interpolates {interp_years} macro steps, but project life is {project_life}!'
        )
    else:
      # if single year, we can use multiyear so np
      self.raiseADebug(
          f'"{self.name}" will be extended to project life ({project_life}) macro steps using <Multicycle>.'
      )
      self.needs_multiyear = project_life




class Function(Placeholder):
  """
    Placeholder for values that are evaluated on the fly
  """
  @classmethod
  def get_input_specs(cls):
    """
      Collects input specifications for this class.
      @ In, None
      @ Out, specs, input_spec.Node, specs
    """
    return data_generators.FUNCTION

  def __init__(self, name=None, source=None, **kwargs):
    """
      Constructor. If a source is given, imports the Python module and collects its callables.
      @ In, name, str, optional, identifier for this data source
      @ In, source, str, optional, location of the Python (.py) file, as in the text of its input node
      @ In, kwargs, dict, passthrough args (loc, messageHandler)
      @ Out, None
    """
    Placeholder.__init__(self, name, source, **kwargs)
    self._type = 'Function'
    self._module = None
    self._module_methods = {}
    if source is not None:
      self._configure()

  def __getstate__(self):
    """
      Serialization.
      @ In, None
      @ Out, d, dict, object contents
    """
    # d = super(self, __getstate__) TODO only if super has one ...
    d = copy.deepcopy(dict((k, v) for k, v in self.__dict__.items() if k not in ['_module','_module_methods']))
    return d

  def __setstate__(self, d):
    """
      Deserialization.
      @ In, d, dict, object contents
      @ Out, None
    """
    self.__dict__ = d
    self._module = None
    self._module_methods = {}
    self._load_module()

  def _configure(self):
    """
      Finds the Python module, checks that it exists, and imports it.
      @ In, None
      @ Out, None
    """
    Placeholder._configure(self)
    # TODO do we need to set the var_names? self._var_names = _var_names
    self._load_module()

  def _load_module(self):
    """
      Imports the user's Python module from self._target_file and collects its callables. The module is
      imported under its file name, with its directory added to sys.path and PYTHONPATH, as RAVEN's
      utils.importFromPath did, so that it can import its neighbors and is importable in RAVEN's
      subprocesses. If a module of that name is already imported, the file is run again into that same
      module object, also as RAVEN did.
      @ In, None
      @ Out, None
    """
    path = os.path.abspath(self._target_file)
    directory, file_name = os.path.split(path)
    module_name = os.path.splitext(file_name)[0]
    if directory not in sys.path:
      sys.path.append(directory)
    self.raiseAMessage(f'Importing module "{path}" for function "{self.name}"')
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None:
      self.raiseAnError(ImportError, f'Module "{self._source}" for function "{self.name}" could not be '
                        f'imported from "{path}"; it should be a Python (.py) file.')
    module = sys.modules.get(module_name)
    is_new = module is None
    if is_new:
      module = importlib.util.module_from_spec(spec)
      sys.modules[module_name] = module
    try:
      spec.loader.exec_module(module)
    except Exception as err:
      if is_new:
        sys.modules.pop(module_name, None)
      # not re-raised as is: the original type (e.g. FileNotFoundError) could be caught by mistake while
      # heron.lib is loaded; the original error is kept and shown as the cause
      self.raiseAnError(ImportError, f'Importing module "{self._source}" for function "{self.name}" failed '
                        f'with error: {type(err).__name__}: {err}')
    python_path = os.environ.get('PYTHONPATH', '')
    if directory not in python_path.split(os.pathsep):
      os.environ['PYTHONPATH'] = python_path + os.pathsep + directory
    self._module = module
    self._set_callables(module)

  def _set_callables(self, module):
    """
      Build a dict of callable methods with the right format
      @ In, module, python Module, module to load methods from
      @ Out, None
    """
    for name, member in module.__dict__.items():
      # check all conditions for not acceptable formats; if none of those true, then it's a good method
      ## check callable as a function
      if not callable(member):
        continue
      self._module_methods[name] = member

  def evaluate(self, method, request, data_dict):
    """
      Evaluates requested method in stored module.
      @ In, method, str, method name
      @ In, request, dict, requested action
      @ In, data_dict, dict, dictonary of evaluation parameters (metadata)
      @ Out, result, dict, results of evaluation
    """
    result = self._module_methods[method](request, data_dict)
    if not (hasattr(result, '__len__') and len(result) == 2 and all(isinstance(r, dict) for r in result)):
      raise RuntimeError(f'From Function "{self.name}" method "{method}" expected {self._source}.{method} ' +\
                         'to return with form (results_dict, meta_dict) with both as dictionaries, but received:\n' +\
                         f'    {result}')
    return result



class ROM(Placeholder):
  """
    Placeholder for values that are evaluated via a RAVEN ROM
  """
  @classmethod
  def get_input_specs(cls):
    """
      Collects input specifications for this class.
      @ In, None
      @ Out, specs, input_spec.Node, specs
    """
    return data_generators.ROM

  def __init__(self, name=None, source=None, **kwargs):
    """
      Constructor. If a source is given, loads the serialized ROM (requires RAVEN).
      @ In, name, str, optional, identifier for this data source
      @ In, source, str, optional, location of the serialized RAVEN ROM, as in the text of its input node
      @ In, kwargs, dict, passthrough args (loc, messageHandler)
      @ Out, None
    """
    super().__init__(name, source, **kwargs)
    self._type = 'ROM'
    self._rom = None          # actual unpickled instance of ROM
    self._rom_location = None # string path to ROM
    if source is not None:
      self._configure()

  def _configure(self):
    """
      Finds the serialized ROM, checks that it exists, and loads it.
      @ In, None
      @ Out, None
    """
    super()._configure()
    # imported here so this module can be imported without RAVEN; only loading a ROM needs it
    hutils.ensure_raven_on_path(required=True)
    from ravenframework.ROMExternal import ROMLoader
    self._runner = ROMLoader(self._target_file)
    # TODO is this serializable? or get/set state for this?

  def evaluate(self, rlz):
    """
      Evaluates requested method in stored module.
      @ In, rlz, dict, input realization as {input_name: value}
      @ Out, result, dict, results of evaluation
    """
    result = self._runner.evaluate(rlz)[0] # [0] because can batch evaluate, I think
    return result


class CSV(Placeholder):
  """
    Placeholder for values taken from a comma-separated file.
  """

  @classmethod
  def get_input_specs(cls):
    """
      Collects input specifications for this class.
      @ In, None
      @ Out, specs, input_spec.Node, specs
    """
    return data_generators.CSV

  def __init__(self, name=None, source=None, variables=None, **kwargs):
    """
      Constructor. If a source is given, finds the CSV file and checks that it has the requested variables.
      @ In, name, str, optional, identifier for this data source
      @ In, source, str, optional, location of the CSV file, as in the text of its input node
      @ In, variables, list(str), optional, names of the CSV columns to use; needed with source
      @ In, kwargs, dict, passthrough args (loc, messageHandler)
      @ Out, None
    """
    super().__init__(name, source, **kwargs)
    self._type = 'CSV'
    self._var_names = variables
    self._data = None
    self.eval_mode = "full"
    self.needs_multiyear = 1
    self.limit_interp = 1
    if source is not None:
      self._configure()

  def _read_specs(self, specs):
    """
      Sets the variables from the parsed input.
      @ In, specs, input_spec.ParsedNode, parsed input for this data source
      @ Out, None
    """
    self._var_names = specs.parameterValues['variable']

  def _configure(self):
    """
      Finds the CSV file, checks that it exists, and checks that its header has the requested variables.
      @ In, None
      @ Out, None
    """
    super()._configure()
    self._check_variables_given()
    with open(self._target_file, 'r', encoding='utf-8-sig') as f:
      headers = list(s.strip() for s in f.readline().split(','))
    for var in self._var_names:
      if var not in headers:
        self.raiseAnError(
          KeyError,
          f'Variable "{var}" requested for "{self.name}" but not found in "{self._target_file}"! Found: {headers}'
        )

  def checkValid(self, case, components, sources):
    """
      Check validity of placeholder given rest of system
      @ In, case, HERON.Case, case
      @ In, components, list(HERON.Component), components
      @ In, sources, list(HERON.Placeholder), sources
      @ Out, None
    """
    self.raiseAMessage(f'Checking CSV at "{self._target_file}"')
    structure = self.get_structure(case)
    interpolated = 'macro' in structure
    clustered = bool(structure['clusters'])
    # segmented = bool(structure['segments']) # TODO
    self.raiseAMessage(
        f'For DataGenerator <{self._type}> "{self.name}", detected: {"" if interpolated else "NOT"} interpolated, ' +
        f'{"" if clustered else "NOT"} clustered.'
    )
    # expect that project life == num macro years
    project_life = hutils.get_project_lifetime(case, components) - 1 # one less for construction year
    if interpolated:
      # if interpolated, needs more checking
      interp_years = structure['macro']['num']
      if interp_years >= project_life:
        self.raiseADebug(
            f'"{self.name}" interpolates {interp_years} macro steps, and project life is {project_life}, so histories will be trunctated.'
        )
        self.limit_interp = project_life
      else:
        self.raiseAnError(
            RuntimeError, f'"{self.name}" interpolates {interp_years} macro steps, but project life is {project_life}!'
        )
    else:
      # if single year, we can use multiyear so np
      self.raiseADebug(
          f'"{self.name}" will be extended to project life ({project_life}) macro steps using <Multicycle>.'
      )
      self.needs_multiyear = project_life

  @functools.cache
  def get_structure(self, case) -> dict:
    """
    Reads the CSV file to determine the structure of the time series samples it contains.
    @ In, None
    @ Out, structure, dict, the number of samples
    """
    # NOTE: The result is cached to avoid needing to read the CSV file repeatedly, and the caching is done here in the
    # Placeholder instead of the utility function so the caching is done on a per-file basis.
    return hutils.get_csv_structure(self._target_file, case.get_year_name(), case.get_time_name())
