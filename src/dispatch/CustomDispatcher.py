
# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Interface for user-provided dispatching strategies.
"""
import os
import sys
import importlib.util
import numpy as np

from HERON.src.input_spec import dispatchers as dispatcher_specs
from .Dispatcher import Dispatcher
from .DispatchState import NumpyState

class Custom(Dispatcher):
  """
    Base class for strategies for consecutive dispatching in a continuous period.
  """
  # ---------------------------------------------
  # INITIALIZATION
  @classmethod
  def get_input_specs(cls):
    """
      Set acceptable input specifications.
      @ In, None
      @ Out, specs, Node, specs
    """
    return dispatcher_specs.CUSTOM

  def __init__(self, location=None, **kwargs):
    """
      Constructor.
      @ In, location, str, optional, where the custom dispatcher module is; ".py" is added if missing,
                                     and "~" and relative paths are resolved from the current directory
      @ In, kwargs, dict, passthrough arguments (e.g. messageHandler, see HERON.src.base.Base)
      @ Out, None
    """
    Dispatcher.__init__(self, **kwargs)
    self.name = 'CustomDispatcher'
    self._usr_loc = None if location is None else self._resolve(location) # path to custom dispatcher module
    self._file = None    # resolved path to the custom dispatcher module

  @staticmethod
  def _resolve(location):
    """
      Makes the path to the custom dispatcher module absolute. Omitting the python extension is a user convenience.
      @ In, location, str, path as the user gave it
      @ Out, path, str, absolute path ending in ".py"
    """
    if not location.endswith('.py'):
      location += '.py'
    return os.path.abspath(os.path.expanduser(location))

  def read_input(self, inputs):
    """
      Loads settings based on provided inputs
      @ In, inputs, ParsedNode, parsed <custom> node; RAVEN's parsed nodes also work
      @ Out, None
    """
    from HERON.src.input_builders.dispatchers import custom_kwargs # pylint: disable=import-outside-toplevel
    self.__init__(messageHandler=self.messageHandler, **custom_kwargs(inputs)) # pylint: disable=unnecessary-dunder-call

  def _load_module(self):
    """
      Imports the user's dispatcher module from self._file, with its directory added to sys.path and
      PYTHONPATH, as RAVEN's utils.importFromPath did. If a module of that name is already imported, the
      file is run again into that same module object, also as RAVEN did.
      @ In, None
      @ Out, module, module, the user's module
    """
    directory, file_name = os.path.split(self._file)
    module_name = os.path.splitext(file_name)[0]
    if directory not in sys.path:
      sys.path.append(directory)
    self.raiseAMessage(f'Importing module "{self._file}" for the custom dispatcher')
    spec = importlib.util.spec_from_file_location(module_name, self._file)
    if spec is None:
      self.raiseAnError(ImportError, f'Custom dispatcher "{self._file}" could not be imported; it should be a Python (.py) file.')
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
      self.raiseAnError(ImportError, f'Importing custom dispatcher "{self._file}" failed with error: {type(err).__name__}: {err}')
    python_path = os.environ.get('PYTHONPATH', '')
    if directory not in python_path.split(os.pathsep):
      os.environ['PYTHONPATH'] = python_path + os.pathsep + directory
    return module

  def initialize(self, case, components, sources, **kwargs):
    """
      Initialize dispatcher properties.
      @ In, case, Case, HERON case instance
      @ In, components, list, HERON components
      @ In, sources, list, HERON sources
      @ In, kwargs, dict, keyword arguments
      @ Out, None
    """
    start_loc = case.run_dir
    file_loc = os.path.abspath(os.path.join(start_loc, self._usr_loc))
    # check that it exists
    if not os.path.isfile(file_loc):
      raise IOError(f'Custom dispatcher not found at "{file_loc}"! (input dir "{start_loc}", provided path "{self._usr_loc}"')
    self._file = file_loc
    print(f'Loading custom dispatch at "{self._file}"')
    # load user module
    module = self._load_module()
    # check it works as intended
    if not 'dispatch' in dir(module):
      raise IOError(f'Custom Dispatch at "{self._file}" does not have a "dispatch" method!')
    # TODO other checks?

  def dispatch(self, case, components, sources, meta):
    """
      Performs technoeconomic dispatch.
      @ In, case, Case, HERON case
      @ In, components, list, HERON components
      @ In, sources, list, HERON sources
      @ Out, results, dict, economic and production metrics
    """
    # load up time indices
    t_start, t_end, t_num = self.get_time_discr()
    time = np.linspace(t_start, t_end, t_num) # Note we don't care about segment/cluster here
    # load user module
    module = self._load_module()
    state = NumpyState()
    indexer = meta['HERON']['resource_indexer']
    state.initialize(components, indexer, time)
    # run dispatch
    results = module.dispatch(meta, state)
    # TODO: Check to make sure user has uploaded all activity data.
    return state


