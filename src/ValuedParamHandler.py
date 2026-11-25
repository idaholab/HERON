
# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Defines the base class ValuedParam entity.
"""
import os
import sys

from HERON.src.base import Base
from HERON.src.ValuedParams import Parametric
from HERON.src.ValuedParams import factory as VPFactory

# ROM inputs are built from, and saved (heron.lib) under, this module's top-level name, ValuedParamHandler
# (see input_builders.valued_params.rom_inputs), which needs HERON's src directory on the path. Importing the
# validator factory used to put it there as a side effect, whenever Case was imported.
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
  sys.path.append(_SRC_DIR)

class ValuedParamHandler(Base):
  """
    This class enables the identification of runtime-evaluated variables
    with a variety of sources (fixed values, parametric values, data histories, function
    evaluations, etc).
  """
  # NOTE: the inputSpec is defined in the ValuedParams Factory module.
  def __init__(self, name, vp=None, multiplier=None, custom_input=None):
    """
      Constructor.
      @ In, name, str, name of this valued param
      @ In, vp, ValuedParams.ValuedParam, optional, where the value comes from; may be set later
      @ In, multiplier, float, optional, scales every evaluated value; None for no scaling
      @ In, custom_input, list, optional, XML elements passed to custom evaluations (<AdditionalInfo>)
      @ Out, None
    """
    super().__init__()
    self.name = name           # member whom this ValuedParam provides values, e.g. Component.economics.alpha
    self._vp = None            # ValuedParam instance
    self._multiplier = None    # scalar multiplier for evaluation values
    self._growth_val = None    # used to grow the value year-by-year
    self._growth_mode = None   # mode for growth (e.g. exponenetial, linear)
    self._custom_input = None  # additional info from input to pass through
    if vp is not None:
      self.set_vp(vp, multiplier=multiplier, custom_input=custom_input)

  def __repr__(self):
    """
      String representation of this Handler and its VP
      @ In, None
      @ Out, repr, str, string representation
    """
    msg = f'<ValuedParam name: "{self.name}" type: "{self.type}">'
    return msg

  @property
  def type(self):
    """
      Provides type of underlying vp
      @ In, None
      @ Out, type, str, string type (class name) of VP
    """
    return self._vp.type

  def set_vp(self, vp, multiplier=None, custom_input=None):
    """
      Sets where the value comes from
      @ In, vp, ValuedParams.ValuedParam, the value source
      @ In, multiplier, float, optional, scales every evaluated value; None for no scaling
      @ In, custom_input, list, optional, XML elements passed to custom evaluations (<AdditionalInfo>)
      @ Out, None
    """
    self._vp = vp
    self._multiplier = multiplier
    self._custom_input = custom_input

  def get_signals(self):
    """
      Provides the variables needed to evaluate the value at run time
      @ In, None
      @ Out, signals, list, variable names
    """
    return self._vp.get_signals()

  def read(self, comp_name, spec, mode, alias_dict=None):
    """
      Used to read valued param from XML input
      @ In, comp_name, str, name of component that this valued param will be attached to; only used for print messages
      @ In, spec, ParsedNode, parsed value node (e.g. <capacity>); RAVEN's parsed nodes also work
      @ In, mode, str, unused
      @ In, alias_dict, dict, optional, unused
      @ Out, signal, list, signals needed to evaluate this ValuedParam at runtime
    """
    # mode and alias_dict were never used
    from HERON.src.input_builders.valued_params import build_value # pylint: disable=import-outside-toplevel
    build_value(self, spec, comp_name)
    return self.get_signals()

  def crosscheck(self, interaction):
    """
      Perform checks to make sure VP is set up correctly.
      @ In, interaction, Component.Interaction, HERON Interaction that "owns" this VP
      @ Out, None (error raised if not correct)
    """
    self._vp.crosscheck(interaction)

  def get_source(self):
    """
      Access the source type and name of the VP
      @ In, None
      @ Out, kind, str, identifier for the expected DataGenerator type (as a string)
      @ Out, source_name, identifier for the name of the associated DataGenerator
    """
    return self._vp.get_source()

  def get_value(self, **kwargs):
    """
      Get fixed values, if any.
      @ In, None
      @ Out, value, object, VP's reported fixed value (may be None)
    """
    return self._vp.get_value(**kwargs)

  def set_value(self, value):
    """
      Get fixed values, if any.
      @ In, value, object, VP's new fixed value (may be None)
      @ Out,
    """
    # should this be allowed if it's not parametric?
    assert isinstance(self._vp, Parametric)
    return self._vp.set_value(value)

  def get_coefficients(self):
    """
      Provide coefficients for linear transformation
      @ In, None
      @ Out, coeffs, dict, coefficients
    """
    assert self.type == 'Linear'
    return self._vp.get_coefficients()

  def is_parametric(self):
    """
      Tell if VP is parametric type
      @ In, None
      @ Out, is, bool, True if parametric
    """
    return isinstance(self._vp, Parametric)

  def set_const_VP(self, value):
    """
      Force the Handler to set a ValuedParam without doing reading.
      Mostly for testing.
      @ In, value, float, fixed value
      @ Out, None
    """
    self._vp = VPFactory.returnInstance('fixed_value')
    self._vp.set_value(value)

  def set_transfer_VP(self, func):
    """
      Force the Handler to set a transfer ValuedParam without doing reading.
      Mostly for testing.
      @ In, func, function, transfer function
      @ Out, None
    """
    from HERON.src.Placeholders import Function
    self._vp = VPFactory.returnInstance('Function')
    self._vp.evaluate = func

  def set_object(self, obj):
    """
      Provides a reference to the requested object for the VP.
      Requests are made through the return of "self.read".
      @ In, obj, isntance, evaluation target
      @ Out, None
    """
    self._vp.set_object(obj)

  def evaluate(self, *args, **kwargs):
    """
      Evaluate the ValuedParam, wherever it gets its data from
      @ In, args, list, positional arguments for ValuedParam
      @ In, kwargs, dict, keyword arguements for ValuedParam
      @ Out, evaluate, object, stuff from ValuedParam evaluation
    """
    data, meta = self._vp.evaluate(*args, custom_input=self._custom_input, **kwargs)
    if self._multiplier is not None:
      for key in data:
        data[key] *= self._multiplier
    return data, meta

