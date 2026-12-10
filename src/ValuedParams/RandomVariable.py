
# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Defines the ValuedParam entity.
  These are objects that need to return values, but come from
  a wide variety of different sources.
"""
from .ValuedParam import ValuedParam
from HERON.src.input_spec.distributions import UNCERTAINTY, MANUAL_LABEL # MANUAL_LABEL used by the manual
from HERON.src.input_spec.raven_compat import to_raven

# TODO: this is temporary until it becomes a part of the ValuedParam registry
CF_TARGET_MAP = {
  'reference_price': 'alpha',
  'driver': 'driver',
  'scaling_factor_x': 'scale',
  'reference_driver': 'reference',
}

# class for potentially dynamically-evaluated quantities
class RandomVariable(ValuedParam):
  """
    Represents a ValuedParam that takes values directly from a sampled distribution. Users specify
    one of the distributions HERON supports (see distributions.py), and values are sampled using a
    RAVEN MonteCarlo sampler.
  """
  # these types represent values that do not need to be evaluated at run time, as they are determined.
  @classmethod
  def get_input_specs(cls):
    """
      Template for parameters that can take a value sampled from a distribution.
      @ In, None
      @ Out, spec, InputData, value-based spec
    """
    # declared in input_spec.distributions; the manual entry refers to the section on distributions
    return to_raven(UNCERTAINTY)

  def __init__(self, distribution=None):
    """
      Constructor.
      @ In, distribution, xml.etree.ElementTree.Element, optional, distribution node written into the RAVEN
        workflow, as returned by distribution_xml
      @ Out, None
    """
    super().__init__()
    self._source_kind = 'uncertainty'  # name of ValuedParam
    self._distribution = distribution # distribution XML node passed on to RAVEN

  def evaluate(self, inputs, target_var=None, aliases=None, custom_input=None):
    """
      Evaluate this ValuedParam, wherever it gets its data from
      @ In, inputs, dict, stuff from RAVEN, particularly including the keys 'meta' and 'raven_vars'
      @ In, target_var, str, optional, requested outgoing variable name if not None
      @ In, aliases, dict, optional, alternate variable names for searching in variables
      @ In, custom_input, list, optional, additional input nodes from user input
      @ Out, value, dict, dictionary of resulting evaluation as {vars: vals}
      @ Out, meta, dict, dictionary of meta (possibly changed during evaluation)
    """
    if aliases is None:
      aliases = {}

    # getting the correct key to extract RAVEN variable
    try:
      # this assumes that HERON template driver overwrote the name of the distribution
      # something like `{comp_name}_{cashflow_name}_{cashflow_attrib}_dist`
      dist_name = self._distribution.attrib['name']
      key = dist_name.split('_dist')[0]
    except KeyError as e:
      msg = 'RandomVariable VP distribution name not set properly.'
      raise KeyError(msg) from e
    except RuntimeError as e:
      # just in case there is some other error
      msg = 'RandomVariable VP distribution not found.'
      raise RuntimeError(msg) from e

    # mapping from `template_driver` naming convention to HERON Dispatch Manager naming convention
    # also serves as a running list of acceptable HERON inputs that can take RandomVariable ValuedParam
    if CF_TARGET_MAP[target_var] not in key:
      msg = 'Target variable not matching with RandomVariable VP distribution.'
      self.raiseAnError(RuntimeError, msg)

    # extract raven variable (already compiled in HERON Dispatch Manager upstream of this)
    value = inputs['HERON']['RAVEN_vars'][key][0]
    return {target_var: value}, inputs


  ### HELPERS
  def get_distribution(self):
    """
      Returns distribution XML node from user.
      @ In, None
      @ Out, distribution, XML node
    """
    return self._distribution

  def convert_spec_to_xml(self, input_spec, rec_depth=0):
    """
      Returns XML node from user.
      @ In, input_spec, ParsedNode, parsed distribution node; RAVEN's parsed nodes also work
      @ In, rec_depth, int, optional, unused
      @ Out, xml, XML node
    """
    from HERON.src.input_builders.valued_params import distribution_xml # pylint: disable=import-outside-toplevel
    return distribution_xml(input_spec)
