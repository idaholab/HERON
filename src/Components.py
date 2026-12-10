
# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Defines the Component entity.
"""
from collections import defaultdict
import numpy as np

from HERON.src.base import Base
from HERON.src.Economics import CashFlowUser
from HERON.src.ValuedParams import factory as vp_factory
from HERON.src.ValuedParamHandler import ValuedParamHandler
from HERON.src.input_spec import components as component_specs

def factory(xml, method='sweep'):
  """
    Tool for constructing components from XML without the input_loader
    @ In, xml, ET.Element, node from which to read component settings
    @ In, method, string, optional, unused (the case mode no longer affects reading a component)
    @ Out, comp, Component instance, component constructed
  """
  from HERON.src.input_builders.components import build_component # pylint: disable=import-outside-toplevel
  comp = build_component(component_specs.COMPONENT.parse(xml))
  comp.finalize_init()
  return comp

class Component(Base, CashFlowUser):
  """
    Represents a unit in the grid analysis. Each component has a single "interaction" that
    describes what it can do (produce, store, demand)
  """
  @classmethod
  def get_input_specs(cls):
    """
      Collects input specifications for this class.
      @ In, None
      @ Out, input_specs, Node, specs
    """
    # declared in input_spec.components
    return component_specs.COMPONENT

  def __init__(self, name=None, interaction=None, **kwargs):
    """
      Constructor. The economics are given afterward with set_economics, since the cash flows refer to the
      component.
      @ In, name, str, optional, name of the component
      @ In, interaction, Interaction, optional, what the component does (a Producer, Storage, or Demand)
      @ In, kwargs, dict, optional, arguments to pass to other constructors (e.g. messageHandler)
      @ Out, None
    """
    Base.__init__(self, **kwargs)
    CashFlowUser.__init__(self)
    self.name = name
    self._produces = []
    self._stores = []
    self._demands = []
    self.levelized_meta = {}
    if name is not None:
      self.raiseADebug(f'Loading component "{self.name}"')
    if interaction is not None:
      match interaction:
        case Producer():
          self._produces.append(interaction)
        case Storage():
          self._stores.append(interaction)
        case Demand():
          self._demands.append(interaction)
        case _:
          raise TypeError(f'Component "{name}": interaction must be a Producer, Storage, or Demand, not {type(interaction).__name__}')

  def __repr__(self):
    """
      String representation.
      @ In, None
      @ Out, __repr__, string representation
    """
    return f'<HERON Component "{self.name}">'

  def read_input(self, xml, mode=None):
    """
      Sets settings from input file
      @ In, xml, xml.etree.ElementTree.Element, input from user
      @ In, mode, string, optional, unused (the case mode no longer affects reading a component)
      @ Out, None
    """
    from HERON.src.input_builders.components import build_component # pylint: disable=import-outside-toplevel
    build_component(component_specs.COMPONENT.parse(xml), component=self)

  def finalize_init(self):
    """
      Finalizes the initialization of the component, and checks input settings.
      @ In, None
      @ Out, None
    """
    self.get_interaction().finalize_init()

  def get_crossrefs(self):
    """
      Collect the required value entities needed for this component to function.
      @ In, None
      @ Out, crossrefs, dict, mapping of dictionaries with information about the entities required.
    """
    inter = self.get_interaction()
    crossrefs = {inter: inter.get_crossrefs()}
    crossrefs.update(self._economics.get_crossrefs())
    return crossrefs

  def set_crossrefs(self, refs):
    """
      Connect cross-reference material from other entities to the ValuedParams in this component.
      @ In, refs, dict, dictionary of entity information
      @ Out, None
    """
    try_match = self.get_interaction()
    for interaction in list(refs.keys()):
      # find associated interaction
      if try_match == interaction:
        try_match.set_crossrefs(refs.pop(interaction))
        break
    # send what's left to the economics
    self._economics.set_crossrefs(refs)
    # if anything left, there's an issue
    assert not refs

  def get_interaction(self):
    """
      Return the interactions this component uses.
      TODO could this just return the only non-empty one, since there can only be one?
      @ In, None
      @ Out, interactions, list, list of Interaction instances
    """
    try:
      return (self._produces + self._stores + self._demands)[0]
    except IndexError: # there are no interactions!
      return None

  def get_sqrt_RTE(self):
    """
      Provide the square root of the round-trip efficiency for this component.
      Note we use the square root due to splitting loss across the input and output.
      @ In, None
      @ Out, RTE, float, round-trip efficiency as a multiplier
    """
    return self.get_interaction().get_sqrt_RTE()

  def print_me(self, tabs=0, tab='  '):
    """
      Prints info about self
      @ In, tabs, int, optional, number of tabs to insert before prints
      @ In, tab, str, optional, characters to use to denote hierarchy
      @ Out, None
    """
    pre = tab*tabs
    self.raiseADebug(pre+'Component:')
    self.raiseADebug(pre+'  name:', self.name)
    self.get_interaction().print_me(tabs=tabs+1, tab=tab)

  def get_inputs(self):
    """
      returns list of all resources consumed here
      @ In, None
      @ Out, inputs, set, set of input resources as strings (resources that are taken/consumed/stored)
    """
    inputs = set()
    # simply combine the inputs for the interaction
    inputs.update(self.get_interaction().get_inputs())
    return inputs

  def get_outputs(self):
    """
      returns list of all resources producable here
      @ In, None
      @ Out, outputs, set, set of output resources as strings (resources that are produced/provided)
    """
    outputs = set()
    outputs.update(self.get_interaction().get_outputs())
    return outputs

  def get_resources(self):
    """
      Provides the full set of resources used by this component.
      @ In, None
      @ Out, res, set, set(str) of resource names
    """
    res = set()
    res.update(self.get_inputs())
    res.update(self.get_outputs())
    return res

  def get_capacity(self, meta, raw=False):
    """
      returns the capacity of the interaction of this component
      @ In, meta, dict, arbitrary metadata from EGRET
      @ In, raw, bool, optional, if True then return the ValuedParam instance for capacity, instead of the evaluation
      @ Out, capacity, float (or ValuedParam), the capacity of this component's interaction
    """
    return self.get_interaction().get_capacity(meta, raw=raw)

  def get_minimum(self, meta, raw=False):
    """
      returns the minimum of the interaction of this component
      @ In, meta, dict, arbitrary metadata from EGRET
      @ In, raw, bool, optional, if True then return the ValuedParam instance for capacity, instead of the evaluation
      @ Out, capacity, float (or ValuedParam), the capacity of this component's interaction
    """
    return self.get_interaction().get_minimum(meta, raw=raw)

  def get_capacity_var(self):
    """
      Returns the variable that is used to define this component's capacity.
      @ In, None
      @ Out, var, str, name of capacity resource
    """
    return self.get_interaction().get_capacity_var()

  def get_tracking_vars(self):
    """
      Provides the variables used by this component to track dispatch
      @ In, None
      @ Out, get_tracking_vars, list, variable name list
    """
    return self.get_interaction().get_tracking_vars()

  def is_dispatchable(self):
    """
      Returns the dispatchability indicator of this component.
      TODO Note that despite the name, this is NOT boolean, but a string indicator.
      @ In, None
      @ Out, dispatchable, str, dispatchability (e.g. independent, dependent, fixed)
    """
    return self.get_interaction().is_dispatchable()

  def is_governed(self):
    """
      Determines if this component is optimizable or governed by some function.
      @ In, None
      @ Out, is_governed, bool, whether this component is governed.
    """
    return self.get_interaction().is_governed()

  def set_capacity(self, cap):
    """
      Set the float value of the capacity of this component's interaction
      @ In, cap, float, value
      @ Out, None
    """
    return self.get_interaction().set_capacity(cap)

  @property
  def ramp_limit(self):
    """
      Accessor for ramp limits on interactions.
      @ In, None
      @ Out, limit, float, limit
    """
    return self.get_interaction().ramp_limit

  @property
  def ramp_freq(self):
    """
      Accessor for ramp frequency limits on interactions.
      @ In, None
      @ Out, limit, float, limit
    """
    return self.get_interaction().ramp_freq

  def get_capacity_param(self):
    """
      Provides direct access to the ValuedParam for the capacity of this component.
      @ In, None
      @ Out, cap, ValuedParam, capacity valued param
    """
    intr = self.get_interaction()
    return intr.get_capacity(None, None, None, None, raw=True)

  def set_levelized_cost_meta(self, cashflows):
    """
      Create a dictionary for determining correct resource to use per cashflow if using levelized
      inner objective (only an option when selecting LC as an econ metric)
      @ In, cashflows, list, list of Interaction instances
      @ Out, None
    """
    for cf in cashflows:
      tracker = cf.get_driver()._vp.get_tracking_var()
      resource = cf.get_driver()._vp.get_resource()
      self.levelized_meta[cf.name] = {tracker:resource}

  def get_uncertain_cashflow_params(self):
    """
      Get all uncertain economic parameters
      @ In, None
      @ Out, params, dict, the uncertain parameters
    """
    params = {}
    for cf in self.get_cashflows():
      uncertain = cf.get_uncertain_params()
      params |= {f"{self.name}_{k}": v for k, v in uncertain.items()}
    return params


class Interaction(Base):
  """
    Base class for component interactions (e.g. Producer, Storage, Demand)
  """
  tag = 'interacts' # node name in input file

  @classmethod
  def get_input_specs(cls):
    """
      Collects input specifications for this class.
      @ In, None
      @ Out, input_specs, Node, specs
    """
    # declared in input_spec.components
    return {'produces': component_specs.PRODUCES, 'stores': component_specs.STORES,
            'demands': component_specs.DEMANDS}[cls.tag]

  def __init__(self, capacity=None, capacity_var=None, capacity_factor=None, minimum=None, dispatch=None, **kwargs):
    """
      Constructor. The resources of the interaction are set by the subclass, which then calls _finish.
      @ In, capacity, ValuedParamHandler, optional, upper limit of this interaction
      @ In, capacity_var, str, optional, resource that the capacity is expressed in; if not given and the
        interaction has one resource, that one is used
      @ In, capacity_factor, ValuedParamHandler, optional, actual output as a fraction of the capacity
      @ In, minimum, ValuedParamHandler, optional, lowest level at which the interaction acts, as a fraction of the capacity
      @ In, dispatch, str, optional, 'fixed', 'independent', or 'dependent'
      @ In, kwargs, dict, arbitrary pass-through arguments (messageHandler; comp_name, the name of the
        component this belongs to, which the subclass uses in messages)
      @ Out, None
    """
    Base.__init__(self, **kwargs)
    self._capacity = None               # upper limit of this interaction
    self._capacity_var = None           # which variable limits the capacity (could be produced or consumed?)
    self._capacity_factor = None        # ratio of actual output as fraction of _capacity
    self._signals = set()               # dependent signals for this interaction
    self._crossrefs = defaultdict(dict) # crossrefs objects needed (e.g. armas, etc), as {attr: {tag, name, obj})
    self._dispatchable = dispatch       # independent, dependent, or fixed?
    self._minimum = None                # lowest interaction level, if dispatchable
    self.ramp_limit = None              # limiting change of production in a time step
    self.ramp_freq = None               # time steps required between production ramping events
    self._function_method_map = {}      # maps things that call functions to the method within the function that needs calling
    self._transfer = None               # the production rate (if any), in produces per consumes
                                        #   for example, {(Producer, 'capacity'): 'method'}
    self._sqrt_rte = 1.0                # sqrt of the round-trip efficiency for this interaction
    self._tracking_vars = []            # list of trackable variables for dispatch activity
    for name, vp in (('_capacity', capacity), ('_capacity_factor', capacity_factor), ('_minimum', minimum)):
      if vp is not None:
        self._set_valued_param(name, vp)
    self._capacity_var = capacity_var

  def read_input(self, specs, mode=None, comp_name=None):
    """
      Sets settings from input file: sets this interaction up again from the values in the input, through
      its constructor, so input and Python-built interactions are the same.
      @ In, specs, ParsedNode, parsed <produces>, <stores>, or <demands>; RAVEN's parsed nodes also work
      @ In, mode, string, optional, unused (the case mode no longer affects reading)
      @ In, comp_name, string, optional, name of component this Interaction belongs to
      @ Out, None
    """
    from HERON.src.input_builders.components import interaction_kwargs # pylint: disable=import-outside-toplevel
    self.raiseADebug(f' ... loading interaction "{self.tag}"')
    self.__init__(messageHandler=self.messageHandler, **interaction_kwargs(specs, comp_name)) # pylint: disable=unnecessary-dunder-call

  def _finish(self, comp_name):
    """
      Checks what the subclass has set, once it has set its resources: if no resource was given for the
      capacity and there is only one resource, then that must be it.
      @ In, comp_name, str, name of the component this interaction belongs to, for messages
      @ Out, None
    """
    resources = set(list(self.get_inputs()) + list(self.get_outputs()))
    if self._capacity_var is None:
      if len(resources) == 1:
        self._capacity_var = list(resources)[0]
      else:
        self.raiseAnError(IOError, f'Component "{comp_name}": If multiple resources are active, "capacity" requires a "resource" specified!')

  def _set_valued_param(self, name, vp):
    """
      Sets up use of a ValuedParam for this interaction for the "name" attribute of this class.
      @ In, name, str, name of member of this class
      @ In, vp, ValuedParamHandler, the value
      @ Out, None
    """
    self._signals.update(vp.get_signals())
    self._crossrefs[name] = vp
    setattr(self, name, vp)

  def finalize_init(self):
    """
      Post-input reading final initialization.
      @ In, None
      @ Out, None
    """
    # nothing to do in general

  def get_capacity(self, meta, raw=False):
    """
      Returns the capacity of this interaction.
      Returns an evaluated value unless "raw" is True, then gives ValuedParam
      @ In, meta, dict, additional variables to pass through
      @ In, raw, bool, optional, if True then provide ValuedParam instead of evaluation
      @ Out, evaluated, float or ValuedParam, requested value
      @ Out, meta, dict, additional variable passthrough
    """
    if raw:
      #NOTE: not returing capacity_factor since it will not be used as a variable
      return self._capacity
    meta['request'] = {self._capacity_var: None}
    evaluated, meta = self._capacity.evaluate(meta, target_var=self._capacity_var)
    # apply capacity factor to get actual capacity for given timestep
    if self._capacity_factor is not None:
      capacity_factor = self._capacity_factor.evaluate(meta, target_var=self._capacity_var)[0]
      evaluated[self._capacity_var] *= capacity_factor[self._capacity_var]
    return evaluated, meta

  def get_capacity_var(self):
    """
      Returns the resource variable that is used to define the capacity limits of this interaction.
      @ In, None
      @ Out, capacity_var, string, name of capacity-limiting resource
    """
    return self._capacity_var

  def set_capacity(self, cap):
    """
      Allows hard-setting the capacity of this interaction.
      This destroys any underlying ValuedParam that was there before.
      @ In, cap, float, capacity value
      @ Out, None
    """
    self._capacity.set_value(float(cap))

  def get_minimum(self, meta, raw=False):
    """
      Returns the minimum level of this interaction.
      Returns an evaluated value unless "raw" is True, then gives ValuedParam
      @ In, meta, dict, additional variables to pass through
      @ In, raw, bool, optional, if True then provide ValuedParam instead of evaluation
      @ Out, evaluated, float or ValuedParam, requested value
      @ Out, meta, dict, additional variable passthrough
    """
    if raw:
      return self._minimum
    cap_var = self.get_capacity_var()
    if self._minimum is None:
      evaluated = {cap_var: 0.0}
    else:
      meta['request'] = {cap_var: None}
      evaluated, meta = self._minimum.evaluate(meta, target_var=cap_var)
      # check that min value is acceptable [0,1]
      # TODO it would be better to be able to check this before run-time, but we don't have a method
      #   in place to check e.g. ARMA,
      value = evaluated[cap_var]
      if not (0 <= value <= 1):
        self.raiseAnError(ValueError, f'While calculating minimum operating level for component "{self.tag}", ' +
            f'an invalid percent was provided/calculated ({value}). Minimums should be between 0 and 1, inclusive.')
      # convert percentage to real value
      evaluated[cap_var] = self.get_capacity(meta)[0][cap_var] * value
    return evaluated, meta

  def get_sqrt_RTE(self):
    """
      Provide the square root of the round-trip efficiency for this component.
      Note we use the square root due to splitting loss across the input and output.
      @ In, None
      @ Out, RTE, float, round-trip efficiency as a multiplier
    """
    return self._sqrt_rte

  def get_crossrefs(self):
    """
      Getter.
      @ In, None
      @ Out, crossrefs, dict, resource references
    """
    return self._crossrefs

  def set_crossrefs(self, refs):
    """
      Setter.
      @ In, refs, dict, resource cross-reference objects
      @ Out, None
    """
    # connect references to ValuedParams (Placeholder objects)
    for attr, obj in refs.items():
      valued_param = self._crossrefs[attr]
      valued_param.set_object(obj)
    # perform crosscheck that VPs have what they need
    for attr, vp in self.get_crossrefs().items():
      vp.crosscheck(self)

  def get_inputs(self):
    """
      Returns the set of resources that are inputs to this interaction.
      @ In, None
      @ Out, inputs, set, set of inputs
    """
    return set()

  def get_outputs(self):
    """
      Returns the set of resources that are outputs to this interaction.
      @ In, None
      @ Out, outputs, set, set of outputs
    """
    return set()

  def get_resources(self):
    """
      Returns set of resources used by this interaction.
      @ In, None
      @ Out, resources, set, set of resources
    """
    return list(self.get_inputs()) + list(self.get_outputs())

  def get_tracking_vars(self):
    """
      Provides the variables used by this component to track dispatch
      @ In, None
      @ Out, get_tracking_vars, list, variable name list
    """
    return self._tracking_vars

  def is_dispatchable(self):
    """
      Getter. Indicates if this interaction is Fixed, Dependent, or Independent.
      @ In, None
      @ Out, dispatchable, string, one of 'fixed', 'dependent', or 'independent'
    """
    return self._dispatchable

  def is_type(self, typ):
    """
      Checks if this interaction matches the request.
      @ In, typ, string, name to check against
      @ Out, is_type, bool, whether there is a match or not.
    """
    return typ == self.__class__.__name__

  def is_governed(self):
    """
      Determines if this interaction is optimizable or governed by some function.
      @ In, None
      @ Out, is_governed, bool, whether this component is governed.
    """
    # Default option is False; specifics by interaction type
    return False

  def check_expected_present(self, data, expected, premessage):
    """
      checks dict to make sure members are present and not None
      @ In, data, dict, variable set to check against
      @ In, expected, list, list of expected entries
      @ In, premessage, str, prepend message to add to print
      @ Out, None
    """
    # check missing
    missing = list(d for d in expected if d not in data)
    if missing:
      self.raiseAWarning(premessage, '| Expected variables are missing:', missing)
    # check None
    nones = list(d for d, v in data.items() if (v is None and v in expected))
    if nones:
      self.raiseAWarning(premessage, '| Expected variables are None:', nones)
    if missing or nones:
      self.raiseAnError(RuntimeError, 'Some variables were missing or None! See warning messages above for details!')

  def _check_capacity_limit(self, res, amt, balance, meta, raven_vars, dispatch, t):
    """
      Check to see if capacity limits of this component have been violated.
      @ In, res, str, name of capacity-limiting resource
      @ In, amt, float, requested amount of resource used in interaction
      @ In, balance, dict, results of requested interaction
      @ In, meta, dict, additional variable passthrough
      @ In, raven_vars, dict, TODO part of meta! consolidate!
      @ In, dispatch, dict, TODO part of meta! consolidate!
      @ In, t, int, TODO part of meta! consolidate!
      @ Out, balance, dict, new results of requested action, possibly modified if capacity hit
      @ Out, meta, dict, additional variable passthrough
    """
    cap = self.get_capacity(meta)[0][self._capacity_var]
    try:
      if abs(balance[self._capacity_var]) > abs(cap):
        #ttttt
        # do the inverse problem: how much can we make?
        balance, meta = self.produce_max(meta, raven_vars, dispatch, t)
        print(f'The full requested amount ({res}: {amt}) was not possible, so accessing maximum available instead ({res}: {balance[res]}).')
    except KeyError:
      raise SyntaxError(f'Resource "{self._capacity_var}" is listed as capacity limiter, but not an output of the component! Got: {balance}')
    return balance, meta

  def get_transfer(self):
    """
      Returns the transfer function, if any
      @ In, None
      @ Out, transfer, transfer ValuedParam
    """
    return self._transfer



class Producer(Interaction):
  """
    Explains a particular interaction, where resources are consumed to produce other resources
  """
  tag = 'produces' # node name in input file

  def __init__(self, resource=None, consumes=None, transfer=None, ramp_limit=None, ramp_freq=None, **kwargs):
    """
      Constructor. With a resource, the producer is complete and is checked.
      @ In, resource, str or list(str), optional, the resource(s) produced
      @ In, consumes, str or list(str), optional, the resource(s) consumed; needs a transfer function
      @ In, transfer, TransferFunc, optional, balance between the consumed and produced resources
      @ In, ramp_limit, float, optional, most the production can change between time steps, as a fraction (0, 1] of the capacity
      @ In, ramp_freq, int, optional, time steps required between production ramping events
      @ In, kwargs, dict, optional, see Interaction (capacity, capacity_var, capacity_factor, minimum, dispatch, comp_name, messageHandler)
      @ Out, None
    """
    Interaction.__init__(self, **kwargs)
    self._produces = []     # the resource(s) produced by this interaction
    self._consumes = []     # the resource(s) consumed by this interaction
    self._tracking_vars = ['production']
    self._transfer = transfer
    self.ramp_limit = ramp_limit
    self.ramp_freq = ramp_freq
    if resource is not None:
      comp_name = kwargs.get('comp_name')
      self._produces = [resource] if isinstance(resource, str) else resource
      if consumes is not None:
        self._consumes = [consumes] if isinstance(consumes, str) else consumes
      self._finish(comp_name)
      # input checking
      ## if a transfer function not given, can't be consuming a resource
      if self._transfer is None:
        if self._consumes:
          self.raiseAnError(IOError, f'Component "{comp_name}": any component that consumes a resource must have a transfer function describing the production process!')
      ## transfer elements are all in IO list
      if self._transfer is not None:
        self._transfer.check_io(self.get_inputs(), self.get_outputs(), comp_name)
        self._transfer.set_io_signs(self.get_inputs(), self.get_outputs())
      ## ramp limit is (0, 1]
      if self.ramp_limit is not None and not 0 < self.ramp_limit <= 1:
        self.raiseAnError(IOError, f'Component "{comp_name}": ramp limit must be (0, 1] but got "{self.ramp_limit}"')

  def get_inputs(self):
    """
      Returns the set of resources that are inputs to this interaction.
      @ In, None
      @ Out, inputs, set, set of inputs
    """
    inputs = Interaction.get_inputs(self)
    inputs.update(np.atleast_1d(self._consumes))
    return inputs

  def get_outputs(self):
    """
      Returns the set of resources that are outputs to this interaction.
      @ In, None
      @ Out, outputs, set, set of outputs
    """
    outputs = set(np.atleast_1d(self._produces))
    return outputs

  def print_me(self, tabs: int=0, tab: str='  ') -> None:
    """
      Prints info about self
      @ In, tabs, int, optional, number of tabs to insert before prints
      @ In, tab, str, optional, characters to use to denote hierarchy
      @ Out, None
    """
    pre = tab*tabs
    self.raiseADebug(pre+'Producer:')
    self.raiseADebug(pre+'  produces:', self._produces)
    self.raiseADebug(pre+'  consumes:', self._consumes)
    self.raiseADebug(pre+'  transfer:', self._transfer)
    self.raiseADebug(pre+'  capacity:', self._capacity)



class Storage(Interaction):
  """
    Explains a particular interaction, where a resource is stored and released later
  """
  tag = 'stores' # node name in input file

  def __init__(self, resource=None, initial_stored=None, periodic_level=True, strategy=None, rte=1.0,
               max_charge_rate=None, max_discharge_rate=None, **kwargs):
    """
      Constructor. With a resource, the storage is complete: if no initial level is given it starts empty.
      @ In, resource, str or list(str), optional, the one resource stored
      @ In, initial_stored, ValuedParamHandler, optional, fraction of the storage full at the start of each optimization sequence
      @ In, periodic_level, bool, optional, whether the level must return to its initial level at the end of each window
      @ In, strategy, ValuedParamHandler, optional, control strategy; if not given the storage has perfect foresight
      @ In, rte, float, optional, round-trip efficiency as a multiplier
      @ In, max_charge_rate, float, optional, maximum charge rate as a fraction (0, 1] of the capacity; no limit if not given
      @ In, max_discharge_rate, float, optional, maximum discharge rate as a fraction [0, 1] of the capacity; no limit if not given
      @ In, kwargs, dict, optional, see Interaction (capacity, capacity_var, capacity_factor, minimum, dispatch, comp_name, messageHandler)
      @ Out, None
    """
    Interaction.__init__(self, **kwargs)
    self.apply_periodic_level = periodic_level # whether to apply periodic boundary conditions for the level of the storage
    self._stores = None              # the resource stored by this interaction
    self._rate = None                # the rate at which this component can store up or discharge
    self._initial_stored = None      # how much resource does this component start with stored?
    self._strategy = None            # how to operate storage unit
    self._tracking_vars = ['level', 'charge', 'discharge'] # stored quantity, charge activity, discharge activity
    self._max_charge_rate = max_charge_rate       # maximum rate storage charges at (default = 1.0 = full capacity)
    self._max_discharge_rate = max_discharge_rate # maximum rate storage discharges at (default = 1.0 = full capacity)
    self._sqrt_rte = np.sqrt(rte)
    comp_name = kwargs.get('comp_name')
    if self._max_charge_rate is not None and (self._max_charge_rate <= 0 or self._max_charge_rate > 1):
      raise ValueError(f'Component "{comp_name}": value for <max_charge_rate> must be greater than 0 and less than or equal to 1. '
                       f'Received {self._max_charge_rate}.')
    if self._max_discharge_rate is not None and (self._max_discharge_rate < 0 or self._max_discharge_rate > 1):
      raise ValueError(f'Component "{comp_name}": value for <max_discharge_rate> must be greater than or equal to 0 and less than or equal to 1. '
                       f'Received {self._max_discharge_rate}.')
    if initial_stored is not None:
      self._set_valued_param('_initial_stored', initial_stored)
    if strategy is not None:
      self._set_valued_param('_strategy', strategy)
    if resource is not None:
      resources = [resource] if isinstance(resource, str) else list(resource)
      # TODO: We might want to relax this constraint. For example
      if len(resources) != 1:
        self.raiseAnError(IOError, f'Component "{comp_name}": a storage can store only one resource, but got {resources}!')
      self._stores = resources[0]
      self._finish(comp_name)
      # checks and defaults
      if self._initial_stored is None:
        self.raiseAWarning(f'Initial storage level for "{comp_name}" was not provided! Defaulting to 0%.')
        vp = ValuedParamHandler('initial_stored')
        vp.set_const_VP(0.0)
        self._initial_stored = vp
      # the capacity is limited by the stored resource.
      self._capacity_var = self._stores

  def get_inputs(self):
    """
      Returns the set of resources that are inputs to this interaction.
      @ In, None
      @ Out, inputs, set, set of inputs
    """
    inputs = Interaction.get_inputs(self)
    inputs.update(np.atleast_1d(self._stores))
    return inputs

  def get_outputs(self):
    """
      Returns the set of resources that are outputs to this interaction.
      @ In, None
      @ Out, outputs, set, set of outputs
    """
    outputs = Interaction.get_outputs(self)
    outputs.update(np.atleast_1d(self._stores))
    return outputs

  def get_resource(self):
    """
      Returns the resource this unit stores.
      @ In, None
      @ Out, stores, str, resource stored
    """
    return self._stores

  def get_strategy(self):
    """
      Returns the resource this unit stores.
      @ In, None
      @ Out, stores, str, resource stored
    """
    return self._strategy

  def is_governed(self):
    """
      Determines if this interaction is optimizable or governed by some function.
      @ In, None
      @ Out, is_governed, bool, whether this component is governed.
    """
    return self._strategy is not None

  def print_me(self, tabs=0, tab='  '):
    """
      Prints info about self
      @ In, tabs, int, optional, number of tabs to insert before prints
      @ In, tab, str, optional, characters to use to denote hierarchy
      @ Out, None
    """
    pre = tab*tabs
    self.raiseADebug(pre+'Storage:')
    self.raiseADebug(pre+'  stores:', self._stores)
    self.raiseADebug(pre+'  rate:', self._rate)
    self.raiseADebug(pre+'  capacity:', self._capacity)

  def _check_capacity_limit(self, res, amt, balance, meta, raven_vars, dispatch, t, level):
    """
      Check to see if capacity limits of this component have been violated.
      overloads Interaction method, since units for storage are "res" not "res per second"
      @ In, res, str, name of capacity-limiting resource
      @ In, amt, float, requested amount of resource used in interaction
      @ In, balance, dict, results of requested interaction
      @ In, meta, dict, additional variable passthrough
      @ In, raven_vars, dict, TODO part of meta! consolidate!
      @ In, dispatch, dict, TODO part of meta! consolidate!
      @ In, t, int, TODO part of meta! consolidate!
      @ In, level, float, current level of storage
      @ Out, balance, dict, new results of requested action, possibly modified if capacity hit
      @ Out, meta, dict, additional variable passthrough
    """
    # note "amt" has units of AMOUNT not RATE (resource, not resource per second)
    sign = np.sign(amt)
    # are we storing or providing?
    #print('DEBUGG supposed current level:', level)
    if sign < 0:
      # we are being asked to consume some
      cap, meta = self.get_capacity(meta, raven_vars, dispatch, t)
      available_amount = cap[res] - level
      #print('Supposed Capacity, Only calculated ins sign<0 (being asked to consumer)',cap)
    else:
      # we are being asked to produce some
      available_amount = level
    # the amount we can consume is the minimum of the requested or what's available
    delta = sign * min(available_amount, abs(amt))
    return {res: delta}, meta

  def _check_rate_limit(self, res, amt, balance, meta, raven_vars, dispatch, t):
    """
      Determines the limiting rate of in/out production for storage
      @ In, res, str, name of capacity-limiting resource
      @ In, amt, float, requested amount of resource used in interaction
      @ In, balance, dict, results of requested interaction
      @ In, meta, dict, additional variable passthrough
      @ In, raven_vars, dict, TODO part of meta! consolidate!
      @ In, dispatch, dict, TODO part of meta! consolidate!
      @ In, t, int, TODO part of meta! consolidate!
      @ Out, balance, dict, new results of requested action, possibly modified if capacity hit
      @ Out, meta, dict, additional variable passthrough
    """
    # TODO distinct up/down rates
    # check limiting rate for resource flow in/out, if any
    if self._rate:
      request = {res: None}
      inputs = {'request': request,
                'meta': meta,
                'raven_vars': raven_vars,
                'dispatch': dispatch,
                't': t}
      max_rate = self._rate.evaluate(inputs, target_var=res)[0][res]
      delta = np.sign(amt) * min(max_rate, abs(amt))
      print('max_rate in _check_rate_limit',max_rate, 'delta (min of maxrate and abs(amt)',delta)
      return {res: delta}, meta
    return {res: amt}, meta

  def get_initial_level(self, meta):
    """
      Find initial level of the storage
      @ In, meta, dict, additional variable passthrough
      @ Out, initial, float, initial level
    """
    res = self.get_resource()
    request = {res: None}
    meta['request'] = request
    pct = self._initial_stored.evaluate(meta, target_var=res)[0][res]
    if not (0 <= pct <= 1):
      self.raiseAnError(ValueError, f'While calculating initial storage level for storage "{self.tag}", ' +
          f'an invalid percent was provided/calculated ({pct}). Initial levels should be between 0 and 1, inclusive.')
    amt = pct * self.get_capacity(meta)[0][self.get_resource()]
    return amt

  def get_charge_rate_limits(self, meta):
    """
      Get the max rates for charging and discharging the storage
      @ In, meta, dict, additional variable passthrough
      @ Out, charge_amt, float | None, max storage charge rate
      @ Out, discharge_amt, float | None, max storage discharge rate
    """
    capacity = self.get_capacity(meta)[0][self.get_resource()]
    charge_amt = None if self._max_charge_rate is None else self._max_charge_rate * capacity
    discharge_amt = None if self._max_charge_rate is None else self._max_discharge_rate * capacity
    return charge_amt, discharge_amt



class Demand(Interaction):
  """
    Explains a particular interaction, where a resource is demanded
  """
  tag = 'demands' # node name in input file

  def __init__(self, resource=None, **kwargs):
    """
      Constructor. With a resource, the demand is complete and is checked.
      @ In, resource, str or list(str), optional, the resource(s) demanded
      @ In, kwargs, dict, optional, see Interaction (capacity, capacity_var, capacity_factor, minimum, dispatch, comp_name, messageHandler)
      @ Out, None
    """
    Interaction.__init__(self, **kwargs)
    self._demands = None  # the resource demanded by this interaction
    self._tracking_vars = ['production']
    if resource is not None:
      self._demands = [resource] if isinstance(resource, str) else resource
      self._finish(kwargs.get('comp_name'))

  def get_inputs(self):
    """
      Returns the set of resources that are inputs to this interaction.
      @ In, None
      @ Out, inputs, set, set of inputs
    """
    inputs = Interaction.get_inputs(self)
    inputs.update(np.atleast_1d(self._demands))
    return inputs

  def print_me(self, tabs: int=0, tab: str='  ') -> None:
    """
      Prints info about self
      @ In, tabs, int, optional, number of tabs to insert before prints
      @ In, tab, str, optional, characters to use to denote hierarchy
      @ Out, None
    """
    pre = tab*tabs
    self.raiseADebug(pre+'Demand/Load:')
    self.raiseADebug(pre+'  demands:', self._demands)
    self.raiseADebug(pre+'  capacity:', self._capacity)
