
# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Defines the Economics entity.
  Each component (or source?) can have one of these to describe its economics.
"""
from collections import defaultdict
import numpy as np
from HERON.src import ValuedParams
from HERON.src.ValuedParamHandler import ValuedParamHandler

from HERON.src.input_spec.economics import ECONOMICS, CASH_FLOW
from HERON.src.input_spec.raven_compat import to_raven


class CashFlowUser:
  """
    Base class for objects that want to access the functionality of the CashFlow objects.
    Generally this means the CashFlowUser will have an "economics" xml node used to define it,
    and will have a group of cash flows associated with it (e.g. a "component")

    In almost all cases, initialization methods should be called as part of the inheritor's method call.
  """
  @classmethod
  def get_input_specs(cls, spec):
    """
      Collects input specifications for this class.
      Note this needs to be called as part of an inheriting class's specification definition
      @ In, spec, InputData, specifications that need cash flow added to it
      @ Out, spec, InputData, specs
    """
    # this unit probably has some economics
    spec.addSub(CashFlowGroup.get_input_specs())
    return spec

  def __init__(self):
    """
      Constructor
      @ In, None
      @ Out, None
    """
    self._economics = None # CashFlowGroup

  def read_input(self, specs):
    """
      Sets settings from input file
      @ In, specs, InputData params, input from user
      @ Out, None
    """
    self._economics = CashFlowGroup(self)
    self._economics.read_input(specs)

  def set_economics(self, economics):
    """
      Sets the cash flows of this cash flow user
      @ In, economics, CashFlowGroup, cash flows for this cash flow user
      @ Out, None
    """
    self._economics = economics

  def get_cashflows(self):
    """
      Getter.
      @ In, None
      @ Out, cashflow, list, cash flows for this cashflow user (ordered)
    """
    return self._economics.get_cashflows()

  def get_crossrefs(self):
    """
      Collect the required value entities needed for this component to function.
      @ In, None
      @ Out, crossrefs, dict, mapping of dictionaries with information about the entities required.
    """
    return self._economics.get_crossrefs()

  def set_crossrefs(self, refs):
    """
      Connect cross-reference material from other entities to the ValuedParams in this component.
      @ In, refs, dict, dictionary of entity information
      @ Out, None
    """
    self._economics.set_crossrefs(refs)

  def get_state_cost(self, activity, meta, marginal=False):
    """
      get the cost given particular activities (state) of the cash flow user
      @ In, raven_vars, dict, additional variables (presumably from raven) that might be needed
      @ In, meta, dict, further dictionary of information that might be needed
      @ In, marginal, bool, optional, if True then only get marginal costs
      @ Out, cost, dict, cost of activity as a breakdown
    """
    return self.get_economics().evaluate_cfs(activity, meta, marginal=marginal)

  def get_economics(self):
    """
      Accessor for economics.
      @ In, None
      @ Out, econ, CashFlowGroup, cash flows for this cash flow user
    """
    return self._economics


class CashFlowGroup:
  """
    Just a holder for multiple cash flows, and methods for doing stuff with them
  """
  ##################
  # INITIALIZATION #
  ##################
  @classmethod
  def get_input_specs(cls):
    """
      Collects input specifications for this class.
      @ In, None
      @ Out, input_specs, InputData, specs
    """
    # declared in input_spec.economics
    return to_raven(ECONOMICS)

  def __init__(self, component, lifetime=None, cash_flows=None):
    """
      Constructor.
      @ In, component, CashFlowUser instance, object to which this group belongs
      @ In, lifetime, int, optional, number of cycles the component operates before replacement
      @ In, cash_flows, list(CashFlow), optional, cash flows of the component
      @ Out, None
    """
    self.name = component.name
    self._component = component # component this one
    self._lifetime = lifetime # lifetime of the component
    self._cash_flows = [] if cash_flows is None else list(cash_flows)

  def read_input(self, source, xml=False):
    """
      Sets settings from input file
      @ In, source, InputData.ParameterInput, input from user
      @ In, xml, bool, if True then XML is passed in, not input data
      @ Out, None
    """
    # allow read_input argument to be either xml or input specs
    if xml:
      specs = self.get_input_specs()()
      specs.parseNode(source)
    else:
      specs = source
    from HERON.src.input_builders.economics import cash_flow_group_kwargs # pylint: disable=import-outside-toplevel
    self.__init__(self._component, **cash_flow_group_kwargs(specs, self._component)) # pylint: disable=unnecessary-dunder-call

  def get_crossrefs(self):
    """
      Provides a dictionary of the entities needed by this cashflow group to be evaluated
      @ In, None
      @ Out, crossrefs, dict, dictionary of crossreferences needed (see ValuedParams)
    """
    crossrefs = dict((cf, cf.get_crossrefs()) for cf in self._cash_flows)
    return crossrefs

  def set_crossrefs(self, refs):
    """
      Provides links to entities needed to evaluate this cash flow group.
      @ In, refs, dict, reference entities
      @ Out, None
    """
    # set up pointers
    for cf in list(refs.keys()):
      for try_match in self._cash_flows:
        if try_match == cf:
          try_match.set_crossrefs(refs.pop(try_match))
          break
      else:
        cf.set_crossrefs({})
    # perform checks


  #######
  # API #
  #######
  def evaluate_cfs(self, activity, meta, marginal=False):
    """
      Calculates the incremental cost of a particular system configuration.
      @ In, activity, XArray.DataArray, array of driver-centric variable values
      @ In, meta, dict, additional user-defined meta
      @ In, marginal, bool, optional, if True then only get marginal cashflows (e.g. recurring hourly)
      @ Out, cost, dict, cash flow evaluations
    """
    # combine all cash flows into single cash flow evaluation
    if marginal:
      # FIXME assuming 'year' is the only non-marginal value
      # FIXME why is it "repeating" and not "Recurring"?
      cost = dict((cf.name, cf.evaluate_cost(activity, meta))
                    for cf in self.get_cashflows()
                    if (cf.get_type() == 'repeating' and cf.get_period() != 'year'))
    else:
      cost = dict((cf.name, cf.evaluate_cost(activity, meta))
                    for cf in self.get_cashflows())
    return cost

  def get_cashflows(self):
    """
      Getter.
      @ In, None
      @ Out, cashflow, list, cash flows for this cashflow group (ordered)
    """
    return self._cash_flows

  def get_component(self):
    """
      Return the cash flow user that owns this group
      @ In, None
      @ Out, component, CashFlowUser instance, owner
    """
    return self._component

  def get_lifetime(self):
    """
      Provides the lifetime of this cash flow user.
      @ In, None
      @ Out, lifetime, int, lifetime
    """
    return self._lifetime

  def check_if_finalized(self):
    """
      Check finalization status of cashflows for this group.
      @ In, None
      @ Out, finalized, bool, True if all are finalized
    """
    return all(k.is_finalized() for k in self._cash_flows)

  def finalize(self, activity, raven_vars, meta, times=None):
    """
      Evaluate the parameters for member cash flows, and freeze values so they aren't changed again.
      @ In, activity, dict, mapping of variables to values (may be np.arrays)
      @ In, raven_vars, dict, TODO part of meta! Consolidate!
      @ In, times, list, optional, times to finalize values for
      @ Out, None
    """
    info = {'raven_vars': raven_vars, 'meta': meta}
    for cf in self._cash_flows:
      cf.finalize(activity, info, times=times)

  def calculate_lifetime_cashflows(self):
    """
      Passthrough to CashFlow method of the same name.
      @ In, None
      @ Out, None
    """
    for cf in self._cash_flows:
      cf.calculate_lifetime_cashflow(self._lifetime)





class CashFlow:
  """
    Hold the economics for a single cash flow, C = m * a * (D/D')^x
    where:
      C is the cashflow ($)
      m is a scalar multiplier
      a is the value of the widget, based on the D' volume sold
      D is the amount of widgets sold
      D' is the nominal amount of widgets sold
      x is the scaling factor
  """
  ##################
  # INITIALIZATION #
  ##################
  @classmethod
  def get_input_specs(cls):
    """
      Collects input specifications for this class.
      @ In, None
      @ Out, input_specs, InputData, specs
    """
    # declared in input_spec.economics
    return to_raven(CASH_FLOW)

  def __init__(self, component, name=None, cf_type=None, taxable=None, inflation=None, driver=None,
               alpha=None, reference=None, scale=None, levelized=None, npv_exempt=False, period='hour',
               depreciate=None):
    """
      Constructor. With a name, the cash flow is complete: values not given take their defaults (alpha 1
      when levelized; reference and scale 1). Without one, it is empty, to be filled by read_input.
      @ In, component, CashFlowUser instance, cash flow user to which this cash flow belongs
      @ In, name, str, optional, name of the cash flow
      @ In, cf_type, str, optional, 'one-time' or 'repeating'
      @ In, taxable, bool, optional, whether the cash flow is taxed
      @ In, inflation, str, optional, how inflation applies (see TEAL)
      @ In, driver, ValuedParamHandler, optional, quantity sold, D; required with a name
      @ In, alpha, ValuedParamHandler, optional, reference price, a; may be left out when levelized
      @ In, reference, ValuedParamHandler, optional, reference driver, D'
      @ In, scale, ValuedParamHandler, optional, scaling factor, x
      @ In, levelized, bool, optional, if True HERON solves for the levelized price of this cash flow
      @ In, npv_exempt, bool, optional, if True the cash flow is left out of the NPV
      @ In, period, str, optional, 'hour' or 'year', how often a repeating cash flow repeats
      @ In, depreciate, int, optional, number of cycles to depreciate over (MACRS)
      @ Out, None
    """
    # assert component is not None # TODO is this necessary? What if it's not a component-based cash flow?
    self._component = component # component instance to whom this cashflow belongs, if any
    # equation values
    self._driver = None       # ValuedParam "quantity produced", D
    self._alpha = None        # ValuedParam "price per produced", a
    self._reference = None    # ValuedParam "where price is accurate", D'
    self._scale = None        # ValuedParam "economy of scale", x
    # other params
    self.name = None          # base name of cash flow
    self._type = None         # needed? one-time, yearly, repeating
    self._taxable = None      # apply tax or not
    self._inflation = None    # apply inflation or not
    self._mult_target = None  # not clear
    self._npv_exempt = None   # inlcude cashflow in NPV calculation
    self._depreciate = None
    self._period = None       # period for recurring cash flows
    # other members
    self._signals = set()     # variable values needed for this cash flow
    self._crossrefs = defaultdict(dict)
    if name is not None:
      self._configure(name, cf_type, taxable, inflation, period, npv_exempt, depreciate, levelized,
                      [('_driver', driver), ('_alpha', alpha), ('_reference', reference), ('_scale', scale)])

  def _configure(self, name, cf_type, taxable, inflation, period, npv_exempt, depreciate, levelized, values):
    """
      Sets the cash flow's values and fills in defaults, as reading the input did
      @ In, name, str, name of the cash flow
      @ In, cf_type, str, 'one-time' or 'repeating'
      @ In, taxable, bool, whether the cash flow is taxed
      @ In, inflation, str, how inflation applies
      @ In, period, str, how often a repeating cash flow repeats
      @ In, npv_exempt, bool, whether the cash flow is left out of the NPV
      @ In, depreciate, int or None, number of cycles to depreciate over
      @ In, levelized, bool, whether HERON solves for the levelized price
      @ In, values, list(tuple(str, ValuedParamHandler or None)), (member, value) for each equation
        value; given values are linked in this order, so give them in input order
      @ Out, None
    """
    self.name = name
    self._taxable = taxable
    self._inflation = inflation
    self._type = cf_type
    self._period = period
    self._npv_exempt = npv_exempt
    for member, vp in values:
      if vp is not None:
        self._set_vp(member, vp)
    self._depreciate = depreciate
    # resolve levelized cost
    self._mult_target = bool(levelized)
    # user asked to find Time Invariant levelized cost
    if self._alpha is None and levelized:
      self._set_fixed_param('_alpha', 1)
    # driver is required!
    if self._driver is None:
      raise IOError(f'No <driver> node provided for CashFlow {self.name}!')
    # defaults
    for member in ['_reference', '_scale']:
      if getattr(self, member) is None:
        # TODO raise a warning?
        self._set_fixed_param(member, 1)

  def read_input(self, item):
    """
      Sets settings from input file
      @ In, item, ParsedNode, parsed <CashFlow>; RAVEN's parsed nodes also work
      @ Out, None
    """
    from HERON.src.input_builders.economics import cash_flow_kwargs # pylint: disable=import-outside-toplevel
    kwargs = cash_flow_kwargs(item)
    # values are linked in input order, as the reader did
    order = [sub.getName() for sub in item.subparts]
    tags = {'driver': 'driver', 'reference_price': 'alpha', 'reference_driver': 'reference', 'scaling_factor_x': 'scale'}
    values = [(f'_{tags[tag]}', kwargs.pop(tags[tag], None)) for tag in order if tag in tags]
    for argument in tags.values():
      kwargs.pop(argument, None)
    self.__init__(self._component) # pylint: disable=unnecessary-dunder-call
    self._configure(kwargs.pop('name'), kwargs.pop('cf_type'), kwargs.pop('taxable'), kwargs.pop('inflation'),
                    kwargs.pop('period', 'hour'), kwargs.pop('npv_exempt', False), kwargs.pop('depreciate', None),
                    kwargs.pop('levelized'), values)

  def get_period(self):
    """
      Getter for Recurring cashflow period type.
      @ In, None
      @ Out, period, str | None, 'hour' or 'year' or None
    """
    return self._period

  def _set_fixed_param(self, name, value):
    """
      Fixes a ValuedParam to have a constant value
      @ In, name, str, name of member to store on "self"
      @ In, value, float, value to set for ValuedParam
      @ Out, None
    """
    vp = ValuedParamHandler(name)
    vp.set_const_VP(value)
    setattr(self, name, vp)

  def _set_vp(self, name, vp):
    """
      Sets a ValuedParam member and records what it needs to be evaluated.
      @ In, name, str, member variable name (e.g. self.<name>)
      @ In, vp, ValuedParamHandler, the value
      @ Out, None
    """
    self._signals.update(vp.get_signals())
    self._crossrefs[name] = vp
    # standard alias: redirect "capacity" variable
    # NOTE this never applies: vp is a ValuedParamHandler, never a Variable. Kept as it was.
    if isinstance(vp, ValuedParams.factory.returnClass('variable')) and vp.get_raven_var() == 'capacity':
      #NOTE: we are assuming here that capacity_factors are only applied in dispatch and
      # are not a variable in the outer optimization.
      vp = self._component.get_capacity_param()
    setattr(self, name, vp)

  def get_alpha_extension(self):
    """
      creates multiplier for the valued shape the alpha cashflow parameter should be in
      @ In, None,
      @ Out, ext, multiplier for "alpha" values based on CashFlow type
    """
    life = self._component.get_economics().get_lifetime()
    if self._type == 'one-time':
      ext = np.zeros(life+1, dtype=float)
      ext[0] = 1.0
    elif self._type == 'repeating':
      ext = np.ones(life+1, dtype=float)
      ext[0] = 0.0
    else:
      raise NotImplementedError(f'type is: {self._type}')
    return ext

  def get_crossrefs(self):
    """
      Accessor for cross-referenced entities needed by this cashflow.
      @ In, None
      @ Out, crossrefs, dict, cross-referenced requirements dictionary
    """
    return self._crossrefs

  def set_crossrefs(self, refs):
    """
      Setter for cross-referenced entities needed by this cashflow.
      @ In, refs, dict, cross referenced entities
      @ Out, None
    """
    # set up pointers
    for attr, obj in refs.items():
      valued_param = self._crossrefs[attr]
      valued_param.set_object(obj)
    # check on VP setup
    for attr, vp in self._crossrefs.items():
      vp.crosscheck(self._component.get_interaction())

  def evaluate_cost(self, activity, values_dict):
    """
      Evaluates cost of a particular scenario provided by "activity".
      @ In, activity, pandas.Series, multi-indexed array of scenario activities
      @ In, values_dict, dict, additional values that may be needed to evaluate cost
      @ In, t, int, time index at which cost should be evaluated
      @ Out, cost, float, cost of activity
    """
    # note this method gets called a LOT, so speedups here are quite effective
    # add the activity to the dictionary
    values_dict['HERON']['activity'] = activity
    params = self.calculate_params(values_dict)
    return params['cost']

  def calculate_params(self, values_dict):
    """
      Calculates the value of the cash flow parameters.
      @ In, values_dict, dict, mapping from simulation variable names to their values (as floats or numpy arrays)
      @ Out, params, dict, dictionary of parameters mapped to values including the cost
    """
    # TODO maybe don't cast these as floats, as they could be symbolic expressions (seems unlikely)
    Dp = float(self._reference.evaluate(values_dict, target_var='reference_driver')[0]['reference_driver'])
    x = float(self._scale.evaluate(values_dict, target_var='scaling_factor_x')[0]['scaling_factor_x'])
    a = self._alpha.evaluate(values_dict, target_var='reference_price')[0]['reference_price']
    D = self._driver.evaluate(values_dict, target_var='driver')[0]['driver']
    cost = a * (D / Dp) ** x
    params = {'alpha': a, 'driver': D, 'ref_driver': Dp, 'scaling': x, 'cost': cost} # TODO float(cost) except in pyomo it's not a float
    return params

  def get_uncertain_params(self):
    """
      Gets any of the cashflow equation parameters which are random variables
      @ In, None
      @ Out, uncertain_params, dict[ValuedParam], the uncertain cashflow parameters
    """
    params = ["_driver", "_alpha", "_reference", "_scale"]
    uncertain_params = {}
    for param_name in params:
      if (param := getattr(self, param_name)).type == "RandomVariable":
        uncertain_params[param_name[1:]] = param
    return uncertain_params

  #######
  # API #
  #######
  def get_price(self):
    """
      Getter for Cashflow Price
      @ In, None
      @ Out, alpha, ValuedParam, valued param for the cash flow price
    """
    return self._alpha

  def get_driver(self):
    """
      Getter for Cashflow Driver
      @ In, None
      @ Out, driver, ValuedParam, valued param for the cash flow driver
    """
    return self._driver

  def get_reference(self):
    """
      Getter for Cashflow Reference Driver
      @ In, None
      @ Out, reference, ValuedParam, valued param for the cash flow reference driver
    """
    return self._reference

  def get_scale(self):
    """
      Getter for Cashflow Scale
      @ In, None
      @ Out, scale, ValuedParam, valued param for the cash flow economy of scale
    """
    return self._scale

  def get_type(self):
    """
      Getter for Cashflow Type
      @ In, None
      @ Out, type, str, one-time, yearly, repeating
    """
    return self._type

  def get_depreciation(self):
    """
      Getter for Cashflow depreciation
      @ In, None
      @ Out, depreciate, int or None
    """
    return self._depreciate

  def is_taxable(self):
    """
      Getter for Cashflow taxable boolean
      @ In, None
      @ Out, taxable, bool, is cashflow taxable?
    """
    return self._taxable

  def is_inflation(self):
    """
      Getter for Cashflow inflation boolean
      @ In, None
      @ Out, inflation, bool, is inflation applied to cashflow?
    """
    return self._inflation

  def is_mult_target(self):
    """
      Getter for Cashflow mult_target boolean
      @ In, None
      @ Out, taxable, bool, is cashflow a multiplier target?
    """
    return self._mult_target

  def is_npv_exempt(self):
    """
      Getter for Cashflow npv_exempt boolean
      @ In, None
      @ Out, npv_exempt, bool, is cashflow exempt from NPV calculations?
    """
    return self._npv_exempt

  def is_uncertain(self):
    """
      Does the cashflow have any uncertain parameters?
      @ In, None
      @ Out, uncertain, bool, is cashflow a random variable?
    """
    return len(self.get_uncertain_params()) > 0
