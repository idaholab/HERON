
# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Example class for validators.
"""
import numpy as np

from HERON.src.input_spec import validators as validator_specs
from .Validator import Validator

class Example(Validator):
  """
    Example class for validating dispatch decisions.
    Arbitrarily, uses percent based ramping limits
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
    return validator_specs.EXAMPLE

  def __init__(self, delta=0.5, tolerance=1e-14):
    """
      Constructor.
      @ In, delta, float, optional, the maximum absolute change in any resource between successive time steps
      @ In, tolerance, float, optional, the strictness with which the constraint is enforced
      @ Out, None
    """
    self.name = 'BaseValidator'
    self._allowable = delta
    self._tolerance = tolerance

  def read_input(self, inputs):
    """
      Loads settings based on provided inputs
      @ In, inputs, ParsedNode, parsed <Example> node; RAVEN's parsed nodes also work
      @ Out, None
    """
    from HERON.src.input_builders.validators import example_kwargs # pylint: disable=import-outside-toplevel
    self.__init__(**example_kwargs(inputs)) # pylint: disable=unnecessary-dunder-call

  # ---------------------------------------------
  # API
  def validate(self, components, dispatch, times, meta):
    """
      Method to validate a dispatch activity.
      @ In, components, list, HERON components whose cashflows should be evaluated
      @ In, activity, DispatchState instance, activity by component/resources/time
      @ In, times, np.array(float), time values to evaluate; may be length 1 or longer
      @ In, meta, dict, extra information pertaining to validation
      @ Out, errs, list, information about validation failures
    """
    errs = [] # TODO best format for this?
    for comp, info in dispatch._resources.items():
      for tracker in comp.get_tracking_vars():
        for res in info:
          for t, time in enumerate(times):
            current = dispatch.get_activity(comp, tracker, res, time)
            if comp.get_interaction().is_type('Storage') and t == 0:
              init_level = comp.get_interaction().get_initial_level(meta)
            if t > 0:
              previous = dispatch.get_activity(comp, tracker, res, times[t-1])
              delta = current - previous
              sign = np.sign(delta)
              if abs(delta) - self._allowable > self._tolerance:
                errs.append({'msg': f'Exceeded ramp of {self._allowable} with {delta:1.8e}',
                             'limit': previous + (sign * self._allowable),
                             'limit_type': 'lower' if (sign < 0) else 'upper',
                             'component': comp,
                             'resource': res,
                             'time': time,
                             'time_index': t,
                            })

    return errs
