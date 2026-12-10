# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Input specifications for <uncertainty> and the probability distributions HERON supports in it.
  HERON chooses which distributions it supports rather than loading every RAVEN Distribution.
  Each declared distribution uses the same node name, attributes, and parameter nodes as the
  RAVEN Distribution of the same name, so the user's XML can be passed to RAVEN unchanged.
  Only one-dimensional distributions are supported, since each <uncertainty> is a single value.
"""
from collections.abc import Sequence

from .spec import Attr, Node, NO_DEFAULT, ZERO_TO_INFINITY, ZERO_TO_ONE, ONE_TO_INFINITY
from .value_types import ValueType, STRING, FLOAT, FLOAT_LIST, INTEGER, FLOAT_OR_STRING, enum

# label of the user manual section that documents <uncertainty> and its distributions
MANUAL_LABEL = 'sec:uncertainty'

def _param(name: str, descr: str, required: bool, content: ValueType | None = FLOAT,
           attrs: Sequence[Attr] = (), occurs: tuple[int, int | None] = ZERO_TO_INFINITY,
           default: object = NO_DEFAULT) -> Node:
  """
    Declares a parameter node of a distribution, e.g. <mean> for the Normal distribution
    @ In, name, str, XML node name
    @ In, descr, str, LaTeX description for the user manual
    @ In, required, bool, True if the distribution needs this parameter; enforced by RAVEN, noted in
      the description
    @ In, content, ValueType or None, optional, type of the node's text, or None for no type
    @ In, attrs, Sequence(Attr), optional, attributes of this node
    @ In, occurs, tuple(int, int or None), optional, occurrences allowed; only documented, for
      distributions with ordered parameters
    @ In, default, object, optional, default shown in the user manual
    @ Out, node, Node, declaration of the parameter node
  """
  return Node(name, descr=f'{descr} Required.' if required else descr, content=content, attrs=attrs,
              occurs=occurs, default=default)

# attributes and bound nodes shared by distributions
_NAME = Attr('name', STRING, required=True,
    descr=r"""unique name for this distribution. HERON replaces it when writing the RAVEN workflow.""")
_VERBOSITY = Attr('verbosity', enum('verbosity', 'verbosityType', ['silent', 'quiet', 'all', 'debug']),
    descr=r"""verbosity of messages from this distribution while RAVEN runs.""")
_BOUNDS = (
  _param('lowerBound', r"""minimum allowed value. For distributions that are not otherwise bounded below, this truncates
    the distribution and renormalizes its probability.""", False),
  _param('upperBound', r"""maximum allowed value. For distributions that are not otherwise bounded above, this truncates
    the distribution and renormalizes its probability.""", False),
)

def _distribution(name: str, descr: str, params: Sequence[Node] = (), ordered: bool = False,
                  bounds: bool = True, verbosity: bool = True) -> Node:
  """
    Declares a distribution HERON supports under <uncertainty>
    @ In, name, str, XML node name, matching the RAVEN Distribution
    @ In, descr, str, LaTeX description for the user manual
    @ In, params, Sequence(Node), optional, parameter nodes, in addition to the bounds
    @ In, ordered, bool, optional, True if the parameter nodes must appear in the declared order
    @ In, bounds, bool, optional, True if the distribution accepts <lowerBound> and <upperBound>
    @ In, verbosity, bool, optional, True if the distribution accepts the "verbosity" attribute
    @ Out, node, Node, declaration of the distribution node
  """
  attrs = (_NAME, _VERBOSITY) if verbosity else (_NAME,)
  children = (_BOUNDS if bounds else ()) + tuple(params)
  return Node(name, descr=descr, attrs=attrs, children=children, ordered=ordered)

SUPPORTED = (
  _distribution('Uniform',
    r"""uniform distribution with probability density $f(x)=\frac{1}{b-a}$ for $a \le x \le b$, where
        $a$ is \xmlNode{lowerBound} and $b$ is \xmlNode{upperBound}. Both bounds are required."""),
  _distribution('Normal',
    r"""normal (Gaussian) distribution with probability density
        $f(x)=\frac{1}{\sqrt{2\pi\sigma^2}}e^{-\frac{(x-\mu)^2}{2\sigma^2}}$.""",
    (_param('mean', r"""mean $\mu$ of the distribution.""", True),
     _param('sigma', r"""standard deviation $\sigma$ of the distribution.""", True))),
  _distribution('LogNormal',
    r"""log-normal distribution with probability density
        $f(x)=\frac{1}{(x-x_{0})\sigma\sqrt{2\pi}}e^{-\frac{(\ln{(x-x_{0})}-\mu)^2}{2\sigma^2}}$ for $x > x_{0}$.""",
    (_param('mean', r"""mean $\mu$ of the logarithm of the variable.""", True),
     _param('sigma', r"""standard deviation $\sigma$ of the logarithm of the variable.""", True),
     _param('low', r"""lower boundary $x_{0}$ of the distribution's domain. \default{0.0}""", False))),
  _distribution('Triangular',
    r"""triangular distribution with probability density $f(x)=\frac{2(x-a)}{(b-a)(c-a)}$ for $a \le x < c$,
        $f(x)=\frac{2(b-x)}{(b-a)(b-c)}$ for $c \le x \le b$, and zero otherwise. Truncation is not supported:
        if \xmlNode{lowerBound} or \xmlNode{upperBound} is given, it must equal \xmlNode{min} or \xmlNode{max}.""",
    (_param('min', r"""lower boundary $a$ of the distribution.""", True),
     _param('max', r"""upper boundary $b$ of the distribution.""", True),
     _param('apex', r"""location $c$ of the peak of the distribution.""", True))),
  _distribution('Beta',
    r"""beta distribution with probability density
        $f(x)=\frac{y^{\alpha-1}(1-y)^{\beta-1}}{(x_{1}-x_{0})B(\alpha,\beta)}$ for $0 \le y \le 1$, where
        $y=\frac{x-x_{0}}{x_{1}-x_{0}}$ and $B$ is the beta function. Give either both \xmlNode{alpha} and
        \xmlNode{beta}, or only \xmlNode{peakFactor}.""",
    (_param('low', r"""lower boundary $x_{0}$ of the distribution. \default{0.0}""", False),
     _param('high', r"""upper boundary $x_{1}$ of the distribution. \default{1.0}""", False),
     _param('alpha', r"""first shape parameter $\alpha$.""", False),
     _param('beta', r"""second shape parameter $\beta$.""", False),
     _param('peakFactor', r"""alternative to \xmlNode{alpha} and \xmlNode{beta} for a symmetric distribution,
         from 0 to 1. Larger values give a sharper peak.""", False))),
  _distribution('Gamma',
    r"""gamma distribution with probability density
        $f(x)=\frac{\beta^{\alpha}(x-x_{0})^{\alpha-1}e^{-\beta (x-x_{0})}}{\Gamma(\alpha)}$ for $x \ge x_{0}$,
        where $\Gamma$ is the gamma function.""",
    (_param('low', r"""lower boundary $x_{0}$ of the distribution's domain. \default{0.0}""", False),
     _param('alpha', r"""shape parameter $\alpha$.""", True),
     _param('beta', r"""rate parameter $\beta$ (the inverse of the scale). \default{1.0}""", False))),
  _distribution('Exponential',
    r"""exponential distribution with probability density $f(x)=\lambda e^{-\lambda (x-x_{0})}$ for $x \ge x_{0}$.""",
    (_param('lambda', r"""rate parameter $\lambda$.""", True),
     _param('low', r"""lower boundary $x_{0}$ of the distribution's domain. \default{0.0}""", False))),
  _distribution('Weibull',
    r"""Weibull distribution with probability density
        $f(x)=\frac{k}{\lambda}\left(\frac{x-x_{0}}{\lambda}\right)^{k-1}e^{-((x-x_{0})/\lambda)^k}$ for $x \ge x_{0}$.""",
    (_param('k', r"""shape parameter $k$.""", True),
     _param('lambda', r"""scale parameter $\lambda$.""", True),
     _param('low', r"""lower boundary $x_{0}$ of the distribution's domain. \default{0.0}""", False))),
  _distribution('LogUniform',
    r"""log-uniform (reciprocal) distribution: the logarithm of the variable is uniformly distributed
        between \xmlNode{lowerBound} and \xmlNode{upperBound}, which are therefore given as exponents of
        \xmlNode{base}. For example, with \xmlNode{base} \texttt{decimal}, bounds of 1 and 3 give values
        from 10 to 1000. Both bounds are required.""",
    # TODO <base> should only allow "natural" or "decimal". RAVEN's spec means to enforce that, but passes
    # the enum type in the wrong argument, so any text parses and a bad value only fails once RAVEN reads
    # the workflow. It is left untyped here to match RAVEN.
    (_param('base', r"""base of the logarithm: \texttt{natural} ($e$) or \texttt{decimal} (10).""", True,
            content=None),)),
  _distribution('Logistic',
    r"""logistic distribution with probability density
        $f(x)=\frac{e^{-(x-\mu)/s}}{s\left(1+e^{-(x-\mu)/s}\right)^2}$.""",
    (_param('location', r"""location parameter $\mu$.""", True),
     _param('scale', r"""scale parameter $s$.""", True))),
  _distribution('Laplace',
    r"""Laplace distribution with probability density $f(x)=\frac{1}{2b}e^{-\frac{|x-\mu|}{b}}$.""",
    (_param('location', r"""location parameter $\mu$.""", True),
     _param('scale', r"""scale parameter $b$.""", True))),
  _distribution('Custom1D',
    r"""distribution defined by a tabulated probability density or cumulative distribution function in a
        CSV file.""",
    (_param('workingDir', r"""directory containing \xmlNode{dataFilename}, relative to the working directory.""",
            False, content=STRING),
     _param('functionType', r"""kind of function tabulated in the file: \texttt{pdf} or \texttt{cdf}.""", True,
            content=STRING),
     _param('dataFilename', r"""name of the CSV file.""", True, content=STRING),
     _param('functionID', r"""column of the file holding the function values.""", True,
            content=STRING),
     _param('variableID', r"""column of the file holding the variable values.""", True,
            content=STRING))),
  # discrete distributions
  _distribution('Poisson',
    r"""Poisson distribution with probability mass function $f(k)=\frac{\mu^k e^{-\mu}}{k!}$ for
        $k=0,1,2,\ldots$. Truncation is not supported.""",
    (_param('mu', r"""mean $\mu$ of the distribution.""", True),)),
  _distribution('Binomial',
    r"""binomial distribution with probability mass function $f(k)=\binom{n}{k}p^k(1-p)^{n-k}$ for
        $k=0,1,\ldots,n$. Truncation is not supported.""",
    (_param('n', r"""number of trials $n$.""", True, content=INTEGER),
     _param('p', r"""probability of success $p$ in each trial.""", True))),
  _distribution('Bernoulli',
    r"""Bernoulli distribution, which takes the value 1 with probability $p$ and 0 with probability $1-p$.
        Truncation is not supported.""",
    (_param('p', r"""probability $p$ of the value 1.""", True),)),
  _distribution('Geometric',
    r"""geometric distribution of the number of independent trials, each with success probability $p$,
        needed to obtain a success. Truncation is not supported.""",
    (_param('p', r"""probability of success $p$ in each trial.""", True),)),
  _distribution('UniformDiscrete',
    r"""discrete distribution in which each of $N$ values is equally likely. The values are either listed
        in \xmlNode{values}, or spaced evenly from \xmlNode{lowerBound} to \xmlNode{upperBound} (both
        required in that case) using either \xmlNode{nPoints} or \xmlNode{step}.""",
    (_param('nPoints', r"""number of values from \xmlNode{lowerBound} to \xmlNode{upperBound}.""", False,
            content=INTEGER),
     _param('step', r"""spacing between values from \xmlNode{lowerBound} to \xmlNode{upperBound}. It must
         evenly divide the range.""", False),
     _param('values', r"""comma-separated list of the values. Cannot be combined with the bounds,
         \xmlNode{nPoints}, or \xmlNode{step}.""", False, content=FLOAT_LIST),
     # TODO <strategy> should only allow "withReplacement" or "withoutReplacement". RAVEN's spec means to
     # enforce that, but passes the enum type in the wrong argument, so any text parses and a bad value
     # only fails once RAVEN reads the workflow. It is left untyped here to match RAVEN.
     _param('strategy', r"""sampling strategy: \texttt{withReplacement} or \texttt{withoutReplacement}. With
         replacement, every sample is drawn from all $N$ values; without replacement, values already sampled
         are excluded until all values have been drawn.""", True, content=None))),
  _distribution('Categorical',
    r"""discrete distribution over a finite set of outcomes, each with its own probability. Outcomes may be
        numbers or strings. The \xmlNode{state} nodes must come before \xmlNode{rtol}.""",
    (_param('state', r"""probability of one outcome. Give one \xmlNode{state} node per outcome.""", True,
            attrs=(Attr('outcome', FLOAT_OR_STRING, required=True, descr=r"""value of this outcome."""),),
            occurs=ONE_TO_INFINITY),
     _param('rtol', r"""relative tolerance for identifying numeric outcomes as equal. Not used for string
         outcomes.""", False, default=1e-6)),
    ordered=True, bounds=False, verbosity=False),
  _distribution('MarkovCategorical',
    r"""discrete distribution over a finite set of outcomes whose probabilities are the steady-state
        probabilities of a Markov model with the given transition matrix. The \xmlNode{state} nodes must come
        before \xmlNode{transition}, which must come before \xmlNode{workingDir}.""",
    (_param('state', r"""one outcome of the distribution. Give one \xmlNode{state} node per outcome.""", True,
            content=STRING,
            attrs=(Attr('outcome', FLOAT, required=True, descr=r"""value of this outcome."""),
                   Attr('index', INTEGER, required=True,
                        descr=r"""index of this outcome's state in the transition matrix, starting from 1.""")),
            occurs=ONE_TO_INFINITY),
     _param('transition', r"""transition matrix of the Markov model, as space-separated values in row order.
         It must be square, with at least two rows.""", True, content=STRING, occurs=ZERO_TO_ONE),
     _param('workingDir', r"""working directory for the distribution.""", False, content=STRING)),
    ordered=True, bounds=False, verbosity=False),
)

# The supported distributions are documented once, in their own manual section, so each place
# <uncertainty> is allowed refers there instead of repeating them.
UNCERTAINTY = Node(
  'uncertainty',
  content=STRING,
  descr=r"""indicates that this value is a random variable whose value is sampled from a
    distribution which needs to be provided by the user. A subnode must be provided
    which matches one of the supported distributions.""",
  children=SUPPORTED,
  manual_ref=f'See Section~\\ref{{{MANUAL_LABEL}}} for the supported distributions.',
)
