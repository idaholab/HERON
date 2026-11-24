# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Input specifications for the data sources under <DataGenerators>. The objects that read them are
  in Placeholders.py.
"""
from .spec import Node, Attr
from .value_types import STRING, STRING_LIST

ARMA = Node(
  'ARMA',
  content=STRING,
  descr=r"""This data source is a source of synthetically-generated histories trained by RAVEN.
              The RAVEN ARMA ROM should be trained and serialized before using it in HERON. The text
              of this node indicates the location of the serialized ROM. This location is usually relative
              with respect to the HERON XML input file; however, a full absolute path can be used,
              or the path can be prepended with ``\%HERON_DATA\%'' to be relative to the HERON data directory (``HERON/data'' in the git repository, but the location of ``\%HERON_DATA\%'' can be overridden by exporting a ``HERON_DATA'' environmental variable),
              or the path can be prepended with ``\%HERON\%'' to be relative to the installation
              directory of HERON.""",
  attrs=[
    Attr('name', STRING, required=True,
         descr=r"""identifier for this data source in HERON and in the HERON input file. """),
    Attr('variable', STRING_LIST, required=True,
         descr=r"""provides the names of the variables from the synthetic history generators that will
              be used in this analysis."""),
    # TODO someday read this directly off the model instead of asking the user!
    Attr('evalMode', STRING, default='clustered',
         descr=r"""desired sampling mode for the ARMA. See the RAVEN manual for options."""),
  ],
)

FUNCTION = Node(
  'Function',
  content=STRING,
  descr=r"""This data source is a custom Python function to provide derived values.
              Python functions have access to the variables within the dispatcher. The text
              of this node indicates the location of the python file. This location is usually relative
              with respect to the HERON XML input file; however, a full absolute path can be used,
               or the path can be prepended with ``\%HERON_DATA\%'' to be relative to the HERON data directory (``HERON/data'' in the git repository, but the location of ``\%HERON_DATA\%'' can be overridden by exporting a ``HERON_DATA'' environmental variable),
              or the path can be prepended with ``\%HERON\%'' to be relative to the installation
              directory of HERON.""",
  attrs=[
    Attr('name', STRING, required=True,
         descr=r"""identifier for this data source in HERON and in the HERON input file. """),
  ],
)

ROM = Node(
  'ROM',
  content=STRING,
  descr=r"""This data source is a trained RAVEN ROM to provide derived values.
              Variables within the dispatcher act as sources for the ROM inputs. The text
              of this node indicates the location of the serialized ROM. This location is usually
              relative with respect to the HERON XML input file; however, a full absolute path can
              be used, or the path can be prepended with ``\%HERON\%'' to be relative to the
              installation directory of HERON.""",
  attrs=[
    Attr('name', STRING, required=True,
         descr=r"""identifier for this data source in HERON and in the HERON input file. """),
  ],
)

CSV = Node(
  'CSV',
  content=STRING,
  descr=r"""This data source is a static comma separated values (CSV) file.
               The text of this node indicates the location of the CSV file.
               This location is usually relative with respect to the HERON XML input file;
               however, a full absolute path can be used, or the path can be prepended
               with ``\%HERON\%'' to be relative to the installation directory of HERON.
               It is expected that variables contained in this file are defined as headers
               in the first row.""",
  attrs=[
    Attr('name', STRING, required=True,
         descr=r"""identifier for this data source in HERON and in the HERON input file."""),
    Attr('variable', STRING_LIST, required=True,
         descr=r"""provides the names of the variables found in the CSV file
               and will be used in the workflow. Please note that all CSV files
               used in HERON for the purpose of input data must contain a variable
               titled ``RAVEN_sample_ID''. This variable can be a column of constant
               values (i.e., 0 or 1). This variable is unlikely to be used in the workflow
               but is required by RAVEN."""),
  ],
)
