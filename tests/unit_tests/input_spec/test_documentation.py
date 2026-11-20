# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Unit tests for the documentation HERON writes from its native input specifications: user manual
  LaTeX (src/input_spec/latex.py) and the NEAMS Workbench input definition (src/input_spec/definition.py).
  Runs without RAVEN.
"""
import os
import sys
import unittest

import pytest

# Load HERON tools
HERON_LOC = os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir]*4))
sys.path.append(HERON_LOC)
from HERON.src.input_spec import Node, Attr, STRING, STRING_LIST
from HERON.src.input_spec.latex import node_latex
from HERON.src.input_spec.definition import node_definition
sys.path.pop()

pytestmark = pytest.mark.raven_free

# a small node with text, both kinds of attribute, and a child; expected outputs are what RAVEN's
# InputData.generateLatex and input_definition.emitDefinition write for the same specification
SPEC = Node('my_node', descr='Outer node.', content=STRING,
            attrs=[Attr('name', required=True, descr='identifier'),
                   Attr('vars', STRING_LIST, descr='variable names')],
            children=[Node('sub', descr='A child.', content=STRING_LIST)])

LATEX = (
  '\n\n\\subsection{my\\_node}\n  Outer node.\n'
  '\n  The \\xmlNode{my\\_node} node recognizes the following parameters:'
  '\n    \\begin{itemize}'
  '\n      \\item \\xmlAttr{name}: \\xmlDesc{string, required}, \n        identifier'
  '\n      \\item \\xmlAttr{vars}: \\xmlDesc{comma-separated strings, optional}, \n        variable names'
  '\n  \\end{itemize}\n'
  '\n  The \\xmlNode{my\\_node} node recognizes the following subnodes:'
  '\n  \\begin{itemize}'
  '\n    \\item \\xmlNode{sub}: \\xmlDesc{comma-separated strings}, \n      A child.\n'
  '  \\end{itemize}\n'
)

# each line is the indentation, a space, then the text, as print() writes it in emitDefinition
DEFINITION = (
  '   my_node {\n'
  '     Description="Outer node."\n'
  '     sub {\n'
  '       Description="A child."\n'
  '         value{\n'
  '           MinOccurs=0 MaxOccurs=NoLimit\n'
  '         }\n'
  '       InputTmpl=\'leaf-element\'\n'
  '     } % end of element  sub\n'
  '     name {\n'
  '       InputAliases["_0"]\n'
  '       MinOccurs=1 MaxOccurs=1\n'
  '       InputTmpl=\'attribute\'\n'
  '     } % end of attribute  name\n'
  '     vars {\n'
  '         MaxOccurs=1\n'
  '       InputTmpl=\'attribute\'\n'
  '     } % end of attribute  vars\n'
  '     InputTmpl=\'named-element\'\n'
  '   } % end of element  my_node\n'
)

class TestLatex(unittest.TestCase):
  """ User manual entries """

  def test_layout(self):
    """
      The entry has RAVEN's layout: subsection, attribute list, then child list
      @ In, None
      @ Out, None
    """
    self.assertEqual(node_latex(SPEC), LATEX)

  def test_long_description_wrapped(self):
    """
      Descriptions are dedented and wrapped at 100 characters, including indentation
      @ In, None
      @ Out, None
    """
    words = ' '.join(['word'] * 60)
    tex = node_latex(Node('n', descr=f'      {words}'))
    lines = [line for line in tex.splitlines() if 'word' in line]
    self.assertEqual(sum(line.count('word') for line in lines), 60)
    self.assertGreater(len(lines), 1)
    for line in lines:
      self.assertLessEqual(len(line), 100)
      self.assertTrue(line.startswith('  word'), line)

class TestDefinition(unittest.TestCase):
  """ NEAMS Workbench input definition """

  def test_layout(self):
    """
      The definition has the layout input_definition.emitDefinition writes
      @ In, None
      @ Out, None
    """
    self.assertEqual(node_definition(SPEC, level=1), DEFINITION)

  def test_element_without_name(self):
    """
      An element with children but no name attribute does not accept a value
      @ In, None
      @ Out, None
    """
    text = node_definition(Node('group', descr='', children=[Node('leaf', descr='')]))
    self.assertIn("InputTmpl='element'\n", text)
    self.assertIn('value(UNKNOWN){}', text)
    self.assertNotIn('Description', text)

if __name__ == '__main__':
  unittest.main()
