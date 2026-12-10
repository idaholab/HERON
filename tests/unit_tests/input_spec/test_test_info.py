# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Unit tests for the <TestInfo> input specification (src/input_spec/test_info.py). Runs without RAVEN.
"""
import glob
import os
import sys
import unittest
import xml.etree.ElementTree as ET

import pytest

# Load HERON tools
HERON_LOC = os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir]*4))
sys.path.append(HERON_LOC)
from HERON.src.input_spec import test_info
from HERON.src.input_spec.latex import node_latex
from HERON.src.input_spec.definition import node_definition
sys.path.pop()

pytestmark = pytest.mark.raven_free

FULL = """
<TestInfo>
  <name>HERON/tests/integration_tests/mechanics/example</name>
  <author>someone</author>
  <created>2026-11-20</created>
  <description>
    A description
    over two lines.
  </description>
  <classesTested>HERON</classesTested>
  <requirements>H-F-1 H-F-2</requirements>
</TestInfo>
"""

def parse(text):
  """
    Parses XML text with the TestInfo declaration
    @ In, text, str, XML
    @ Out, parsed, ParsedNode, result
  """
  return test_info.TEST_INFO.parse(ET.fromstring(text))

class TestTestInfo(unittest.TestCase):
  """ Parsing <TestInfo> """

  def test_full_block(self):
    """
      Tests all declared children are read, with text kept as written
      @ In, None
      @ Out, None
    """
    parsed = parse(FULL)
    self.assertEqual([s.getName() for s in parsed.subparts],
                     ['name', 'author', 'created', 'description', 'classesTested', 'requirements'])
    self.assertEqual(parsed.findFirst('created').value, '2026-11-20')
    self.assertEqual(parsed.findFirst('requirements').value, 'H-F-1 H-F-2')
    self.assertEqual(parsed.findFirst('description').value, '\n    A description\n    over two lines.\n  ')

  def test_empty(self):
    """
      Tests an empty block is accepted
      @ In, None
      @ Out, None
    """
    self.assertEqual(parse('<TestInfo/>').subparts, [])

  def test_unknown_child_rejected(self):
    """
      Tests an undeclared child is rejected
      @ In, None
      @ Out, None
    """
    with self.assertRaises(IOError):
      parse('<TestInfo><revisions><revision author="a" date="2026-01-01">x</revision></revisions></TestInfo>')

  def test_attributes_rejected(self):
    """
      Tests attributes on the block and on its children are rejected
      @ In, None
      @ Out, None
    """
    with self.assertRaises(IOError):
      parse('<TestInfo kind="x"><name>a</name></TestInfo>')
    with self.assertRaises(IOError):
      parse('<TestInfo><name kind="x">a</name></TestInfo>')

  def test_nested_element_rejected(self):
    """
      Tests an element inside a child is rejected
      @ In, None
      @ Out, None
    """
    with self.assertRaises(IOError):
      parse('<TestInfo><description><b>bold</b></description></TestInfo>')

  def test_repository_inputs(self):
    """
      Tests the <TestInfo> of every HERON input in the repository tests is accepted
      @ In, None
      @ Out, None
    """
    tests_dir = os.path.join(HERON_LOC, 'HERON', 'tests')
    checked = 0
    for path in sorted(glob.glob(os.path.join(tests_dir, '**', '*.xml'), recursive=True)):
      try:
        root = ET.parse(path).getroot()
      except ET.ParseError:
        continue # not every XML file under tests is well formed; none of those are HERON inputs
      if root.tag != 'HERON':
        continue
      for node in root.findall('TestInfo'):
        with self.subTest(path=os.path.relpath(path, tests_dir)):
          test_info.TEST_INFO.parse(node)
        checked += 1
    self.assertGreater(checked, 0)

class TestTestInfoDocumentation(unittest.TestCase):
  """ Manual and input definition entries for <TestInfo> """

  def test_latex(self):
    """
      Tests the manual entry documents the block and each child
      @ In, None
      @ Out, None
    """
    tex = node_latex(test_info.TEST_INFO)
    self.assertTrue(tex.startswith('\n\n\\subsection{TestInfo}\n'))
    for child in test_info.TEST_INFO.children:
      self.assertIn(f'\\item \\xmlNode{{{child.name}}}', tex)

  def test_definition(self):
    """
      Tests the input definition entry allows at most one block and declares each child
      @ In, None
      @ Out, None
    """
    text = node_definition(test_info.TEST_INFO, occurs=('0', '1'))
    self.assertTrue(text.startswith(' TestInfo {\n'))
    self.assertIn('MinOccurs= 0  MaxOccurs= 1', text)
    for child in test_info.TEST_INFO.children:
      self.assertIn(f'}} % end of element  {child.name}\n', text)

if __name__ == '__main__':
  unittest.main()
