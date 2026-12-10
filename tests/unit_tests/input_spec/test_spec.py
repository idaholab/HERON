# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Unit tests for HERON's native input specifications (src/input_spec): parsing, value conversions, and
  the <DataGenerators> declarations. Runs without RAVEN.
"""
import os
import sys
import unittest
import xml.etree.ElementTree as ET

import pytest

# Load HERON tools
HERON_LOC = os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir]*4))
sys.path.append(HERON_LOC)
from HERON.src.input_spec import Node, Attr, STRING, STRING_LIST
from HERON.src.input_spec import data_generators
sys.path.pop()

pytestmark = pytest.mark.raven_free

def parse(spec, text):
  """
    Parses XML text with a declaration
    @ In, spec, Node, declaration
    @ In, text, str, XML
    @ Out, parsed, ParsedNode, result
  """
  return spec.parse(ET.fromstring(text))

class TestValueTypes(unittest.TestCase):
  """ Value conversions match RAVEN's InputTypes """

  def test_string_keeps_text(self):
    """
      Strings are not converted: whitespace is kept and an empty element is None, not ''
      @ In, None
      @ Out, None
    """
    self.assertEqual(STRING.convert(' a b '), ' a b ')
    self.assertIsNone(STRING.convert(None))

  def test_string_list(self):
    """
      Lists split on commas if there are any, otherwise on whitespace, and drop empty entries
      @ In, None
      @ Out, None
    """
    self.assertEqual(STRING_LIST.convert('a, b ,c'), ['a', 'b', 'c'])
    self.assertEqual(STRING_LIST.convert('a b\n c'), ['a', 'b', 'c'])
    self.assertEqual(STRING_LIST.convert('a b, c'), ['a b', 'c'])
    self.assertEqual(STRING_LIST.convert(' , a,,'), ['a'])
    self.assertEqual(STRING_LIST.convert(''), [])
    with self.assertRaises(ValueError):
      STRING_LIST.convert(None) # empty element

class TestParse(unittest.TestCase):
  """ Parsing XML with a declaration """

  SPEC = Node('outer', content=STRING, attrs=[Attr('name', required=True), Attr('items', STRING_LIST)],
              children=[Node('inner', content=STRING_LIST), Node('loose', strict=False)])

  def test_values(self):
    """
      Text, attributes, and children are read into the RAVEN-style interface
      @ In, None
      @ Out, None
    """
    parsed = parse(self.SPEC, '<outer name="n" items="x,y">text<inner>1 2</inner><inner>3</inner></outer>')
    self.assertEqual(parsed.getName(), 'outer')
    self.assertEqual(parsed.value, 'text')
    self.assertEqual(parsed.parameterValues, {'name': 'n', 'items': ['x', 'y']})
    self.assertEqual([s.value for s in parsed.findAll('inner')], [['1', '2'], ['3']])
    self.assertEqual(parsed.findFirst('inner').value, ['1', '2'])
    self.assertIsNone(parsed.findFirst('loose'))

  def test_missing_optional_attribute_absent(self):
    """
      Optional attributes not given are left out of parameterValues (no default is filled in)
      @ In, None
      @ Out, None
    """
    parsed = parse(self.SPEC, '<outer name="n"/>')
    self.assertEqual(parsed.parameterValues, {'name': 'n'})
    self.assertIsNone(parsed.value)

  def test_non_strict_keeps_unknown(self):
    """
      A non-strict node keeps undeclared children as XML and ignores undeclared attributes
      @ In, None
      @ Out, None
    """
    parsed = parse(self.SPEC, '<outer name="n"><loose any="1"><free>x</free></loose></outer>')
    loose = parsed.findFirst('loose')
    self.assertEqual([e.tag for e in loose.additionalInput], ['free'])
    self.assertEqual(loose.additionalInput[0].text, 'x')
    self.assertEqual(loose.parameterValues, {})

  def test_rejections(self):
    """
      Missing required attributes, unknown attributes, and unknown children raise IOError
      @ In, None
      @ Out, None
    """
    for text in ['<outer/>',
                 '<outer name="n" bogus="1"/>',
                 '<outer name="n"><bogus/></outer>',
                 '<outer name="n"><inner><deeper/></inner></outer>']:
      with self.subTest(text=text), self.assertRaises(IOError):
        parse(self.SPEC, text)

  def test_all_errors_reported(self):
    """
      Every problem in the input is reported in one error, with its location
      @ In, None
      @ Out, None
    """
    with self.assertRaises(IOError) as cm:
      parse(self.SPEC, '<outer bogus="1"><inner><deeper/></inner></outer>')
    msg = str(cm.exception)
    self.assertIn('outer: Required attribute "name"', msg)
    self.assertIn('outer: "bogus" not in node attributes', msg)
    self.assertIn('outer.inner: Unrecognized input node "deeper"', msg)

  def test_shared_declaration_unchanged(self):
    """
      Parsing does not change the declaration, so one declaration can be used for many parses
      @ In, None
      @ Out, None
    """
    first = parse(self.SPEC, '<outer name="a"><inner>1</inner></outer>')
    second = parse(self.SPEC, '<outer name="b"/>')
    self.assertEqual(len(first.subparts), 1)
    self.assertEqual(second.subparts, [])
    self.assertIs(first.spec, second.spec)

  def test_duplicate_declarations_rejected(self):
    """
      A declaration with two attributes or two children of the same name is a programming error
      @ In, None
      @ Out, None
    """
    with self.assertRaises(ValueError):
      Node('x', attrs=[Attr('a'), Attr('a')])
    with self.assertRaises(ValueError):
      Node('x', children=[Node('c'), Node('c')])

class TestDataGenerators(unittest.TestCase):
  """ The <DataGenerators> declarations accept what HERON inputs use """

  def test_arma(self):
    """
      ARMA reads its file location, name, variables, and optional evaluation mode
      @ In, None
      @ Out, None
    """
    parsed = parse(data_generators.ARMA, '<ARMA name="Price" variable="Signal, Load" evalMode="full">%HERON_DATA%/a.pk</ARMA>')
    self.assertEqual(parsed.value, '%HERON_DATA%/a.pk')
    self.assertEqual(parsed.parameterValues, {'name': 'Price', 'variable': ['Signal', 'Load'], 'evalMode': 'full'})

  def test_csv(self):
    """
      CSV requires a name and variables
      @ In, None
      @ Out, None
    """
    parsed = parse(data_generators.CSV, '<CSV name="data" variable="price">data.csv</CSV>')
    self.assertEqual(parsed.parameterValues, {'name': 'data', 'variable': ['price']})
    with self.assertRaises(IOError):
      parse(data_generators.CSV, '<CSV name="data">data.csv</CSV>')

  def test_function_and_rom(self):
    """
      Function and ROM take only a name, and reject the ARMA's attributes
      @ In, None
      @ Out, None
    """
    for spec in (data_generators.FUNCTION, data_generators.ROM):
      with self.subTest(spec=spec.name):
        parsed = parse(spec, f'<{spec.name} name="f">f.py</{spec.name}>')
        self.assertEqual(parsed.parameterValues, {'name': 'f'})
        with self.assertRaises(IOError):
          parse(spec, f'<{spec.name} name="f" variable="x">f.py</{spec.name}>')

  def test_no_children_allowed(self):
    """
      Data generators have no child nodes
      @ In, None
      @ Out, None
    """
    with self.assertRaises(IOError):
      parse(data_generators.ARMA, '<ARMA name="a" variable="x">a.pk<variable>y</variable></ARMA>')

if __name__ == '__main__':
  unittest.main()
