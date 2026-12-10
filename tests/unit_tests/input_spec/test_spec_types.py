# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Unit tests for the value types, documentation-only declaration fields, and RAVEN conversion of HERON's
  native input specifications (src/input_spec). Runs without RAVEN.
"""
import math
import os
import sys
import unittest
import xml.etree.ElementTree as ET
from enum import Enum

import pytest

# Load HERON tools
HERON_LOC = os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir]*4))
sys.path.append(HERON_LOC)
from HERON.src.input_spec import (Node, Attr, STRING, STRING_LIST, FLOAT, FLOAT_LIST, INTEGER, INTEGER_LIST,
                                  FLOAT_OR_STRING, BOOL, enum, ONE, ONE_TO_INFINITY, ZERO_TO_ONE)
from HERON.src.input_spec.latex import node_latex
from HERON.src.input_spec.definition import node_definition
from HERON.src.input_spec.raven_compat import from_raven
sys.path.pop()

@pytest.mark.raven_free
class TestValueTypes(unittest.TestCase):
  """ Conversions match RAVEN's InputTypes, including its quirks """

  def test_integer_through_float(self):
    """
      Integers convert through float, as RAVEN's IntegerType does
      @ In, None
      @ Out, None
    """
    self.assertEqual(INTEGER.convert('3.7'), 3)
    self.assertEqual(INTEGER.convert('1e3'), 1000)
    self.assertEqual(INTEGER.convert(' -2 '), -2)
    for text in [None, 'abc', 'nan', 'inf']:
      with self.subTest(text=text), self.assertRaises(Exception):
        INTEGER.convert(text)

  def test_float(self):
    """
      Floats use Python's float()
      @ In, None
      @ Out, None
    """
    self.assertEqual(FLOAT.convert(' 3 '), 3.0)
    self.assertEqual(FLOAT.convert('1_000'), 1000.0)
    self.assertTrue(math.isnan(FLOAT.convert('nan')))
    for text in [None, '', 'abc']:
      with self.subTest(text=text), self.assertRaises(Exception):
        FLOAT.convert(text)

  def test_bool_prefix(self):
    """
      Booleans are read from the first letter, and an empty element is False
      @ In, None
      @ Out, None
    """
    for text in ['True', 'true', 't', 'Yes', 'y', '1', '1.5', ' Tru ']:
      with self.subTest(text=text):
        self.assertIs(BOOL.convert(text), True)
    for text in ['False', 'f', 'No', 'n', '0', 'none', None]:
      with self.subTest(text=text):
        self.assertIs(BOOL.convert(text), False)
    with self.assertRaises(IOError):
      BOOL.convert('maybe')

  def test_enum_exact(self):
    """
      Enumerations match exactly, without stripping whitespace
      @ In, None
      @ Out, None
    """
    mode = enum('ModeOptions', 'ModeOptionsType', ['opt', 'sweep'])
    self.assertEqual(mode.convert('opt'), 'opt')
    for text in [' opt', 'Opt', None, '']:
      with self.subTest(text=text), self.assertRaises(IOError):
        mode.convert(text)
    self.assertEqual(mode.latex, '[opt, sweep]')
    self.assertEqual(mode.choices, ('opt', 'sweep'))

  def test_lists(self):
    """
      Lists split on commas if there are any, otherwise on whitespace
      @ In, None
      @ Out, None
    """
    self.assertEqual(FLOAT_LIST.convert('1, 2.5'), [1.0, 2.5])
    self.assertEqual(FLOAT_LIST.convert('1 2'), [1.0, 2.0])
    self.assertEqual(INTEGER_LIST.convert('1,,2'), [1, 2])
    with self.assertRaises(ValueError):
      INTEGER_LIST.convert('1.0') # unlike INTEGER, list entries are not read through float

  def test_float_or_string(self):
    """
      Floats where possible, otherwise the text
      @ In, None
      @ Out, None
    """
    self.assertEqual(FLOAT_OR_STRING.convert('2'), 2.0)
    self.assertEqual(FLOAT_OR_STRING.convert('two'), 'two')

@pytest.mark.raven_free
class TestDocumentationFields(unittest.TestCase):
  """ Fields that change only the documentation """

  def test_defaults_not_filled_in(self):
    """
      Defaults are documented, but parsing does not fill them in
      @ In, None
      @ Out, None
    """
    spec = Node('n', attrs=[Attr('flag', BOOL, default=False)], children=[Node('k', content=FLOAT, default=1e-6)])
    parsed = spec.parse(ET.fromstring('<n/>'))
    self.assertEqual(parsed.parameterValues, {})
    self.assertEqual(parsed.subparts, [])
    with self.assertRaises(ValueError):
      Attr('a', required=True, default=1)

  def test_default_latex(self):
    """
      Defaults are written as RAVEN writes them
      @ In, None
      @ Out, None
    """
    spec = Node('outer', descr='O.', attrs=[Attr('flag', BOOL, descr='F.', default=False)],
                children=[Node('k', descr='K.', content=FLOAT, default=1e-6)])
    tex = node_latex(spec)
    self.assertIn('\\item \\xmlNode{k}: \\xmlDesc{float}, \n      K.\n  \\default{1e-06}\n', tex)
    self.assertIn('optional}, \n        F. \\default{False}\n', tex)

  def test_manual_ref(self):
    """
      A node documented in its own section is listed with its description and reference only, while the
      input definition still lists its children
      @ In, None
      @ Out, None
    """
    ref = Node('uncertainty', descr='Random.', content=STRING, manual_ref='See Section~\\ref{x}.',
               children=[Node('Normal', descr='N.')])
    tex = node_latex(Node('outer', descr='O.', children=[ref]))
    self.assertIn('    \\item \\xmlNode{uncertainty}:\n      Random. See Section~\\ref{x}.\n', tex)
    self.assertNotIn('Normal', tex)
    self.assertIn('Normal {', node_definition(ref))

  def test_enum_definition(self):
    """
      Enumerated text and attributes list their values in the input definition
      @ In, None
      @ Out, None
    """
    kind = enum('k', 'kType', ['a', 'b'])
    text = node_definition(Node('n', content=kind, attrs=[Attr('opt', kind)]))
    self.assertIn('     value{\n       ValEnums[ a b ]\n       MinOccurs=0 MaxOccurs=NoLimit\n', text)
    self.assertIn('   opt {\n     value{MinOccurs=1 MaxOccurs=1\n       ValEnums[ a b ]\n     }\n', text)

  def test_ordered_occurrences(self):
    """
      Children of an ordered node give their occurrences in the input definition, except those allowed at
      most once (as RAVEN's input definition does); occurrences are not checked when parsing
      @ In, None
      @ Out, None
    """
    spec = Node('d', ordered=True, children=[Node('a', occurs=ONE_TO_INFINITY), Node('b', occurs=ZERO_TO_ONE),
                                             Node('c', occurs=ONE)])
    text = node_definition(spec)
    self.assertIn('   a {\n     Description="-- no description yet --"\n   MinOccurs= 1  MaxOccurs= NoLimit\n', text)
    self.assertIn('   c {\n     Description="-- no description yet --"\n   MinOccurs= 1  MaxOccurs= 1\n', text)
    self.assertEqual(text.count('MinOccurs='), 2) # none written for b
    parsed = spec.parse(ET.fromstring('<d><b/><b/></d>'))
    self.assertEqual([s.name for s in parsed.subparts], ['b', 'b'])
    with self.assertRaises(ValueError):
      Node('x', occurs=(2, 3))

  def test_extend(self):
    """
      with_attrs and with_children copy a shared declaration without changing it
      @ In, None
      @ Out, None
    """
    base = Node('b', attrs=[Attr('x')], children=[Node('c')])
    more = base.with_attrs(Attr('y'), descr='More.').with_children(Node('d'))
    self.assertEqual([a.name for a in more.attrs], ['x', 'y'])
    self.assertEqual([c.name for c in more.children], ['c', 'd'])
    self.assertEqual(more.descr, 'More.')
    self.assertEqual(len(base.attrs), 1)
    self.assertEqual(len(base.children), 1)

  def test_pop_sub_does_nothing(self):
    """
      popSub on a parsed node leaves the parsed values and the declaration unchanged
      @ In, None
      @ Out, None
    """
    spec = Node('r', children=[Node('levelized_cost')])
    parsed = spec.parse(ET.fromstring('<r><levelized_cost/></r>'))
    self.assertIsNone(parsed.popSub('levelized_cost'))
    self.assertEqual(len(parsed.subparts), 1)
    self.assertIsNotNone(spec.child('levelized_cost'))

# Stand-ins for the parts of RAVEN's InputData and InputTypes that from_raven reads, written as FARM's
# validators use them (parameterInputFactory, addParam, addSub; content types with convert)
class _FakeQuantity(Enum):
  """ RAVEN InputData.Quantity """
  zero_to_one = (0, 1)
  zero_to_infinity = (0, 2)
  one = (1, 1)
  one_to_infinity = (1, 2)

class _FakeFloatType:
  """ RAVEN InputTypes.FloatType """
  @classmethod
  def getName(cls):
    """
      @ In, None
      @ Out, name, str, type name
    """
    return 'float'
  @classmethod
  def getXMLType(cls):
    """
      @ In, None
      @ Out, xml_type, str, XSD type
    """
    return 'xsd:double'
  @classmethod
  def generateLatexType(cls):
    """
      @ In, None
      @ Out, latex, str, manual type name
    """
    return 'float'
  @classmethod
  def convert(cls, value):
    """
      @ In, value, str, text
      @ Out, value, float, converted
    """
    return float(value)

class _FakeInterpretedListType(_FakeFloatType):
  """ RAVEN InputTypes.InterpretedListType, which HERON has no type for """
  @classmethod
  def getName(cls):
    """
      @ In, None
      @ Out, name, str, type name
    """
    return 'interpreted_list'
  @classmethod
  def getXMLType(cls):
    """
      @ In, None
      @ Out, xml_type, str, XSD type
    """
    return 'xsd:string'
  @classmethod
  def generateLatexType(cls):
    """
      @ In, None
      @ Out, latex, str, manual type name
    """
    return 'comma-separated strings, integers, and floats'
  @classmethod
  def convert(cls, value):
    """
      @ In, value, str, text
      @ Out, value, list, converted entries
    """
    return [x.strip() for x in value.split(',')]

def _fake_spec(name, descr, content=None, params=(), subs=(), ordered=False):
  """
    Makes a stand-in for a RAVEN spec class
    @ In, name, str, node name
    @ In, descr, str, description
    @ In, content, type, optional, content type
    @ In, params, tuple, optional, (name, type, required, descr) attributes
    @ In, subs, tuple, optional, (spec, quantity) children
    @ In, ordered, bool, optional, children are ordered
    @ Out, spec, type, stand-in spec class
  """
  attrs = {'name': name, 'description': descr, 'contentType': content, 'strictMode': True, 'default': 'no-default',
           'parameters': {p[0]: {'type': p[1], 'required': p[2], 'description': p[3], 'default': 'no-default'} for p in params},
           'subs': dict.fromkeys(s for s, _ in subs),
           'subOrder': list(subs) if ordered else None,
           'getName': classmethod(lambda cls: cls.name)}
  return type(name + 'Spec', (), attrs)

@pytest.mark.raven_free
class TestFromRaven(unittest.TestCase):
  """ RAVEN specifications from outside HERON (e.g. FARM's validators) read as declarations """

  def test_farm_like_spec(self):
    """
      A FARM-style validator spec parses and documents through the native code
      @ In, None
      @ Out, None
    """
    step = _fake_spec('FMUSimulationStep', 'Step.', _FakeFloatType)
    names = _fake_spec('InputVarNames', 'Names.', _FakeInterpretedListType)
    comp = _fake_spec('ComponentForFARM', 'Comp.', params=[('name', _FakeFloatType, True, 'N.')],
                      subs=[(step, _FakeQuantity.zero_to_infinity), (names, _FakeQuantity.one)], ordered=True)
    farm = _fake_spec('FARM_SISO', 'FARM.', subs=[(comp, _FakeQuantity.zero_to_infinity)])
    node = from_raven(farm)
    self.assertEqual(node.name, 'FARM_SISO')
    self.assertEqual(node.child('ComponentForFARM').child('InputVarNames').occurs, ONE)
    parsed = node.parse(ET.fromstring('<FARM_SISO><ComponentForFARM name="1"><FMUSimulationStep>0.5</FMUSimulationStep>'
                                      '<InputVarNames>a, b</InputVarNames></ComponentForFARM></FARM_SISO>'))
    comp_parsed = parsed.subparts[0]
    self.assertEqual(comp_parsed.parameterValues, {'name': 1.0})
    self.assertEqual(comp_parsed.findFirst('FMUSimulationStep').value, 0.5)
    self.assertEqual(comp_parsed.findFirst('InputVarNames').value, ['a', 'b'])
    with self.assertRaises(IOError):
      node.parse(ET.fromstring('<FARM_SISO><ComponentForFARM/></FARM_SISO>'))
    self.assertIn('comma-separated strings, integers, and floats', node_latex(node))
    self.assertIn('MinOccurs= 1  MaxOccurs= 1', node_definition(node))

class TestToRaven(unittest.TestCase):
  """ Declarations converted to RAVEN specifications and back are unchanged. Needs RAVEN, so not raven_free. """
  def test_round_trip(self):
    """
      to_raven then from_raven gives a declaration that documents the same
      @ In, None
      @ Out, None
    """
    from HERON.src.input_spec.raven_compat import to_raven # pylint: disable=import-outside-toplevel
    spec = Node('outer', descr='O.', content=STRING,
                attrs=[Attr('name', required=True, descr='N.'), Attr('flag', BOOL, default=False),
                       Attr('kind', enum('k', 'kType', ['a', 'b']))],
                children=[Node('d', ordered=True, children=[Node('s', content=FLOAT_OR_STRING, occurs=ONE_TO_INFINITY),
                                                            Node('t', content=FLOAT, default=1e-6, occurs=ZERO_TO_ONE)]),
                          Node('free', strict=False, content=INTEGER_LIST),
                          Node('ref', descr='R.', manual_ref='See there.', children=[Node('hidden')])])
    back = from_raven(to_raven(spec))
    self.assertEqual(node_definition(back), node_definition(spec))
    # from_raven cannot see that a RAVEN spec's manual entry was replaced, so compare the entries without it
    self.assertEqual(node_latex(back).replace('hidden', ''), node_latex(Node(spec.name, spec.descr, spec.content,
                     spec.attrs, spec.children[:2] + (Node('ref', descr='R.', children=[Node('hidden')]),))).replace('hidden', ''))
    self.assertIn('R. See there.', to_raven(spec).generateLatex())

if __name__ == '__main__':
  unittest.main()
