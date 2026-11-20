# Copyright 2020, Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
"""
  Writes the user manual entry (LaTeX) for an input specification. The layout matches what RAVEN's
  InputData.generateLatex writes, so the manual is unchanged as specifications move to HERON.
"""
import re
import textwrap

from .spec import Node

def indent(depth: int, extra: int = 0) -> str:
  """
    Indentation for a nesting depth
    @ In, depth, int, nesting depth
    @ In, extra, int, optional, additional levels
    @ Out, indent, str, two spaces per level
  """
  return '  ' * (depth + extra)

def wrap_text(text: str, prefix: str, width: int = 100) -> str:
  """
    Removes the common leading whitespace of a description, then fills it to a width
    @ In, text, str, description
    @ In, prefix, str, indentation put before each line
    @ In, width, int, optional, line width, including the indentation
    @ Out, wrapped, str, filled text
  """
  return textwrap.fill(textwrap.dedent(text), width=width, initial_indent=prefix, subsequent_indent=prefix)

def escape_underscores(text: str) -> str:
  """
    Escapes underscores for LaTeX, except those already escaped or followed by "{"
    @ In, text, str, LaTeX text
    @ Out, escaped, str, text with underscores escaped
  """
  return re.sub(r'(?<!\\)_(?!{)', r'\_', text)

def node_latex(node: Node, depth: int = 0) -> str:
  """
    Writes the manual entry for a node and everything below it
    @ In, node, Node, declaration to document
    @ In, depth, int, optional, nesting depth; 0 starts a subsection, deeper nodes are list items
    @ Out, tex, str, LaTeX
  """
  descr = wrap_text(node.descr, indent(depth, 1))
  if depth == 0:
    tex = f'\n\n\\subsection{{{node.name}}}\n{descr}\n'
  else:
    tex = f'{indent(depth)}\\item \\xmlNode{{{node.name}}}:'
    if node.content is not None:
      tex += f' \\xmlDesc{{{node.content.latex}}}, '
    tex += f'\n{descr}'
  tex += '\n' + _attrs_latex(node, depth + 1)
  if node.children:
    tex += f'\n{indent(depth, 1)}The \\xmlNode{{{node.name}}} node recognizes the following subnodes:'
    tex += f'\n{indent(depth, 1)}\\begin{{itemize}}'
    for child in node.children:
      tex += '\n' + node_latex(child, depth + 2)
    tex += f'{indent(depth, 1)}\\end{{itemize}}\n'
  if depth == 0:
    tex = escape_underscores(tex)
  return tex

def _attrs_latex(node: Node, depth: int) -> str:
  """
    Writes the list of a node's attributes
    @ In, node, Node, declaration to document
    @ In, depth, int, nesting depth of the list
    @ Out, tex, str, LaTeX; empty if the node has no attributes
  """
  if not node.attrs:
    return ''
  tex = f'{indent(depth)}The \\xmlNode{{{escape_underscores(node.name)}}} node recognizes the following parameters:'
  tex += f'\n{indent(depth, 1)}\\begin{{itemize}}'
  for attr in node.attrs:
    required = 'required' if attr.required else 'optional'
    descr = wrap_text(attr.descr, indent(depth, 3))
    tex += (f'\n{indent(depth, 1)}  \\item \\xmlAttr{{{escape_underscores(attr.name)}}}: '
            f'\\xmlDesc{{{attr.value_type.latex}, {required}}}, \n{descr}')
  tex += f'\n{indent(depth)}\\end{{itemize}}\n'
  return tex
