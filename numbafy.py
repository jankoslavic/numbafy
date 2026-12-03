"""numbafy: turn a SymPy expression into a Numba-compiled function.

``sympy.lambdify`` builds one Python lambda from the whole expression. For
very large expressions (hundreds of thousands of operations) that lambda is
slow to evaluate and practically impossible to compile with Numba. ``numbafy``
instead writes the expression as the source code of a plain Python function:
constants become local assignments, common subexpressions (``sympy.cse``) become
intermediate variables and the function is decorated with ``numba.jit``. The
result is source code that Numba compiles in seconds and evaluates in
microseconds.

Example::

    import sympy as sym
    from numbafy import numbafy_function

    a, b, c = sym.symbols('a, b, c')
    f = numbafy_function(c * a**b, parameters=(a, b), constants={c: 1.4},
                         use_cse=True)
    f(2.0, 3.0)   # 11.2

``numbafy`` returns the generated source code as a string (for inspection, for
saving to a file or for ``exec``); ``numbafy_function`` executes it and returns
the compiled function.
"""

__version__ = '1.0.0'
__all__ = ['numbafy', 'numbafy_function', '__version__']

from collections.abc import Iterable

import sympy as sym
from sympy.printing.numpy import NumPyPrinter
from sympy.printing.pycode import PythonCodePrinter
from sympy.utilities.iterables import topological_sort

_PRINTERS = {'math': PythonCodePrinter, 'numpy': NumPyPrinter}
_HEADERS = {'math': 'import math\nfrom numba import jit\n\n',
            'numpy': 'import numpy\nfrom numba import jit\n\n'}


def _as_symbol(p):
    """Accept SymPy symbols or names as parameters and constants."""
    return p if isinstance(p, sym.Basic) else sym.Symbol(str(p))


def _print_value(value, printer):
    """Source code for the value of a constant."""
    if not isinstance(value, sym.Basic) and hasattr(value, 'item'):
        value = value.item()  # NumPy scalar -> Python number
    if isinstance(value, (int, float, complex)):
        return repr(value)
    return printer.doprint(sym.sympify(value))


def numbafy(expression, parameters=None, constants=None, use_cse=False,
            new_function_name='numbafy_func', jit_options=None, header=True,
            module='math'):
    """Return the source code of a Numba-jitted function for ``expression``.

    Parameters
    ----------
    expression : sympy.Expr or sequence of sympy.Expr
        The expression to convert. A list or tuple of expressions gives a
        function that returns a tuple.
    parameters : sequence of sympy.Symbol or str, optional
        The arguments of the generated function, in order. Symbol names must
        be valid Python identifiers.
    constants : dict, optional
        ``{symbol: value}``; every symbol becomes a local variable assigned
        at the start of the function. Values may be Python or NumPy numbers
        or SymPy expressions of other constants, in any order.
    use_cse : bool, optional
        Apply ``sympy.cse`` (common subexpression elimination) and write each
        subexpression as an intermediate variable. Recommended for large
        expressions.
    new_function_name : str, optional
        Name of the generated function (default ``'numbafy_func'``).
    jit_options : dict, optional
        Keyword arguments for ``numba.jit``, for example
        ``{'cache': True}`` or ``{'fastmath': True}``. With ``None`` the
        function is decorated with a bare ``@jit``.
    header : bool, optional
        Prepend ``import math`` (or ``import numpy``) and ``from numba import
        jit`` so that the returned code is self-contained (default ``True``).
        With ``False`` both names must already exist in the namespace where
        the code is executed.
    module : {'math', 'numpy'}, optional
        Library whose functions appear in the code. ``'math'`` (default)
        gives ``math.sin`` etc.: scalar arguments only, fastest. ``'numpy'``
        gives ``numpy.sin`` etc., so the compiled function also accepts NumPy
        arrays (element-wise). Not every SymPy function has a NumPy
        counterpart that Numba supports.

    Returns
    -------
    str
        Python source code. Execute it with ``exec`` (or use
        :func:`numbafy_function`) to obtain the compiled function.

    Raises
    ------
    ValueError
        If the expression contains a free symbol that is neither a parameter
        nor a constant.
    """
    if module not in _PRINTERS:
        raise ValueError(f"module must be 'math' or 'numpy', not {module!r}")
    printer = _PRINTERS[module]({'fully_qualified_modules': True})

    is_sequence = isinstance(expression, Iterable) and not isinstance(expression, sym.Basic)
    if isinstance(expression, sym.MatrixBase):
        expression, is_sequence = list(expression), True
    expressions = [sym.sympify(e) for e in expression] if is_sequence else [sym.sympify(expression)]

    parameters = [_as_symbol(p) for p in (parameters or ())]
    constants = {_as_symbol(k): v for k, v in (constants or {}).items()}

    free = set().union(*(e.free_symbols for e in expressions))
    for v in constants.values():
        if isinstance(v, sym.Basic):
            free |= v.free_symbols
    unknown = free - set(parameters) - set(constants)
    if unknown:
        names = ', '.join(sorted(str(s) for s in unknown))
        raise ValueError(f'Free symbols that are neither parameters nor constants: {names}')

    lines = []
    order = list(constants)
    edges = [(s, k) for k, v in constants.items() if isinstance(v, sym.Basic)
             for s in v.free_symbols & constants.keys()]
    for k in topological_sort((order, edges), key=order.index):
        lines.append(f'{k} = {_print_value(constants[k], printer)}')

    if use_cse:
        replacements, reduced = sym.cse(expressions)
        for k, v in replacements:
            lines.append(f'{k} = {printer.doprint(v)}')
        results = [printer.doprint(e) for e in reduced]
    else:
        results = [printer.doprint(e) for e in expressions]

    ret = f"({', '.join(results)},)" if is_sequence else results[0]
    lines.append(f'return {ret}')

    if jit_options:
        opts = ', '.join(f'{k}={v!r}' for k, v in jit_options.items())
        decorator = f'@jit({opts})'
    else:
        decorator = '@jit'

    args = ', '.join(str(p) for p in parameters)
    body = '\n'.join('    ' + line for line in lines)
    code = f'{decorator}\ndef {new_function_name}({args}):\n{body}\n'
    return _HEADERS[module] + code if header else code


def numbafy_function(expression, parameters=None, constants=None, use_cse=False,
                     new_function_name='numbafy_func', jit_options=None, module='math'):
    """Return the Numba-jitted function for ``expression``.

    Same arguments as :func:`numbafy`; the generated source code is executed
    in a fresh namespace and the resulting function is returned. Numba
    compiles it on the first call. The source code is available as the
    ``numbafy_source`` attribute of the returned function.
    """
    code = numbafy(expression, parameters=parameters, constants=constants,
                   use_cse=use_cse, new_function_name=new_function_name,
                   jit_options=jit_options, header=True, module=module)
    namespace = {}
    exec(code, namespace)
    func = namespace[new_function_name]
    func.numbafy_source = code
    return func


if __name__ == '__main__':
    a, b, c = sym.symbols('a, b, c')
    f = numbafy_function(c * a**b, parameters=(a, b), constants={c: 1.4}, use_cse=True)
    print(f.numbafy_source)
    print(f(2.0, 3.0))
