import decimal
import fractions
import gzip
import json
import math
import pathlib

import numpy as np
import pytest
import sympy as sym

from numbafy import numbafy, numbafy_function, __version__

HERE = pathlib.Path(__file__).resolve().parent
LARGE_MODEL = HERE.parent / 'examples' / 'large_model.json.gz'


def test_version():
    assert __version__.count('.') == 2


def test_readme_example():
    a, b, c = sym.symbols('a, b, c')
    code = numbafy(expression=c * a**b, parameters=(a, b), constants={c: 1.4}, use_cse=True)
    namespace = {}
    exec(code, namespace)
    assert namespace['numbafy_func'](a=2.0, b=3.0) == pytest.approx(11.2)


def test_numbafy_function():
    a, b, c = sym.symbols('a, b, c')
    f = numbafy_function(c * a**b, parameters=(a, b), constants={c: 1.4}, use_cse=True)
    assert f(2.0, 3.0) == pytest.approx(11.2)
    assert 'def numbafy_func(a, b):' in f.numbafy_source


def test_code_is_self_contained_and_indented():
    x = sym.Symbol('x')
    code = numbafy(sym.sin(x), parameters=[x])
    assert code.startswith('import math\nfrom numba import jit\n\n@jit\ndef numbafy_func(x):\n    return math.sin(x)\n')
    code = numbafy(sym.sin(x), parameters=[x], header=False)
    assert code.startswith('@jit\ndef numbafy_func(x):')


@pytest.mark.parametrize('use_cse', [False, True])
def test_math_functions_match_sympy(use_cse):
    x, y = sym.symbols('x, y')
    expr = (sym.sin(x) * sym.sqrt(y) + sym.Abs(x)**3 + sym.exp(-y) + sym.pi * sym.atan2(y, x)
            + sym.acos(x / 3) + sym.Rational(1, 3) * sym.log(y) + sym.Max(x, y) + sym.sign(x) - sym.E)
    f = numbafy_function(expr, parameters=(x, y), use_cse=use_cse)
    reference = sym.lambdify((x, y), expr, 'math')
    for xv, yv in [(0.3, 2.0), (-1.2, 0.5), (2.5, 7.0)]:
        assert f(xv, yv) == pytest.approx(reference(xv, yv), rel=1e-12)


def test_constants_of_several_kinds():
    x, k, r, n, e, g, q, d = sym.symbols('x, k, r, n, e, g, q, d')
    expr = k * x + r * x**2 + n + e * x**3 + g + q + d
    f = numbafy_function(expr, parameters=[x],
                         constants={k: 1.5, r: sym.Rational(1, 4), n: 2, e: sym.pi / 2, g: np.float64(0.5),
                                    q: fractions.Fraction(1, 8), d: decimal.Decimal('0.25')})
    assert f(2.0) == pytest.approx(1.5 * 2 + 0.25 * 4 + 2 + math.pi / 2 * 8 + 0.5 + 0.125 + 0.25)


def test_constants_may_depend_on_other_constants():
    x, a, b = sym.symbols('x, a, b')
    f = numbafy_function(a * x + b, parameters=[x], constants={b: a + 1, a: 2.0})
    assert f(1.0) == pytest.approx(5.0)


def test_parameters_and_constants_by_name():
    f = numbafy_function(sym.sympify('c * a**b'), parameters=('a', 'b'), constants={'c': 1.4})
    assert f(2.0, 3.0) == pytest.approx(11.2)


def test_custom_function_name_and_jit_options():
    x = sym.Symbol('x')
    code = numbafy(x**2, parameters=[x], new_function_name='square', jit_options={'fastmath': True})
    assert '@jit(fastmath=True)\ndef square(x):' in code
    f = numbafy_function(x**2, parameters=[x], new_function_name='square', jit_options={'fastmath': True})
    assert f(3.0) == pytest.approx(9.0)


def test_sequence_of_expressions_returns_tuple():
    x, y = sym.symbols('x, y')
    f = numbafy_function([x + y, x * y, sym.sin(x)], parameters=(x, y), use_cse=True)
    assert f(2.0, 3.0) == pytest.approx((5.0, 6.0, math.sin(2.0)))
    g = numbafy_function(sym.Matrix([x, y]), parameters=(x, y))
    assert g(1.0, 2.0) == (1.0, 2.0)


def test_cse_intermediate_variables_are_used():
    x = sym.Symbol('x')
    expr = sym.sin(x)**2 + sym.cos(sym.sin(x)) + sym.exp(sym.sin(x))
    code = numbafy(expr, parameters=[x], use_cse=True)
    assert 'x0 = math.sin(x)' in code
    assert code.count('math.sin(') == 1


def test_missing_symbol_raises():
    x, y = sym.symbols('x, y')
    with pytest.raises(ValueError, match='y'):
        numbafy(x + y, parameters=[x])


def test_numpy_module_accepts_arrays():
    x, y = sym.symbols('x, y')
    expr = sym.sin(x) * y + sym.sqrt(y) * sym.exp(-x) + sym.pi
    code = numbafy(expr, parameters=(x, y), module='numpy')
    assert code.startswith('import numpy\nfrom numba import jit\n')
    assert 'numpy.sin(x)' in code and 'math.' not in code
    f = numbafy_function(expr, parameters=(x, y), module='numpy', use_cse=True)
    xv = np.linspace(0, 1, 5)
    assert np.allclose(f(xv, 2.0), np.sin(xv) * 2 + np.sqrt(2) * np.exp(-xv) + np.pi)
    assert f(0.5, 2.0) == pytest.approx(np.sin(0.5) * 2 + np.sqrt(2) * np.exp(-0.5) + np.pi)


def test_unknown_module_raises():
    x = sym.Symbol('x')
    with pytest.raises(ValueError, match='module'):
        numbafy(x, parameters=[x], module='scipy')


def test_large_model():
    with gzip.open(LARGE_MODEL, 'rt') as fh:
        model = json.load(fh)
    symbols = {name: sym.Symbol(name) for name in model['parameters'] + list(model['constants'])}
    expression = sym.parse_expr(model['expression'], local_dict=symbols)
    parameters = [symbols[name] for name in model['parameters']]
    constants = {symbols[name]: value for name, value in model['constants'].items()}
    assert sym.count_ops(expression) > 200_000

    f = numbafy_function(expression, parameters=parameters, constants=constants, use_cse=True)
    args = [1.0] * len(parameters)
    assert f(*args) == pytest.approx(-15898.5045995663, rel=1e-9)
    # A second, differently scaled point, checked against SymPy's own evaluation of the
    # reduced (CSE) form so that the reference is affordable.
    args = [0.3, 0.1, -0.2, 0.5, 0.7, -0.1, 0.2, 0.4]
    reduced = sym.cse(expression)
    values = dict(zip(parameters, args))
    values.update(constants)
    for name, sub in reduced[0]:
        values[name] = sub.xreplace(values).evalf()
    reference = float(reduced[1][0].xreplace(values).evalf())
    assert f(*args) == pytest.approx(reference, rel=1e-8)
