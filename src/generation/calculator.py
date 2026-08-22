"""
calculator.py

A safe arithmetic calculator, per section 20 of the project spec.

Why not just use Python's built-in eval()?
    eval("...") runs arbitrary Python, including things that have
    nothing to do with arithmetic (file access, imports, etc). Since
    this expression can come from an LLM-driven agent (Phase 6's
    LangChain agent decides what string to pass in), we don't want to
    trust it blindly. safe_calculate() instead parses the expression
    into a syntax tree with Python's ast module and only evaluates the
    handful of node types arithmetic actually needs (numbers, + - * /
    **, unary +/-). Anything else -- a function call, a name, an
    attribute lookup -- is rejected before it can run.

Section 20 also asks us to keep retrieved information and calculated
information separate rather than asking the LLM to do arithmetic
itself:

    Revenue in 2024: $100B          <- retrieved from the documents
    Revenue in 2025: $120B          <- retrieved from the documents
    Calculated growth: 20%          <- computed here in Python, reliably

calculate_growth_rate() below is that exact formula from section 20,
kept as its own function since "percentage growth between two
retrieved numbers" is by far the most common calculation this project
needs, and it reads more clearly than an inline expression.
"""

import ast
import operator

_ALLOWED_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}

_ALLOWED_UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def safe_calculate(expression: str) -> float:
    """
    Safely evaluate a plain arithmetic expression.

    Supports numbers, + - * / **, unary +/-, and parentheses. Nothing
    else -- no variables, no function calls, no attribute access.

    Args:
        expression: An arithmetic expression as a string, e.g.
            "(120 - 100) / 100" or "391.0 * 1.02".

    Returns:
        The numeric result.

    Raises:
        ValueError: If the expression is empty, not valid arithmetic
            syntax, or uses anything outside the allowed operators
            (e.g. a function call or a variable name).
        ZeroDivisionError: If the expression divides by zero.
    """
    if not expression or not expression.strip():
        raise ValueError("safe_calculate() received an empty expression.")

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as error:
        raise ValueError(f"'{expression}' is not a valid arithmetic expression.") from error

    return _eval_node(tree.body, original_expression=expression)


def _eval_node(node: ast.AST, original_expression: str):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value

    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINARY_OPERATORS:
        left = _eval_node(node.left, original_expression)
        right = _eval_node(node.right, original_expression)
        apply_operator = _ALLOWED_BINARY_OPERATORS[type(node.op)]
        return apply_operator(left, right)

    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY_OPERATORS:
        value = _eval_node(node.operand, original_expression)
        apply_operator = _ALLOWED_UNARY_OPERATORS[type(node.op)]
        return apply_operator(value)

    raise ValueError(
        f"'{original_expression}' uses something other than numbers and "
        f"+ - * / ** operators, which safe_calculate() does not allow."
    )


def calculate_growth_rate(current: float, previous: float) -> float:
    """
    Revenue Growth = (Current - Previous) / Previous

    The exact formula from section 20 of the spec, as its own function
    so "percentage growth between two numbers already pulled from the
    documents" doesn't need to be re-derived as a raw expression every
    time it comes up.

    Args:
        current: The more recent value (e.g. this year's revenue).
        previous: The earlier value (e.g. last year's revenue).

    Returns:
        The growth rate as a decimal fraction (e.g. 0.2 for 20% growth).
        Multiply by 100 to display as a percentage.

    Raises:
        ZeroDivisionError: If previous is 0.
    """
    if previous == 0:
        raise ZeroDivisionError("Cannot calculate growth rate from a previous value of 0.")
    return (current - previous) / previous
