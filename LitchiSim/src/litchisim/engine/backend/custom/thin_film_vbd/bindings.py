"""Bind the pinned Newton VBD implementation to task-owned kernels.

Each copied Python function keeps Newton's code and source location, but resolves
the declared kernel names in a private namespace. Neither installed modules nor
other solver instances are modified. Private API changes fail at construction.
"""

from types import CodeType, FunctionType, MethodType

import newton


def _global_names(code):
    names = set(code.co_names)
    for value in code.co_consts:
        if isinstance(value, CodeType):
            names.update(_global_names(value))
    return names


def with_bindings(function, **bindings):
    missing = set(bindings) - _global_names(function.__code__)
    if missing:
        raise RuntimeError(f"Newton {newton.__version__}: {function.__qualname__} no longer uses {sorted(missing)}")
    namespace = dict(function.__globals__, **bindings)
    bound = FunctionType(function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__)
    bound.__annotations__ = function.__annotations__.copy()
    bound.__kwdefaults__ = function.__kwdefaults__
    bound.__qualname__ = function.__qualname__
    bound.__module__ = function.__module__
    return bound


def bind_method(instance, method, **bindings):
    setattr(instance, method.__name__, MethodType(with_bindings(method, **bindings), instance))
