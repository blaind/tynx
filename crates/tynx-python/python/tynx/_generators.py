"""Gradient-mode guards for generator functions."""

import functools
import sys
from collections.abc import Callable, Generator
from typing import Any

from ._tynx import no_grad


def no_grad_generator(
    function: Callable[..., Generator[Any, Any, Any]],
) -> Callable[..., Generator[Any, Any, Any]]:
    """Wrap a generator function so its body runs without gradients each time it resumes."""

    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Generator[Any, Any, Any]:
        generator = function(*args, **kwargs)
        try:
            with no_grad():
                response = generator.send(None)
            while True:
                try:
                    request = yield response
                except GeneratorExit:
                    with no_grad():
                        generator.close()
                    raise
                except BaseException:
                    with no_grad():
                        response = generator.throw(*sys.exc_info()[:2])
                else:
                    with no_grad():
                        response = generator.send(request)
        except StopIteration as stop:
            return stop.value

    return wrapper
