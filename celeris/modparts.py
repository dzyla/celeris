# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""A module kept in several files that is still ONE module: one namespace, one binding per name.

    # celeris/x.py                                        # celeris/x_a.py (a part)
    from . import modparts                                from . import modparts
    modparts.include(__name__, ("x_a", "x_b"))            modparts.part(__name__, "x")
                                                          from .x_b import helper       # (for readers and linters)

`include` runs the code of each part file in the namespace of the module that calls it, in the order given, as if the
part's text stood at that line. A function of a part therefore has the module's globals: it reads `NAME` where
`x.NAME = v`, `monkeypatch.setattr(x, "NAME", v)`, `vars(x)["NAME"] = v`, a `global NAME` statement of any file and a
`del x.NAME` act - there is no copy that could differ, in one thread or in several. Functions and classes of a part
have `__module__` = the module (pickles, logger names, warning filters and stored qualified names are those of the
module before it was split), `__name__` / `__file__` read in a part are the module's, and a traceback names the part's
file.

A part is not a module of its own. While and after the module is imported, `sys.modules["pkg.x_a"]` is the module
itself, so the imports a part states (`from .x_b import helper`) and an `import pkg.x_a` elsewhere reach the one
namespace. Importing a part before its module is refused (`part`, the first statement of every part file), because it
would run the file a second time as a separate module.

Refused at import (ImportError): a name that two parts bind to different things, or that a part binds over another
thing the module had bound before the include (the same import repeated in several files is the same thing, and fine).

Reloading: `importlib.reload(x)` runs the module and all its parts again, as at a first import (the names the parts
bound last time are dropped first, with values set on them since, so the same refusals apply; a part no longer
included loses its name). A part cannot be reloaded alone (`importlib.reload(sys.modules["pkg.x_a"])` reloads the
whole module). A part that raises leaves the part names as they were before the call, and a reload that failed can be
repeated. `python -m pkg.x` and a multiprocessing spawn of it (`__mp_main__`) run module and parts under that name.

Not covered: importing a part by its own name from another thread while the module is still being imported (the
partial module comes back: import the module, never a part); a module that raises after its include leaves its part
names bound to the failed module until it is imported again; from a zip archive, source lines of a part's functions
(tracebacks, `inspect.getsource`) are read from the module's file (linecache asks the module's loader).

Limit: `inspect.getsource` of a CLASS looks in the file of the class's module, so it does not find a class defined in
a part (functions are found by their code's file; Python 3.13+ would read the class's `__firstlineno__` in the
module's file instead: other lines, no error - pyproject keeps < 3.13). A class whose source is read - a job's
settings class: jobspec reads its field comments - stays in the module's own file. Tested in
tests/test_modparts.py."""
from __future__ import annotations

import sys

# module name -> (the module, its parts, {name: (the part, the object it bound)}); kept by a reload of this file
_included: dict = globals().get("_included", {})
_UNSET = object()
_OWN_DUNDERS = ("__doc__", "__annotations__", "__builtins__")   # (every file's code sets them; __doc__ is put back)


def part(name: str, module: str) -> None:
    """The first statement of a part file: `name` is the `__name__` its code runs under, `module` the last component of
    the module it is a part of. Refuses the import of the part as a module of its own."""
    if name not in ("__main__", "__mp_main__") and name.rpartition(".")[2] != module:
        raise ImportError(f"{name} is a part of the module {module} and not a module of its own: import "
                          f"{name.rpartition('.')[0]}.{module} (celeris/modparts.py)", name=name)


def _code(full: str, path):
    """The code object of the file a module name stands for, by the import system's finders (source, bytecode cache,
    zip), without importing it."""
    for finder in sys.meta_path:
        find = getattr(finder, "find_spec", None)
        spec = find(full, path) if find is not None else None
        if spec is not None and getattr(spec.loader, "get_code", None) is not None:
            code = spec.loader.get_code(full)
            if code is not None:
                return code
    raise ImportError(f"no code found for {full}", name=full)


def include(name: str, parts) -> None:
    """Called once by the module `name` (its `__name__`), after its imports: run the part files `parts` (module names
    in its package, in this order) in its namespace."""
    mod = sys.modules[name]
    ns = vars(mod)
    pkg = ns.get("__package__") or name.rpartition(".")[0]
    package = sys.modules[pkg]
    parts = tuple(parts)
    seen = _included.get(name)
    if seen is not None and seen[0] is not mod:                     # (an earlier import of this name that failed)
        seen = None
    old_parts, owned = (seen[1], seen[2]) if seen is not None else ((), {})
    for k in owned:                                                 # a reload: the parts' names of the last run go
        ns.pop(k, None)                                             # (with any value set on them since), so the parts
                                                                    # run as at a first import
    new, doc, mine = {}, ns.get("__doc__"), []
    try:
        for p in parts:
            full = f"{pkg}.{p}"
            was = sys.modules.get(full)
            if was is not None and was is not mod and getattr(was, "__name__", None) == full:
                raise ImportError(f"{full} was imported as a module of its own before {name}, which it is a part of "
                                  f"(celeris/modparts.py)", name=full)
            code = _code(full, package.__path__)
            before = dict(ns)
            mine.append((full, p, was, getattr(package, p, _UNSET)))
            sys.modules[full] = mod
            setattr(package, p, mod)
            exec(code, ns)
            for k, v in ns.items():
                if before.get(k, _UNSET) is v or k in _OWN_DUNDERS:
                    continue
                first = new.get(k)
                if (first is not None and first[0] != p) or (first is None and k in before):
                    raise ImportError(f"{name}: `{k}` is bound by {p} and, to another thing, by "
                                      f"{first[0] if first else 'the module before its parts'}: one module has one "
                                      f"binding per name (celeris/modparts.py)", name=name)
                new[k] = (p, v)
    except BaseException:
        for full, p, was, had in reversed(mine):                    # (the part names as they were before this call)
            if was is None:
                sys.modules.pop(full, None)
            else:
                sys.modules[full] = was
            if had is _UNSET:
                if getattr(package, p, _UNSET) is mod:
                    delattr(package, p)
            else:
                setattr(package, p, had)
        if seen is None:
            _included.pop(name, None)
        else:                                                       # (a reload that failed: a later one still knows
            _included[name] = (mod, old_parts, {**owned, **new})    # every name a part bound)
        raise
    finally:
        ns["__doc__"] = doc
    for p in old_parts:                                             # (a part the module no longer includes)
        if p not in parts:
            if sys.modules.get(f"{pkg}.{p}") is mod:
                del sys.modules[f"{pkg}.{p}"]
            if getattr(package, p, None) is mod:
                delattr(package, p)
    _included[name] = (mod, parts, new)
