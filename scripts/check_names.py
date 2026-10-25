#!/usr/bin/env python
"""Every name a module uses must be defined somewhere in it.

ast.parse only proves a file is syntactically valid. While patching the generator I
deleted turn_needs_redo() with an index-based slice; the file still parsed and the whole
test suite still passed, because nothing resolved the name. The call site would have
raised NameError at the first generated turn, after the model had been loaded onto eight
GPUs. This closes that gap without needing a GPU or a third-party linter.
"""
import ast, builtins, sys, os


def check(path):
    tree = ast.parse(open(path, encoding="utf-8").read(), path)
    defined = set(dir(builtins)) | {"__name__", "__file__", "__doc__"}
    # every binding anywhere in the file: imports, assignments, defs, args, comprehensions
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(n.name)
            for a in getattr(n.args, "args", []) + getattr(n.args, "posonlyargs", []) \
                     + getattr(n.args, "kwonlyargs", []):
                defined.add(a.arg)
            if getattr(n.args, "vararg", None):
                defined.add(n.args.vararg.arg)
            if getattr(n.args, "kwarg", None):
                defined.add(n.args.kwarg.arg)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                defined.add((a.asname or a.name).split(".")[0])
        elif isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            defined.add(n.id)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            defined.add(n.name)
        elif isinstance(n, ast.Global):
            defined.update(n.names)
    used = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
            used.setdefault(n.id, n.lineno)
    missing = sorted((ln, nm) for nm, ln in used.items() if nm not in defined)
    for ln, nm in missing:
        print(f"{path}:{ln}: undefined name {nm!r}")
    return len(missing)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    files = sys.argv[1:] or [os.path.join(here, f) for f in
                             ("run_dialogue_generation.py", "qc_dialogues.py",
                              "ask_vocab.py", "speech_time.py")]
    bad = sum(check(f) for f in files if os.path.exists(f))
    print("no undefined names" if not bad else f"{bad} undefined name(s)")
    sys.exit(1 if bad else 0)
