"""Trusted shim executed only inside the CPython WebAssembly instance."""
import ast
import builtins
import json
import math
import sys

class PolicyError(Exception):
    pass


def check(source, signature, imports):
    if not isinstance(source, str) or not source.strip() or len(source.encode()) > 65536 or "```" in source:
        raise ValueError("invalid code-only module")
    tree = ast.parse(source)
    required = ast.parse("def " + signature + ":\n    pass").body[0]
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == required.name]
    if len(functions) != 1 or ast.dump(functions[0].args) != ast.dump(required.args):
        raise PolicyError("public signature changed")
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign)):
            raise PolicyError("unapproved top-level statement")
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            try:
                ast.literal_eval(node.value)
            except (ValueError, TypeError):
                raise PolicyError("only literal top-level constants allowed")
        if isinstance(node, ast.FunctionDef):
            if node.decorator_list or node.returns or any(arg.annotation for arg in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]):
                raise PolicyError("decorators/annotations disallowed")
            for default in [*node.args.defaults, *[d for d in node.args.kw_defaults if d is not None]]:
                try:
                    ast.literal_eval(default)
                except (ValueError, TypeError):
                    raise PolicyError("nonliteral default")
    denied = {"open", "exec", "eval", "compile", "getattr", "setattr", "delattr", "vars", "globals", "locals", "dir", "input", "breakpoint", "help", "print", "exit", "quit", "type", "object", "super"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
            raise PolicyError("attribute mutation disallowed")
        if isinstance(node, (ast.Name, ast.Attribute, ast.arg, ast.FunctionDef)):
            name = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else node.arg if isinstance(node, ast.arg) else node.name
            if name.startswith("_") or name in denied:
                raise PolicyError("forbidden name")
        if isinstance(node, (ast.ClassDef, ast.AsyncFunctionDef, ast.Global, ast.Nonlocal)):
            raise PolicyError("unsupported language capability")
        if isinstance(node, ast.Import):
            if any(a.name not in imports for a in node.names):
                raise PolicyError("forbidden import")
        if isinstance(node, ast.ImportFrom):
            if node.level or node.module not in imports or any(a.name.startswith("_") or a.name == "*" for a in node.names):
                raise PolicyError("forbidden import")
    return tree, required.name


def json_value(value, depth=0):
    if depth > 32:
        raise ValueError("return nesting too deep")
    if type(value) is int and value.bit_length() > 4096:
        # json.dumps refuses ints over sys.get_int_max_str_digits() (4300) digits;
        # treat oversized integers as a candidate's unsupported return value.
        raise ValueError("integer return value too large")
    if value is None or type(value) in (str, int, bool):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if type(value) in (list, tuple):
        return [json_value(v, depth+1) for v in value]
    if type(value) is dict and all(type(k) is str for k in value):
        return {k: json_value(v, depth+1) for k, v in value.items()}
    raise ValueError("unsupported return type")


def main():
    request = json.loads(sys.argv[1])
    results = []
    for test in request["tests"]:
        compiled = False
        try:
            tree, function = check(request["source"], request["signature"], request["imports"])
            code = compile(tree, "<candidate>", "exec")
            compiled = True
            names = ("abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float", "frozenset", "int", "isinstance", "issubclass", "iter", "len", "list", "map", "max", "min", "next", "pow", "range", "reversed", "round", "set", "slice", "sorted", "str", "sum", "tuple", "zip", "Exception", "ValueError", "TypeError", "IndexError", "KeyError", "ZeroDivisionError", "StopIteration")
            safe = {name: getattr(builtins, name) for name in names}
            def importer(name, globals=None, locals=None, fromlist=(), level=0):
                if level or name not in request["imports"]:
                    raise PolicyError("import denied")
                return builtins.__import__(name, globals, locals, fromlist, level)
            safe["__import__"] = importer
            namespace = {"__builtins__": safe}
            exec(code, namespace)
            try:
                value = namespace[function](*test["args"], **test["kwargs"])
                response = {"status": "OK", "compiled": True, "returned": True, "value": json_value(value)}
            except MemoryError:
                response = {"status": "RESOURCE_LIMIT", "compiled": True}
            except Exception:
                response = {"status": "OK", "compiled": True, "returned": False}
        except (SyntaxError, RecursionError):
            response = {"status": "COMPILE_ERROR", "compiled": False}
        except PolicyError:
            response = {"status": "POLICY_VIOLATION", "compiled": compiled}
        except MemoryError:
            response = {"status": "RESOURCE_LIMIT", "compiled": compiled}
        except (ValueError, TypeError):
            response = {"status": "INVALID_OUTPUT", "compiled": compiled}
        response.update(cpu_ms=0, peak_memory_bytes=0)
        results.append(response)
        if response["status"] != "OK":
            break
    sys.stdout.write(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    main()
