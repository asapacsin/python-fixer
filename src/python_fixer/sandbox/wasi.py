"""Local capability-limited CPython in Wasmtime; no Docker, host exec or sockets.

Each suite gets a fresh WebAssembly instance. Only a pinned, read-only Python
standard library is preopened. Expected outputs stay in the trusted gateway.
Candidate execution never happens in the host interpreter.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import threading
import tempfile
import time

from python_fixer.common import digest, text_digest
from .policy import SandboxUnavailable

ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class WasiPolicy:
    runtime_dir: str
    wall_seconds: float = 5
    cpu_seconds: int = 2
    memory_mib: int = 256
    output_bytes: int = 65536
    imports: tuple = ("math", "collections", "itertools", "functools", "heapq", "bisect", "re", "string")

    def __post_init__(self):
        if not (0 < self.wall_seconds <= 60 and 0 < self.cpu_seconds <= 30
                and 32 <= self.memory_mib <= 256 and 1024 <= self.output_bytes <= 65536):
            raise ValueError("invalid WASI resource policy")

    @property
    def lock(self):
        return json.loads((ROOT / "configs/wasi-runtime.lock.json").read_text())

    @property
    def image(self):
        return "python-wasi@sha256:" + digest(self.lock)

    @property
    def sha256(self):
        code = {n: text_digest(Path(__file__).with_name(n).read_text())
                for n in ("wasi.py", "child_wasi.py", "gateway.py")}
        return digest({"version": "python-wasi-v1", "runtime": self.lock,
                       "limits": {k: v for k, v in self.__dict__.items() if k != "runtime_dir"},
                       "runner_code": code})


class WasiSandbox:
    def __init__(self, policy: WasiPolicy):
        self.policy = policy
        self._threads = threading.local()
        self._verified = False
        self._verify_lock = threading.Lock()

    def available(self):
        self._verify_runtime()
        import wasmtime
        # Compile the interpreter now, before any candidate is scored. The gateway
        # starts a candidate's wall clock before calling invoke_suite, so a lazy
        # first compile (about 2 s alone, about 8 s on 4 threads) used to land in
        # the 5 s budget and score correct references as TIMEOUT.
        self._compiled(wasmtime)

    def _verify_runtime(self):
        with self._verify_lock:
            if self._verified:
                return
            root = Path(self.policy.runtime_dir)
            sys.path.insert(0, str(root / "site-packages")) if str(root / "site-packages") not in sys.path else None
            try:
                import wasmtime
                lock = self.policy.lock
                if importlib.metadata.version("wasmtime") != lock["wasmtime_version"]:
                    raise ValueError("Wasmtime version differs from the runtime lock")
                for rel, expected in lock["files"].items():
                    p = root / "python" / rel
                    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
                        raise ValueError(f"WASI runtime hash mismatch: {rel}")
                # The only preopen must contain exactly the hash-locked stdlib files.
                actual = {str(p.relative_to(root / 'python')).replace('\\', '/')
                          for p in (root / 'python/usr/local').rglob('*') if p.is_file()}
                expected = {p for p in lock['files'] if p.startswith('usr/local/')}
                if actual != expected or any(p.is_symlink() for p in (root / 'python').rglob('*')):
                    raise ValueError('unexpected files or symlinks in WASI stdlib')
                self._verified = True
            except (OSError, ImportError, ValueError) as exc:
                raise SandboxUnavailable(str(exc)) from exc

    def _compiled(self, w):
        # Compile the hash-locked interpreter once per sandbox; each thread gets its
        # own Engine (epoch interruption is engine-wide, so engines are not shared)
        # and deserializes these bytes, which this process produced itself.
        with self._verify_lock:
            if getattr(self, "_module_bytes", None) is None:
                engine = w.Engine(self._engine_config(w))
                path = str(Path(self.policy.runtime_dir) / "python/bin/python-3.12.0.wasm")
                self._module_bytes = w.Module.from_file(engine, path).serialize()
            return self._module_bytes

    @staticmethod
    def _engine_config(w):
        cfg = w.Config()
        cfg.epoch_interruption = True
        cfg.wasm_threads = False
        return cfg

    def _runtime(self):
        self.available()
        if not hasattr(self._threads, "runtime"):
            import wasmtime as w
            engine = w.Engine(self._engine_config(w))
            module = w.Module.deserialize(engine, self._compiled(w))
            linker = w.Linker(engine)
            linker.define_wasi()
            self._threads.runtime = w, engine, module, linker
        return self._threads.runtime

    def run_program(self, program: str, argument: str = "", *, wall_seconds=None, cpu_seconds=None) -> dict:
        """Trusted operator programs only; the candidate path uses child_wasi.py."""
        w, engine, module, linker = self._runtime()
        p = self.policy
        temporary = tempfile.TemporaryDirectory(prefix="pf-wasi-io-")
        output_path, error_path = (Path(temporary.name) / n for n in ("stdout", "stderr"))
        output_path.touch()
        error_path.touch()
        overflow = [False]
        store = w.Store(engine)
        store.set_limits(memory_size=p.memory_mib * 1024 * 1024, memories=1, instances=1)
        store.set_epoch_deadline(1)
        wasi = w.WasiConfig()
        wasi.argv = ["python", "-I", "-B", "-c", program, argument]
        wasi.preopen_dir(str(Path(p.runtime_dir) / "python/usr/local"), "/usr/local", False)
        # No inherited environment, stdin, host descriptors, network or other directories.
        # Native file sinks avoid Python callbacks on Wasmtime's async shutdown threads.
        # These files are never preopened to the guest; only stdout/stderr are supplied.
        wasi.stdout_file, wasi.stderr_file = str(output_path), str(error_path)
        store.set_wasi(wasi)
        started = time.monotonic()
        cpu_started = time.thread_time()
        clock = (time.pthread_getcpuclockid(threading.get_ident())
                 if hasattr(time, 'pthread_getcpuclockid') else None)
        stop = threading.Event()
        timed_out = [False]
        wall = min(p.wall_seconds, wall_seconds or p.wall_seconds)
        cpu = min(p.cpu_seconds, cpu_seconds or p.cpu_seconds)
        # Windows has no pthread CPU clock. A tighter wall bound also bounds CPU.
        if clock is None:
            wall = min(wall, cpu)
        def monitor():
            while not stop.wait(0.01):
                if (time.monotonic() - started > wall or
                        (clock is not None and time.clock_gettime(clock) - cpu_started > cpu)):
                    timed_out[0] = True
                    engine.increment_epoch()
                    return
                if output_path.stat().st_size + error_path.stat().st_size > p.output_bytes:
                    overflow[0] = True
                if overflow[0]:
                    engine.increment_epoch()
                    return
        watcher = threading.Thread(target=monitor, daemon=True)
        watcher.start()
        status = "OK"
        diagnostic = ""
        try:
            linker.instantiate(store, module).exports(store)["_start"](store)
        except w.ExitTrap as exc:
            if exc.code != 0:
                status, diagnostic = "INTERNAL_ERROR", str(exc)
        except w.Trap as exc:
            status = "TIMEOUT" if timed_out[0] else "RESOURCE_LIMIT"
            diagnostic = str(exc)
        except w.WasmtimeError as exc:
            status, diagnostic = "INTERNAL_ERROR", str(exc)
        finally:
            stop.set()
            watcher.join()
            cpu_ms = int((time.thread_time() - cpu_started) * 1000)
            store.close()
        if output_path.stat().st_size + error_path.stat().st_size > p.output_bytes:
            overflow[0] = True
        with output_path.open("rb") as f:
            output = f.read(p.output_bytes)
        with error_path.open("rb") as f:
            error = f.read(max(0, p.output_bytes - len(output)))
        temporary.cleanup()
        if overflow[0]:
            status = "RESOURCE_LIMIT"
        if timed_out[0]:
            status = "TIMEOUT"
        return {"status": status, "stdout": bytes(output), "stderr": bytes(error),
                "cpu_ms": cpu_ms, "wall_ms": int((time.monotonic() - started) * 1000),
                "diagnostic": diagnostic}

    def invoke_suite(self, source: str, signature: str, tests: list[dict]) -> list[dict]:
        request = {"source": source, "signature": signature, "imports": self.policy.imports, "tests": tests}
        raw = json.dumps(request, ensure_ascii=True)
        if len(raw.encode()) > 131072:
            return [{"status": "INVALID_OUTPUT", "compiled": False}]
        result = self.run_program(Path(__file__).with_name("child_wasi.py").read_text(), raw)
        if result["status"] != "OK":
            if result["status"] == "INTERNAL_ERROR":
                raise SandboxUnavailable(result["diagnostic"] or result["stderr"].decode(errors='replace'))
            return [{"status": result["status"], "compiled": False, "cpu_ms": result["cpu_ms"], "peak_memory_bytes": 0}]
        try:
            data = json.loads(result["stdout"])
            if not isinstance(data, list) or not data:
                raise ValueError("invalid WASI result")
            data[0]["cpu_ms"] = result["cpu_ms"]
            for record in data[1:]:
                record["cpu_ms"] = 0
            return data
        except (ValueError, KeyError, TypeError) as exc:
            raise SandboxUnavailable("WASI worker did not return valid results") from exc

    def invoke(self, source, signature, test, **kwargs):
        return self.invoke_suite(source, signature, [test])[0]
