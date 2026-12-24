"""Runs the tests without pytest:  python tests/run_all.py"""
import importlib
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import conftest  # noqa: E402,F401  (sets the import paths)

failed = 0
for f in sorted(HERE.glob("test_*.py")):
    mod = importlib.import_module(f.stem)
    for name in [n for n in dir(mod) if n.startswith("test_")]:
        fn = getattr(mod, name)
        try:
            if "tmp_path" in fn.__code__.co_varnames[:fn.__code__.co_argcount]:
                with tempfile.TemporaryDirectory() as d:
                    fn(Path(d))
            else:
                fn()
            print("ok     ", f.stem, name, flush=True)
        except Exception as e:
            failed += 1
            print("FAILED ", f.stem, name, type(e).__name__, e, flush=True)
print("failed:", failed)
sys.exit(failed > 0)
