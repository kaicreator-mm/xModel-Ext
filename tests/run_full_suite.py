"""Explicitly load every test_*.py with unique module names and helper paths."""
from __future__ import annotations

import argparse
import importlib.util
import sys
import unittest
from pathlib import Path


def discover_suite(root: Path) -> tuple[unittest.TestSuite, int]:
    tests = root / "tests"
    files = sorted(tests.rglob("test_*.py"))
    if not files:
        raise RuntimeError("zero test files discovered")

    sys.path.insert(0, str(root / "src"))
    for directory in sorted({path.parent for path in tests.rglob("*.py")}, reverse=True):
        sys.path.insert(0, str(directory))

    suite = unittest.TestSuite()
    for index, path in enumerate(files):
        module_name = f"xmodel_full_{index}_{path.stem}"
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        module_suite = unittest.defaultTestLoader.loadTestsFromModule(module)
        count = module_suite.countTestCases()
        if count == 0:
            raise RuntimeError(f"zero tests discovered in {path}")
        print(f"DISCOVER {path.relative_to(root).as_posix()} {count}")
        suite.addTests(module_suite)
    return suite, len(files)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    suite, file_count = discover_suite(root)
    print(f"INVENTORY files={file_count} tests={suite.countTestCases()}", flush=True)
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    print(
        f"RESULT run={result.testsRun} failures={len(result.failures)} "
        f"errors={len(result.errors)} skipped={len(result.skipped)}"
    )
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
