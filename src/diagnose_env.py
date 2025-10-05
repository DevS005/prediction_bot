"""Diagnostic helper: prints environment and attempts to import numpy.
Run with: python -u src\diagnose_env.py
"""
import os
import sys
import importlib.util
import traceback

def main():
    print("cwd:", os.getcwd())
    print("python executable:", sys.executable)
    print("PYTHONPATH:", os.environ.get('PYTHONPATH'))
    print("--- sys.path ---")
    for p in sys.path:
        print(p)
    print("--- end sys.path ---")
    print("cwd files:")
    try:
        for f in os.listdir('.'):
            print('  ', f)
    except Exception as e:
        print('  could not list cwd:', e)

    spec = importlib.util.find_spec('numpy')
    print('importlib.util.find_spec("numpy") ->', spec)

    try:
        import numpy
        print('numpy imported OK, file =', getattr(numpy, '__file__', 'n/a'))
    except Exception:
        print('FAILED importing numpy, traceback:')
        traceback.print_exc()

if __name__ == '__main__':
    main()
