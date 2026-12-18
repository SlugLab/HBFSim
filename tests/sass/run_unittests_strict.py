#!/usr/bin/env python3
"""Run a unittest directory and fail when any test is skipped.

ctest runs the SASS recovery tests with every tool given, so a skip there
means a tool or input went missing, not that the test does not apply.
"""

import sys
import unittest


def main():
    if len(sys.argv) != 2:
        sys.exit('usage: run_unittests_strict.py TEST_DIRECTORY')
    suite = unittest.defaultTestLoader.discover(sys.argv[1], top_level_dir=sys.argv[1])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    for test, reason in result.skipped:
        print(f'SKIPPED (not allowed here): {test}: {reason}', file=sys.stderr)
    sys.exit(0 if result.wasSuccessful() and not result.skipped else 1)


if __name__ == '__main__':
    main()
