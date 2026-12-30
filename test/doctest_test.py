__copyright__ = "Copyright 2016-2018, Netflix, Inc."
__license__ = "Apache, Version 2.0"

"""
Run embedded doctests
"""

import doctest

from sureal.tools import misc, stats


def load_tests(loader, tests, ignore):
    tests.addTests(doctest.DocTestSuite(misc))
    tests.addTests(doctest.DocTestSuite(stats))
    return tests
