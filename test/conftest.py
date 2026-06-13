# Tests load modules via importlib.util.spec_from_file_location.
#
# mihir_test.py and ref_test.py are scratch/reference scripts (no test functions)
# that import packages/modules no longer present (layout.base, bezier). They are
# excluded from collection so `pytest test/` runs clean.
collect_ignore = ["mihir_test.py", "ref_test.py"]
