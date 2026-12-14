import os, tempfile
# Use an isolated database for the whole test run (set before backend.main is imported)
os.environ["SPP_DB"] = os.path.join(tempfile.mkdtemp(), "test.db")
