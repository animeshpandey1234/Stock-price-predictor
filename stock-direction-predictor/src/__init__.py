"""
src package
===========

Marks the `src/` folder as an importable Python package so notebooks can do:

    from src import data_loader, features, model, utils

The notebooks also insert the project root onto sys.path before importing, so
these modules are found regardless of where Jupyter is launched from.
"""
