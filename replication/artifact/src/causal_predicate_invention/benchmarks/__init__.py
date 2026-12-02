"""Reproducible causal benchmark suite.

The benchmark package deliberately keeps dataset loading, splitting, model
adapters, metrics, and run persistence separate.  That makes the data boundary
auditable and permits every run to be reproduced from its JSON record.
"""

from .datasets import DatasetBundle, DatasetCatalog
from .runner import run_suite

__all__ = ["DatasetBundle", "DatasetCatalog", "run_suite"]
