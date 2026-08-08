"""
Init file for partitioners modules.

Author: Matteo Caligiuri
"""

from .dirichlet import DirichletPartitioner
from .partitioner import Partitioner

__all__ = ["Partitioner", "DirichletPartitioner"]
