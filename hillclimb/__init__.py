"""PACA Autonomous Hill-Climbing & Verification Engine.

Provides:
- `codec_interface`: Uniform CLI adapter for PACA prototypes and external baselines.
- `verify`: Strict SHA-256 round-trip, edge-case, fuzz, and corruption oracle.
- `pareto`: MAP-Elites + 3D Pareto frontier archive, hypervolume, and overfitting detection.
- `runner`: End-to-end CLI for registering, verifying, benchmarking, and recording experiments.
"""

__version__ = "0.1.0"
