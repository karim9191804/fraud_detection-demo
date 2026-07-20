"""fraud_demo -- standalone, fully self-contained demonstration package.

Everything under this package is written specifically for this public
repository. It does not import from, load data from, or otherwise depend on
the private production implementation, its trained models, its
configuration, or any external service (Kafka, Redis, Ollama, Docker).

See settings.py for the illustrative-parameters disclaimer.
"""

from __future__ import annotations

__all__ = ["__version__"]
__version__ = "0.1.0-demo"
