"""Guide generation pipeline for the kohstool collection.

The package turns the tool links listed in the kohstool README into AI
generated guide pages, keeps ``data.json`` and the monthly indexes in sync,
and records which links could not be processed.

Modules:

- ``config``    static configuration, vocabulary and filesystem locations
- ``models``    the dataclasses shared across the pipeline
- ``normalize`` tool name, tag, category, platform and URL normalization
- ``markdown``  guide markdown construction, parsing and repair
- ``sources``   page fetching (Jina Reader, origin fallback) and LLM calls
- ``store``     data.json, guide file paths and the guide URL mapping
- ``indexes``   repository README and monthly index generation
- ``pipeline``  orchestration of a run
- ``validate``  verification of the entries produced by a run
"""

__all__ = [
    "config",
    "indexes",
    "markdown",
    "models",
    "normalize",
    "pipeline",
    "sources",
    "store",
    "validate",
]
