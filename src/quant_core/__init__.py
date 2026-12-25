"""quant_core: stateless quantitative research, factor, risk, and validation primitives.

Importing this package must not pull in optional oracle dependencies
(scipy, statsmodels, TA-Lib) -- see docs/versioning.md and
docs/migration/technical-spec.md section 2.

Every public function enforces explicit financial semantics (no silent
annualization or window defaults), preserves input immutability, supports
Series/DataFrame axis polymorphism where applicable, and is backed by
frozen golden numerical anchors.
"""

from __future__ import annotations

__version__ = "1.0.2"
