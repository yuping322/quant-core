"""Keeps docs/migration/catalog.yaml honest against the real API surface.

Three checks, escalating in what they need to actually run:

  A. Every public function in ``quant_core`` has exactly one catalog entry,
     and the catalog has no entry for a function that no longer exists.
     Always runs; needs nothing but this checkout. This is the check that
     stops the catalog from drifting the way docs/roadmap.md and
     docs/migration/inventory.md already have (docs/migration/plan.md
     section 5, batch B15).

  B. Every catalog entry's ``source`` paths exist in the origin repo. Only
     runs for a source repo whose checkout path is given via an environment
     variable (see ``SOURCE_REPO_ENV`` below); otherwise that repo's entries
     are skipped, not silently passed -- the skip is reported by name so a
     CI job that meant to check this can fail loudly if it forgot to set
     the variable (``--require source``).

  C. Every catalog entry's ``consumers`` list is real: each named consumer
     repo actually imports that function from ``quant_core`` rather than a
     local copy. Only runs for a consumer repo whose checkout path is given
     via an environment variable (see ``CONSUMER_REPO_ENV``); same
     skip-and-report behaviour as B (``--require consumers``).

  D. Every catalog entry names at least one golden anchor, every named
     anchor has a frozen file under ``tests/golden/data/``, every frozen
     file is claimed by some entry, and no frozen value is degenerate (an
     anchor over an all-NaN or all-identical multi-element result freezes
     nothing and cannot detect drift). This is what turns
     docs/versioning.md section 5's "每个公共数值函数至少一个锚点" from a
     promise into a gate. Always runs; needs nothing but this checkout.

  E. The ``golden`` mapping is not merely declared but observed: given the
     coverage map a golden run emits (``QUANT_CORE_GOLDEN_COVERAGE``, see
     tests/golden/_coverage.py), the catalog's api -> anchors mapping must
     equal the one recorded while the tests actually ran. Only runs when
     ``--golden-manifest`` names that file; same skip-and-report behaviour
     as B/C (``--require golden``).

Usage:
    python scripts/check_catalog.py                       # A + D, always
    ANALYSIS_V2_PATH=... python scripts/check_catalog.py   # + B for analysis_v2
    python scripts/check_catalog.py --require source consumers   # fail (not skip)
                                                                  # if B/C can't run
    python scripts/check_catalog.py --golden-manifest cov.json --require golden
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "quant_core"
CATALOG_PATH = ROOT / "docs" / "migration" / "catalog.yaml"
GOLDEN_DATA = ROOT / "tests" / "golden" / "data"

# Golden anchors that deliberately belong to no public function, with why.
# Check D's "every frozen file is claimed" rule would otherwise force either
# a fake catalog entry or the deletion of a useful anchor.
UNOWNED_ANCHORS = {
    "evaluation.normal_cdf": "quant_core.evaluation._stats, a private helper the public "
    "significance functions all route through -- worth freezing on its own, but it is not "
    "part of the public surface check A enumerates",
    "evaluation.normal_ppf": "same as evaluation.normal_cdf",
    "evaluation.t_cdf_df10": "same as evaluation.normal_cdf",
}

# Functions whose output is constant *by definition*, so check D's
# "a constant anchor cannot detect drift" rule does not apply: the constant
# IS the thing being frozen.
CONSTANT_ANCHOR_OK = {
    "portfolio.equal_weight": "equal_weight(n) is 1/n in every slot by construction; a "
    "varying fixture would mean the function is broken",
}

# repo name (as it appears in a catalog entry's `source`/`consumers` list,
# e.g. "analysis_v2/...", consumers: ["short-alpha-admission"]) -> the env
# var pointing at a local checkout of it. Extend this as B16+ batches and
# adoptions add more source/consumer repos.
SOURCE_REPO_ENV = {
    "analysis_v2": "ANALYSIS_V2_PATH",
    "factor-portfolio-engine": "FACTOR_PORTFOLIO_ENGINE_PATH",
}
CONSUMER_REPO_ENV = {
    "short-alpha-admission": "SHORT_ALPHA_ADMISSION_PATH",
    "factor-portfolio-engine": "FACTOR_PORTFOLIO_ENGINE_PATH",
    "investment-platform": "INVESTMENT_PLATFORM_PATH",
    "analysis_v2": "ANALYSIS_V2_PATH",
}


def public_api() -> set[str]:
    """Every public (non-underscore) top-level function in quant_core."""
    names: set[str] = set()
    for path in SRC.rglob("*.py"):
        if path.name.startswith("_") or path.name == "__init__.py":
            continue
        dotted = ".".join(path.relative_to(ROOT / "src").with_suffix("").parts)
        tree = ast.parse(path.read_text())
        for node in tree.body:
            if isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef)
            ) and not node.name.startswith("_"):
                names.add(f"{dotted}.{node.name}")
    return names


def load_catalog() -> list[dict]:
    if not CATALOG_PATH.exists():
        print(f"FAIL: {CATALOG_PATH} does not exist", file=sys.stderr)
        raise SystemExit(1)
    with CATALOG_PATH.open() as f:
        entries = yaml.safe_load(f) or []
    if not isinstance(entries, list):
        print("FAIL: catalog.yaml must be a list of entries", file=sys.stderr)
        raise SystemExit(1)
    return entries


def check_a(entries: list[dict]) -> list[str]:
    errors = []
    code_api = public_api()
    catalog_api = [e["api"] for e in entries]

    seen: set[str] = set()
    for api in catalog_api:
        if api in seen:
            errors.append(f"duplicate catalog entry: {api}")
        seen.add(api)

    missing_from_catalog = code_api - set(catalog_api)
    for api in sorted(missing_from_catalog):
        errors.append(f"public function has no catalog entry: {api}")

    stale_in_catalog = set(catalog_api) - code_api
    for api in sorted(stale_in_catalog):
        errors.append(f"catalog entry has no matching function (renamed/removed?): {api}")

    return errors


def repo_prefix(path: str) -> str:
    """First path segment, e.g. 'analysis_v2/foo/bar.py' -> 'analysis_v2'."""
    return path.split("/", 1)[0]


def check_b(entries: list[dict], require: bool) -> list[str]:
    errors: list[str] = []
    checked_repos: set[str] = set()
    skipped_repos: set[str] = set()

    for e in entries:
        for src in e.get("source", []):
            file_part = src.split("::", 1)[0]  # strip an optional ::symbol suffix
            repo = repo_prefix(file_part)
            env_var = SOURCE_REPO_ENV.get(repo)
            if env_var is None:
                continue  # unknown repo prefix; nothing we can check it against
            repo_root = os.environ.get(env_var)
            if not repo_root:
                skipped_repos.add(repo)
                continue
            checked_repos.add(repo)
            # file_part already includes the repo name as its first segment
            # (e.g. "analysis_v2/analysis_v2/backtesting/metrics.py"); the
            # env var points at the outer checkout root.
            candidate = Path(repo_root) / Path(*Path(file_part).parts[1:])
            if not candidate.exists():
                errors.append(f"{e['api']}: source file not found: {candidate}")

    for repo in sorted(skipped_repos - checked_repos):
        msg = f"check B skipped for repo '{repo}': {SOURCE_REPO_ENV[repo]} not set"
        if require:
            errors.append(msg)
        else:
            print(f"SKIP: {msg}")

    return errors


def _api_imported_in_tree(tree: ast.AST, *, module: str, fn: str) -> bool:
    """True if ``tree`` statically imports or qualifies ``module.fn``."""
    module_aliases: dict[str, str] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.asname or alias.name.split(".")[-1]
                module_aliases[name] = alias.name
                if alias.name == module:
                    return True
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                if alias.name == fn and node.module == module:
                    return True
                if alias.name == "*":
                    return node.module == module or module.startswith(f"{node.module}.")
        elif isinstance(node, ast.Attribute) and node.attr == fn:
            qual = _dotted_name(node.value, module_aliases)
            if qual == module:
                return True
    return False


def _dotted_name(node: ast.AST, aliases: dict[str, str]) -> str | None:
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        base = _dotted_name(node.value, aliases)
        if base is None:
            return None
        return f"{base}.{node.attr}"
    return None


def consumer_actually_imports(repo_root: str, api: str) -> bool:
    module, _, fn = api.rpartition(".")
    for path in Path(repo_root).rglob("*.py"):
        if "/.git/" in str(path) or path.name.startswith("."):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
            tree = ast.parse(text, filename=str(path))
        except (OSError, SyntaxError):
            continue
        if _api_imported_in_tree(tree, module=module, fn=fn):
            return True
    return False


def check_c(entries: list[dict], require: bool) -> list[str]:
    errors: list[str] = []
    checked_repos: set[str] = set()
    skipped_repos: set[str] = set()

    for e in entries:
        for consumer in e.get("consumers", []):
            env_var = CONSUMER_REPO_ENV.get(consumer)
            if env_var is None:
                errors.append(
                    f"{e['api']}: consumer '{consumer}' has no entry in CONSUMER_REPO_ENV"
                )
                continue
            repo_root = os.environ.get(env_var)
            if not repo_root:
                skipped_repos.add(consumer)
                continue
            checked_repos.add(consumer)
            if not consumer_actually_imports(repo_root, e["api"]):
                errors.append(
                    f"{e['api']}: catalog claims '{consumer}' consumes this, "
                    f"but no import of it was found under {repo_root}"
                )

    for repo in sorted(skipped_repos - checked_repos):
        msg = f"check C skipped for repo '{repo}': {CONSUMER_REPO_ENV[repo]} not set"
        if require:
            errors.append(msg)
        else:
            print(f"SKIP: {msg}")

    return errors


def golden_path(anchor: str) -> Path:
    """Same anchor-name -> file mapping tests/golden/_harness.py uses."""
    return GOLDEN_DATA / f"{anchor.replace('.', '/')}.json"


def _frozen_values(record: object) -> list[float] | None:
    """Flatten a frozen golden value to a list of numbers, or ``None`` when
    it is not a numeric payload this check knows how to inspect."""
    if isinstance(record, dict) and record.get("__type__") == "series":
        return list(record["values"])
    if isinstance(record, dict) and record.get("__type__") == "dataframe":
        return [v for row in record["values"] for v in row]
    if isinstance(record, list):
        return record if all(isinstance(v, (int, float, type(None))) for v in record) else None
    return None


def check_d(entries: list[dict]) -> list[str]:
    errors: list[str] = []
    claimed: set[str] = set()

    for e in entries:
        anchors = e.get("golden")
        if not anchors:
            errors.append(
                f"{e['api']}: no golden anchor -- docs/versioning.md section 5 requires at "
                "least one per public numeric function"
            )
            continue
        for anchor in anchors:
            claimed.add(anchor)
            path = golden_path(anchor)
            if not path.exists():
                errors.append(f"{e['api']}: golden anchor {anchor!r} has no file at {path}")
                continue
            values = _frozen_values(json.loads(path.read_text())["value"])
            if values is None or anchor in CONSTANT_ANCHOR_OK:
                continue
            present = [v for v in values if v is not None and not math.isnan(v)]
            if not present:
                errors.append(f"{anchor}: frozen value is entirely NaN -- it cannot detect drift")
            elif len(values) > 1 and len(set(present)) == 1 and len(present) == len(values):
                errors.append(
                    f"{anchor}: every element of the frozen value is {present[0]!r} -- a "
                    "constant anchor cannot detect drift; give the test a fixture that "
                    "actually varies"
                )

    for path in sorted(GOLDEN_DATA.rglob("*.json")):
        anchor = ".".join(path.relative_to(GOLDEN_DATA).with_suffix("").parts)
        if anchor not in claimed and anchor not in UNOWNED_ANCHORS:
            errors.append(
                f"golden file {path} is claimed by no catalog entry -- either add it to "
                "the owning function's `golden:` list or delete the stale file"
            )

    return errors


def check_e(entries: list[dict], manifest_path: str | None, require: bool) -> list[str]:
    if not manifest_path:
        msg = "check E skipped: no --golden-manifest given (run the golden suite with "
        msg += "QUANT_CORE_GOLDEN_COVERAGE set to produce one)"
        if require:
            return [msg]
        print(f"SKIP: {msg}")
        return []

    recorded = json.loads(Path(manifest_path).read_text())
    declared = {e["api"]: sorted(e.get("golden") or []) for e in entries}
    errors: list[str] = []

    for api, anchors in sorted(declared.items()):
        observed = sorted(recorded.get(api, []))
        if observed == anchors:
            continue
        if not observed:
            errors.append(
                f"{api}: catalog claims golden anchors {anchors} but the golden run never "
                "called this function directly before freezing a value"
            )
        else:
            errors.append(f"{api}: catalog golden {anchors} != observed {observed}")

    for api in sorted(set(recorded) - set(declared)):
        errors.append(f"{api}: exercised by a golden test but absent from the catalog")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require",
        nargs="*",
        choices=["source", "consumers", "golden"],
        default=[],
        help="treat a skipped check B ('source'), C ('consumers') or E ('golden') as a "
        "failure instead of a skip -- use this in a CI job that is supposed to have the "
        "relevant repo(s) checked out or the golden manifest available.",
    )
    parser.add_argument(
        "--golden-manifest",
        help="path to the api -> anchors map a golden run writes when "
        "QUANT_CORE_GOLDEN_COVERAGE is set; enables check E.",
    )
    args = parser.parse_args()

    entries = load_catalog()
    errors = check_a(entries)
    errors += check_b(entries, require="source" in args.require)
    errors += check_c(entries, require="consumers" in args.require)
    errors += check_d(entries)
    errors += check_e(entries, args.golden_manifest, require="golden" in args.require)

    if errors:
        print(f"\ncatalog check FAILED ({len(errors)} problem(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"catalog check OK: {len(entries)} entries, {len(public_api())} public functions in sync")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
