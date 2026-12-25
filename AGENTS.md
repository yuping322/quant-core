# Repository Guidance

## Scope

This repository is a stateless quantitative computation library. Add reusable functions, immutable configuration/result objects, and thin callable algorithm classes only.

## Hard boundaries

- No network, database, filesystem, environment-variable, scheduler, broker, or UI behavior.
- No strategy admission, approval, lifecycle, production configuration, or account policy.
- No hidden clock, random seed, cache, registry, singleton, or mutable module state.
- State-transition utilities must receive state explicitly and return new state.
- Prefer a function over an Engine, Manager, Service, Workflow, or Framework abstraction.

## Development

- Keep dependencies minimal and dependencies between modules acyclic.
- Document input shape, units, missing-value behavior, and numerical assumptions.
- Add unit, property, and differential tests for financial calculations.
- Do not migrate old modules wholesale; extract the smallest independently useful calculation.

## Maintenance / Bug-Only Freeze (v1.0.2+)

- `quant-core` is **feature-frozen (Bug-only maintenance mode)** as the shared mathematical base layer.
- Only bug fixes, numerical/OOM hardening, and compatibility fixes are permitted.
- Do not add new domain logic, strategy rules, or speculative abstractions.
- Downstream consumers pin tagged releases (e.g. `v1.0.2`); every change must keep `ruff check`, `ruff format --check`, `mypy`, `scripts/check_docs.py`, `scripts/check_catalog.py`, `scripts/check_api_snapshot.py`, and tests green.
