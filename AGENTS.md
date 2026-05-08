# Agent Coding Guidance

## Project Style

- Use Python 3.12+ and the existing `src/` package layout.
- Follow the repo Ruff configuration, including line length 88.
- Prefer small modules, explicit helper functions, and narrow public APIs.
- Keep `patch.daspy` namespace methods thin, documented, and DASCore-oriented.
- Public code requires complete type hints and NumPy-style docstrings with
  examples.

## Development Workflow

- Use red/green TDD for behavior changes:
  1. Write or update a failing test first.
  2. Implement the smallest change that passes.
  3. Refactor only after the test is green.
- Implement one DASPy namespace functionality at a time for review.
- Do not bundle unrelated wrappers, refactors, formatting churn, or docs edits.
- Aim for 100% test coverage for new and changed behavior.

## Quality Checks

- Run Ruff before handoff.
- Run the ty type checker before handoff.
- Run pytest for the focused tests touched by the change.
- Treat coverage gaps in new or changed behavior as blockers.
- Do not add or change coverage tooling/config unless explicitly requested.

## DASCore/DASPy Rules

- Use UniDAS as the primary conversion boundary between DASCore and DASPy.
- Preserve DASCore semantics: never mutate the input `Patch`.
- Only expose DASPy functionality that DASCore does not already provide.
- Validate required dimensions before converting to DASPy.
- Preserve the original DASCore dimension order when returning patches.

## Testing Expectations

- Use pytest.
- Test namespace registration when namespace behavior changes.
- Test non-mutation, dimension-order preservation, and unsupported dimensions.
- Add method-specific tests with small synthetic patches.
- Keep expensive DASPy algorithms isolated or marked.

## Documentation Expectations

- Treat `docs/daspy_namespace_plan.md` as the implementation roadmap.
- Update docs only when public behavior changes.
