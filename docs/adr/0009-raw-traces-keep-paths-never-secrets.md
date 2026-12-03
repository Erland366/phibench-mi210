# Raw traces keep internal paths but never secrets

Status: accepted (2026-11-26); amended 2026-12-03: the trace dataset is public

A trace's raw files are kept byte for byte so that they show exactly what the model saw (ADR 0008), and they are
full of internal paths and node names. Those stay. Secrets (tokens, passwords, API keys, a proxy address with
credentials) are never stored: a raw file that holds one has only that secret blanked out, and the record's `scrub`
field says which file and what was changed.

The trace dataset `Erland/rsi-traces` was private to the group when this was decided. Since 2026-12-03 it is public
by the owner's decision (user, 2026-12-03), with the internal paths and node names left in; they were not scrubbed
first. The converter's secret check is therefore the only thing between a raw file and the public, and `upload`
reports the dataset's visibility instead of refusing a public one.

## Considered options

- Scrub paths and node names from every trace before storing it: safer to share, but the raw model calls would no
  longer be what the model saw, which is why they are kept.
- Keep the dataset private, or scrub paths, nodes and accounts before making it public: the owner chose to make it
  public as it is.

## Consequences

- Anything a run writes into its files becomes public once stored, except the secrets the converter refuses. A
  contributor who does not want a path, name or text published must leave that run out.
- The task package is held to the stricter rule as before: `instruction.md` and `environment/` name nothing internal
  (checked by `row.py` and `premerge.py`), because the solver sees them and the task dataset may become public.
