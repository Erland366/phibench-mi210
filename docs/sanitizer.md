# Sanitizer: masking personal and machine details in trace datasets

Status: design, not built yet (2026-12-07). The standardization step (turning other people's datasets into our
record format) is designed separately; the sanitizer runs after it, on data that is already in our format.

## Why

We combine trace datasets from several people (our own `Erland/rsi-traces`, and others such as Zhonghang's prima.cpp
Codex sessions). Their files are full of home folders, machine names, addresses and account names. Each contributor
cleans these in their own way, and the result cannot be trusted or compared. Zhonghang's dataset, for example,
replaces some home folders with a made-up path: a session on a Mac reads `/home/user/Desktop/...` in one place and
`/Users/mac/...` in another, and nobody can tell which path is real, which was rewritten, or which was missed. A
made-up path also teaches a model facts that never happened, such as a `/home/user` folder on a Mac.

So our sanitizer masks visibly: what was removed is replaced by a token that says so, and nothing is replaced by
something that looks real.

## Rules

1. **A visible mask, never a stand-in.** A masked value becomes `[REDACTED:<kind>]`, for example
   `/Users/zhonghang/Desktop/prima.cpp` becomes `[REDACTED:home]/Desktop/prima.cpp`. The rest of the text stays, so it
   still reads naturally.
2. **One token per kind, the same every time.** The kinds are `home` (a home folder), `host` (a machine name), `ip`
   (an address), `account` (a user, organization or account name), `email`, and `secret`. There is no numbering
   (`home1`, `home2`): numbers would tell how many people or machines there were, and add little.
3. **Known stand-ins count as values to mask.** A dataset that was already cleaned with made-up values (such as
   `/home/user` and `/Users/mac` in Zhonghang's) lists them, and they are masked like real ones, so every home folder
   ends up the same way.
4. **Everything is covered.** Every text field of every message (`content`, `reasoning`, `tool_calls` arguments,
   `extra`), `record.json`, `prompt.txt`, and the side files (patches, diffs, logs, join tables). A value left in one
   place and masked in another is the failure this design exists to prevent.
5. **Secrets are masked and the record says so.** As in our converter (ADR 0009), a token, password, API key or a
   proxy address with credentials is blanked to `[REDACTED:secret]` and listed. Placeholders that only look like
   secrets (such as `hf_abcdefgh...` in a test) are listed for a person to confirm, not silently passed.
6. **Loopback stays.** `127.0.0.1`, `localhost` and `::1` name no machine and are kept, so commands still make sense.

## What it gets

- The dataset folder, never edited: the sanitizer writes a new folder.
- A **sanitize sheet** per source: the exact values to mask, by kind (the contributor's user names, home folders,
  machine names, account names, known stand-ins), plus patterns for addresses and emails. The sheet holds the real
  values, so it stays local and git ignores it, like `specs/local-roots.json`; the repository keeps an example with
  made-up values.

## What it gives

- The sanitized copy.
- In each `record.json`, a `sanitized` field: the sheet's name (not its values), the date, and for each file and
  kind how many values were masked.
- A report for the whole dataset: counts per kind and per source, the secret-like placeholders to confirm, and the
  check below.

## The check

After masking, the sanitizer searches the new copy again for every value in the sheet and every pattern. Any hit
means a value was missed, and the run fails, naming the file and the place. A dataset is not combined until this
check passes. Running the sanitizer twice gives the same result as running it once.

## Known costs

- A masked path inside code, a diff or a shell command no longer works: a patch that names `[REDACTED:home]/...` will
  not apply as it is. That is acceptable for reading and training, and the record says which files were masked.
- A message whose length or exact bytes mattered (a checksum of the original, a byte offset) no longer matches after
  masking; the sanitized copy gets new checksums, and the record keeps the source's checksums for reference.

## Decisions (user, 2026-12-07)

- **Our own traces are sanitized too.** `Erland/rsi-traces` goes through the same sanitizer as everyone else's data
  when the datasets are combined, with its own sanitize sheet (our home folders, node names such as `auh7-...`, the
  cluster accounts, and the folders behind `$RESULTS` and `$WORK`). This changes ADR 0009, which kept paths and node names in our
  traces: when the sanitizer is built, ADR 0009 is amended and the combined dataset no longer holds them.
- **Repository and organization names are masked**, as `account`: `github.com/Erland366/phibench-mi210` becomes
  `github.com/[REDACTED:account]/phibench-mi210`. The repository name itself stays, so it still says which project it
  was.
- **Private addresses are masked** like public ones, as `ip`: `10.x.x.x`, `172.16-31.x.x`, `192.168.x.x`, and IPv6
  addresses. Only loopback stays (rule 6).
