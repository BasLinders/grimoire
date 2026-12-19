# Changelog fragments

Every pull request with a change a user of Grimoire can see adds one file here. At release time
`python tools/changelog.py build <version>` turns the fragments into the release section of
`CHANGELOG.md`, deletes them and sets the version. The release notes are written as the work
lands, not reconstructed from the commit log afterwards.

"Users" means anyone who trains, fine-tunes, chats with or exports a Grimoire model: the CLIs, the
UIs, `agents.json`, checkpoint and config formats, the `scripts/` pipeline and the Python API.

## One fragment per change

- **Name:** `<slug>.<kind>.md`, e.g. `knn-gate-fitting.added.md`. The slug is lowercase letters,
  digits and hyphens. Name it for the change, not the branch.
- **Kind**, in the order a release lists them:

  | Kind | Use for |
  |---|---|
  | `breaking` | a checkpoint, tokenizer, config or `agents.json` format that no longer loads; a CLI flag or public name removed or renamed (major release only) |
  | `removed` | something taken out that was deprecated before |
  | `model` | a new production checkpoint in `agents.json`: what it replaces, the measured deltas against the previous one and their noise band (roadmap §3), the baseline file once A1 exists |
  | `changed` | different output or behaviour for the same call or command, e.g. a new default, a moved script |
  | `deprecated` | still works, will go in the next major release |
  | `added` | a new option, flag, script, module or feature |
  | `fixed` | a bug fix |

- **Content:** the first line is `# <title>`, a short phrase that starts in lowercase. The release
  section renders it as `### Added: <title>`. Below it, the text for users: what changed, who is
  affected and what to do (a new flag's name, a command to re-run). Headings inside the body start
  at `####`.
- Claims follow the numbers: a fragment that says something got better names what was measured.
  Internal changes (tests, CI, refactors) need no fragment.

## Checks

- `python tools/changelog.py check` validates every fragment; `tests/test_changelog.py` runs it.
- On every pull request, CI checks that the title is a conventional title
  (`<type>(<scope>): <summary>`) and that the pull request adds or changes a fragment. Titles of
  type `docs`, `refactor`, `test`, `ci`, `build`, `chore` or `style` need no fragment (add one
  anyway when users should hear about it). A `!` before the colon marks a breaking change and
  always needs one.

## Releasing

1. `python tools/changelog.py build 3.1.0` (the date defaults to today; `--date` overrides it).
   It refuses a version that is not above the current one.
2. Add a summary paragraph under the new heading if the release needs one.
3. Open the pull request as `chore(release): 3.1.0`; add the roadmap's progress-log row.
4. After merging, tag `v3.1.0` and publish the GitHub release with the section's text.
