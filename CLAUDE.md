# CLAUDE.md

## Commits

- Break work into logical commits instead of one big commit at the end of a session: one commit
  per self-contained change (a feature, its tests, a fix, a docs update, a dependency change),
  as many as still each hold one coherent change.
- Each commit should pass `make test` on its own where practical, and its message should say
  what changed and why.
- Keep personal corpus content (`corpus/`, except its README) out of commits; it is git-ignored.
