# GitHub and Overleaf update workflow

GitHub tracks code, research notes, and the manuscript snapshot. Overleaf is the collaborative manuscript editor. Pull remote edits before making local manuscript changes; never force-overwrite an unreviewed edit.

## Start a session

1. Run `git status` and preserve any local changes.
2. Run `git pull --ff-only` when the working tree is clean.
3. From `paper/`, run `olcli diff --exit-code` to inspect remote drift. Exit 1 means differences; exit 2 means a failure.
4. If Overleaf changed, reconcile those edits before editing or pushing. Use a temporary pull directory for comparison when both sides changed.

## Publish a manuscript update

1. Review manuscript and bibliography changes locally.
2. From `paper/`, run `olcli push --dry-run`, then `olcli push` after checking remote drift.
3. Run `olcli compile`, and optionally `olcli pdf -o main.pdf`.
4. Confirm `olcli diff --exit-code` is clean, then commit the matching manuscript and push to GitHub.

## Restore the Overleaf link on another machine

Authenticate with `olcli` outside the repository. The project ID is `6aca307b83c2fdefd7a61ae4`. Pull it into a temporary directory and reconcile its manuscript with `paper/`. Local `.olcli*` metadata and `.olauth` credentials are ignored by Git. Never put session cookies or cloud credentials in tracked files.

## Shared infrastructure

The execution harness will initially live in `counterexample-search-rl`. The transfer study should use a pinned commit/version once an interface exists, rather than maintain a silently divergent copy. No shared package has been implemented yet.

## Research integrity

Do not turn hypotheses into findings without experiment evidence. Keep the two papers' contributions distinct. Do not publish the private repositories, enable public Overleaf sharing, or submit manuscripts as part of routine synchronization.
