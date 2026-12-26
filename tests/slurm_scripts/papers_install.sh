#!/usr/bin/env bash
# Bootstrap from the requested commit, even when ARC has the older installer.
set -o pipefail
if [[ $# != 3 || "$1" != --install || ! "$2" =~ ^[0-9a-f]{40}$ ]]; then
    echo 'Stopped | Expected --install COMMIT RUN' >&2
    exit 1
fi
git merge-base --is-ancestor "$2" FETCH_HEAD || {
    echo 'Stopped | Check the fetched branch and requested revision' >&2
    exit 1
}
git show "$2:tests/slurm_scripts/papers_install.py" | python3 -I -B - "$@"
