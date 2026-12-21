"""Inspect the offline pretraining encoder files on an allocated compute node.

Run from the repository root after setup.sh. This reads checkpoints to
identify the files. It neither deserializes weights nor contacts the hub.
"""
import argparse
import os
from pathlib import Path
import sys

if __name__ == '__main__':
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    tests = Path(__file__).resolve().parents[2]
    for path in (tests.parent / 'src', tests, tests / 'experiments'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

from experiments.papers import pretraining_encoders as encoders


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--view', choices=sorted(encoders.LEARNED), action='append',
                        help='Check a specific learned view. Repeat for several views.')
    args = parser.parse_args(argv)
    views = sorted(set(args.view or encoders.LEARNED))
    print(f'Working directory {Path.cwd()}', flush=True)
    verified = 0
    for name in views:
        try:
            source = encoders.Encoder(name)
            revision = (encoders.hub.revision(source.files)
                        if name in encoders.hub.HUB_REPOS else None)
            source.check_files()
        except (OSError, ValueError, RuntimeError, ImportError, AttributeError) as exc:
            print(f'{name} | check required | {exc}', flush=True)
            continue
        verified += 1
        where = f'revision {revision}' if revision else 'local files'
        files = len(source.files)
        print(f'{name} | {files} file{"s" if files != 1 else ""} | {where} | SHA256 {source.digest}', flush=True)
    subject = 'learned view has' if len(views) == 1 else 'learned views have'
    print(f'{verified} of {len(views)} {subject} identifiable encoder files.')
    print('Only selected views are required by a training unit. Earlier feature values still need checking.')
    return int(verified != len(views))


if __name__ == '__main__':
    raise SystemExit(main())
