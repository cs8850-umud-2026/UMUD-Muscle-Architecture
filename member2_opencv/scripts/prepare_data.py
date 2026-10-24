"""Safely expand official download(s), preserving folder names; never executes contents."""
import argparse
from pathlib import Path
import zipfile


def extract(path,dest):
    dest=dest.resolve();dest.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(path) as z:
        for entry in z.infolist():
            target=(dest/entry.filename).resolve()
            if not target.is_relative_to(dest):raise ValueError('Unsafe ZIP path')
            if (entry.external_attr>>16)&0o170000==0o120000:raise ValueError('ZIP symlink rejected')
            if not entry.is_dir() and target.exists():
                if target.stat().st_size!=entry.file_size:raise ValueError(f'Existing file differs: {target}')
                continue
            z.extract(entry,dest)
    print(f'Extracted {path.name} into {dest}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive');p.add_argument('--dest',default='data/raw');args=p.parse_args()
    dest=Path(args.dest);extract(Path(args.archive),dest)
    done=set()
    while True:
        pending=[p for p in dest.rglob('*.zip') if p not in done]
        if not pending:break
        for archive in pending:
            # Kaggle frequently packages each image collection in an inner ZIP.
            extract(archive,archive.parent/archive.stem);done.add(archive)
