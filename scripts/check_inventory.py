"""Verify retained export hashes and optionally restore private inputs or kernels."""
import argparse
import csv
from pathlib import Path
from zipfile import ZipFile
from check_repository import ROOT, RUNTIME, sha_file, sha_stream

EXPORT = ROOT / 'docs/original_exports/all_retained_data'

def verify_inventory(runtime=RUNTIME, unpack=False, review=None):
    with (EXPORT / 'DATA_INVENTORY.csv').open(newline='') as fh:
        rows = list(csv.DictReader(fh))
    count = 0
    for row in rows:
        rel = Path(row['path'])
        expected = row['sha256']
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError(rel)
        if rel.parts[0] == RUNTIME.name:
            dest = runtime.joinpath(*rel.parts[1:])
        elif rel.name == 'READ_ME_FIRST.md':
            dest = EXPORT / rel
        elif rel.name == 'requirements.txt':
            dest = ROOT / rel
        else:
            dest = ROOT / 'docs' / rel
        raw = 'raw' in rel.parts
        kernel = dest.suffix == '.pkl'
        if raw and not review and not dest.exists():
            continue
        if kernel or (raw and review):
            archive = review if raw else dest.with_suffix('.pkl.zip')
            member = 'Market_Execution_Complete_Review_Package/' + rel.as_posix() if raw else dest.name
            with ZipFile(archive) as z:
                with z.open(member) as f:
                    if sha_stream(f) != expected:
                        raise ValueError(f'Archive mismatch: {rel}')
                if (raw or unpack) and not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with dest.open('xb') as f:
                        f.write(z.read(member))
            if kernel and not dest.exists():
                count += 1
                continue
        if sha_file(dest) != expected:
            raise ValueError(f'File mismatch: {dest}')
        count += 1
    return count

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unpack', action='store_true', help='Restore all four kernel files')
    parser.add_argument('--review', type=Path, help='Restore private raw inputs from the original review ZIP')
    args = parser.parse_args()
    print(f'Checked {verify_inventory(unpack=args.unpack, review=args.review)} of 89 paths (80 public + 9 private).')
