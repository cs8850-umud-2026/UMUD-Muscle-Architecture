"""Replay archived numerical features without changing frozen experiment artifacts."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile

P = Path(__file__).resolve().parent

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    with tempfile.TemporaryDirectory(prefix='umud-feature-replay-') as tmp:
        target = Path(tmp) / 'UMUD_Final_Round_2026-11-13'
        shutil.copytree(P / 'experiments' / target.name, target)
        for command in ([sys.executable, str(target / 'code/check_methods.py')],
                        [sys.executable, str(target / 'code/run_round.py'), 'replay']):
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(result.stdout + result.stderr)
        pairs = [
            ('submission_01_prior_threshold015_free.csv', 'threshold015_free_0.50739.csv'),
            ('submission_02_prior_threshold015_locked.csv', 'threshold015_locked_BEST_PUBLIC_0.49749.csv'),
        ]
        verified = []
        for output, frozen in pairs:
            a, b = target / 'submissions' / output, P / 'submissions' / frozen
            assert digest(a) == digest(b), f'Export mismatch: {frozen}'
            verified.append({'file': frozen, 'sha256': digest(b), 'exact_match': True})
        report = {'analytic_geometry_checks': 'passed', 'benchmark_images': 34, 'test_images': 309,
                  'selected_csvs': verified,
                  'scope': 'Saved-feature replay only; no training, image inference, or Kaggle submission.'}
        print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
