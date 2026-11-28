"""Standalone sequential rerun/resume entry point (raw Kaggle data required)."""
from pathlib import Path
import subprocess,sys
R=Path(__file__).resolve().parents[1]
def run(name,*args):subprocess.run([sys.executable,str(R/'code'/name),*args],check=True)
run('audit_data.py');run('check_geometry.py');run('official_metric.py');run('diagnose.py');run('train.py');run('infer.py','--device','cpu')
for stage in ['development','benchmark']:run('evaluate.py',stage)
run('refit_if_warranted.py');run('evaluate.py','audit')
run('export_candidates.py');run('paired_annotations.py','prepare');run('paired_annotations.py','evaluate');run('diagnostic_uncertainty.py');run('visualize_development.py');run('test_delta_report.py');run('make_report.py');run('verify_package.py');run('package_results.py')
print('All local experiments and submissions are complete. No Kaggle upload was performed.')
