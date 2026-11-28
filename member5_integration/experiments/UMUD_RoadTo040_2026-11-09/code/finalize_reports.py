"""Re-export/report from locked parameters. Does not re-select thresholds or read audit to tune."""
from pathlib import Path
import json,subprocess,sys,hashlib
R=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(n,*args):print('FINALIZE',n,flush=True);subprocess.run([sys.executable,str(R/'code'/n),*args],check=True)
prior={c['file']:c['sha256'] for c in json.loads((R/'submissions/candidates.json').read_text())}
run('export_candidates.py')
assert all(sha(R/'submissions'/f)==h for f,h in prior.items()),'Previously exported candidates must remain identical'
(R/'reports/catalog_completeness_change.json').write_text(json.dumps({'previous_candidates_unchanged':True,'addition':'Standard ResNet34 and fixed-pair alternative exported from already locked pre-audit ranking entries','no_parameter_or_ranking_changes':True},indent=2))
run('paired_annotations.py','evaluate');run('diagnostic_uncertainty.py');run('visualize_development.py');run('test_delta_report.py');run('make_report.py');run('verify_package.py')
(R/'reports/pipeline_complete.json').write_text(json.dumps({'finished':True,'submitted':False,'recovery':'Report text formatting fixed; standard ResNet comparison export added; previously exported CSV hashes unchanged, all postprocessing revalidated'},indent=2))
print('PIPELINE_COMPLETE',flush=True)
