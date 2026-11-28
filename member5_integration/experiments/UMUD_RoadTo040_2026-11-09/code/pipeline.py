"""Wait for serial GPU training, infer finished models on CPU, then finish local evaluation.
This is one finite experiment pipeline, not a scheduled/background recurring job.
"""
from pathlib import Path
import subprocess,sys,time,json
R=Path(__file__).resolve().parents[1];specs=json.loads((R/'experiments/plan.json').read_text())['models']
def run(script,*args):
    print('RUN',script,args,flush=True);subprocess.run([sys.executable,str(R/'code'/script),*args],check=True)
for s in specs:
    summary=R/'experiments'/s['name']/'summary.json'
    while not summary.exists():time.sleep(15)
    run('infer.py','--models',s['name'],'--device','cpu')
# Reference CPU inference may have completed earlier; cached outputs make this idempotent.
run('infer.py','--models','tam_frozen,tam_half_bce','--device','cpu')
for stage in ['development','benchmark']:run('evaluate.py',stage)
run('refit_if_warranted.py')
run('evaluate.py','audit')
run('export_candidates.py')
run('paired_annotations.py','prepare')
run('paired_annotations.py','evaluate')
run('diagnostic_uncertainty.py');run('visualize_development.py');run('test_delta_report.py')
run('make_report.py')
run('verify_package.py')
(R/'reports/pipeline_complete.json').write_text(json.dumps({'finished':True,'submitted':False}))
print('PIPELINE_COMPLETE',flush=True)
