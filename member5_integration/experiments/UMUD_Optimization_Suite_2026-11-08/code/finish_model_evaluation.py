"""Wait for this finite local training batch, then run the dependent evaluations."""
import time,subprocess,sys
from common import P
required=[P/f'experiments/{n}/training_summary.json' for n in ['local_aug_boundary','resnet_aug_boundary','deeplab_resnet34']]
start=time.monotonic()
while not all(f.exists() for f in required):
    log=P/'logs/training_suite.log'
    if log.exists() and 'Traceback (most recent call last)' in log.read_text():raise RuntimeError('Training failed; inspect training_suite.log')
    if time.monotonic()-start>3600:raise TimeoutError('Training batch did not complete within one hour')
    time.sleep(10)
for script,args,log in [('infer_suite.py',[],'probability_dev.log'),('evaluate_model_suite.py',[],'model_evaluation.log'),('rank_models.py',[],'model_ranking.log'),('infer_suite.py',['--subset','test'],'probability_test.log'),('run_test_suite.py',['--family','model'],'test_models.log')]:
    print('START',script,args,flush=True)
    with (P/'logs'/log).open('w') as f:subprocess.run([sys.executable,str(P/'code'/script),*args],stdout=f,stderr=subprocess.STDOUT,check=True)
    print('DONE',script,flush=True)
