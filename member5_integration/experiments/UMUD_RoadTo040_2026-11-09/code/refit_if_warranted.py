"""Pre-audit conditional final refit. Never selects parameters using audit labels."""
from project import *
from train import cached,Data,lossfn
from torch.utils.data import DataLoader,WeightedRandomSampler
from collections import Counter
import random,time,subprocess

def main():
    path=R/'reports/refit_decision.json'
    if path.exists():
        decision=json.loads(path.read_text())
        if decision.get('status')=='skipped':return
        if decision.get('status')=='complete':
            policy_path=R/'experiments/policies_locked_before_audit.json';policies=json.loads(policy_path.read_text());names={p['name'] for p in policies};policies.extend(p for p in decision['new_policies'] if p['name'] not in names);dump(policy_path,policies)
            subprocess.run([sys.executable,str(R/'code/evaluate.py'),'benchmark'],check=True);return
    ranking=json.loads((R/'experiments/measurement_selection_locked.json').read_text());policies=json.loads((R/'experiments/policies_locked_before_audit.json').read_text());pd={p['name']:p for p in policies};newnames={s['name'] for s in PLAN['models']};candidates=[r for r in ranking if r['policy'] in pd and len(pd[r['policy']]['components'])==1 and pd[r['policy']]['components'][0][0] in newnames];best=candidates[0];base=next(r for r in ranking if r['policy']=='reference_0.51346');gain=1-best['balanced_diagnostic_objective']/base['balanced_diagnostic_objective'];decision={'criterion':'newly trained single-model balanced diagnostic gain >=2%, decided before audit','local_gain':gain,'parent':best,'audit_used':False}
    if gain<.02:
        dump(path,{**decision,'status':'skipped','reason':'No new single-model candidate passed predeclared improvement gate.'});print('REFIT_SKIPPED gain',gain,flush=True);return
    assert not (R/'reports/audit_selection_lock.json').exists(),'Refit must be decided before audit'
    dump(path,{**decision,'status':'running'});p=pd[best['policy']];parentname,tta,_=p['components'][0];spec=next(s.copy() for s in PLAN['models'] if s['name']==parentname);name=parentname+'_refit900';spec.update(name=name,epochs=10,seed=2026);out=R/'experiments'/name;out.mkdir(exist_ok=True)
    random.seed(2026);np.random.seed(2026);torch.manual_seed(2026);torch.set_num_threads(4);cv2.setNumThreads(2);x,y,d=cached();rs=rows(R/'manifests/fascicle_split.csv');ids=[i for i,r in enumerate(rs) if r['phase']!='audit'];assert len(ids)==900;freq=Counter(rs[i]['pixel_hash'] for i in ids);sampler=WeightedRandomSampler([1/freq[rs[i]['pixel_hash']] for i in ids],len(ids),replacement=True) if spec.get('sampler') else None;loader=DataLoader(Data(x,y,d,ids,True,spec),batch_size=4,shuffle=sampler is None,sampler=sampler);m=checkpoint_model(spec).to(DEVICE);ck=torch.load(R/'checkpoints'/(parentname+'.pt'),map_location='cpu',weights_only=True);m.load_state_dict(ck['model_state_dict']);opt=torch.optim.AdamW(m.parameters(),lr=5e-5,weight_decay=1e-4);hist=[];start=time.monotonic()
    for epoch in range(1,11):
        m.train();losses=[];t=time.monotonic()
        for a,b,c in loader:
            a=a.to(DEVICE);b=b.to(DEVICE);c=c.to(DEVICE);opt.zero_grad(set_to_none=True);loss=lossfn(m(a),b,c,spec['enhanced']);assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();losses.append(loss.item())
        hist.append(dict(epoch=epoch,train_loss=float(np.mean(losses)),seconds=time.monotonic()-t));writecsv(out/'history.csv',hist);print('REFIT',name,hist[-1],flush=True)
    cp=R/'checkpoints'/(name+'.pt');torch.save({'model_state_dict':{k:v.detach().cpu() for k,v in m.state_dict().items()},'spec':spec,'epoch':10,'parent_checkpoint_sha256':sha(R/'checkpoints'/(parentname+'.pt')),'input_size':512,'training_ids':[rs[i]['filename'] for i in ids],'audit_excluded':True},cp);dump(out/'summary.json',dict(spec=spec,actual_epochs=10,seconds=time.monotonic()-start,checkpoint_sha256=sha(cp),validation_selection='none; fixed last epoch, parent threshold inherited'))
    dump(R/'experiments/extra_models.json',[spec]);del m,opt,x,y,d;torch.mps.empty_cache() if DEVICE=='mps' else None
    subprocess.run([sys.executable,str(R/'code/infer.py'),'--models',name,'--device','cpu'],check=True)
    policies.extend([{'name':name,'components':[[name,tta,1.]],'threshold':p['threshold'],'development':'NOT retuned; parent threshold inherited after train+dev refit'},{'name':name+'_blend50','components':[['tam_frozen',False,.5],[name,tta,.5]],'threshold':p['threshold'],'development':'Fixed blend and inherited threshold; no audit tuning'}]);dump(R/'experiments/policies_locked_before_audit.json',policies)
    subprocess.run([sys.executable,str(R/'code/evaluate.py'),'benchmark'],check=True);dump(path,{**decision,'status':'complete','refit_name':name,'training_count':900,'audit_count':145,'threshold_inherited':p['threshold'],'epochs':10,'new_policies':policies[-2:]})
if __name__=='__main__':main()
