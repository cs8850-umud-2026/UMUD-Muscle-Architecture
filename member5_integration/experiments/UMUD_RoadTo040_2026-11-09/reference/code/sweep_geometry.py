"""Geometry-only comparison on public measurements; candidate constants fixed upfront.
These 35 images are development diagnostics, not an untouched holdout.
"""
from openpyxl import load_workbook
from common import *
from geometry_suite import from_masks
CONFIGS={
 'A_spatial3':{},'median':{'aggregation':'median'},'weighted_median':{'aggregation':'weighted_median'},'trimmed_mean':{'aggregation':'trimmed_mean'},'weighted_mean':{'aggregation':'weighted_mean'},'consensus_angle':{'aggregation':'consensus'},
 'median_adjacent':{'aggregation':'median','intervening_weight':2.4},'median_no_adjacency':{'aggregation':'median','intervening_weight':0},'median_fascicle_priority':{'aggregation':'median','fasc_weight':2.4},'median_shallow_prior':{'aggregation':'median','shallow_prior':True},
 'median_ROI':{'aggregation':'median','roi':True},'A_ROI':{'roi':True},'median_quadratic':{'aggregation':'median','curve':True},'A_quadratic':{'curve':True},'median_no_inner_refit':{'aggregation':'median','no_refine':True},
 'weighted_median_ROI':{'aggregation':'weighted_median','roi':True},'weighted_median_adjacent':{'aggregation':'weighted_median','intervening_weight':2.4},'trimmed_mean_ROI':{'aggregation':'trimmed_mean','roi':True},
}
def expert_rows():
    it=iter(load_workbook(BENCH/'Results_benchmark_architecture_v0.1.0.xlsx',data_only=True).active.values);headers=next(it);return [dict(zip(headers,row)) for row in it]
def targets(row):return {k:float(np.mean([row[f'R{i}_{s}'] for i in range(1,8) if isinstance(row[f'R{i}_{s}'],(int,float))])) for k,s in [('pa_deg','PA'),('fl_mm','FL'),('mt_mm','MT')]}
def values(r,scale):return {'pa_deg':r.get('pa_image_deg'),'fl_mm':None if r.get('fl_px') is None else r['fl_px']*scale,'mt_mm':None if r.get('mt_column_inner_px') is None else r['mt_column_inner_px']*scale}
def bounded(v):return {k:None if x is None or not np.isfinite(x) or x<=0 else float(np.clip(x,*{'pa_deg':(5,45),'fl_mm':(30,200),'mt_mm':(10,50)}[k])) for k,x in v.items()}
def main():
    dump(P/'experiments/geometry_plan.json',CONFIGS);result=[];raw=[]
    for name,cfg in CONFIGS.items():
        for row in expert_rows():
            n=row['ImageID'];data=np.load(P/'external_benchmark/predictions'/(n+'.npz'));a=gray(BENCH/(n+'.tif'));scale=10/row['Scale_pixel_per_cm'];r=from_masks(data['apo'],data['tam'],scale,cfg,a);source='tam'
            if r['pa_image_deg'] is None:
                alt=from_masks(data['apo'],data['local_fasc'],scale,cfg,a)
                if alt['pa_image_deg'] is not None:r=alt;source='local_backup'
            v=bounded(values(r,scale));truth=targets(row);result.append({'variant':name,'image_id':n,'source':source,**v,**{'true_'+k:x for k,x in truth.items()}});raw.append({'variant':name,'image_id':n,**r})
        print(name,flush=True)
    writecsv(P/'experiments/geometry_measurements.csv',result);dump(P/'experiments/geometry_details.json',raw)
if __name__=='__main__':main()
