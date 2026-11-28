"""Audit ruler arithmetic and sensitivity without changing physical tick units."""
from common import *
def main():
    out=[];rs=json.loads((P/'baseline_0.73796/calibration_final.json').read_text())
    for r in rs:
        pts=np.asarray(r['tick_points']);step=r['tick_spacing_px'];idx=np.rint((pts-pts[0])/step);fit=np.polyfit(idx,pts,1);spacing=float(fit[0]);scale=r['mm_per_pixel'];unit=scale*step
        refit_scale=unit/spacing;residual=float(np.max(abs(np.polyval(fit,idx)-pts)))
        out.append({'image_id':r['image_id'],'method':r['method'],'mm_per_pixel':scale,'visible_ticks':len(pts),'tick_unit_mm_implied':unit,'max_grid_residual_px':residual,'refit_scale':refit_scale,'relative_change':refit_scale/scale-1,'unit_evidence':r['unit_evidence'],'uses_donor_signature':'equivalent' in r['method'],'host_convention_only':'bottom' in r['method']})
    writecsv(P/'reports/calibration_audit.csv',out)
    dump(P/'reports/calibration_summary.json',{'n':len(rs),'max_refit_relative_change':max(abs(r['relative_change']) for r in out),'max_grid_residual_px':max(r['max_grid_residual_px'] for r in out),'donor_signature_images':[r['image_id'] for r in out if r['uses_donor_signature']],'host_convention_images':sum(r['host_convention_only'] for r in out),'decision':'Retain original A scales. Numerical refitting is not independent evidence of tick units or zero/end-point correctness. No verified calibration correction found.','unresolved':'Physical accuracy and isotropic-pixel assumption cannot be proven from arithmetic alone; donor and cropped-ruler assumptions retained.'})
if __name__=='__main__':main()
