"""Independent NumPy implementation of organizer UMUD_score v9 formula.
Source viewed 2026-11-09: https://www.kaggle.com/code/paulritsche/umud-score
Kernel version 307798454; image-level evaluation; PA/FL/MT tolerances 6/12/3.
Local ground truth is a public diagnostic expert mean, NOT hidden Kaggle ground truth.
"""
import numpy as np
TOLERANCES=np.array([6.,12.,3.])
def score_errors(errors):
    e=np.asarray(errors,dtype=float)
    if e.ndim!=2 or e.shape[1]!=3 or not len(e) or not np.isfinite(e).all():raise ValueError('Expected finite Nx3 errors')
    primary=float(np.mean(np.abs(e).mean(0)/TOLERANCES))
    secondary=float(np.mean(np.median(np.abs(e),axis=0)/TOLERANCES))
    tertiary=float(np.mean(np.sqrt(np.mean(e**2,axis=0))/TOLERANCES))
    return primary+1e-6*secondary+1e-9*tertiary

if __name__=='__main__':
    assert score_errors(np.zeros((2,3)))==0.
    assert np.isclose(score_errors([[6,12,3]]),1+1e-6+1e-9,atol=1e-12)
    assert np.isclose(score_errors([[6,0,0]]),(1+1e-6+1e-9)/3,atol=1e-12)
    assert np.isclose(score_errors([[-6,-12,-3]]),score_errors([[6,12,3]]),atol=1e-12)
    print('Official formula sanity checks passed.')
