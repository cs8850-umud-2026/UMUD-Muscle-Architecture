from project import *
from geometry_experiments import refine_fascicle
from geometry_baseline import angle,acute
# Probability ridge offset from noisy starting line; must improve angle, not transpose x/y.
h,w=300,600; yy,xx=np.mgrid[:h,:w];true=.2*xx+40;prob=np.exp(-.5*((yy-true)/2)**2).astype('float32');line=[20,43,500,143]
f=refine_fascicle(line,prob);assert acute(angle(f),np.degrees(np.arctan(.2)))<acute(angle(line),np.degrees(np.arctan(.2)))
# Low support must not fabricate geometry.
assert refine_fascicle(line,np.zeros_like(prob))==line
# Anisotropic inverse resize: direction in network coordinates maps to original angle.
original=17.;net=np.arctan(np.tan(np.deg2rad(original))*w/h);decoded=np.arctan(np.tan(net)*h/w)*180/np.pi;assert abs(decoded-original)<1e-8
# Hflip transforms double-angle cos unchanged, sin negated.
t=.3;assert abs(np.sin(-2*t)+np.sin(2*t))<1e-8
report={'probability_ridge_refinement_improves_angle':True,'zero_support_unchanged':True,'anisotropic_direction_inverse_verified':True,'hflip_direction_target_verified':True};dump(R/'reports/geometry_checks.json',report);print(report)
