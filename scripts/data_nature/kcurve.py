import numpy as np
from scipy.stats import norm, spearmanr
from scipy.optimize import brentq
z=np.linspace(-10,30,40001); dz=z[1]-z[0]
def pc(d,N=200): return np.sum(norm.pdf(z-d)*norm.cdf(z)**(N-1))*dz
ks=[1,2,3,5,10,20,80]
obs={'m0':[7.9,13.1,17.2,23.0,31.1,37.6,44.8],'m300':[9.5,15.8,20.6,27.3,36.1,43.4,50.9]}
for name,o in obs.items():
    d1=brentq(lambda d: pc(d)-o[0]/100,0,10)
    pred=[100*pc(d1*np.sqrt(k)) for k in ks]
    # implied d' per k from observed
    dk=[brentq(lambda d: pc(d)-v/100,0,25) for v in o]
    # fit d'(k) = d_inf * sqrt(k/(k+k0))? i.e. signal + session-shared noise: 1/d'^2 = a/k + b
    A=np.vstack([1/np.array(ks),np.ones(len(ks))]).T; coef,*_=np.linalg.lstsq(A,1/np.array(dk)**2,rcond=None)
    fit=[100*pc(1/np.sqrt(coef[0]/k+coef[1])) for k in ks]
    print(name,'d1=%.3f'%d1)
    print(' obs  ',o); print(' 1/sqrt(k) pred',np.round(pred,1)); print(" implied d'",np.round(dk,2), " d'/sqrt(k)", np.round(np.array(dk)/np.sqrt(ks),3))
    print(' 2-param fit 1/d^2=a/k+b: a=%.3f b=%.4f -> d_inf=%.2f, k_half(var)=%.1f'%(coef[0],coef[1],1/np.sqrt(coef[1]) if coef[1]>0 else np.inf, coef[0]/coef[1]), np.round(fit,1))
ceil=[14.9,11.3,21.8,22.0,12.5,20.2,21.2,36.8,7.4,32.5]
m4z=[7.71,8.49,9.16,6.67,5.71,9.77,8.37,7.96,5.01,11.36]; m4c=[8.57,9.28,11.41,7.64,8.07,10.96,9.82,10.92,5.58,12.89]
valz=[9.17,9.00,8.97,8.18,5.67,10.52,10.80,10.37,6.48,15.32]
k80=[53.5,45.5,44.3,38.0,44.7,48.5,41.8,36.0,44.5,53.2]
print('spearman ceiling vs M4 test zero',spearmanr(ceil,m4z)); print('vs test cal300',spearmanr(ceil,m4c)); print('vs val zero',spearmanr(ceil,valz)); print('vs k80 zero', spearmanr(ceil,k80))
