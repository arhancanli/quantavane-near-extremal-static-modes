"""Section 6: numbers of onsets for the charged modes, D = 5. FLOATING POINT, no error bounds; no theorem uses this program. Python 3 with NumPy.

((y-1)(y-c)Q_y)_y+[m-m^2(1-c)y/(y-c)-K^2 y/4]Q = 0, y = r^2, r_+ = 1, c = 1-2d, K^2 = k^2-4m^2 Omega_H^2, Omega_H^2 = c/(1+c). With y = 1+d(cosh eta-1):
Q'' = -coth(eta) Q'-[m-2m^2 y/(1+cosh eta)-K^2 y/4]Q. Regular solution from the horizon to r = 1+16/K (Runge-Kutta); onsets are changes of sign of Q_r+KQ in K, refined twice.
Limits set before the run: two step sizes give the same number and k within 1e-4; the number equals the number of zeros of the regular solution at the smallest K (Theorem 2); published value: 2.673761 for m = 2
at Omega_H r_+ = .66 (arXiv:2211.02672), within 1e-4; all k below sqrt(4m^2 Omega_H^2+4m-1). Control: at Omega_H r_+ = .599 < 3/5, m = 2, there is no onset (Theorem 2(a)); at .62 the regular solution at small K has zeros."""
import numpy as np, sys
def run(d,m,K,H):
    X=1+16/K; eX=np.arccosh((X*X-1)/d+1); n=int(eX.max()/H)+1
    def F(e,Q,P): y=1+d*(np.cosh(e)-1); return P,-P/np.tanh(e)-(m-2*m*m*y/(1+np.cosh(e))-K*K*y/4)*Q
    e=np.full_like(K,1e-3); c0=m-m*m-K*K/4; Q=1-c0*e*e/4; P=-c0*e/2; nod=np.zeros(len(K),int)
    e=np.broadcast_to(np.geomspace(1e-3,1,150)[:,None],(150,len(K))); g=np.linspace(0,1,n+1)[1:,None]*(eX-1)+1; e=np.concatenate([e,g])
    for a,b in zip(e[:-1],e[1:]):
        h=b-a; q1,p1=F(a,Q,P); q2,p2=F(a+h/2,Q+h/2*q1,P+h/2*p1); q3,p3=F(a+h/2,Q+h/2*q2,P+h/2*p2); q4,p4=F(b,Q+h*q3,P+h*p3)
        R=Q+h/6*(q1+2*q2+2*q3+q4); P=P+h/6*(p1+2*p2+2*p3+p4); nod+=(R*Q<0); w=np.hypot(R,P); Q=R/w; P=P/w
    return P*2*X/(d*np.sinh(eX))+K*Q,nod                                                # dQ/dr = Q' 2r/(d sinh eta)
def onsets(d,m,Kmin,H,n=400):
    K=np.geomspace(Kmin,np.sqrt(4*m-1)*1.02,n); z,nod=run(d,m,K,H); j=np.nonzero(z[1:]*z[:-1]<0)[0]; br=[(K[i],K[i+1]) for i in j]; o=[]
    for t in range(2):
        if not br: break
        g=[np.linspace(a,b,11) for a,b in br]; z,_=run(d,m,np.concatenate(g),H); z=z.reshape(-1,11); br=[]; o=[]
        for x,v in zip(g,z): i=int(np.nonzero(v[1:]*v[:-1]<0)[0][0]); br.append((x[i],x[i+1])); o.append((x[i]*v[i+1]-x[i+1]*v[i])/(v[i+1]-v[i]))
    c=1-2*d; return np.sqrt(np.array(o)**2+4*m*m*c/(1+c)),int(nod[0]),np.sqrt(4*m*m*c/(1+c)+4*m-1)
ok=True; rot=lambda w:(1-2*w*w)/(2*(1-w*w))
for m,d,Kmin,name in [(2.,rot(.66),.004,'Omega_H r_+ = .66'),(2.,rot(.66),.0005,'the same, smaller K')]+[(float(m),d,.15,'d = %.0e'%d) for m in (2,3) for d in (1e-2,1e-4,1e-6,1e-8,1e-10)]:
    k,nz,top=onsets(d,m,Kmin,.03); k2,_,_=onsets(d,m,Kmin,.02); g=len(k)==len(k2)==nz and np.allclose(k,k2,atol=1e-4,rtol=0) and k2.max()<top and (name[0]=='d' or abs(k2.max()-2.673761)<1e-4); ok&=bool(g)
    print('m=%g %s: number with K > %g: %d, zeros %d, k r_+ = %s, bound %.5f, extremal limit %.5f %s'%(m,name,Kmin,len(k2),nz,np.round(k2,6).tolist(),top,np.sqrt(2*m*m+4*m-1),'ok' if g else 'CHECK FAILED'),flush=True)
z=[int(run(rot(w),2.,np.array([1e-7]),.02)[1][0]) for w in (.599,.602)]; z2=int(run(rot(.62),2.,np.array([1e-7]),.02)[1][0]); g=z[0]==0 and z2>0; ok&=g
print('CONTROL zeros at K = 1e-7: %d at Omega_H r_+ = .599, %d at .602, %d at .62: %s'%(z[0],z[1],z2,'ok' if g else 'FAILED')); print('RESULT ALL CHECKS PASSED' if ok else 'RESULT FAILED'); sys.exit(0 if ok else 1)
