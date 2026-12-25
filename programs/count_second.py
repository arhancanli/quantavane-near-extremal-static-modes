"""Section 6: numbers of onsets for the invariant modes in D = 5, second program. FLOATING POINT, no error bounds; no theorem uses this program. Python 3 with NumPy.

It shares no code and no formulas with count_neutral.py: connection, curvature and the operator nabla^2+2Riem are computed from the structure functions of the frame at each point (derivatives by a complex step),
five regular solutions are integrated outwards to r = 9, and the sign of det(nabla_1 h+k h) is followed in mu = k^2. r_+ = 1, r_-^2 = 1-2d.
Limits set before the run: Ricci below 1e-9; without rotation (d = 1/2) one onset at k r_+ = 1.27 up to .01; two step sizes give the same number. Positions are middle points of a grid with steps of 1 per cent in k.
Control: without the curvature term (nabla^2 h = mu h) there is no onset at d = 1/2."""
import numpy as np, sys, time
eta=np.diag([-1.,1,1,1,1]); n=5; CURV=1.
def geo(et,d):
    y=1+d*(np.cosh(et)-1); r=np.sqrt(y); M=1-d; Ma=1-2*d; a=np.sqrt(Ma/(2*M)); h2=y*(1+Ma/y**2); h=np.sqrt(h2); fl=d*np.sinh(et)/np.sqrt(y)/h     # f=r sqrt W/h, sqrt W=d sinh/y
    Om=2*M*a/(y*h2); OH=2*M*a/(1+Ma); dy=d*np.sinh(et); e1=2/r
    dlr=dy/(2*y); dh2=dy*(1-Ma/y**2); dlh=dh2/(2*h2); dlf=np.cosh(et)/np.sinh(et)-dlr-dlh; dOm=-Om*(dy/y+dh2/h2)
    f=np.zeros((n,n,n),complex)
    def w(p,b,c,v): f[p,b,c]+=v; f[p,c,b]-=v
    w(0,1,0,e1*dlf); w(2,1,2,e1*dlh); w(2,1,0,-h*e1*dOm/fl); w(2,3,4,2*h/y); w(3,1,3,e1*dlr); w(4,1,4,e1*dlr); q=2*(Om-OH)/fl
    w(3,4,2,2/h); w(3,4,0,q); w(4,2,3,2/h); w(4,0,3,q)
    g=eta@f.reshape(n,-1); g=g.reshape(n,n,n); om=.5*(g-g.transpose(1,0,2)-g.transpose(1,2,0)); return f,om,e1
def D0(T,ou):
    out=np.zeros((n,)+T.shape)
    for k in range(T.ndim): out-=np.moveaxis(np.moveaxis(np.tensordot(ou,T,axes=(0,k)),1,0),1,k+1)
    return out
B=np.zeros((5,n,n)); B[0,0,0]=B[1,1,1]=B[2,2,2]=1; B[3,0,2]=B[3,2,0]=1; B[4,3,3]=B[4,4,4]=1
ex=lambda h:np.array([h[0,0],h[1,1],h[2,2],h[0,2],h[3,3]])
def mats(et,d):
    f,om,e1=geo(et+1e-30j,d); dom=(om.imag*1e30)*e1.real; f,om,e1=f.real,om.real,e1.real; ou=np.einsum('ad,dbc->abc',eta,om)
    Rm=np.einsum('abe,ecd->abcd',om,f)+np.einsum('aec,ebd->abcd',om,ou)-np.einsum('aed,ebc->abcd',om,ou); Rm[:,:,1,:]+=dom; Rm[:,:,:,1]-=dom
    ric=abs(np.einsum('ac,abcd->bd',eta,Rm)).max(); Rm=CURV*Rm; G=np.zeros((5,5)); S1=G.copy(); S2=G.copy()
    for j in range(5):
        T=D0(B[j],ou); G[:,j]=ex(T[1]); T[1]=0; S1[:,j]=ex(np.einsum('cd,cdab->ab',eta,D0(T,ou)))+2*ex(np.einsum('acbd,cd->ab',Rm,eta@B[j]@eta))
        T=np.zeros((n,n,n)); T[1]=B[j]; S2[:,j]=ex(np.einsum('cd,cdab->ab',eta,D0(T,ou)))
    return G,S1,S2,e1,ric
def count(d,mu,H,X=9.):
    e0=2e-3; eX=np.arccosh((X*X-1)/d+1); m=int(np.ceil((eX-e0)/H)); H=(eX-e0)/m; k=len(mu); rc=0
    def A(et):
        nonlocal rc
        G,S1,S2,e1,ric=mats(et,d); rc=max(rc,ric); M=np.zeros((k,10,10)); M[:,:5,:5]=-G/e1; M[:,:5,5:]=np.eye(5)/e1; M[:,5:,:5]=-S1/e1+np.eye(5)*(mu/e1)[:,None,None]; M[:,5:,5:]=-S2/e1; return M
    G,_,_,e1,_=mats(e0,d); h=np.array([[-1,1,0,0,0],[0,0,1,0,0],[0,0,0,0,1],[0,0,0,e0,0],[e0*e0,0,0,0,0]],float).T; dh=np.array([[0]*5]*3+[[0,0,0,1,0],[2*e0,0,0,0,0]],float).T
    U=np.vstack([h,e1*dh+G@h]); U,Rr=np.linalg.qr(U); U=np.repeat(U[None],k,0); sg=np.ones(k); M0=A(e0)
    for i in range(m):
        t=e0+i*H; Mh=A(t+H/2); M1=A(t+H); a=M0@U; b=Mh@(U+H/2*a); c=Mh@(U+H/2*b); e=M1@(U+H*c); U=U+H/6*(a+2*b+2*c+e); M0=M1
        if i%10==9 or i==m-1: U,R=np.linalg.qr(U); sg*=np.sign(np.prod(np.diagonal(R,axis1=1,axis2=2),axis=1))
    s=np.sign(np.linalg.det(U[:,5:]+np.sqrt(mu)[:,None,None]*U[:,:5]))*sg; j=np.nonzero(s[1:]*s[:-1]<0)[0]; return len(j),np.sqrt(mu[j]*mu[j+1]),rc
if __name__=='__main__':
    ok=True; mu=np.geomspace(.25,40,240)
    for d,w in ((.5,1),(1e-2,1),(1.8e-3,1),(1.2e-3,3),(1e-3,3),(1e-4,3),(8e-6,5),(1e-6,5)):
        c,z,rc=count(d,mu,.02); c2,z2,_=count(d,mu,.03); g=c==c2==w and rc<1e-9; g&=(d!=.5 or abs(np.sqrt(z[0])-1.27)<.01); ok&=bool(g)
        print('d=%.1e number %d, number found by count_neutral.py %d, k r_+ = %s, Ricci %.0e %s'%(d,c,w,np.round(np.sqrt(z),3).tolist(),rc,'ok' if g else 'CHECK FAILED'),flush=True)
    CURV=0.; c,z,_=count(.5,mu,.02); g=c==0; ok&=g; print('CONTROL without curvature: number %d %s'%(c,'ok' if g else 'FAILED'))
    print('RESULT ALL CHECKS PASSED' if ok else 'RESULT FAILED'); sys.exit(0 if ok else 1)
