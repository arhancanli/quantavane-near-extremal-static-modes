"""Theorem 2: the equation of the charged modes, exactly modulo a prime. Python 3, no other library.

String over the hole in D = 5 with equal spins: e0 = f dt, e1 = dr/sqrt F, e2 = h(sigma_3/2-Om dt), e3 = (r/2)sigma_1, e4 = (r/2)sigma_2, d sigma_1 = sigma_2 sigma_3 and cyclic;
r_+ = 1, y = r^2, F = (y-1)(y-c)/y^2, H = (y^2+c)/y^2, f^2 = F/H, h^2 = y H, Om = A/(y^2+c), A^2 = c(1+c).
Mode: h = Q(r) exp(-i om t) (e3+i e4)^2 times the function of highest weight j on the sphere S^3, m = j+2.
TEST 1: (nabla^2+2 Riem) h = X h with X Q = (4/y) d/dy((y-1)(y-c) Q_y)+[(H/F)(om-2m Om)^2-4m^2/(yH)+4m/y] Q. All components, all functions on S^3 of spin j, from the structure constants alone.
   So the wave exp(ikz) h solves the linearised Einstein equation of the string if X = k^2. This is equation (4.6) of arXiv:2211.02672. Also Ricci = 0, trace h = 0, divergence h = 0.
TEST 2: at om = 2m Om(1) and K^2 = k^2-4m^2 Om(1)^2: (y/4)(X Q-k^2 Q) = ((y-1)(y-c)Q_y)_y+[m-m^2(1-c)y/(y-c)-K^2 y/4] Q.
Random numbers modulo a prime of 61 bits, 10 points for each of m = 2, 5/2, 3, 7/2. A false identity between the rational functions in question passes one point with probability below 1e-15.
Controls: m+1 in place of m in TEST 1, and lowest weight in place of highest weight, must fail at every point."""
import random, sys
def isprime(n):
    d,s=n-1,0
    while d%2==0: d//=2; s+=1
    for a in (2,3,5,7,11,13,17,19,23,29,31,37):
        x=pow(a,d,n)
        if x in (1,n-1): continue
        for _ in range(s-1):
            x=x*x%n
            if x==n-1: break
        else: return False
    return True
p=2**60+1
while p%8!=1 or not isprime(p): p+=2
rnd=random.Random(2026); r=lambda:rnd.randrange(2,p); inv=lambda x:pow(x%p,p-2,p)
def sqrt(a):
    """square root modulo p (Tonelli and Shanks) or None"""
    a%=p
    if pow(a,(p-1)//2,p)!=1: return None
    q,s=p-1,0
    while q%2==0: q//=2; s+=1
    z=next(z for z in range(2,200) if pow(z,(p-1)//2,p)==p-1); m,c,t,x=s,pow(z,q,p),pow(a,q,p),pow(a,(q+1)//2,p)
    while t!=1:
        i,u=0,t
        while u!=1: u=u*u%p; i+=1
        b=pow(c,1<<(m-i-1),p); m,c,t,x=i,b*b%p,t*b*b%p,x*b%p
    return x
I=sqrt(-1); half=inv(2); n=5; eta=[-1,1,1,1,1]; K=4                                    # power series in y with K terms
def mul(a,b): return [sum(a[i]*b[k-i] for i in range(k+1))%p for k in range(K)]
def add(*v): return [sum(x)%p for x in zip(*v)]
def sc(c,a): return [c*x%p for x in a]
def div(a,b):
    q=[]; b0=inv(b[0])
    for k in range(K): q.append((a[k]-sum(q[i]*b[k-i] for i in range(k)))*b0%p)
    return q
def root(a):
    s=sqrt(a[0])
    if s is None: return None
    o=[s]; h=inv(2*s)
    for k in range(1,K): o.append((a[k]-sum(o[i]*o[k-i] for i in range(1,k)))*h%p)
    return o
def der(a): return [(k+1)*a[k+1]%p for k in range(K-1)]+[0]
def con(c): return [c%p]+[0]*(K-1)
def point(two_j,lowest=False):
    dim=two_j+1; j=two_j*half%p; m=(j+2)%p
    while True:
        y0,c=r(),r(); y=[y0,1]+[0]*(K-2); D=mul(add(y,con(-1)),add(y,con(-c))); u=add(mul(y,y),con(c)); A=sqrt(c*(1+c)); s=root(sc(4,div(D,y))); h=root(div(u,y)); f=root(div(D,u)); rr=root(y)   # s: e1 = s d/dy
        if None not in (A,s,h,f,rr): break
    Om=div(con(A),u); om=r(); e1=lambda a:mul(s,der(a)); lg=lambda a:div(e1(a),a)
    # de^a = sum C[a,b,c] e^b e^c (b<c)
    C={(0,1,0):lg(f),(2,1,2):lg(h),(3,1,3):lg(rr),(4,1,4):lg(rr),(2,1,0):sc(-1,div(mul(h,e1(Om)),f)),(2,3,4):sc(2,div(h,y))}; w=sc(2,div(Om,f)); v=div(con(2),h)
    # d sigma_1 = sigma_2 sigma_3, sigma_3 = 2(e2/h+Om e0/f)
    C[3,4,2]=v; C[3,4,0]=w; C[4,2,3]=v; C[4,0,3]=w
    cc={}                                                                              # c[a,b,c] = g([E_b,E_c],E_a)
    for (a,b,d),x in C.items(): cc[a,b,d]=sc(-eta[a],x); cc[a,d,b]=sc(eta[a],x)
    Z=con(0); g=lambda a,b,d:cc.get((a,b,d),Z); om_={}                                 # nabla_{E_c} E_b = om_[a,b,c] E_a
    for a in range(n):
        for b in range(n):
            for d in range(n):
                x=sc(eta[a]*half,add(g(a,d,b),sc(-1,g(d,b,a)),g(b,a,d)))
                if any(x): om_[a,b,d]=x
    # action of the frame on functions of spin j: X_i = i J_i, basis v_0 (highest weight), ...; time dependence exp(-i om t)
    Jm=[[int(a==b+1) for b in range(dim)] for a in range(dim)]; Jp=[[b*(two_j-b+1) if a==b-1 else 0 for b in range(dim)] for a in range(dim)]; J3=[[(j-a)%p if a==b else 0 for b in range(dim)] for a in range(dim)]
    X1=[[I*(Jp[a][b]+Jm[a][b])*half%p for b in range(dim)] for a in range(dim)]; X2=[[(Jp[a][b]-Jm[a][b])*half%p for b in range(dim)] for a in range(dim)]; X3=[[I*J3[a][b]%p for b in range(dim)] for a in range(dim)]
    act=lambda M,c,V:[add(*[sc(M[a][b],mul(c,V[b])) for b in range(dim)]) for a in range(dim)]; fi=div(con(1),f); ri=div(con(2),rr)
    def E(a,V):
        if a==0: return [add(P,sc(-I*om,mul(fi,V[b]))) for b,P in enumerate(act(X3,mul(sc(2,Om),fi),V))]
        if a==1: return [e1(x) for x in V]
        return act({2:X3,3:X1,4:X2}[a],v if a==2 else ri,V)
    by={}
    for (a,b,d),x in om_.items(): by.setdefault(a,[]).append((b,d,x))
    def nab(T):
        o={}
        def put(ix,V): o[ix]=[add(P,q) for P,q in zip(o[ix],V)] if ix in o else V
        for ix,V in T.items():
            for d in range(n): put((d,)+ix,E(d,V))
            for q in range(len(ix)):
                for b,d,x in by.get(ix[q],()): put((d,)+ix[:q]+(b,)+ix[q+1:],[sc(-1,mul(x,P)) for P in V])
        return o
    Q=[r() for _ in range(K)]; hw=dim-1 if lowest else 0; one=[Q if b==hw else Z for b in range(dim)]; tm=lambda c,V:[sc(c,x) for x in V]; H={(3,3):one,(3,4):tm(I,one),(4,3):tm(I,one),(4,4):tm(-1,one)}
    T1=nab(H); T2=nab(T1); out={}
    R={}                                                                               # R^a_{b c d}
    o3=lambda a,b,d:om_.get((a,b,d),Z)
    for a in range(n):
        for b in range(n):
            for c1 in range(n):
                for d in range(n):
                    x=add(e1(o3(a,b,d)) if c1==1 else Z,sc(-1,e1(o3(a,b,c1))) if d==1 else Z,*[add(mul(o3(a,e,c1),o3(e,b,d)),sc(-1,mul(o3(a,e,d),o3(e,b,c1))),sc(-eta[e],mul(o3(a,b,e),g(e,c1,d)))) for e in range(n)])
                    if x[0]: R[a,b,c1,d]=x[0]
    ric=all(sum(R.get((a,b,a,d),0) for a in range(n))%p==0 for b in range(n) for d in range(n))
    for (c1,d,a,b),V in T2.items():
        if c1==d: out[a,b]=[(P+eta[d]*q[0])%p for P,q in zip(out.get((a,b),[0]*dim),V)]
    for (a,c1,b,d),x in R.items():
        if (c1,d) in H: out[a,b]=[(P+2*eta[a]*eta[c1]*eta[d]*x*q[0]*eta[c1])%p for P,q in zip(out.get((a,b),[0]*dim),H[c1,d])]
    dv={}
    for (c1,a,b),V in T1.items():
        if c1==a: dv[b]=[(P+eta[a]*q[0])%p for P,q in zip(dv.get(b,[0]*dim),V)]
    div0=all(x==0 for V in dv.values() for x in V)
    def ok(mm):
        X=(4*inv(y0)*der(mul(D,der(Q)))[0]+((u[0]*inv(D[0]))*(om-2*mm*Om[0])**2-4*mm*mm*y0*inv(u[0])+4*mm*inv(y0))*Q[0])%p; want={(3,3):X,(3,4):I*X%p,(4,3):I*X%p,(4,4):-X%p}
        return all(x==(want.get(ix,0) if b==hw else 0) for ix,V in out.items() for b,x in enumerate(V))
    OH=A*inv(1+c)%p; k2=r(); K2=(k2-4*m*m*OH*OH)%p; o2=2*m*OH; L=der(mul(D,der(Q)))[0]
    left=y0*inv(4)*(4*inv(y0)*L+(u[0]*inv(D[0])*(o2-2*m*Om[0])**2-4*m*m*y0*inv(u[0])+4*m*inv(y0)-k2)*Q[0]); right=L+(m-m*m*(1-c)*y0*inv(y0-c)-K2*y0*inv(4))*Q[0]
    return ric and div0 and ok(m),ok(m+1),(left-right)%p==0
good=True
for two_j in range(4):
    a=[point(two_j) for _ in range(10)]; low=[point(two_j,True)[0] for _ in range(10)] if two_j else []
    g=all(x[0] and x[2] and not x[1] for x in a) and not any(low); good&=g
    print('m = %s: TEST 1 %d/10, TEST 2 %d/10; controls rejected %d/10%s: %s'%(('2','5/2','3','7/2')[two_j],sum(x[0] for x in a),sum(x[2] for x in a),sum(not x[1] for x in a),', %d/10'%low.count(False) if low else '','ok' if g else 'FAILED'),flush=True)
print('RESULT ALL CHECKS PASSED' if good else 'RESULT FAILED'); sys.exit(0 if good else 1)
