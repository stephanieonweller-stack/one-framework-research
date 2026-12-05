"""Section 92: basis-independent affine parity contractions and dual matching.
Exact arithmetic, with explicit exponential fallback only for unresolved objectives.
"""
import argparse,itertools,json,random,math
from pathlib import Path
from fractions import Fraction as Q
from collections import Counter
import networkx as nx
from ONE_affine_parity_contraction import affine,normalize,value,signed_cut
from ONE_chronological_parity_solver import primes,brute

def basis(vectors):
    B={}
    for i,v in enumerate(vectors):
        w=1<<i
        while v:
            j=v.bit_length()-1
            if j not in B: B[j]=(v,w); break
            a,b=B[j];v^=a;w^=b
    return B

def representation(B,v):
    w=0
    while v:
        j=v.bit_length()-1
        if j not in B:return None
        a,b=B[j];v^=a;w^=b
    return w

def dependencies(vectors):
    B={}; D=[]
    for i,v in enumerate(vectors):
        w=1<<i
        while v:
            j=v.bit_length()-1
            if j not in B:B[j]=(v,w);break
            a,b=B[j];v^=a;w^=b
        if not v:D.append(w)
    return B,D

def columns(terms,d):
    return [sum(1<<j for j,(S,b,w) in enumerate(terms) if S>>i&1) for i in range(d)]

def small_direction(terms,d):
    """Search the entire image for weight 1, 2 or 3 using dual syndrome labels."""
    B,D=dependencies([S for S,b,w in terms]); labels=[sum(1<<i for i,r in enumerate(D) if r>>j&1) for j in range(len(terms))]
    first={}
    for j,h in enumerate(labels):
        if h==0: inds=[j];break
        if h in first: inds=[first[h],j];break
        first[h]=j
    else:
        inds=None
        for i in range(len(labels)):
            for j in range(i+1,len(labels)):
                k=first.get(labels[i]^labels[j])
                if k is not None and k>j:inds=[i,j,k];break
            if inds is not None:break
    if inds is None:return None
    q=sum(1<<j for j in inds); v=representation(basis(columns(terms,d)),q)
    assert v is not None and v
    return v

def solve_rows(rows,rhs,d):
    """Solve rows*z=rhs by column-space readback."""
    return representation(basis([sum(1<<j for j,S in enumerate(rows) if S>>i&1) for i in range(d)]),rhs)

def dominant_direction(terms,d):
    """Polynomial sufficient search: annihilate largest other terms until tail <= pivot."""
    total=sum(w for S,b,w in terms)
    order=sorted(range(len(terms)),key=lambda i:(-terms[i][2],i))
    for i,(S,b,w) in enumerate(terms):
        head=[S];tail=total-w
        for j in order:
            if tail<=w:break
            if i!=j:head.append(terms[j][0]);tail-=terms[j][2]
        v=solve_rows(head,1,d)
        if v is not None:return v
    return None

def contract(terms,v):
    """Set a pivot coordinate of the residual to zero, use z=w+t*v."""
    bit=v&-v
    involved=[(S,b,w) for S,b,w in terms if (S&v).bit_count()%2]
    rest=[(S&~bit,b,w) for S,b,w in terms if not (S&v).bit_count()%2]
    # Involved residual forms are restricted to the complement hyperplane.
    local=[(S&~bit,b,w) for S,b,w in involved]; k=len(local)
    if k==0:out=[]
    elif k<=3:
        if k==1:out=[]
        elif k==2:
            (a,b,w),(c,e,u)=local;out=[(a^c,b^e,min(w,u))]
        else:
            W=sum(w for S,b,w in local); a=[min(w,W-w) for S,b,w in local];out=[]
            for i,j in itertools.combinations(range(3),2):
                h=3-i-j;S,b,w=local[i];T,c,u=local[j]
                out.append((S^T,b^c,Q(a[i]+a[j]-a[h],2)))
                assert out[-1][2]>=0
    else:
        S,b,w=max(local,key=lambda t:t[2]);assert w>=sum(u for T,c,u in local)-w
        out=[(S^T,b^c,u) for T,c,u in local if (T,c,u)!=(S,b,w)]
        # normalized terms are distinct before restriction; affected supports remain distinct
    C,new=normalize(rest+out)
    assert len(new)<=len(terms)
    return C,new,(v,bit,involved)

def rank(rows):return len(basis(rows))

def dual_matching(terms,d,D):
    """Given a certified dependency system of column degree <=2, solve exact T-join."""
    m=len(terms); rows=[S for S,b,w in terms]; r=rank(rows)
    if rank(D)!=m-r or any(q>>m for q in D):return None
    if any(_xor(rows[j] for j in range(m) if q>>j&1) for q in D):return None
    loc=[[i for i,q in enumerate(D) if q>>j&1] for j in range(m)]
    if any(len(a)>2 for a in loc):return None
    beta=sum(b<<j for j,(S,b,w) in enumerate(terms)); t=[(q&beta).bit_count()%2 for q in D]
    root=len(D);t.append(sum(t)%2);G=nx.Graph();G.add_nodes_from(range(len(D)+1))
    scale=math.lcm(*(Q(w).denominator for S,b,w in terms))
    for j,(a,(_,_,w)) in enumerate(zip(loc,terms)):
        if not a:continue
        u=a[0];v=a[1] if len(a)==2 else root; w=int(w*scale)
        if not G.has_edge(u,v) or w<G[u][v]['weight']:G.add_edge(u,v,weight=w,j=j)
    e=0
    for comp in nx.connected_components(G):
        odd=sorted(i for i in comp if t[i]);assert len(odd)%2==0
        if not odd:continue
        H=nx.Graph();H.add_nodes_from(odd);paths={}
        for i,u in enumerate(odd):
            dist,path=nx.single_source_dijkstra(G,u,weight='weight')
            for v in odd[i+1:]:H.add_edge(u,v,weight=dist[v]);paths[u,v]=path[v]
        for u,v in nx.min_weight_matching(H,weight='weight'):
            path=paths[min(u,v),max(u,v)]
            for a,b in zip(path,path[1:]):e^=1<<G[a][b]['j']
    z=solve_rows(rows,e^beta,d);assert z is not None
    cost=sum(w for j,(S,b,w) in enumerate(terms) if e>>j&1);assert value(terms,z)==cost
    return cost,z

def _xor(xs):
    a=0
    for x in xs:a^=x
    return a

def planar_dependencies(terms,d):
    if any(S.bit_count()>2 for S,b,w in terms):return None
    G=nx.Graph();root=d
    for j,(S,b,w) in enumerate(terms):
        a=[i for i in range(d) if S>>i&1];assert a
        u=a[0];v=a[1] if len(a)==2 else root
        G.add_edge(u,v,j=j)
    ok,emb=nx.check_planarity(G)
    if not ok:return None
    seen=set();D=[]
    for u,v in emb.edges():
        if (u,v) in seen:continue
        face=emb.traverse_face(u,v,seen)
        D.append(_xor(1<<G[a][b]['j'] for a,b in zip(face,face[1:]+face[:1])))
    return D

def short_dependencies(terms):
    """Construct dual incidence rows from ALL weight-3 and (if needed) weight-4 dependencies.
    Normalized nonzero distinct forms; representation invariant under any invertible basis change.
    Return only when rank and column-degree certificates hold.
    """
    S=[a for a,b,w in terms];m=len(S);target=m-rank(S)
    if not target:return []
    assert len(set(S))==m and all(S)
    lookup={a:i for i,a in enumerate(S)};D=set();degree=[0]*m
    def add(r):
        if r in D:return True
        D.add(r)
        while r:
            bit=r&-r;j=bit.bit_length()-1;r^=bit;degree[j]+=1
            if degree[j]>2:return False
        return True
    for i in range(m):
        for j in range(i+1,m):
            k=lookup.get(S[i]^S[j],-1)
            if k>j and not add((1<<i)|(1<<j)|(1<<k)):return None
    if rank(sorted(D))==target:return sorted(D)
    pairs={}
    for i in range(m):
        for j in range(i+1,m):
            a=S[i]^S[j];p=(1<<i)|(1<<j)
            for q in pairs.get(a,()):
                if not p&q and not add(p|q):return None
            pairs.setdefault(a,[]).append(p)
    return sorted(D) if rank(sorted(D))==target else None

def optimize(terms,d):
    C,core=normalize(terms);trail=[];stats=Counter()
    while core:
        v=small_direction(core,d)
        if v is None:v=dominant_direction(core,d)
        if v is None:break
        count=sum((S&v).bit_count()%2 for S,b,w in core);stats[f'contract_{count}']+=1
        delta,core,step=contract(core,v);C+=delta;trail.append(step)
    live={i for i in range(d) if any(S>>i&1 for S,b,w in core)}
    D=dependencies([S for S,b,w in core])[1]
    out=dual_matching(core,d,D)
    if out is None:
        D=short_dependencies(core)
        if D is not None:out=dual_matching(core,d,D)
    if out is None:
        D=planar_dependencies(core,d)
        if D is not None:out=dual_matching(core,d,D)
    if not core:cost,z=0,0;mode='algebra'
    elif out is not None:cost,z=out;mode='dual_matching'
    else:
        scale=math.lcm(*(Q(w).denominator for S,b,w in core));cut=signed_cut([(S,b,int(w*scale)) for S,b,w in core],live)
        if cut is not None:cost,z=Q(cut[0],scale),cut[1];mode='signed_cut'
        else:
            vs=sorted(live);cost,z=min((value(core,z),z) for z in (sum(1<<v for j,v in enumerate(vs) if x>>j&1) for x in range(1<<len(vs))));mode='enumeration'
    for v,bit,old in reversed(trail):
        assert not(z&bit);z=min((z,z^v),key=lambda x:(value(old,x),x))
    assert value(terms,z)==C+cost
    return C+cost,z,mode,dict(stats)

def prime_case(n,G,weighted):
    af=affine(n,G)
    if af is None:return None,'inconsistent',{}
    forms,free=af;p=primes(n);terms=[(S,b,sum(p[i]**2 for i in g) if weighted else 1) for (S,b),g in zip(forms,G)]
    v,z,mode,stats=optimize(terms,len(free));x=[((S&z).bit_count()%2)^b for S,b in forms];h=[sum(xj for xj,g in zip(x,G) if i in g) for i in range(n)]
    assert all(j%2 for j in h) and v==(sum(p[i]**2*h[i] for i in range(n)) if weighted else sum(x))
    return v,mode,stats

def scramble(terms,d,rng):
    # invertible column operations on the free coordinates
    result=list(terms)
    for _ in range(4*d):
        i,j=rng.sample(range(d),2);result=[(S^((1<<j) if S>>i&1 else 0),b,w) for S,b,w in result]
    return result

def audit():
    rng=random.Random(92027); pc=Counter(); ac=Counter(); piv=Counter(); local=0
    for _ in range(400):
        n=rng.choice([3,6,9,12]);allg=list(itertools.combinations(range(n),3));G=rng.sample(allg,rng.randrange(min(14,len(allg))+1));(bw,bc),exact=brute(n,G)
        for weighted,ref in [(True,bw),(False,bc)]:
            v,mode,stats=prime_case(n,G,weighted);assert v==ref;pc[mode]+=1;piv.update(stats)
    for _ in range(400):
        d=rng.randrange(1,11);T=[(rng.randrange(1<<d),rng.randrange(2),rng.randrange(1,100)) for _ in range(rng.randrange(1,23))]
        v,z,mode,stats=optimize(T,d);assert v==min(value(T,j) for j in range(1<<d));ac[mode]+=1;piv.update(stats)
    for _ in range(300):
        d=4; weights=[rng.randrange(1,100) for i in range(3)];T=[(1|(1<<(i+1)),rng.randrange(2),weights[i]) for i in range(3)]
        C,R,_=contract(T,1)
        for z in range(0,1<<d,2):assert C+value(R,z)==min(value(T,z),value(T,z|1));local+=1
    # A basis-hidden three-incidence direction in a simplex-free support code.
    hidden=[(1,0,7),(3,1,11),(5,0,13),(2,0,100),(4,1,100),(6,0,100)]
    for _ in range(100):
        T=scramble(hidden,3,rng);C,R,_=contract(T,small_direction(T,3));assert C+min(value(R,z) for z in range(8))==min(value(T,z) for z in range(8))
    # Signed planar objectives: test arbitrary signs, then scramble and use the same dual certificate.
    dualchecks=0
    for _ in range(200):
        d=9;G=nx.grid_2d_graph(3,3);G=nx.convert_node_labels_to_integers(G)
        T=[((1<<u)|(1<<v),rng.randrange(2),rng.randrange(1,100)) for u,v in G.edges()];D=planar_dependencies(T,d)
        ref=min(value(T,z) for z in range(1<<d));out=dual_matching(T,d,D);assert out[0]==ref
        U=scramble(T,d,rng);out=dual_matching(U,d,D);assert out[0]==ref;dualchecks+=2
        DD=short_dependencies(U);assert DD is not None and dual_matching(U,d,DD)[0]==ref
    # Wide frustrated planar lattice: each edge belongs to exactly one disjoint odd triangle;
    # join triangles by bridges with arbitrary signs. Analytic optimum = sum cheapest edge of each triangle.
    wide=[]
    for k in [20,60,120,240]:
        d=3*k;T=[];ref=0
        for j in range(k):
            a,b,c=3*j,3*j+1,3*j+2;weights=[3+j,5+j,7+j];ref+=min(weights)
            T.extend([((1<<a)|(1<<b),1,weights[0]),((1<<b)|(1<<c),1,weights[1]),((1<<a)|(1<<c),1,weights[2])])
            if j:T.append(((1<<a)|(1<<(a-1)),j%2,11))
        D=planar_dependencies(T,d);out=dual_matching(T,d,D);assert out[0]==ref
        U=scramble(T,d,rng);DD=short_dependencies(U);assert DD is not None;out=dual_matching(U,d,DD);assert out[0]==ref
        wide.append(dict(coordinates=d,terms=len(T),dual_rows=len(D),minimum=ref,max_scrambled_support=max(S.bit_count() for S,b,w in U),recovered_dual_rows=len(DD)))
    # Dense grid: all internal faces frustrated by horizontal edge signs alternating by row.
    grids=[]
    for k in [4,8,16]:
        G=nx.grid_2d_graph(k,k);d=k*k;T=[]
        for (a,b),(c,e) in G.edges():T.append(((1<<(a*k+b))|(1<<(c*k+e)),a%2 if a==c else 0,1))
        U=scramble(T,d,rng);D=short_dependencies(U);assert D is not None;out=dual_matching(U,d,D)
        # lower bound ceil((k-1)^2/2); attain by pairing consecutive face columns and sending each leftover to exterior.
        assert out[0]==((k-1)**2+1)//2
        grids.append(dict(coordinates=d,terms=len(T),minimum=out[0],frustrated_faces=(k-1)**2,recovered_dual_rows=len(D),max_scrambled_support=max(S.bit_count() for S,b,w in U)))
    # Local four-incidence Fourier identity, all sixteen patterns.
    for x in range(16):
        h=x.bit_count();pairs=sum(((x>>i)^(x>>j))&1 for i,j in itertools.combinations(range(4),2));assert min(h,4-h)==Q(pairs-(h%2),2)
    # Actual threefold ledger, with all normalized forms distinct and no <=3 or dominant direction.
    n=12;allg=list(itertools.combinations(range(n),3));control=None
    for _ in range(10000):
        G=rng.sample(allg,20);af=affine(n,G)
        if af is None:continue
        forms,free=af;p=primes(n);T=[(S,b,sum(p[i]**2 for i in g)) for (S,b),g in zip(forms,G)];C,R=normalize(T)
        if len(R)!=len(T) or small_direction(R,len(free)) is not None:continue
        assert dominant_direction(R,len(free)) is None
        v,z,mode,_=optimize(T,len(free));assert v==min(value(T,z) for z in range(1<<len(free)))
        if mode!='enumeration':continue
        control=dict(n=n,groups=[list(g) for g in G],free=len(free),terms=len(T),minimum=int(v),floor=sum(x*x for x in p),mode=mode,min_nonzero_direction=min(sum((S&z).bit_count()%2 for S,b,w in R) for z in range(1,1<<len(free))));break
    assert control is not None
    return dict(seed=92027,prime_minima=dict(pc),parity_minima=dict(ac),pivots=dict(piv),local_three_checks=local,hidden_basis_checks=100,dual_reference_checks=dualchecks,automatic_dual_checks=207,wide_frustrated=wide,grid_frustrated=grids,four_term_checks=16,irreducible_prime_control=control)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path);a=p.parse_args();s=json.dumps(audit(),indent=2)+'\n';print(s,end='');a.output and a.output.write_text(s)
