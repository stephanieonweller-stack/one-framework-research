"""Section 86: exact modular substitution of ONE Clifford vacancy signatures.
Standard library only.  Graph vertices are relationships, edges are conflicts.
"""
from dataclasses import dataclass
from itertools import combinations
from math import prod
from fractions import Fraction
from pathlib import Path
import argparse, json, random
from ONE_clifford_signature_solver import primes, validate, brute, contract

@dataclass
class Node:
    kind: str
    children: tuple = ()
    adj: tuple = ()
    vertex: int = -1

def graph(groups):
    sets=list(map(set,groups)); m=len(groups)
    return tuple(sum(1<<j for j in range(m) if i!=j and sets[i]&sets[j]) for i in range(m))

def components(a, complement=False):
    n=len(a); remaining=(1<<n)-1; out=[]
    while remaining:
        todo=remaining&-remaining; remaining^=todo; comp=0
        while todo:
            b=todo&-todo; todo^=b; i=b.bit_length()-1; comp|=b
            nei=(~a[i] if complement else a[i])&remaining
            remaining^=nei; todo|=nei
        out.append([i for i in range(n) if comp>>i&1])
    return out

def induced(a, ids):
    return tuple(sum(1<<j for j,v in enumerate(ids) if a[u]>>v&1) for u in ids)

def decompose(a, nodes=None):
    # All transformations are certified by direct uniform adjacency tests.
    nodes=tuple(Node('leaf',vertex=i) for i in range(len(a))) if nodes is None else tuple(nodes)
    n=len(a)
    if n==0:return Node('parallel')
    if n==1:return nodes[0]
    for comp,kind in ((False,'parallel'),(True,'series')):
        parts=components(a,comp)
        if len(parts)>1:
            return Node(kind,tuple(decompose(induced(a,ids),[nodes[i] for i in ids]) for ids in parts))
    # Pair of modules with identical external neighborhoods can be merged.
    for i in range(n):
        for j in range(i+1,n):
            if ((a[i]^a[j])&~((1<<i)|(1<<j)))==0:
                kind='series' if a[i]>>j&1 else 'parallel'
                ids=[v for v in range(n) if v!=j]; nn=list(nodes)
                nn[i]=Node(kind,(nodes[i],nodes[j]))
                return decompose(induced(a,ids),[nn[v] for v in ids])
    return Node('quotient',nodes,a)

def verify_tree(root,a):
    # Check every pair of child modules has constant cross adjacency and that
    # it equals the declared quotient. Also certify each leaf occurs once.
    def rec(t):
        if t.kind=='leaf':return [t.vertex]
        parts=[rec(c) for c in t.children]
        for i,j in combinations(range(len(parts)),2):
            expected=t.kind=='series' or (t.kind=='quotient' and bool(t.adj[i]>>j&1))
            assert all(bool(a[u]>>v&1)==expected for u in parts[i] for v in parts[j])
        return sum(parts,[])
    assert sorted(rec(root))==list(range(len(a)))

def evaluate(root,weights,mod=None,stats=None):
    if mod is not None and mod<=0:raise ValueError('positive modulus required')
    stats={} if stats is None else stats
    stats.setdefault('nodes',0); stats.setdefault('max_quotient',0); stats.setdefault('peak_signatures',1); stats.setdefault('transitions',0)
    def reduce(x):return x if mod is None else x%mod
    def rec(t):
        stats['nodes']+=1
        if t.kind=='leaf':return reduce(1+weights[t.vertex]),1,1<<t.vertex
        kids=[rec(c) for c in t.children]; ws=[reduce(z-1) for z,_,_ in kids]
        if t.kind=='parallel':return reduce(prod(z for z,_,_ in kids)),sum(s for _,s,_ in kids),sum(w for _,_,w in kids)
        if t.kind=='series':
            _,s,w=max(kids,key=lambda x:x[1]); return reduce(1+sum(ws)),s,w
        # Exact Section 85 future-signature recurrence on the quotient.
        n=len(kids); stats['max_quotient']=max(stats['max_quotient'],n)
        states={0:(reduce(1),0,0)}
        for i,(v,(_,score,wit)) in enumerate(zip(ws,kids)):
            nxt={}; bit=1<<i; future=t.adj[i]&~((1<<(i+1))-1)
            def offer(f,z,s,w):
                oz,os,ow=nxt.get(f,(0,-1,0)); nxt[f]=(reduce(oz+z),s,w) if s>os else (reduce(oz+z),os,ow)
                stats['transitions']+=1
            for f,(z,s,w) in states.items():
                g=f&~bit; offer(g,z,s,w)
                if not f&bit:offer(g|future,z*v,s+score,w|wit)
            states=nxt;stats['peak_signatures']=max(stats['peak_signatures'],len(states))
        return states[0]
    return rec(root)

def solve(n,groups,moduli=()):
    groups=validate(n,groups); a=graph(groups); root=decompose(a);verify_tree(root,a)
    ps=primes(n+3); Q=prod(ps[:n]); R=prod(ps[n:]); k=(len(groups)+7)//4
    v=[prod(ps[i] for i in g) for g in groups]; w=[x**k for x in v]; stats={}
    N,s,mask=evaluate(root,w,stats=stats); N1,s1,_=evaluate(root,[x*y for x,y in zip(w,v)])
    C,rem=divmod(N,Q**k); D=Fraction(R*Q*N-N1,(R-1)*Q**(k+1)); wit=[i for i in range(len(groups)) if mask>>i&1]
    assert s==s1==len(wit) and len(set(i for g in wit for i in groups[g]))==3*s
    assert bool(C)==(3*s==n) and 0<=D-C<=Fraction(15,232) and 16*rem<=Q**k
    if C:assert prod(v[i] for i in wit)==Q
    residues=[evaluate(root,w,M)[0] for M in moduli];assert residues==[N%M for M in moduli]
    return dict(N=N,N1=N1,count=C,k=k,Q=Q,contact=D,witness=wit if C else None,maximum=s,**stats)

def audit():
    rng=random.Random(861127); yes=0; residues=0; maxq=0; signatures=0; comparisons=0
    for _ in range(400):
        n=rng.choice([6,9,12]); m=rng.randint(0,13); gs=rng.sample(list(combinations(range(n),3)),m)
        if rng.random()<.5:
            p=list(range(n));rng.shuffle(p);gs=list(dict.fromkeys([tuple(sorted(p[i:i+3])) for i in range(0,n,3)]+gs))
        rng.shuffle(gs);k=(len(gs)+7)//4; mods=[p**k for p in primes(n)]+[2,6,35];residues+=len(mods)
        o=solve(n,gs,mods);assert (o['N'],o['N1'],o['count'])==brute(n,gs,k);yes+=bool(o['count']); maxq=max(maxq,o['max_quotient']);signatures=max(signatures,o['peak_signatures']);comparisons+=1
    # Independently check arbitrary weighted graph substitutions, including
    # nested modules not necessarily realizable as triple conflict graphs.
    graphchecks=0
    for _ in range(200):
        n=rng.randint(2,10); a=[0]*n
        for i,j in combinations(range(n),2):
            if rng.random()<.45:a[i]|=1<<j;a[j]|=1<<i
        # Make vertices 0,1 twins, alternately true and false.
        for j in range(2,n):
            if a[0]>>j&1:a[1]|=1<<j;a[j]|=2
            else:a[1]&=~(1<<j);a[j]&=~2
        w=[rng.randint(1,13) for i in range(n)]; root=decompose(tuple(a));verify_tree(root,a)
        z=0; best=0
        for mask in range(1<<n):
            if any((mask>>i&1) and (a[i]&mask) for i in range(n)):continue
            z+=prod(w[i] for i in range(n) if mask>>i&1);best=max(best,mask.bit_count())
        e,s,wi=evaluate(root,w);assert (e,s)==(z,best);assert wi.bit_count()==best and not any((wi>>i&1) and a[i]&wi for i in range(n));graphchecks+=1
    structured=[]
    for r in (10,30,60,120):
        blocks=[[(6*i,6*i+1,6*i+2),(6*i+3,6*i+4,6*i+5),(6*i,6*i+3,6*i+4),(6*i+1,6*i+2,6*i+5)] for i in range(r)]
        gs=[b[0] for b in blocks]+[g for b in blocks for g in b[1:]]; o=solve(6*r,gs); k=o['k']; ps=primes(6*r)
        def direct(t):
            ans=1
            for b in blocks:
                A,B,C,D=[prod(ps[i] for i in g)**t for g in b];ans*=(1+A)*(1+B)+(1+C)*(1+D)-1
            return ans
        assert o['N']==direct(k) and o['N1']==direct(k+1) and o['count']==2**r
        structured.append(dict(blocks=r,primes=6*r,relationships=4*r,flat_cut_signatures=str(2**r),exact_covers=str(o['count']),nodes=o['nodes'],max_quotient=o['max_quotient'],peak_signatures=o['peak_signatures']))
    d=dict(seed=861127,random_ledgers=comparisons,feasible=yes,infeasible=comparisons-yes,residue_checks=residues,weighted_graph_checks=graphchecks,max_random_quotient=maxq,max_random_signatures=signatures,structured=structured,disagreements=0)
    Path(__file__).with_name('ONE_clifford_module_results.json').write_text(json.dumps(d,indent=2)+'\n'); print(json.dumps(d,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--audit',action='store_true');p.add_argument('--ledger',type=Path); args=p.parse_args()
    if args.audit:audit()
    elif args.ledger:
        d=json.loads(args.ledger.read_text());print(json.dumps(solve(d['n'],d['groups']),default=str,indent=2))
    else:p.print_help()
