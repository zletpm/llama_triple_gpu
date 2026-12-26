import sys,collections
G=[];W=[]
for l in open(sys.argv[1]):
    p=l.strip().split(',')
    if p[0]=='G' and len(p)==8:G.append((int(p[1]),*map(float,p[2:6]),int(p[6]),int(p[7])))
    elif p[0]=='W' and len(p)==4:W.append((p[1],float(p[2]),float(p[3])))
big=[g for g in G if g[5]>50];t0=min(g[1] for g in big);t1=max(g[2] for g in big);a,b=t0+(t1-t0)*.15,t0+(t1-t0)*.9;T=b-a   # steady middle part
def union(I):
    o=[];
    for x,y in sorted(I):
        if o and x<=o[-1][1]:o[-1][1]=max(o[-1][1],y)
        else:o.append([x,y])
    return o
clip=lambda I:[(max(x,a),min(y,b)) for x,y in I if y>a and x<b];L=lambda I:sum(y-x for x,y in I)
D=sorted({g[0] for g in big});U={d:union(clip([(g[1],g[2]) for g in big if g[0]==d])) for d in D};al=union([tuple(x) for d in D for x in U[d]])
print(f'window {T/1000:.1f} s | '+' | '.join(f'card {d} computing {L(U[d])/T:.0%}' for d in D),f'| at least one {L(al)/T:.0%}, both {(sum(L(U[d]) for d in D)-L(al))/T:.0%}, none {1-L(al)/T:.0%}')
for d in D:
    H=collections.defaultdict(list);[H[(g[6]+63)//64*64].append(g[2]-g[1]) for g in big if g[0]==d and a<g[1]<b];print(' card',d,'steps by tokens (up to: count, ms each):',{k:(len(v),round(sum(v)/len(v),1)) for k,v in sorted(H.items())})
w=collections.defaultdict(float);[w.__setitem__(k,w[k]+L(clip([(x,y)]))) for k,x,y in W];print('host waits:',{k:f'{v/T:.0%}' for k,v in w.items()},'| host submitting',f'{L(union(clip([(g[3],g[4]) for g in big])))/T:.0%}')
gaps=[(y[0]-x[1]) for x,y in zip(al,al[1:])];print('gaps with no card working:',len(gaps),'mean ms',round(sum(gaps)/max(1,len(gaps)),1),'longest',[round(x) for x in sorted(gaps)[-5:]])
s=[g for g in big if g[1]>(a+b)/2][:14];z=s[0][1]
for g in s:print(f'  card {g[0]} {g[1]-z:7.1f} -> {g[2]-z:7.1f} ms  tokens {g[6]:4d} submitted {g[3]-z:7.1f}..{g[4]-z:.1f}')
