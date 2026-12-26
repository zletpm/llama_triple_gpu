"""What the host threads did around one step: python hosttrace.py <timeline.csv> [step] [ms]"""
import csv,sys
W=[];G=[]
for r in csv.reader(open(sys.argv[1])):
    if r[0]=='W' and len(r)==4: W.append((r[1],float(r[2]),float(r[3])))
    elif r[0]=='G' and len(r)==8: G.append((int(r[1]),*map(float,r[2:6]),int(r[7])))
d=min(g[0] for g in G);c=sorted(g for g in G if g[0]==d);z=c[int(sys.argv[2]) if len(sys.argv)>2 else 60][1];T=float(sys.argv[3]) if len(sys.argv)>3 else 180
E=[(k,a-z,b-z) for k,a,b in W if b-a>.5]+[(f'submit card{g[0]} {g[5]}',g[3]-z,g[4]-z) for g in G]+[(f'   GPU card{g[0]} {g[5]}',g[1]-z,g[2]-z) for g in G]
for e in sorted(E,key=lambda x:x[1]):
    if -80<e[1]<T: print('%-22s %8.1f %8.1f'%e)
