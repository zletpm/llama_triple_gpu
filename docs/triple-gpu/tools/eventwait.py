"""Long waits of the main thread for a signal: when was that signal set? python eventwait.py <timeline.csv>"""
import csv,sys
E=[]
for r in csv.reader(open(sys.argv[1])):
    if r[0]=='W' and r[1][:3] in('eve','rec'):
        k,d,p=r[1].split();E.append((float(r[2]),float(r[3]),k,d,p[-5:]))
    elif r[0]=='G' and int(r[6])>50: E.append((float(r[2]),float(r[3]),'GPU','CUDA'+r[1],r[7]))
E.sort();rec={};c={};L=[e for e in E if e[2]=='event' and e[1]-e[0]>10];z=L[len(L)//2][0]
for a,b,k,d,p in E:
    if k=='rec':c[d]=c.get(d,0)+1;rec[(d,p)]=(a,c[d])
    if k=='event' and b-a>10 and -50<a-z<500:
        r=rec.get((d,p));g=[(round(x[0]-z,1),round(x[1]-z,1)) for x in E if x[2]=='GPU' and x[3]==d and x[0]<b+1 and x[1]>a]
        print(f'{a-z:7.1f}..{b-z:7.1f} wait {d} {p} |',f'set at {r[0]-z:.1f}, {c[d]-r[1]} signals ago' if r else 'no record',f'| set during the wait: {sum(1 for x in E if x[2]=="rec" and x[3]==d and x[4]==p and a<x[0]<b)} | card runs',g)
