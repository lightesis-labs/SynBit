import sys,time
n=int(sys.argv[1]);t=time.time()
def A(i,j):return 1.0/((i+j)*(i+j+1)//2+i+1)
def mul(v,tr):
    return [sum(v[j]*(A(j,i) if tr else A(i,j)) for j in range(n)) for i in range(n)]
u=[1.0]*n
for _ in range(10):
    v=mul(mul(u,0),1);u=mul(mul(v,0),1)
vbv=sum(a*b for a,b in zip(u,v));vv=sum(b*b for b in v)
print(round((vbv/vv)**.5,9),round(time.time()-t,3))
