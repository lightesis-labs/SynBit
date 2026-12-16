import sys,time
n=int(sys.argv[1]);t=time.time();c=0
for y in range(n):
    ci=2.0*y/n-1.0
    for x in range(n):
        cr=2.0*x/n-1.5;zr=zi=0.0;i=0
        while i<50 and zr*zr+zi*zi<=4.0:
            zr,zi=zr*zr-zi*zi+cr,2*zr*zi+ci;i+=1
        c+=i==50
print(c,round(time.time()-t,3))
