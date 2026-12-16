import os, subprocess, sys, time, statistics, tempfile, json
B="/opt/synbit/bin"; S="/opt/synbit/bench/benchgame/synbit"
tasks={"mandelbrot":16000,"spectralnorm":5500,"fannkuchredux":12}
def run(cmd, env=None):
    e=dict(os.environ); e.update(env or {})
    t=time.perf_counter()
    with tempfile.TemporaryFile() as o:
        subprocess.run(cmd,stdout=o,stderr=subprocess.DEVNULL,check=True,env=e)
        wall=time.perf_counter()-t; o.seek(0); data=o.read()
    return wall,data
res={}
for name,n in tasks.items():
    r={}
    ref=None
    w=[];
    for _ in range(5):
        t,d=run([f"{B}/rust-{name}",str(n)]); w.append(t); ref=d
    r["rust"]=statistics.median(w)
    cmd=["python3",f"{S}/{name}.py",str(n),"--backend","cpu"]
    # first run builds the ISPC kernel (cold cache), then warm
    cold,d=run(cmd,{"SYNBIT_CACHE_DIR":"/tmp/c_"+name}); r["ispc_cold"]=cold
    w=[]
    for _ in range(5):
        t,d2=run(cmd,{"SYNBIT_CACHE_DIR":"/tmp/c_"+name}); w.append(t)
    r["ispc_warm"]=statistics.median(w)
    r["same_as_rust"]= d2==ref
    r["len"]=(len(d2),len(ref))
    print(name,r,flush=True); res[name]=r
