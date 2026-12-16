const n=+process.argv[2];const t=Date.now();
const A=(i,j)=>1/(((i+j)*(i+j+1)>>1)+i+1);
function mul(v,tr){const r=new Float64Array(n);for(let i=0;i<n;i++){let s=0;for(let j=0;j<n;j++)s+=v[j]*(tr?A(j,i):A(i,j));r[i]=s}return r}
let u=new Float64Array(n).fill(1),v;
for(let k=0;k<10;k++){v=mul(mul(u,0),1);u=mul(mul(v,0),1)}
let a=0,b=0;for(let i=0;i<n;i++){a+=u[i]*v[i];b+=v[i]*v[i]}
console.log(Math.sqrt(a/b).toFixed(9),(Date.now()-t)/1000)
