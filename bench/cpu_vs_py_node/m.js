const n=+process.argv[2];const t=Date.now();let c=0;
for(let y=0;y<n;y++){const ci=2*y/n-1;for(let x=0;x<n;x++){const cr=2*x/n-1.5;let zr=0,zi=0,i=0;
while(i<50&&zr*zr+zi*zi<=4){const a=zr*zr-zi*zi+cr;zi=2*zr*zi+ci;zr=a;i++}if(i==50)c++}}
console.log(c,(Date.now()-t)/1000)
