import json,math,os
def med(a):
 s=sorted(a);n=len(s)
 if not n:return 0.0
 h=n//2
 return s[h] if n%2 else (s[h-1]+s[h])/2.0
def active(T,V):
 L=sorted(math.log(v) for v in V);c=None
 for i in range(1,len(L)-1):
  g=L[i]-L[i-1]
  if g<0.3 or med(L[:i])-med(L[i:])>math.log(0.4):continue
  if c is None or g>c[0]:c=(g,i)
 f=-math.inf if c is None else math.exp(0.5*(L[c[1]-1]+L[c[1]]))
 if sum(v>=f for v in V[-10:])<5:f=-math.inf
 return [(t,math.log(v)) for t,v in zip(T,V) if v>=f]
def sen(X,Y):
 d=max(1,len(X)//40)
 p=[(Y[j]-Y[i])/(X[j]-X[i]) for i in range(0,len(X),d) for j in range(i+d,len(X),d) if X[j]>X[i]]
 return med(p) if p else 0.0
def grad(t,y,j):
 n=len(y);w=max(6,min(200,int(12*n/max(1e-9,t[-1]-t[0]))))
 lo=max(6,j-min(80,j//2));d=max(1,(j-lo)//80)
 c=[(m,sen(t[m:min(n,m+w)],y[m:min(n,m+w)])) for m in range(lo,j,d)]
 z=max((s for _,s in c),default=0.0)
 for m,s in c:
  if s>0.30*z and med(y[m:m+w])>med(y[:m])+0.05:return m
 return j
def tail(t,y,k):
 q=len(y)-k
 return k>=6 and 2<=q<=5 and min(y[k:])>=med(y[max(0,k-20):k])+0.22 and t[-1]-0.5*(t[k-1]+t[k])<7
def out(a,b):return {"label":a,"onset_time":b}
def solve(T,V):
 A=active(T,V)
 if len(A)<15 or A[-1][0]-A[0][0]<14:return out("insufficient_data",None)
 t=[p[0] for p in A];y=[p[1] for p in A];n=len(y)
 c=any(tail(t,y,k) for k in range(max(6,n-5),n-1))
 d=max(1,n//2000);B=max(4,n//8);ov=med(y[-B:])-med(y[:B]);bt=0.10 if ov<1.2 else 0.19
 j=None
 for k in range(6,n-1,d):
  s=max(0,k-20)
  while s and t[k-1]-t[s]<10:s=max(0,s-10)
  if t[k-1]-t[s]<10:continue
  p=y[s:k];m=med(p)
  if y[k]<m+0.04:continue
  df=[abs(p[i]-p[i-1]) for i in range(1,len(p))]
  nz=max(0.5*med(df),0.02) if df else 0.025
  sh=med(y[k:k+6])-m
  if sh<max(bt,2.2*nz):continue
  lg=max(med(y[k:k+15]),med(y[k:k+6]))-m
  if lg<0.18 or lg<0.5*sh:continue
  j=k;break
 if j is None:
  if c:return out("insufficient_data",None)
  if med(y[-B:])-med(y[:B])>0.22 and sen(t,y)>0.00003:
   b=med(y[:min(10,n)]);k=next((q for q in range(1,n) if y[q]>b+0.05),0)
   return out("sustained_rise",round(t[k],6))
  return out("no_change",None)
 post=y[j:]
 if j<6 or t[j-1]-t[0]<10 or len(post)<7 or t[-1]-t[j]<14:return out("insufficient_data",None)
 m=med(y[:j]);z=max(1,len(post)//3)
 b1=med(post[:z]);b2=med(post[z:2*z]);b3=med(post[-z:])
 pk=max(med(post[:6]),b1,b2,b3)
 sl=sen(t[j+z:],post[z:]) if len(post)>2*z+2 else 0.0
 onset=round(t[j],6)
 if pk-m>0.28 and b3<pk-0.15 and b3<m+0.6*(pk-m):lab="spike_recovery"
 elif (b3>b2+0.07 and b2>b1+0.05) or (b3>b2+0.04 and sl>0.0015):
  lab="sustained_rise"
  if ov<1.2:onset=round(t[grad(t,y,j)],6)
 elif med(post)-m>0.18:
  lab="step_stable";b=med(y[max(0,j-20):j])
  for q in range(max(0,j-15),j):
   if y[q]>b+0.08 and med(y[q:q+4])>b+0.12 and min(y[q:j])>b+0.04:
    onset=round(t[q],6);break
 else:lab="no_change"
 return out(lab,onset)
def main():
 i=os.environ.get("MAKEFUN_INPUT_DIR","/input");o=os.environ.get("MAKEFUN_OUTPUT_DIR","/output")
 os.makedirs(o,exist_ok=True)
 for f in sorted(os.listdir(i)):
  if not f.endswith(".in"):continue
  with open(os.path.join(i,f),encoding="utf-8") as h:d=json.loads(h.readline())
  r=solve(d["timestamps"],d["values"])
  with open(os.path.join(o,f[:-3]+".out"),"w",encoding="utf-8") as h:h.write(json.dumps(r,separators=(",",":"))+"\n")
if __name__=="__main__":main()
