// Batched scalar_refresh, one independent derivative root per relay/object.
#include <vector>
#include <algorithm>
extern "C" void rates(int n,int k,long *idx,double *w,double *g,double *theta,double *cap,double *u){
 std::vector<std::vector<int>> ids(k);
 for(int i=0;i<n;i++)if(w[i]>0 && g[i]>0)ids[idx[i]].push_back(i);
 for(int j=0;j<k;j++){
   auto above=[&](double x){double s=0;for(int i:ids[j]){double d=x+g[i];s+=w[i]*g[i]/(d*d);}return s>theta[j];};
   double a=0,b=cap[j];u[j]=0;
   if(!above(a))continue;
   if(above(b)){u[j]=b;continue;}
   do{double m=(a+b)*.5;if(above(m))a=m;else b=m;}while(b-a>1e-10*std::max(1.,cap[j]));
   u[j]=(a+b)*.5;
 }
}
