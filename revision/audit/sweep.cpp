#include <algorithm>
#include <vector>
#include <cmath>
struct Event{double t;int k;int m;bool operator<(const Event& b)const{return t<b.t;}};
extern "C" void sweep(int n,int N,int M,double*y,double*l,double*u,double*out){
 std::vector<Event> events;
 events.reserve(n+1+M*(2*n+N));
 events.push_back({0.,-1,0});
 for(int i=0;i<n;i++)events.push_back({y[i],0,0});
 for(int j=0;j<M;j++){
  for(int i=0;i<n;i++){events.push_back({l[j*n+i],1,j}); events.push_back({std::max(y[i],l[j*n+i]),2,j});}
  for(int i=0;i<N;i++)events.push_back({u[j*N+i],3,j});
 }
 std::sort(events.begin(),events.end());
 int g=0,prev=0;
 std::vector<int>a(M+1),b(M+1),c(M+1);
 for(size_t i=0;i<events.size();){
  double t=events[i].t;
  do{auto e=events[i++]; if(e.k==0)g++;if(e.k==1)a[e.m]++;if(e.k==2)b[e.m]++;if(e.k==3)c[e.m]++;}while(i<events.size()&&events[i].t==t);
  double best=1e30;int w=-1;
  for(int j=0;j<=M;j++){
   double d=g-a[j];
   double val=((g+a[j]-2*b[j])*double(n)-d*d)/(n*(n-1.))+double(n)/N*c[j]*(N-c[j])/(N*(N-1.));
   if(val<best-1e-14){best=val;w=j;}
  }
  double score=(g-a[w])/double(n)+c[w]/double(N)-.5;
  bool yes=std::abs(score)<=1.959963984540054*std::sqrt(best/n);
  if(t==0){out[0]=yes;out[2]=w==M;out[3]=score;out[4]=best/n;}
  if(yes&&i<events.size()){out[1]+=events[i].t-t;if(!prev)out[5]++;}
  prev=yes;
 }
}
