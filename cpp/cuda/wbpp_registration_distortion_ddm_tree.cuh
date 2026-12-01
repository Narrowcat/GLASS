// Independently implemented CUDA; native DLLs are development oracles only.
#pragma once
#include <cuda_runtime.h>
#include <cmath>
namespace wbpp_distortion {
struct KDNode{int begin,end,left,right;double x0,y0,x1,y1;};
struct KDView{
 const double*x,*y;int n,nn;int*index;KDNode*nodes;
 __device__ static void swap(int&a,int&b){int t=a;a=b;b=t;}
 __device__ static void swap(double&a,double&b){double t=a;a=b;b=t;}
 __device__ static bool less(int a,int b,const double*c){return c[a]!=c[b]?c[a]<c[b]:a<b;}
 __device__ void select(int lo,int hi,int k,const double*c){--hi;while(hi>lo){int mid=lo+(hi-lo)/2;if(less(index[mid],index[lo],c))swap(index[mid],index[lo]);if(less(index[hi],index[lo],c))swap(index[hi],index[lo]);if(less(index[hi],index[mid],c))swap(index[hi],index[mid]);int p=index[mid],i=lo,j=hi;for(;;){while(less(index[i],p,c))++i;while(less(p,index[j],c))--j;if(i<=j){swap(index[i],index[j]);++i;--j;}if(i>j)break;}if(k<=j)hi=j;else if(k>=i)lo=i;else break;}}
 __device__ int build(int begin,int end){
  struct Task{int parent,slot,begin,end;};
  Task st[64];int top=0,root=-1;
  st[top++]={-1,0,begin,end};
  while(top){
   Task t=st[--top];
   int id=nn++;
   if(t.parent<0)root=id;
   else if(t.slot==0)nodes[t.parent].left=id;
   else nodes[t.parent].right=id;
   KDNode a{t.begin,t.end,-1,-1,1e300,1e300,-1e300,-1e300};
   for(int i=t.begin;i<t.end;++i){int j=index[i];a.x0=fmin(a.x0,x[j]);a.x1=fmax(a.x1,x[j]);a.y0=fmin(a.y0,y[j]);a.y1=fmax(a.y1,y[j]);}
   nodes[id]=a;
   if(t.end-t.begin>8&&top+2<=64){
    int mid=t.begin+(t.end-t.begin)/2;
    select(t.begin,t.end,mid,a.x1-a.x0>=a.y1-a.y0?x:y);
    st[top++]={id,1,mid,t.end};
    st[top++]={id,0,t.begin,mid};
   }
  }
  return root;
 }
 __device__ void initialize(){nn=0;for(int i=0;i<n;++i)index[i]=i;build(0,n);}
 __device__ static double boxdist(const KDNode&a,double x,double y){double dx=x<a.x0?a.x0-x:x>a.x1?x-a.x1:0.,dy=y<a.y0?a.y0-y:y>a.y1?y-a.y1:0.;return dx*dx+dy*dy;}
 __device__ static void down(int*out,double*d,int i,int m){for(;;){int l=2*i+1,r=l+1,g=i;if(l<m&&d[l]>d[g])g=l;if(r<m&&d[r]>d[g])g=r;if(g==i)break;swap(out[i],out[g]);swap(d[i],d[g]);i=g;}}
 __device__ static void up(int*out,double*d,int i){while(i>0){int p=(i-1)/2;if(!(d[i]>d[p]))break;swap(out[i],out[p]);swap(d[i],d[p]);i=p;}}
 __device__ void nearest(int id,double px,double py,int k,int*out,double*d,int&count)const{
  int st[64];int top=0;st[top++]=id;
  while(top){
   int cur=st[--top];const auto&a=nodes[cur];
   if(count==k&&boxdist(a,px,py)>d[0])continue;
   if(a.left<0){
    for(int i=a.begin;i<a.end;++i){int j=index[i];double dx=x[j]-px,dy=y[j]-py,v=dx*dx+dy*dy;if(count<k){out[count]=j;d[count]=v;up(out,d,count++);}else if(v<d[0]){out[0]=j;d[0]=v;down(out,d,0,k);}}
    continue;
   }
   int first=a.left,second=a.right;
   if(boxdist(nodes[second],px,py)<boxdist(nodes[first],px,py))swap(first,second);
   st[top++]=second;st[top++]=first;
  }
 }
 __device__ int k_nearest(double px,double py,int k,int*out,double*d)const{k=k<n?k:n;int c=0;nearest(0,px,py,k,out,d,c);for(int m=c;m>1;){--m;swap(out[0],out[m]);swap(d[0],d[m]);down(out,d,0,m);}return c;}
 __device__ void radius(int id,double px,double py,double r2,int*out,int&count)const{
  int st[64];int top=0;st[top++]=id;
  while(top){
   int cur=st[--top];const auto&a=nodes[cur];
   if(boxdist(a,px,py)>r2)continue;
   if(a.left<0){for(int i=a.begin;i<a.end;++i){int j=index[i];double dx=x[j]-px,dy=y[j]-py;if(dx*dx+dy*dy<=r2)out[count++]=j;}continue;}
   st[top++]=a.right;st[top++]=a.left;
  }
 }
 __device__ void groups(int id,int maxn,int*out,int&count)const{
  int st[64];int top=0;st[top++]=id;
  while(top){
   int cur=st[--top];const auto&a=nodes[cur];
   if(a.end-a.begin<=maxn||a.left<0)out[count++]=cur;
   else{st[top++]=a.right;st[top++]=a.left;}
  }
 }
};
struct DDMGeometry{KDView tree,t1,t2;int*order,*batches,*groups,*counts;double*sx1,*sy1,*sx2,*sy2,*scratch,*diameter;int n1,n2,ncorr;};
__global__ void ddm_geometry(DDMGeometry g){
 int n=g.tree.n;g.tree.initialize();double dx=g.tree.nodes[0].x1-g.tree.nodes[0].x0,dy=g.tree.nodes[0].y1-g.tree.nodes[0].y0;*g.diameter=sqrt(dx*dx+dy*dy);
 double cx=0,cy=0;for(int i=0;i<n;++i){cx+=g.tree.x[i];cy+=g.tree.y[i];}cx/=n;cy/=n;
 for(int i=0;i<n;++i){double x=g.tree.x[i]-cx,y=g.tree.y[i]-cy;g.scratch[i]=x*x+y*y;}
 int nc=g.ncorr>g.n1?g.ncorr:g.n1;for(int c=0;c<nc;++c){int k=0;for(int i=1;i<n;++i)if(g.scratch[i]>g.scratch[k])k=i;g.order[c]=k;for(int i=0;i<n;++i){double x=g.tree.x[i]-g.tree.x[k],y=g.tree.y[i]-g.tree.y[k],d=x*x+y*y;if(d<g.scratch[i])g.scratch[i]=d;}}
 for(int i=0;i<g.n1;++i){g.sx1[i]=g.tree.x[g.order[i]];g.sy1[i]=g.tree.y[g.order[i]];}for(int i=0;i<g.n2;++i){g.sx2[i]=g.tree.x[g.order[i]];g.sy2[i]=g.tree.y[g.order[i]];}
 g.t1.initialize();g.t2.initialize();int nb=0,ng=0;g.tree.groups(0,32,g.batches,nb);g.tree.groups(0,1000,g.groups,ng);g.counts[0]=nb;g.counts[1]=ng;
}
// The farthest-point sequence is dependent, but candidate selection and the
// distance update for each point are independent within an iteration. Keep
// the original ordered centroid, first-index ties and strict minimum update.
__device__ void ddm_geometry_parallel_one(DDMGeometry g){
 constexpr int lanes=128;
 if(blockIdx.x!=0||blockDim.x!=lanes)return;
 const int lane=threadIdx.x,n=g.tree.n;
 __shared__ double cx,cy,maxima[lanes];
 __shared__ int indices[lanes],selected;
 if(lane==0){
  g.tree.initialize();
  double dx=g.tree.nodes[0].x1-g.tree.nodes[0].x0,dy=g.tree.nodes[0].y1-g.tree.nodes[0].y0;
  *g.diameter=sqrt(dx*dx+dy*dy);
  double x=0,y=0;for(int i=0;i<n;++i){x+=g.tree.x[i];y+=g.tree.y[i];}cx=x/n;cy=y/n;
 }
 __syncthreads();
 for(int i=lane;i<n;i+=lanes){double x=g.tree.x[i]-cx,y=g.tree.y[i]-cy;g.scratch[i]=x*x+y*y;}
 __syncthreads();
 const int nc=g.ncorr>g.n1?g.ncorr:g.n1;
 for(int c=0;c<nc;++c){
  double maximum=-1;int index=n;
  for(int i=lane;i<n;i+=lanes)if(g.scratch[i]>maximum){maximum=g.scratch[i];index=i;}
  maxima[lane]=maximum;indices[lane]=index;
  __syncthreads();
  for(int step=lanes/2;step;step/=2){
   if(lane<step){double value=maxima[lane+step];int index=indices[lane+step];
    if(value>maxima[lane]||(value==maxima[lane]&&index<indices[lane])){maxima[lane]=value;indices[lane]=index;}}
   __syncthreads();
  }
  if(lane==0){selected=isnan(g.scratch[0])?0:indices[0];g.order[c]=selected;}
  __syncthreads();
  const double px=g.tree.x[selected],py=g.tree.y[selected];
  for(int i=lane;i<n;i+=lanes){double x=g.tree.x[i]-px,y=g.tree.y[i]-py,d=x*x+y*y;if(d<g.scratch[i])g.scratch[i]=d;}
  __syncthreads();
 }
 for(int i=lane;i<g.n1;i+=lanes){g.sx1[i]=g.tree.x[g.order[i]];g.sy1[i]=g.tree.y[g.order[i]];}
 for(int i=lane;i<g.n2;i+=lanes){g.sx2[i]=g.tree.x[g.order[i]];g.sy2[i]=g.tree.y[g.order[i]];}
 __syncthreads();
 if(lane==0){g.t1.initialize();g.t2.initialize();int nb=0,ng=0;g.tree.groups(0,32,g.batches,nb);g.tree.groups(0,1000,g.groups,ng);g.counts[0]=nb;g.counts[1]=ng;}
}
__global__ void ddm_geometry_parallel(DDMGeometry g){ddm_geometry_parallel_one(g);}
__device__ void ddm_neighborhood_one(DDMGeometry g,int nb,int*centers,int*lengths,int*tmp,double*dist,unsigned char*flags){
 int b=blockIdx.x*blockDim.x+threadIdx.x;if(b>=nb)return;int n=g.tree.n;int*c=centers+size_t(b)*n,*cand=tmp+size_t(b)*n;double*d=dist+size_t(b)*n;unsigned char*f=flags+size_t(b)*n;
 const auto&node=g.tree.nodes[g.batches[b]];int nt=node.end-node.begin,nc=0;double bx=0,by=0;
 for(int i=node.begin;i<node.end;++i){int t=g.tree.index[i];c[nc++]=t;f[t]=1;bx+=g.tree.x[t];by+=g.tree.y[t];}bx/=nt;by/=nt;
 double br2=0;for(int i=0;i<nt;++i){double dx=g.tree.x[c[i]]-bx,dy=g.tree.y[c[i]]-by;br2=fmax(br2,dx*dx+dy*dy);}double maxLocal2=25.*br2,lr2=br2;int nn[25];double nd[25];
 for(int i=0;i<nt;++i){int k=g.tree.k_nearest(g.tree.x[c[i]],g.tree.y[c[i]],25,nn,nd);for(int j=0;j<k;++j)if(nd[j]<=maxLocal2&&!f[nn[j]]){int v=nn[j];f[v]=1;c[nc++]=v;double dx=g.tree.x[v]-bx,dy=g.tree.y[v]-by;lr2=fmax(lr2,dx*dx+dy*dy);}}
 double rad=sqrt(lr2);for(int shell=0;rad>0&&rad<*g.diameter;++shell){double R=5.*rad;KDView tree=shell==0?g.t1:g.t2;int count=0;tree.radius(0,bx,by,R*R,cand,count);
  if(count){double cx=0,cy=0;for(int i=0;i<count;++i){cx+=tree.x[cand[i]];cy+=tree.y[cand[i]];}cx/=count;cy/=count;for(int i=0;i<count;++i){double dx=tree.x[cand[i]]-cx,dy=tree.y[cand[i]]-cy;d[i]=dx*dx+dy*dy;}double sep=.2*rad,sep2=sep*sep;
   for(int s=0;s<25&&s<count;++s){int k=0;for(int i=1;i<count;++i)if(d[i]>d[k])k=i;if(s>0&&d[k]<sep2)break;int v=g.order[cand[k]];double dx=g.tree.x[v]-bx,dy=g.tree.y[v]-by;if(dx*dx+dy*dy>rad*rad&&!f[v]){f[v]=1;c[nc++]=v;}
    double xx=tree.x[cand[k]],yy=tree.y[cand[k]];for(int i=0;i<count;++i){double dx=tree.x[cand[i]]-xx,dy=tree.y[cand[i]]-yy,val=dx*dx+dy*dy;if(val<d[i])d[i]=val;}
   }
  }rad=R;
 }lengths[b]=nc;
}
__global__ void ddm_neighborhood(DDMGeometry g,int nb,int*centers,int*lengths,int*tmp,double*dist,unsigned char*flags){ddm_neighborhood_one(g,nb,centers,lengths,tmp,dist,flags);}
}
