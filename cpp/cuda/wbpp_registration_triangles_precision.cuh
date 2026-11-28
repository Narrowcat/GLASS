#pragma once
// Included inside native_triangles, after the unchanged descriptor ABI and
// integer sorting helpers. Only geometric arithmetic is selectable.
template<class Real>
__device__ Real triangle_distance_r(const double*xy,int a,int b){
 using namespace glass_real;
 Real dx=Real(xy[2*b])-Real(xy[2*a]),dy=Real(xy[2*b+1])-Real(xy[2*a+1]);
 return sqrt_(fma_rn(dy,dy,mul_rn(dx,dx)));
}
template<class Real>
__global__ void build_raw_r(const double*xy,const float*flux,int n,int requested,
 bool brightness,bool scale,Neighbor*scratch,Descriptor*out){
 using namespace glass_real;
 int anchor=blockIdx.x*blockDim.x+threadIdx.x,per=per_star(n,requested);
 if(anchor>=n||per==0)return;
 int k=2*per,have=0;Neighbor*neighbors=scratch+(long long)anchor*k;
 for(int j=0;j<n;++j)if(j!=anchor){
  Real d=triangle_distance_r<Real>(xy,anchor,j);int pos;
  if(have<k)pos=have++;
  else{if(d>=Real(neighbors[k-1].distance))continue;pos=k-1;}
  while(pos>0&&!(d>=Real(neighbors[pos-1].distance))){neighbors[pos]=neighbors[pos-1];--pos;}
  neighbors[pos]=Neighbor{j,0,to_double(d)};
 }
 for(int j=0;j<per;++j){
  int b=neighbors[2*j].id,c=neighbors[2*j+1].id;
  Edge e0{anchor,b,neighbors[2*j].distance},e1{b,c,to_double(triangle_distance_r<Real>(xy,b,c))},e2{c,anchor,neighbors[2*j+1].distance};
  if(!(e0.d>=e1.d))edge_swap(e0,e1);
  if(!(e0.d>=e2.d))edge_swap(e0,e2);
  if(!(e1.d>=e2.d))edge_swap(e1,e2);
  Descriptor d{};
  d.ids[0]=intersection(e0,e2);d.ids[1]=intersection(e0,e1);d.ids[2]=intersection(e1,e2);
  d.r[0]=to_double(div_rn(Real(e1.d),Real(e0.d)));d.r[1]=to_double(div_rn(Real(e2.d),Real(e1.d)));
  if(scale)d.perimeter=to_int(rint_(add_rn(add_rn(Real(e0.d),Real(e1.d)),Real(e2.d))))&0x3fffffff;
  if(brightness)d.flags=(flux[d.ids[1]]>flux[d.ids[0]]?1u:0u)|(flux[d.ids[2]]>flux[d.ids[1]]?2u:0u);
  out[(long long)anchor*per+j]=d;
 }
}
template<class Real>
__device__ bool accepts_r(const Descriptor&r,const Descriptor&s,bool brightness,bool scale,
 float scale_tolerance,float tolerance=0.003f){
 const Real t(tolerance);
 if(!(Real(s.r[0])>=Real(r.r[0])-t&&Real(s.r[0])<=Real(r.r[0])+t&&Real(s.r[1])>=Real(r.r[1])-t&&Real(s.r[1])<=Real(r.r[1])+t))return false;
 if(brightness&&((r.flags^s.flags)&3))return false;
 if(scale){
  unsigned a=(unsigned)r.perimeter&0x3fffffffu,b=(unsigned)s.perimeter&0x3fffffffu;
  float delta=(float)(a>b?a-b:b-a),denom=(float)(a>b?a:b);
  float ratio=__fdiv_rn(delta,denom);if(ratio>=scale_tolerance)return false;
 }
 return true;
}
template<class Real>
__global__ void accumulate_r(const Descriptor*ref,const int*nr,const Descriptor*src,const int*ns,
 int nsource,bool brightness,bool scale,float scale_tolerance,int*dense_votes,float tolerance=0.003f){
 long long total=(long long)*nr**ns;
 for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;i<total;i+=(long long)gridDim.x*blockDim.x){
  const Descriptor&r=ref[i/ *ns];const Descriptor&s=src[i% *ns];
  if(accepts_r<Real>(r,s,brightness,scale,scale_tolerance,tolerance))
   for(int j=0;j<3;++j)atomicAdd(dense_votes+(long long)r.ids[j]*nsource+s.ids[j],1);
 }
}
