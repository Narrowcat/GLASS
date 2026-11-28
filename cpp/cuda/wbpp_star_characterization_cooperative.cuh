#pragma once
// Large rings retain packed source row order. Exact nonnegative finite rank
// selection is read-only; exceptional IEEE inputs use the original median.
// Scalar flux, stdev and centroid accumulation order is retained.

using CharBarrier=cuda::barrier<cuda::thread_scope_block>;
struct CharRequest{int command,n,delta,capacity,w,h;double*values;const float*image;Shape shape;double center,result;int count,bad;unsigned int hist[256];unsigned long long prefix,anchor,varying;int rank;CharBarrier*gate;};
__device__ int char_lane(){return threadIdx.x==0?0:threadIdx.x-31;}
__device__ unsigned long long radix_rank(CharRequest&r,int rank){
 const int lane=char_lane();if(lane==0){r.prefix=0;r.rank=rank;}r.gate->arrive_and_wait();
 for(int shift=56;shift>=0;shift-=8){
  // A globally constant byte is also constant in every remaining prefix
  // subset. It cannot change rank; retain its exact bits without a histogram.
  const unsigned long long byte_mask=0xffULL<<shift;
  if((r.varying&byte_mask)==0){if(lane==0)r.prefix|=r.anchor&byte_mask;r.gate->arrive_and_wait();continue;}
  for(int i=lane;i<256;i+=129)r.hist[i]=0;r.gate->arrive_and_wait();
  for(int first=0;first<r.n;first+=129){int i=first+lane;unsigned long long bits=0;bool selected=false;
   if(i<r.n){bits=__double_as_longlong(r.values[i]);selected=shift==56||(bits>>(shift+8))==(r.prefix>>(shift+8));}
   unsigned active=__activemask(),included=__ballot_sync(active,selected);
   if(selected){unsigned bin=unsigned((bits>>shift)&255),peers=__match_any_sync(included,bin);if((int(threadIdx.x)&31)==__ffs(peers)-1)atomicAdd(r.hist+bin,__popc(peers));}
  }
  r.gate->arrive_and_wait();if(lane==0){unsigned sum=0;for(int bin=0;bin<256;++bin){unsigned next=sum+r.hist[bin];if(next>unsigned(r.rank)){r.rank-=sum;r.prefix|=static_cast<unsigned long long>(bin)<<shift;break;}sum=next;}}
  r.gate->arrive_and_wait();
 }
 return r.prefix;
}
__device__ void median_service(CharRequest&r){
 const int lane=char_lane();if(lane==0){r.bad=0;r.anchor=__double_as_longlong(r.values[0]);r.varying=0;}r.gate->arrive_and_wait();
 unsigned long long varying=0;
 for(int i=lane;i<r.n;i+=129){auto bits=__double_as_longlong(r.values[i]);if(bits<0||!isfinite(r.values[i]))atomicOr(&r.bad,1);varying|=static_cast<unsigned long long>(bits)^r.anchor;}
 atomicOr(&r.varying,varying);r.gate->arrive_and_wait();
 if(r.bad){if(lane==0)r.result=median(r.values,r.n);r.gate->arrive_and_wait();return;}
 unsigned long long high=radix_rank(r,r.n/2);double high_value=__longlong_as_double(high);
 if(r.n&1){if(lane==0)r.result=high_value;}else{auto low=radix_rank(r,r.n/2-1);if(lane==0)r.result=.5*(high_value+__longlong_as_double(low));}
 r.gate->arrive_and_wait();
}
__device__ void ring_service(CharRequest&r){
 const int lane=char_lane();const Shape&s=r.shape;int x0=max(0,s.x0-r.delta),x1=min(r.w,s.x1+r.delta),y0=max(0,s.y0-r.delta),y1=min(r.h,s.y1+r.delta),width=x1-x0,left=s.x0-x0,right=x1-s.x1,middle=left+right;
 const int top=(s.y0-y0)*width,mid=(s.y1-s.y0)*middle,total=top+mid+(y1-s.y1)*width;
 if(lane==0)r.count=total>r.capacity?-1:total;r.gate->arrive_and_wait();
 if(r.count>=0)for(int i=lane;i<total;i+=129){int x,y;if(i<top){x=x0+i%width;y=y0+i/width;}else if(i<top+mid){int k=i-top,v=k%middle;x=v<left?x0+v:s.x1+v-left;y=s.y0+k/middle;}else{int k=i-top-mid;x=x0+k%width;y=s.y1+k/width;}r.values[i]=r.image[y*r.w+x];}
 r.gate->arrive_and_wait();
}
__device__ double median_request(CharRequest*r,double*values,int n){
 if(!r||n<1024)return median(values,n);
 r->values=values;r->n=n;r->command=1;r->gate->arrive_and_wait();median_service(*r);r->gate->arrive_and_wait();return r->result;
}
__device__ int ring_request(CharRequest*r,double*values,int capacity,const float*image,int w,int h,const Shape&s,int delta){
 int x0=max(0,s.x0-delta),x1=min(w,s.x1+delta),y0=max(0,s.y0-delta),y1=min(h,s.y1+delta);int size=(x1-x0)*(y1-y0)-(s.x1-s.x0)*(s.y1-s.y0);
 if(!r||size<1024)return ring_values(values,capacity,image,w,h,s,delta);
 r->values=values;r->capacity=capacity;r->image=image;r->w=w;r->h=h;r->shape=s;r->delta=delta;r->command=2;r->gate->arrive_and_wait();ring_service(*r);r->gate->arrive_and_wait();return r->count;
}
__device__ void char_workers(CharRequest&r){for(;;){r.gate->arrive_and_wait();if(r.command==3)break;if(r.command==1)median_service(r);else ring_service(r);r.gate->arrive_and_wait();}}
