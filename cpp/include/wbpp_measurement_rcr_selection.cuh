#pragma once
// The original select_k pivot, scan-stop order, disjoint exchanges and final
// cursors are reproduced collectively. FP64 values and all tie permutations
// remain unchanged. Two caller-owned int32 cursor planes are admitted per row.
namespace exact_rcr_select {
struct State {
 double pivot,result;int lo,hi,i,j,pairs,left_count,right_count;
 int lp[4],rp[4],lt,rt;bool done;
};
__device__ double select(double* a,int n,int wanted,int* left,int* right,State& s){
 int lane=threadIdx.x,warp=lane/32,sub=lane%32;
 // Every thread must finish reading the previous call's done/result before
 // lane zero resets them; even-length medians call select back to back.
 __syncthreads();
 if(lane==0){s.lo=0;s.hi=n-1;s.done=false;}
 __syncthreads();
 for(;;){
  // Slower warps may still read the previous iteration's done/result.
  __syncthreads();
  if(lane==0){
   if(s.hi-s.lo+1<=32){s.result=select_k(a+s.lo,s.hi-s.lo+1,wanted-s.lo);s.done=true;}
   else s.pivot=a[s.lo+(s.hi-s.lo)/2];
  }
  __syncthreads();if(s.done)return s.result;
  const int lo=s.lo,hi=s.hi;const double pivot=s.pivot;int lc=0,rc=0;
  for(int base=0;base<=hi-lo;base+=128){
   const int i=lo+base+lane,j=hi-base-lane;
   const bool l=i<=hi&&!(a[i]<pivot),r=j>=lo&&!(a[j]>pivot);
   unsigned lb=__ballot_sync(0xffffffffU,l),rb=__ballot_sync(0xffffffffU,r);
   if(sub==0){s.lp[warp]=__popc(lb);s.rp[warp]=__popc(rb);}
   __syncthreads();
   if(lane==0){int lt=0,rt=0;for(int w=0;w<4;++w){int l=s.lp[w],r=s.rp[w];s.lp[w]=lt;s.rp[w]=rt;lt+=l;rt+=r;}s.lt=lt;s.rt=rt;}
   __syncthreads();
   const unsigned before=(1U<<sub)-1U;
   if(l)left[lo+lc+s.lp[warp]+__popc(lb&before)]=i;
   if(r)right[lo+rc+s.rp[warp]+__popc(rb&before)]=j;
   lc+=s.lt;rc+=s.rt;
  }
  __syncthreads();
  if(lane==0){
   // Before crossing, every rank-paired swap is disjoint. After the last
   // swap, the original while loop either exits immediately or scans toward
   // the remaining stops. Its last exchanged values act as closer sentinels
   // if the next original stop has moved; retain those exact final cursors.
   int first=0,last=min(lc,rc);while(first<last){int mid=first+(last-first)/2;if(left[lo+mid]<=right[lo+mid])first=mid+1;else last=mid;}
   s.pairs=first;const int li=left[lo+first-1],rj=right[lo+first-1];s.i=li+1;s.j=rj-1;
   if(s.i<=s.j){s.i=first<lc?min(left[lo+first],rj):rj;s.j=first<rc?max(right[lo+first],li):li;}
  }
  __syncthreads();
  for(int k=lane;k<s.pairs;k+=128){const int i=left[lo+k],j=right[lo+k];const double t=a[i];a[i]=a[j];a[j]=t;}
  __syncthreads();
  if(lane==0){if(wanted<=s.j)s.hi=s.j;else if(wanted>=s.i)s.lo=s.i;else{s.result=a[wanted];s.done=true;}}
  __syncthreads();if(s.done)return s.result;
 }
}
__device__ double median(double* a,int n,int* left,int* right,State& s){
 const double upper=select(a,n,n/2,left,right,s);
 return n&1?upper:0.5*(upper+select(a,n,n/2-1,left,right,s));
}
// Only the even-rank average is arithmetic. Keep the Float64 storage,
// comparisons, exchange order, and cursor planes of the exact selector.
template<class Real>
__device__ Real median_real(double* a,int n,int* left,int* right,State& s){
 const Real upper(select(a,n,n/2,left,right,s));
 return n&1?upper:Real(0.5)*(upper+Real(select(a,n,n/2-1,left,right,s)));
}
} // namespace exact_rcr_select
