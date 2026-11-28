#pragma once

namespace native_vote_order {
struct SortPartition { long long lo,hi; };

// Partition pivots, comparisons and swaps are identical to pcl_quicksort.
// Descendant ranges are disjoint, so their execution order cannot change the
// native nonstable equal-key permutation. Small ranges keep the scalar helper.
template<class T,class Less>
__global__ void sort_partitions(T* a,Less less,const SortPartition* input,int count,
                               SortPartition* next,int capacity,int* state) {
    const int task=blockIdx.x;if(task>=count||threadIdx.x)return;
    const long long lo=input[task].lo,hi=input[task].hi;
    if(hi-lo+1<=256){pcl_quicksort(a+lo,hi-lo+1,less);return;}
    const long long mid=lo+(hi-lo)/2;
    record_swap(a[lo+1],a[mid]);
    if(less(a[hi],a[lo]))record_swap(a[hi],a[lo]);
    if(less(a[hi],a[lo+1]))record_swap(a[hi],a[lo+1]);
    if(less(a[lo+1],a[lo]))record_swap(a[lo+1],a[lo]);
    const T pivot=a[lo+1];long long i=lo+1,j=hi;
    for(;;){
        do{++i;}while(less(a[i],pivot));
        do{--j;}while(less(pivot,a[j]));
        if(j<i)break;
        record_swap(a[i],a[j]);
    }
    a[lo+1]=a[j];a[j]=pivot;
    const SortPartition children[2]={{lo,j-1},{i,hi}};
    for(const auto& child:children){
        const long long length=child.hi-child.lo+1;
        if(length<=256){if(length>1)pcl_quicksort(a+child.lo,length,less);}
        else{
            const int slot=atomicAdd(state,1);
            if(slot<capacity)next[slot]=child;
            else atomicExch(state+1,1);
        }
    }
}
template<class T,class Less>
__global__ void sort_scalar(T* a,long long n,Less less){pcl_quicksort(a,n,less);}

// Only lengths and partition-completion counters cross the host boundary.
// Each queued range has at least 257 elements, bounding the live frontier.
inline std::size_t parallel_sort_workspace_bytes(long long n){
    return n<=256?0:2*std::size_t(n/257+1)*sizeof(SortPartition)+2*sizeof(int);
}
template<class T,class Less>
void pcl_quicksort_parallel(T* a,long long n,Less less){
    if(n<=256){sort_scalar<<<1,1>>>(a,n,less);return;}
    const int capacity=int(n/257+1);
    WbppRegistrationBuffer<SortPartition> first(capacity),second(capacity);
    WbppRegistrationBuffer<int> state(2);
    const SortPartition root{0,n-1};
    wbpp_registration_checked(wbpp_registration_copy(first.p,&root,sizeof(root),cudaMemcpyHostToDevice));
    auto* current=first.p;auto* next=second.p;int count=1;
    while(count){
        wbpp_registration_checked(cudaMemsetAsync(state.p,0,2*sizeof(int)));
        sort_partitions<<<count,1>>>(a,less,current,count,next,capacity,state.p);
        wbpp_registration_checked(cudaGetLastError());
        int result[2];
        wbpp_registration_checked(wbpp_registration_copy(result,state.p,sizeof(result),cudaMemcpyDeviceToHost));
        if(result[1]||result[0]>capacity)throw std::runtime_error("registration sort partition capacity exceeded");
        count=result[0];std::swap(current,next);
    }
}
} // namespace native_vote_order
