#pragma once

// Its 2*n cursor buffers are admitted in the same job workspace. Direct
// legacy/unowned callers retain the previous route without new allocation.
namespace native_vote_order {
template<class T> struct CooperativePartitionState {
    T pivot;
    long long left_count,right_count,pairs,i,j;
    int left_prefix[4],right_prefix[4],left_total,right_total;
    bool ready;
};

// Enumerate the original left/right scan stops in their original order.
// Swap pairs before crossing are disjoint and can execute simultaneously.
// The final cursor scan can stop on a value moved by the last distinct pair;
// a last self-swap must not hide that preceding pair's sentinels.
template<class T,class Less>
__global__ void sort_partitions_cooperative(T* a,Less less,
        const SortPartition* input,int count,SortPartition* next,int capacity,
        int* result,long long* left,long long* right) {
    const int task=blockIdx.x;if(task>=count)return;
    const long long lo=input[task].lo,hi=input[task].hi;
    if(hi-lo+1<=256){if(threadIdx.x==0)pcl_quicksort(a+lo,hi-lo+1,less);return;}
    __shared__ CooperativePartitionState<T> s;
    const int lane=threadIdx.x,warp=lane/32,sub=lane%32;
    if(lane==0){
        const long long mid=lo+(hi-lo)/2;
        record_swap(a[lo+1],a[mid]);
        if(less(a[hi],a[lo]))record_swap(a[hi],a[lo]);
        if(less(a[hi],a[lo+1]))record_swap(a[hi],a[lo+1]);
        if(less(a[lo+1],a[lo]))record_swap(a[lo+1],a[lo]);
        s.pivot=a[lo+1];s.left_count=s.right_count=0;s.ready=true;
    }
    __syncthreads();
    for(long long base=0;base<hi-lo;base+=128){
        const long long i=lo+2+base+lane,j=hi-1-base-lane;
        const bool l=i<=hi&&!less(a[i],s.pivot);
        const bool r=j>=lo&&!less(s.pivot,a[j]);
        const unsigned lb=__ballot_sync(0xffffffffU,l),rb=__ballot_sync(0xffffffffU,r);
        if(sub==0){s.left_prefix[warp]=__popc(lb);s.right_prefix[warp]=__popc(rb);}
        __syncthreads();
        if(lane==0){
            int lt=0,rt=0;
            for(int w=0;w<4;++w){int lc=s.left_prefix[w],rc=s.right_prefix[w];
                s.left_prefix[w]=lt;s.right_prefix[w]=rt;lt+=lc;rt+=rc;}
            s.left_total=lt;s.right_total=rt;
        }
        __syncthreads();
        const unsigned before=(1U<<sub)-1U;
        if(l)left[lo+s.left_count+s.left_prefix[warp]+__popc(lb&before)]=i;
        if(r)right[lo+s.right_count+s.right_prefix[warp]+__popc(rb&before)]=j;
        __syncthreads();
        if(lane==0){s.left_count+=s.left_total;s.right_count+=s.right_total;}
        __syncthreads();
    }
    if(lane==0){
        const long long length=s.left_count<s.right_count?s.left_count:s.right_count;
        long long first=0,last=length;
        while(first<last){const long long middle=first+(last-first)/2;
            if(right[lo+middle]>=left[lo+middle])first=middle+1;else last=middle;}
        s.pairs=first;
        if(first>=length){s.ready=false;atomicExch(result+1,1);}
        else{
            s.i=left[lo+first];s.j=right[lo+first];
            long long distinct=first-1;
            if(distinct>=0&&left[lo+distinct]==right[lo+distinct])--distinct;
            if(distinct>=0){
                s.i=s.i<right[lo+distinct]?s.i:right[lo+distinct];
                s.j=s.j>left[lo+distinct]?s.j:left[lo+distinct];
            }
            if(s.j>=s.i){s.ready=false;atomicExch(result+1,1);}
        }
    }
    __syncthreads();if(!s.ready)return;
    for(long long pair=lane;pair<s.pairs;pair+=128)
        record_swap(a[left[lo+pair]],a[right[lo+pair]]);
    __syncthreads();
    if(lane==0){
        a[lo+1]=a[s.j];a[s.j]=s.pivot;
        const SortPartition children[2]={{lo,s.j-1},{s.i,hi}};
        for(const auto& child:children){
            const long long length=child.hi-child.lo+1;
            if(length<=256){if(length>1)pcl_quicksort(a+child.lo,length,less);}
            else{const int slot=atomicAdd(result,1);
                if(slot<capacity)next[slot]=child;else atomicExch(result+1,1);}
        }
    }
}

inline std::size_t cooperative_sort_workspace_bytes(long long n){
    if(n<=256)return 0;
    if(std::size_t(n)>(std::numeric_limits<std::size_t>::max()-parallel_sort_workspace_bytes(n))/(2*sizeof(long long)))
        throw std::overflow_error("registration cooperative sort size overflow");
    return parallel_sort_workspace_bytes(n)+2*std::size_t(n)*sizeof(long long);
}
template<class T,class Less>
void pcl_quicksort_cooperative_parallel(T* a,long long n,Less less){
    if(n<=256){sort_scalar<<<1,1>>>(a,n,less);return;}
    cooperative_sort_workspace_bytes(n); // Check before any allocation.
    const int capacity=int(n/257+1);
    WbppRegistrationBuffer<SortPartition> first(capacity),second(capacity);
    WbppRegistrationBuffer<int> state(2);
    WbppRegistrationBuffer<long long> left(n),right(n);
    const SortPartition root{0,n-1};
    wbpp_registration_checked(wbpp_registration_copy(first.p,&root,sizeof(root),cudaMemcpyHostToDevice));
    auto* current=first.p;auto* next=second.p;int count=1;
    while(count){
        wbpp_registration_checked(cudaMemsetAsync(state.p,0,2*sizeof(int)));
        sort_partitions_cooperative<<<count,128>>>(a,less,current,count,next,capacity,state.p,left.p,right.p);
        wbpp_registration_checked(cudaGetLastError());
        int result[2];wbpp_registration_checked(wbpp_registration_copy(result,state.p,sizeof(result),cudaMemcpyDeviceToHost));
        if(result[1]||result[0]>capacity)throw std::runtime_error("registration cooperative partition guard failed");
        count=result[0];std::swap(current,next);
    }
}
template<class T,class Less>
void pcl_quicksort_admitted(T* a,long long n,Less less){
    auto* workspace=wbpp_measurement_current_workspace;
    auto* stats=wbpp_registration_sort_stats;
    const std::size_t required=cooperative_sort_workspace_bytes(n);
    const bool budget_fallback=workspace&&n>256&&
        required>workspace->limit_bytes()-workspace->live_bytes();
    if(!workspace||n<=256||budget_fallback){
        if(stats){++stats->legacy_attempts;if(budget_fallback)++stats->budget_fallbacks;}
        pcl_quicksort_parallel(a,n,less);return;
    }
    if(stats){++stats->cooperative_attempts;
        stats->maximum_cursor_bytes=std::max(stats->maximum_cursor_bytes,2*std::size_t(n)*sizeof(long long));}
    pcl_quicksort_cooperative_parallel(a,n,less);
}
} // namespace native_vote_order
