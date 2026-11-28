"""Root-owned admission and leases for bounded independent native work.

Workers use only already borrowed tensors. They never operate the FrameStore,
publish device owners, or outlive the root producer's lease scope.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import sys

from glass.engine.wbpp_frame_store import CapacityError
from glass.engine.wbpp_job_runtime import DeviceProduction,operator_gpu_headroom


def supported():
    # The image/native context has already loaded this module on GPU paths.
    # Capability inspection itself must not initialize CUDA on CPU assembly.
    native=sys.modules.get('_glass_wbpp_native')
    return getattr(native,'cuda_compute_stream_mode','legacy')=='per_thread'


def run(runtime,handles,costs,worker,*,stage,progress=None,max_workers=4,scientific_errors=()):
    """Return complete CPU results in input order; errors retain no worker frames.

    Width may forecast already queued workspace retirement. Actual admission
    still counts every byte and waits for its retirement acknowledgement.
    """
    if len(handles)!=len(costs) or any(type(v) is not int or v<=0 for v in costs):
        raise ValueError('cohort handles and positive scratch bounds must align')
    if type(max_workers) is not int or not 1<=max_workers<=64:
        raise ValueError('compute cohorts require one to sixty-four workers')
    store=runtime.store
    demand=getattr(runtime,'demand',None)
    if demand is not None:
        demand.needed_next(handles)
    results=[]
    try:
        with ThreadPoolExecutor(max_workers=max_workers,thread_name_prefix='wbpp-compute') as pool:
            cursor=0
            while cursor<len(handles):
                width=min(max_workers,len(handles)-cursor)
                budget=store.budget_info()
                forecast=min(store.gpu_budget_bytes,operator_gpu_headroom(store)+budget.get('gpu_pending_workspace_bytes',0))
                free_gpu=budget.get('gpu_available_bytes',forecast)+budget.get('gpu_pending_workspace_bytes',0)
                non_resident=[
                    0 if (hasattr(store,'status') and store.status(h)['device_resident']) else h.spec.nbytes
                    for h in handles[cursor:cursor+width]
                ]
                while width>1 and (
                    sum(costs[cursor:cursor+width])+sum(h.spec.nbytes for h in handles[cursor:cursor+width])>forecast
                    or sum(costs[cursor:cursor+width])+sum(non_resident[:width])>free_gpu+8*1024**3
                ):
                    width=max(1,width//2)
                while True:
                    indices=list(range(cursor,cursor+width))

                    def producer(borrowed,_):
                        if cursor+width<len(handles) and hasattr(store,'prefetch_device') and hasattr(store,'status'):
                            ahead=[]
                            for h in handles[cursor+width:cursor+width+max_workers*2]:
                                st=store.status(h)
                                if not st['discarded'] and not st['device_resident'] and st['compute_ready']:
                                    ahead.append(h)
                            if ahead:
                                store.prefetch_device(ahead,speculative=True)
                        def call(j,i):
                            try:
                                return worker(i,borrowed['frame'+str(j)])
                            except BaseException as error:
                                error.__traceback__=error.__context__=error.__cause__=None
                                return error
                        futures=[pool.submit(call,j,i) for j,i in enumerate(indices)]
                        rows=[future.result() for future in futures]
                        pressure=next((v for v in rows if isinstance(v,MemoryError)
                                       and str(v).startswith('fixed_gpu_arena_exhausted')),None)
                        if pressure is not None:
                            # The workers only read their inputs, so the whole batch can replay.
                            for row in rows:
                                cancel=getattr(row,'cancel',None)
                                if callable(cancel):cancel()
                            raise pressure
                        # Pass error values through the normal producer return.
                        # Raising here would attach its borrowed-tensor locals
                        # to the traceback and could keep hidden device owners.
                        return DeviceProduction({},rows)
                    try:
                        _,rows=runtime.produce(stage+':'+handles[cursor].key.source_id,
                            {'frame'+str(j):handles[i] for j,i in enumerate(indices)}, {},producer,
                            scratch_bytes=sum(costs[i] for i in indices),reclaim_output_on_pressure=True)
                        break
                    except CapacityError as error:
                        if width==1:raise
                        error.__traceback__=error.__context__=error.__cause__=None
                        width=max(1,width//2)
                if demand is not None:
                    tail_base=(demand.phase<<32)+len(handles)
                    for i in indices:
                        demand.set_next_use(handles[i],tail_base+i)
                fatal=next((v for v in rows if isinstance(v,BaseException) and not isinstance(v,scientific_errors)),None)
                if fatal is not None:
                    for row in rows:
                        cancel=getattr(row,'cancel',None)
                        if callable(cancel):cancel()
                    raise fatal
                results.extend(rows)
                if progress is not None:
                    progress(stage,'succeeded',dict(source_ids=[handles[i].key.source_id for i in indices],
                        workers=width,scratch_bytes=sum(costs[i] for i in indices)))
                cursor+=width
        return results
    except BaseException:
        for result in results:
            cancel=getattr(result,'cancel',None)
            if callable(cancel):cancel()
        raise
