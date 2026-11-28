"""Check FP64 source retention; this is not a GPU numerical-equivalence test."""
from pathlib import Path
import re, json, hashlib, subprocess
ROOT=Path(__file__).resolve().parents[3]
FILES=['cpp/cuda/wbpp_ln_estimator_kernels.cu','cpp/cuda/wbpp_ln_multiscale.cuh','cpp/cuda/local_norm_kernels.cu']

def function(text,name):
    m=re.search(r'^.*\b'+name+r'\s*\([^;]*?\)\s*\{',text,re.M)
    if m is None: raise ValueError(name)
    depth=1;i=text.index('{',m.start())+1
    while depth:
        if text[i]=='{':depth+=1
        elif text[i]=='}':depth-=1
        i+=1
    return text[m.start():i]

def check():
    checked=[]
    for path in FILES:
        old=subprocess.check_output(['git','show','1abcee21:'+path],cwd=ROOT).decode()
        new=(ROOT/path).read_text()
        matches=list(re.finditer(r'^(?:__host__\s+)?(?:__device__|__global__)\s+(?:__forceinline__\s+|__noinline__\s+)?\w+\s+(\w+)\(',old,re.M))
        for m in matches:
            tail=old[m.start():];before=function(tail,m[1])
            assert before in new, f'Original FP64 device function changed: {path}:{m[1]}'
        assert not re.search(r'epsilon\s*<|huge\s*<',new),path
        checked.append({'file':path,'original_device_functions_unchanged':len(matches),
                        'sha256':hashlib.sha256(new.encode()).hexdigest()})
    ln=(ROOT/FILES[0]).read_text();ms=(ROOT/FILES[1]).read_text()
    serial=function(ln,'robust_kernel_r')
    assert '1.0 + to_double(r.scale) == 1.0' in serial
    assert 'static_cast<double>(count) / large_sample' in serial
    assert '__double2int_rn(__dmul_rn(double(count),0.00005))' in function(ms,'reject_robust_tails_r')
    for name in ['sampling_geometry_r','sampling_geometry_cooperative_r','shepard_grid_r']:
        assert '1.0 + p[2]' in function(ln,name)
    assert ln.count('dispatch(glass_real::Component::rcr')==4
    report={'baseline':'1abcee21','checks':checked,'original_count':sum(x['original_device_functions_unchanged'] for x in checked),
            'original_control_checks':'pass','GPU_equivalence':'pending'}
    (Path(__file__).parent/'source_check.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
if __name__=='__main__':check()
