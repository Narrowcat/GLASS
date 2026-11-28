"""Audit preserved FP64 bodies and control logic against the frozen baseline."""
from pathlib import Path
import json
import re
import subprocess

ROOT=Path(__file__).resolve().parents[2]
BASE='1abcee21'

def block(text,start):
    opening=text.index('{',start);end=opening+1;depth=1
    while depth:
        depth+=(text[end]=='{')-(text[end]=='}');end+=1
    return text[opening+1:end-1]

def body(text,name):
    m=re.search(r'^.*\b'+name+r'\([^;]*?\)\s*\{',text,re.M)
    if not m:raise ValueError(name)
    return block(text,m.start())

def reference(path):
    return subprocess.check_output(['git','show',f'{BASE}:{path}'],cwd=ROOT).decode()

def canonical(text):
    return re.sub(r'\s+','',text)

checks=[]
for path,kept,branched in [
    ('cpp/cuda/wbpp_linear_pattern_kernels.cu',
     ['unit_sample','nearest_kernel','bilinear_kernel','multiway_median_kernel','mitchell','mitchell_kernel',
      'keys_weights','keys_sum','keys_kernel','keys_tiled_kernel','mitchell_rows_first','mitchell_tiled_kernel',
      'gaussian_weights_kernel','gaussian_matrix_kernel','gaussian_matrix_pass_kernel','gaussian_pass_kernel',
      'mwt_weights','select_k','middle','partial_segments'],
     ['reject_wavelet','binarize','prepare_small_scale','classify_lines','line_statistics']),
    ('cpp/cuda/wbpp_dark_optimization_kernels.cu',
     ['median','accumulate','objective','optimize','sign_of','request_objective','advance_search','initialize_search',
      'advance_objective','widen','host_rounding_matches_device','accumulate_host','threshold_pixels','disable_flag'],
     ['bin_image','median_stat','threshold_finish','objective_rows','combine_device_rows','combined_mean','combined_deviation'])
]:
    old=reference(path);new=(ROOT/path).read_text()
    for name in kept:
        same=canonical(body(old,name))==canonical(body(new,name))
        checks.append({'file':path,'name':name,'original_body':same})
        assert same,(path,name)
    for name in branched:
        current=body(new,name)
        fp64=block(current,current.index('if constexpr(std::is_same<Real,double>::value)'))
        same=canonical(body(old,name))==canonical(fp64)
        checks.append({'file':path,'name':name,'original_body':same})
        assert same,(path,name)

path='cpp/include/wbpp_lps_line_cooperative.cuh'
old=reference(path);new=(ROOT/path).read_text()
assert canonical(body(old,'lps_line_rank'))==canonical(body(new,'lps_line_rank'))
checks.append({'file':path,'name':'lps_line_rank','original_body':True})

print(json.dumps({'baseline':BASE,'passed':len(checks),'checks':checks},indent=2))
