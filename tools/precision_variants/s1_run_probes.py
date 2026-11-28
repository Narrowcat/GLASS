"""Execute the small probes sequentially, only within a root-granted GPU window."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

if sys.argv[1:]!=['--gpu-window']:
    raise SystemExit('Run only after root grants a GPU window: s1_run_probes.py --gpu-window')
ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/'tools/precision_variants/s1_build'
timings=[]
for component in ['lps','dark']:
    for precision in ['reference','fp64','df64','fp32']:
        env=os.environ.copy()
        env['GLASS_WBPP_PRECISION']=f'{component}={"fp64" if precision=="reference" else precision}'
        env['PATH']=r'C:\Users\ljs\AppData\Local\Programs\Python\Python312;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin;'+env['PATH']
        binary=BUILD/f'{component}_{"reference" if precision=="reference" else "variant"}.exe'
        args=[str(binary)]
        if component=='lps':args.append(str(BUILD/precision))
        log=BUILD/f'{component}_{precision}.jsonl'
        print('Running',component,precision,flush=True)
        start=time.perf_counter()
        with log.open('w') as out,(BUILD/f'{component}_{precision}.stderr').open('w') as err:
            result=subprocess.run(args,cwd=ROOT,env=env,stdout=out,stderr=err,timeout=90)
        timings.append({'component':component,'precision':precision,'returncode':result.returncode,'wall_seconds':time.perf_counter()-start})
        if result.returncode:
            (BUILD/'probe_runs.json').write_text(json.dumps(timings,indent=2))
            raise SystemExit(f'{component} {precision} failed ({result.returncode}); inspect its logs')
(BUILD/'probe_runs.json').write_text(json.dumps(timings,indent=2))
subprocess.run([sys.executable,str(ROOT/'tools/precision_variants/s1_compare_probes.py')],cwd=ROOT,check=True)
