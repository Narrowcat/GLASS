from pathlib import Path
import os,subprocess,json,time,hashlib,sys,argparse
r=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=r/'.s9-test-build');options=parser.parse_args();e=options.output;e.mkdir(parents=True,exist_ok=True)
msvc=Path('C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Tools/MSVC/14.44.35207');sdk=Path('C:/Program Files (x86)/Windows Kits/10');v='10.0.26100.0'
env=os.environ.copy();prior=next((v for k,v in env.items() if k.lower()=='path'),'')
for k in list(env):
 if k.lower() in ('path','include','lib','libpath'):del env[k]
env['PATH']=str(msvc/'bin/Hostx64/x64')+';'+prior
tmp=e/'_tmp';tmp.mkdir(exist_ok=True);env['TEMP']=str(tmp);env['TMP']=str(tmp)
env['INCLUDE']=';'.join(map(str,[msvc/'include',*[sdk/'Include'/v/p for p in ('ucrt','shared','um')]]))
env['LIB']=';'.join(map(str,[msvc/'lib/x64',sdk/'Lib'/v/'ucrt/x64',sdk/'Lib'/v/'um/x64']))
args=['C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/nvcc.exe','--use-local-env','-O2','-std=c++17','-arch=sm_120','--fmad=false','-Xptxas=-v','--default-stream=per-thread','-DCUDA_API_PER_THREAD_DEFAULT_STREAM=1','--allow-unsupported-compiler','-Xcompiler=/fp:strict','-Xcompiler=/Zc:preprocessor','-Xcompiler=/EHsc','-I'+str(r/'cpp/cuda'),'-I'+str(r/'cpp/include'),str(r/'tests/cuda/registration_s9_fuzz.cu')]
for kind,defs in [('fuzz',['-DS9_FUZZ_TRACE=1']),('bench',[])]:
 argv=args+defs+['-o',str(e/(kind+'.exe'))];start=time.perf_counter()
 with (e/(kind+'_build.log')).open('wb') as f:result=subprocess.run(argv,env=env,cwd=e,stdout=f,stderr=subprocess.STDOUT,timeout=180)
 report=dict(returncode=result.returncode,elapsed_s=time.perf_counter()-start,argv=argv,source_sha256=hashlib.sha256((r/'tests/cuda/registration_s9_fuzz.cu').read_bytes()).hexdigest())
 if result.returncode==0:report['binary_sha256']=hashlib.sha256((e/(kind+'.exe')).read_bytes()).hexdigest()
 (e/(kind+'_build.json')).write_text(json.dumps(report,indent=2)+'\n')
 print(kind,result.returncode,report['elapsed_s'],flush=True)
 if result.returncode:
  print((e/(kind+'_build.log')).read_text(errors='replace')[-6000:]);sys.exit(result.returncode)
