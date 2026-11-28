"""Freeze the actual LPS selection/line kernels in a standalone CUDA probe."""
from pathlib import Path
import argparse
import hashlib
import json


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    args.out.mkdir(parents=True, exist_ok=False)
    source = (repo/'cpp/cuda/wbpp_linear_pattern_kernels.cu').read_text()
    selection = source.split('template<class T> __device__ double sorted_mid', 1)[1]
    selection = 'template<class T> __device__ double sorted_mid'+selection.split('template<class Real> void statistics_impl', 1)[0]
    lines = '__device__ double select_k'+source.split('__device__ double select_k', 1)[1].split('template<class Real>\n__global__ void binarize', 1)[0]
    # This extraction must keep the production include, not a rewritten kernel.
    assert '#include "wbpp_lps_line_cooperative.cuh"' in lines
    prelude = '''#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <cub/device/device_radix_sort.cuh>
#include "wbpp_real.cuh"
#include <algorithm>
#include <memory>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
void cuda_check(cudaError_t status,const char* op){if(status!=cudaSuccess)throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(status));}
class WbppDeviceTensor {};
template<class T>struct JobBuffer {
 thrust::device_vector<T> storage;
 explicit JobBuffer(std::shared_ptr<WbppDeviceTensor> anchor={}){}
 void resize(size_t n){storage.resize(n);}
 size_t size()const{return storage.size();}
 size_t capacity()const{return storage.capacity();}
};
template<class T>T* ptr(JobBuffer<T>& v){return thrust::raw_pointer_cast(v.storage.data());}
template<class T>T* ptr(thrust::device_vector<T>& v){return thrust::raw_pointer_cast(v.data());}
'''
    harness = (Path(__file__).parent/'probe_main.cpp').read_text()
    frozen = prelude+selection+lines+harness
    (args.out/'probe.cu').write_text(frozen)
    dependencies = ['wbpp_real.cuh', 'wbpp_lps_line_cooperative.cuh']
    hashes = {}
    for name in dependencies:
        data = (repo/'cpp/include'/name).read_bytes()
        (args.out/name).write_bytes(data)
        hashes[name] = sha(data)
    manifest = dict(production_source_sha256=sha(source.encode()),
                    probe_source_sha256=sha(frozen.encode()), dependencies=hashes,
                    scope='actual production rank selector versus CUB and unchanged line kernel full versus bounded launches',
                    GPU_executed=False)
    (args.out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest))


if __name__ == '__main__':
    main()
