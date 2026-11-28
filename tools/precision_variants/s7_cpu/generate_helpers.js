// Extract production functions for a CPU-only A/B probe; baseline snapshots are pinned to 1abcee21.
const fs=require('node:fs');const path=require('node:path');
const root=path.resolve(__dirname,'../../..');
const specs={
  "warp": {
    "file": "cpp/cuda/wbpp_warp_kernels.cu",
    "names": [
      "reflected",
      "coordinates",
      "sinc",
      "direct_weights",
      "weights",
      "sample_lanczos",
      "clamped",
      "half_reflected",
      "filter_value",
      "sample_filter",
      "cubic_weights",
      "cubic_dot",
      "sample_other",
      "integer_weights",
      "sample_lanczos_uint16"
    ],
    "prefix": "constexpr double kPi=3.141592653589793238462643383279502884;\n"
  },
  "integration": {
    "file": "cpp/cuda/wbpp_final_integration_kernels.cu",
    "names": [
      "increment",
      "strided_median",
      "strided_deviation",
      "strided_mean",
      "compact_rejection",
      "strided_winsorized",
      "generic_rejection",
      "small_rejection",
      "median",
      "reference_centers",
      "reference_deviations",
      "reference_mad_fallback",
      "reference_finish",
      "reference_normalize"
    ],
    "prefix": ""
  },
  "expanded": {
    "file": "cpp/cuda/wbpp_final_integration_expanded_kernels.cu",
    "names": [
      "increment",
      "prepare",
      "global_normalize",
      "insert",
      "median",
      "combine",
      "subtract_locations",
      "metadata_values",
      "diagnostic_values",
      "weight_values"
    ],
    "prefix": ""
  },
  "masters": {
    "file": "cpp/cuda/wbpp_masters_kernels.cu",
    "names": [
      "sort",
      "median",
      "sn",
      "deviation",
      "winsorized",
      "esd",
      "set_location",
      "set_scales",
      "combine",
      "prepare_streamed",
      "insert_strided",
      "combination_median",
      "combine_streamed"
    ],
    "prefix": "constexpr int capacity=64;\n"
  },
  "parity": {
    "file": "cpp/cuda/wbpp_parity_kernels.cu",
    "names": [
      "esd_mask",
      "weighted_average"
    ],
    "prefix": ""
  }
};
function extract(t,name){const m=new RegExp('(?:__device__|__global__)[^\\n]*\\b'+name+'\\s*\\(').exec(t);if(!m)throw Error(name);let b=t.lastIndexOf('\n',m.index)+1;const previous=t.lastIndexOf('\n',b-2)+1;if(/^template[^{}]*>\s*$/.test(t.slice(previous,b).trim()))b=previous;let j=t.indexOf('{',m.index)+1,d=1;for(;d;j++){if(t[j]==='{')d++;else if(t[j]==='}')d--;}return t.slice(b,j);}
let out='#pragma once\n#include "wbpp_warp.hpp"\n#include "wbpp_final_integration.hpp"\n#include "wbpp_masters.hpp"\n#include "wbpp_real.cuh"\n';
for(const [group,spec]of Object.entries(specs)){const t=fs.readFileSync(path.join(root,spec.file),'utf8');out+='namespace s7_variant_'+group+' {\n'+spec.prefix;for(const n of spec.names)out+=extract(t,n)+'\n';out+='}\n';}
fs.writeFileSync(path.join(__dirname,'generated_helpers.cuh'),out);
