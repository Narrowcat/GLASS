"""CPU-only boundary proof for the native Gaussian exponent-scale contract.

Extracts the actual PSF functions, checks the native Double function text is
unchanged, and uses an independent unsigned-bit oracle for native scale wrap.
Shared arithmetic is read from the immutable coefficient lean-v1 snapshot.
No CUDA library, native module, or GPU is loaded.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def extract(source, marker):
    start = source.index(marker)
    brace = source.index("{", start)
    depth = 1
    end = brace + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-pin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    source_path = root / "cpp/cuda/wbpp_psf_kernels.cu"
    source = source_path.read_text(encoding="utf8")
    pin = json.loads(a.candidate_pin.read_text(encoding="utf8"))
    include = Path(pin["candidate"]["binary_path"]).parent / "cpp/include"
    shared = include / "wbpp_real.cuh"
    expected = next(item["sha256"] for item in pin["source_snapshots"] if Path(item["path"]).resolve() == shared.resolve())
    assert hashlib.sha256(shared.read_bytes()).hexdigest() == expected
    reference = subprocess.check_output(["git", "show", "1abcee21:cpp/cuda/wbpp_psf_kernels.cu"], cwd=root, text=True)
    before = subprocess.check_output(["git", "show", "a74a3013:cpp/cuda/wbpp_psf_kernels.cu"], cwd=root, text=True)
    marker = "__device__ double gaussian_exp(double x)"
    double = extract(source, marker)
    assert double == extract(reference, marker), "Original Double body changed"
    lower_marker = "template<class Real>\n__device__ Real gaussian_exp_r(Real x)"
    lower = extract(source, lower_marker)
    old_lower = extract(before, lower_marker)
    poly_begin = "    Real reduced=fma_rn("
    poly_end = "      polynomial=fma_rn(polynomial,reduced,Real(1)/Real(factorial[degree]));"
    def polynomial_text(text):
        return text[text.index(poly_begin):text.index(poly_end) + len(poly_end)]
    assert polynomial_text(lower) == polynomial_text(old_lower), "Real reduced/polynomial expressions changed"
    assert "static_cast<int>(exponent_double)" in lower and "to_int(exponent)" not in lower
    assert not a.out.exists(), "Refuse to overwrite a prior proof"
    a.out.mkdir(parents=True)
    shim = r'''#pragma once
#include <cmath>
#include <cstring>
#define __host__
#define __device__
using std::isfinite;using std::isnan;
inline double __fma_rn(double a,double b,double c){return std::fma(a,b,c);}
inline float __fmaf_rn(float a,float b,float c){return std::fma(a,b,c);}
inline double __dadd_rn(double a,double b){return a+b;}
inline double __dsub_rn(double a,double b){return a-b;}
inline double __dmul_rn(double a,double b){return a*b;}
inline double __ddiv_rn(double a,double b){return a/b;}
inline float __fadd_rn(float a,float b){return a+b;}
inline float __fsub_rn(float a,float b){return a-b;}
inline float __fmul_rn(float a,float b){return a*b;}
inline float __fdiv_rn(float a,float b){return a/b;}
inline long long __double_as_longlong(double x){long long b;std::memcpy(&b,&x,8);return b;}
inline double __longlong_as_double(unsigned long long b){double x;std::memcpy(&x,&b,8);return x;}
'''
    (a.out / "cuda_runtime.h").write_text(shim, encoding="utf8")
    cpp = '#include "wbpp_real.cuh"\n#include <cstdio>\n#include <cstdint>\n#include <limits>\n#include <vector>\n'
    cpp += "namespace frozen {\n" + extract(reference, marker) + "\n}\n"
    cpp += "namespace before {\n" + double + "\n" + old_lower + "\n}\n"
    cpp += "namespace after {\n" + double + "\n" + lower + "\n}\n"
    cpp += r'''
uint64_t bits(double x){uint64_t b;std::memcpy(&b,&x,8);return b;}
double frombits(uint64_t b){double x;std::memcpy(&x,&b,8);return x;}
// Independent modulo-2^64 bit arithmetic: no float-to-integer cast and no
// signed subtraction/addition overflow in the oracle.
double scale_oracle(double k){return frombits((bits(k+6755399441055744.0)-bits(6755399441055744.0)+uint64_t(1023))<<52);}
double scale_native(double k){long long integer=__double_as_longlong(k+6755399441055744.0)-__double_as_longlong(6755399441055744.0);
 return __longlong_as_double(static_cast<unsigned long long>(integer+1023)<<52);}
const char* cls(double x){return std::isnan(x)?"nan":std::isinf(x)?(x<0?"-inf":"+inf"):x==0?(std::signbit(x)?"-zero":"+zero"):"finite";}
template<class Real>Real oracle(Real x){
 using namespace glass_real;
 const double factorial[14]={1,1,2,6,24,120,720,5040,40320,362880,3628800,39916800,479001600,6227020800};
 double k=nearbyint(to_double(x)*1.4426950408889634074);Real exponent(k);
 Real reduced=fma_rn(exponent,Real(-.693145751953125),x);
 reduced=fma_rn(exponent,Real(-1.42860682030941723212e-6),reduced);
 Real polynomial=Real(1)/Real(factorial[13]);
 for(int degree=12;degree>=0;--degree)polynomial=fma_rn(polynomial,reduced,Real(1)/Real(factorial[degree]));
 double scale=scale_oracle(k);
 // A normal power of two scales every pair component exactly. The required
 // fast branch keeps the original Real multiplication/rounding, while the
 // outside branch explicitly uses native Double scale before the final cast.
 if(k>=-126&&k<=127)return polynomial*Real(scale);
 return Real(to_double(polynomial)*scale);
}
bool same(double a,double b){return (std::isnan(a)&&std::isnan(b))||bits(a)==bits(b);}
long lower_checks=0,double_checks=0,scale_checks=0,errors=0,changed_df=0,changed_float=0;
template<class Real>void check(double input,const char* label,bool report){
 Real x(input);double value=glass_real::to_double(after::gaussian_exp_r(x));
 double expected=glass_real::to_double(oracle(x));++lower_checks;
 if(!same(value,expected)){++errors;std::printf("FAIL type=%s input=%.17g actual=%s oracle=%s\n",label,input,cls(value),cls(expected));}
 double actual_input=glass_real::to_double(x),k=nearbyint(actual_input*1.4426950408889634074);
 // The old unbounded float-to-int conversion is deliberately NOT invoked on
 // nonfinite/huge inputs. The new path exercises these safely without a cast.
 if(std::isfinite(k)&&k>=-10000&&k<=10000){
  double old=glass_real::to_double(before::gaussian_exp_r(x));
  if(!same(old,value)){if(std::is_same<Real,float>::value)++changed_float;else ++changed_df;}
  if(report)std::printf("case %s input=%.17g k=%.17g scale_bits=%016llx old=%s after=%s oracle=%s\n",label,actual_input,k,(unsigned long long)bits(scale_oracle(k)),cls(old),cls(value),cls(expected));
 }else if(report)std::printf("case %s input=%s k=%s scale_bits=%016llx after=%s oracle=%s old_unsafe_cast_skipped\n",label,cls(actual_input),cls(k),(unsigned long long)bits(scale_oracle(k)),cls(value),cls(expected));
}
int main(){
 struct Boundary{double k;uint64_t expected;};
 Boundary exact[]={{-1022,0x0010000000000000ULL},{-1023,0x0000000000000000ULL},{-1024,0xfff0000000000000ULL},
  {-1025,0xffe0000000000000ULL},{-2046,0xc010000000000000ULL},
  {-150,0x3690000000000000ULL},{-149,0x36a0000000000000ULL},{-127,0x3800000000000000ULL},
  {-126,0x3810000000000000ULL},{127,0x47e0000000000000ULL},{128,0x47f0000000000000ULL}};
 for(auto b:exact){++scale_checks;if(bits(scale_native(b.k))!=b.expected||bits(scale_oracle(b.k))!=b.expected)++errors;
  std::printf("scale k=%.0f bits=%016llx class=%s\n",b.k,(unsigned long long)bits(scale_native(b.k)),cls(scale_native(b.k)));
  double center=b.k/1.4426950408889634074;
  check<float>(center,"fp32",true);check<glass_real::df64>(center,"df64",true);
  // Half-integer centers and adjacent representable Float32 values; a wider
  // Double-ULP neighborhood also resolves both sides for the df64 pair.
  for(double half:{b.k-.5,b.k+.5}){
   double h=half/1.4426950408889634074;
   for(int direction:{-1,0,1}){
    float f=float(h);if(direction)f=std::nextafter(f,direction<0?-INFINITY:INFINITY);
    check<float>(double(f),"fp32_half_neighbor",false);
    double d=h;for(int j=0;j<32&&direction;++j)d=std::nextafter(d,direction<0?-INFINITY:INFINITY);
    check<glass_real::df64>(d,"df64_half_neighbor",false);
   }
  }
 }
 std::vector<double> cases={0.,-0.,-INFINITY,INFINITY,std::numeric_limits<double>::quiet_NaN(),
   frombits(0xfff8000000000000ULL),std::numeric_limits<double>::max(),-std::numeric_limits<double>::max(),
   double(FLT_MAX),-double(FLT_MAX),1e20,-1e20,1e30,-1e30,6755399441055744.,-6755399441055744.};
 for(double x:cases){++scale_checks;if(bits(scale_native(x))!=bits(scale_oracle(x)))++errors;
  check<float>(x,"fp32_nonfinite_huge",true);check<glass_real::df64>(x,"df64_nonfinite_huge",true);}
 for(int i=0;i<=8192;++i)cases.push_back(-1500.+2500.*double(i)/8192.);
 for(double x:cases){double a=frozen::gaussian_exp(x),b=after::gaussian_exp_r<double>(x);++double_checks;if(!same(a,b))++errors;
  check<float>(x,"fp32_sweep",false);check<glass_real::df64>(x,"df64_sweep",false);}
 std::printf("{\"gpu_used\":false,\"scale_bit_checks\":%ld,\"native_double_checks\":%ld,\"lower_precision_oracle_checks\":%ld,\"mismatches\":%ld,\"changed_df_values\":%ld,\"changed_fp32_values\":%ld}\n",scale_checks,double_checks,lower_checks,errors,changed_df,changed_float);
 return errors!=0;
}
'''
    (a.out / "exp_boundary.cpp").write_text(cpp, encoding="utf8")
    vcvars = Path("C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat")
    cmd = a.out / "check.cmd"
    cmd.write_text('@echo off\ncall "' + str(vcvars) + '" >nul\ncl /nologo /std:c++17 /O2 /fp:strict /EHsc /I"' + str(a.out.resolve()) + '" /I"' + str(include) + '" "' + str((a.out / "exp_boundary.cpp").resolve()) + '" /Fe:"' + str((a.out / "exp_boundary.exe").resolve()) + '" /Fo:"' + str((a.out / "exp_boundary.obj").resolve()) + '"\n', encoding="utf8")
    result = subprocess.run(["cmd.exe", "/d", "/c", str(cmd.resolve())], capture_output=True, text=True, errors="replace")
    (a.out / "compile.log").write_text(result.stdout + result.stderr, encoding="utf8")
    assert result.returncode == 0, result.stdout + result.stderr
    checked = subprocess.run([str((a.out / "exp_boundary.exe").resolve())], capture_output=True, text=True)
    (a.out / "boundary_cases.txt").write_text(checked.stdout + checked.stderr, encoding="utf8")
    report = json.loads(checked.stdout.splitlines()[-1])
    report.update(original_double_function_text_exact=True, real_reduced_polynomial_text_exact=True,
                  shared_header=str(shared), shared_header_sha256=expected,
                  psf_source_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
                  nonfinite_and_huge_cases_skip_old_unsafe_cast=True,
                  host_nonfinite_comparison="NaN classification; all non-NaN values compared by bits",
                  host_only=True, compile_returncode=result.returncode)
    (a.out / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report))
    raise SystemExit(checked.returncode)


if __name__ == "__main__":
    main()
