#pragma once
constexpr double kSqrt2=1.414213562373095048801688724209698079;
__device__ double stable_hypot(double a,double b){
  a=fabs(a);b=fabs(b);if(a>b){double r=b/a;return a*sqrt(fma(r,r,1.0));}
  if(b==0)return 0;double r=a/b;return b*sqrt(fma(r,r,1.0));
}
// Direct registration experiment; original FP64 implementation remains above.
template<class Real>
__device__ reg_real::Scalar<Real> stable_hypot_r(reg_real::Scalar<Real> a,reg_real::Scalar<Real> b){
  a=reg_real::Math<Real>::abs(a);b=reg_real::Math<Real>::abs(b);if(a>b){reg_real::Scalar<Real> r=b/a;return a*reg_real::Math<Real>::sqrt(reg_real::Math<Real>::fma(r,r,reg_real::Scalar<Real>(1.0)));}
  if(b==0)return 0;reg_real::Scalar<Real> r=a/b;return b*reg_real::Math<Real>::sqrt(reg_real::Math<Real>::fma(r,r,reg_real::Scalar<Real>(1.0)));
}

__device__ __noinline__ bool bidiagonal_svd(double* a,double* w,double* v){
  double rv[9]={0},g=0,scale=0,anorm=0;int l=0;
  for(int i=0;i<9;++i){l=i+1;rv[i]=scale*g;g=scale=0;double sum=0;
    for(int k=i;k<9;++k)scale+=fabs(a[9*k+i]);
    if(scale!=0){for(int k=i;k<9;++k){a[9*k+i]*=(1.0/scale);sum+=a[9*k+i]*a[9*k+i];}
      double f=a[9*i+i];g=f>=0?-sqrt(sum):sqrt(sum);double h=fma(f,g,-sum);a[9*i+i]=f-g;
      for(int j=l;j<9;++j){sum=0;for(int k=i;k<9;++k)sum+=a[9*k+i]*a[9*k+j];f=sum*(1.0/h);
        for(int k=i;k<9;++k)a[9*k+j]=fma(f,a[9*k+i],a[9*k+j]);}
      for(int k=i;k<9;++k)a[9*k+i]*=scale;}
    w[i]=scale*g;g=scale=sum=0;
    if(i!=8){if(i==0){double t[8];for(int k=0;k<8;++k)t[k]=fabs(a[k+1]);scale=((t[0]+t[4])+(t[1]+t[5]))+((t[2]+t[6])+(t[3]+t[7]));}else for(int k=l;k<9;++k)scale+=fabs(a[9*i+k]);
      if(scale!=0){if(i==0){double t[8];for(int k=0;k<8;++k){a[k+1]/=scale;t[k]=a[k+1]*a[k+1];}sum=((t[0]+t[4])+(t[1]+t[5]))+((t[2]+t[6])+(t[3]+t[7]));}else for(int k=l;k<9;++k){a[9*i+k]*=(1.0/scale);sum+=a[9*i+k]*a[9*i+k];}
        double f=a[9*i+l];g=f>=0?-sqrt(sum):sqrt(sum);double h=fma(f,g,-sum);a[9*i+l]=f-g;
        for(int k=l;k<9;++k)rv[k]=a[9*i+k]*(1.0/h);
        for(int j=l;j<9;++j){sum=0;if(i==0){double t[8];for(int k=0;k<8;++k)t[k]=a[9*j+k+1]*a[k+1];sum=((t[0]+t[4])+(t[1]+t[5]))+((t[2]+t[6])+(t[3]+t[7]));}else for(int k=l;k<9;++k)sum+=a[9*j+k]*a[9*i+k];for(int k=l;k<9;++k)a[9*j+k]+=sum*rv[k];}
        for(int k=l;k<9;++k)a[9*i+k]*=scale;}}
    anorm=fmax(anorm,fabs(w[i])+fabs(rv[i]));}
  for(int i=8;i>=0;--i){if(i<8){if(g!=0){for(int j=l;j<9;++j)v[9*j+i]=a[9*i+j]/(a[9*i+l]*g);
          for(int j=l;j<9;++j){double sum=0;for(int k=l;k<9;++k)sum+=a[9*i+k]*v[9*k+j];for(int k=l;k<9;++k)v[9*k+j]=fma(sum,v[9*k+i],v[9*k+j]);}}
      for(int j=l;j<9;++j)v[9*i+j]=v[9*j+i]=0;}
    v[9*i+i]=1;g=rv[i];l=i;}
  for(int i=8;i>=0;--i){l=i+1;g=w[i];for(int j=l;j<9;++j)a[9*i+j]=0;
    if(g!=0){g=1/g;for(int j=l;j<9;++j){double sum=0;for(int k=l;k<9;++k)sum+=a[9*k+i]*a[9*k+j];double f=(sum/a[9*i+i])*g;
        for(int k=i;k<9;++k)a[9*k+j]=fma(f,a[9*k+i],a[9*k+j]);}for(int j=i;j<9;++j)a[9*j+i]*=g;}
    else for(int j=i;j<9;++j)a[9*j+i]=0;++a[9*i+i];}
  for(int k=8;k>=0;--k)for(int it=1;it<=30;++it){bool flag=true;int nm=0;
    for(l=k;l>=0;--l){nm=l-1;if(fabs(rv[l])+anorm==anorm){flag=false;break;}if(nm>=0&&fabs(w[nm])+anorm==anorm)break;}
    if(l<0)return false;
    if(flag){double c=0,s=1;for(int i=l;i<=k;++i){double f=s*rv[i];rv[i]=c*rv[i];if(fabs(f)+anorm==anorm)break;
        g=w[i];double h=stable_hypot(f,g);w[i]=h;h=1/h;c=g*h;s=-f*h;
        for(int j=0;j<9;++j){double y=a[9*j+nm],z=a[9*j+i];a[9*j+nm]=fma(y,c,z*s);a[9*j+i]=fma(z,c,-y*s);}}}
    double z=w[k];if(l==k){if(z<0){w[k]=-z;for(int j=0;j<9;++j)v[9*j+k]=-v[9*j+k];}break;}
    if(it==30)return false;
    double x=w[l];nm=k-1;double y=w[nm];g=rv[nm];double h=rv[k];double f=fma(g-h,g+h,(y-z)*(y+z))/(2*h*y);
    g=fabs(f)>1?stable_hypot(f,1):sqrt(1+f*f);f=fma(h,(y/(f+(f>=0?fabs(g):-fabs(g))))-h,(x-z)*(x+z))/x;
    double c=1,s=1;
    for(int j=l;j<=nm;++j){int i=j+1;g=rv[i];y=w[i];h=s*g;g=c*g;z=stable_hypot(f,h);rv[j]=z;double iz=1.0/z;c=f*iz;s=h*iz;
      f=fma(x,c,g*s);g=fma(g,c,-x*s);h=y*s;y*=c;
      for(int jj=0;jj<9;++jj){x=v[9*jj+j];z=v[9*jj+i];v[9*jj+j]=fma(x,c,z*s);v[9*jj+i]=fma(z,c,-x*s);}
      z=stable_hypot(f,h);w[j]=z;if(z!=0){z=1/z;c=f*z;s=h*z;}f=fma(s,y,c*g);x=fma(c,y,-s*g);
      for(int jj=0;jj<9;++jj){y=a[9*jj+j];z=a[9*jj+i];a[9*jj+j]=fma(y,c,z*s);a[9*jj+i]=fma(z,c,-y*s);}}
    rv[l]=0;rv[k]=f;w[k]=x;}
  return true;
}
// Direct registration experiment; original FP64 implementation remains above.
template<class Real>
__device__ __noinline__ bool bidiagonal_svd_r(double*  a,double*  w,double*  v){
  double rv[9]={double(0)};reg_real::Scalar<Real> g=0;reg_real::Scalar<Real> scale=0;reg_real::Scalar<Real> anorm=0;int l=0;
  for(int i=0;i<9;++i){l=i+1;reg_real::Buffer<Real>(const_cast<double*>(rv))[i]=scale*g;g=scale=0;reg_real::Scalar<Real> sum=0;
    for(int k=i;k<9;++k)scale+=reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+i]);
    if(scale!=0){for(int k=i;k<9;++k){reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+i]*=(reg_real::Scalar<Real>(1.0)/scale);sum+=reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+i]*reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+i];}
      reg_real::Scalar<Real> f=reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+i];g=f>=0?-reg_real::Math<Real>::sqrt(sum):reg_real::Math<Real>::sqrt(sum);reg_real::Scalar<Real> h=reg_real::Math<Real>::fma(f,g,-sum);reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+i]=f-g;
      for(int j=l;j<9;++j){sum=0;for(int k=i;k<9;++k)sum+=reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+i]*reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+j];f=sum*(reg_real::Scalar<Real>(1.0)/h);
        for(int k=i;k<9;++k)reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+j]=reg_real::Math<Real>::fma(f,reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+i],reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+j]);}
      for(int k=i;k<9;++k)reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+i]*=scale;}
    reg_real::Buffer<Real>(const_cast<double*>(w))[i]=scale*g;g=scale=sum=0;
    if(i!=8){if(i==0){double t[8];for(int k=0;k<8;++k)reg_real::Buffer<Real>(const_cast<double*>(t))[k]=reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(a))[k+1]);scale=((reg_real::Buffer<Real>(const_cast<double*>(t))[0]+reg_real::Buffer<Real>(const_cast<double*>(t))[4])+(reg_real::Buffer<Real>(const_cast<double*>(t))[1]+reg_real::Buffer<Real>(const_cast<double*>(t))[5]))+((reg_real::Buffer<Real>(const_cast<double*>(t))[2]+reg_real::Buffer<Real>(const_cast<double*>(t))[6])+(reg_real::Buffer<Real>(const_cast<double*>(t))[3]+reg_real::Buffer<Real>(const_cast<double*>(t))[7]));}else for(int k=l;k<9;++k)scale+=reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+k]);
      if(scale!=0){if(i==0){double t[8];for(int k=0;k<8;++k){reg_real::Buffer<Real>(const_cast<double*>(a))[k+1]/=scale;reg_real::Buffer<Real>(const_cast<double*>(t))[k]=reg_real::Buffer<Real>(const_cast<double*>(a))[k+1]*reg_real::Buffer<Real>(const_cast<double*>(a))[k+1];}sum=((reg_real::Buffer<Real>(const_cast<double*>(t))[0]+reg_real::Buffer<Real>(const_cast<double*>(t))[4])+(reg_real::Buffer<Real>(const_cast<double*>(t))[1]+reg_real::Buffer<Real>(const_cast<double*>(t))[5]))+((reg_real::Buffer<Real>(const_cast<double*>(t))[2]+reg_real::Buffer<Real>(const_cast<double*>(t))[6])+(reg_real::Buffer<Real>(const_cast<double*>(t))[3]+reg_real::Buffer<Real>(const_cast<double*>(t))[7]));}else for(int k=l;k<9;++k){reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+k]*=(reg_real::Scalar<Real>(1.0)/scale);sum+=reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+k]*reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+k];}
        reg_real::Scalar<Real> f=reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+l];g=f>=0?-reg_real::Math<Real>::sqrt(sum):reg_real::Math<Real>::sqrt(sum);reg_real::Scalar<Real> h=reg_real::Math<Real>::fma(f,g,-sum);reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+l]=f-g;
        for(int k=l;k<9;++k)reg_real::Buffer<Real>(const_cast<double*>(rv))[k]=reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+k]*(reg_real::Scalar<Real>(1.0)/h);
        for(int j=l;j<9;++j){sum=0;if(i==0){double t[8];for(int k=0;k<8;++k)reg_real::Buffer<Real>(const_cast<double*>(t))[k]=reg_real::Buffer<Real>(const_cast<double*>(a))[9*j+k+1]*reg_real::Buffer<Real>(const_cast<double*>(a))[k+1];sum=((reg_real::Buffer<Real>(const_cast<double*>(t))[0]+reg_real::Buffer<Real>(const_cast<double*>(t))[4])+(reg_real::Buffer<Real>(const_cast<double*>(t))[1]+reg_real::Buffer<Real>(const_cast<double*>(t))[5]))+((reg_real::Buffer<Real>(const_cast<double*>(t))[2]+reg_real::Buffer<Real>(const_cast<double*>(t))[6])+(reg_real::Buffer<Real>(const_cast<double*>(t))[3]+reg_real::Buffer<Real>(const_cast<double*>(t))[7]));}else for(int k=l;k<9;++k)sum+=reg_real::Buffer<Real>(const_cast<double*>(a))[9*j+k]*reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+k];for(int k=l;k<9;++k)reg_real::Buffer<Real>(const_cast<double*>(a))[9*j+k]+=sum*reg_real::Buffer<Real>(const_cast<double*>(rv))[k];}
        for(int k=l;k<9;++k)reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+k]*=scale;}}
    anorm=reg_real::Math<Real>::max(anorm,reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(w))[i])+reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(rv))[i]));}
  for(int i=8;i>=0;--i){if(i<8){if(g!=0){for(int j=l;j<9;++j)reg_real::Buffer<Real>(const_cast<double*>(v))[9*j+i]=reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+j]/(reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+l]*g);
          for(int j=l;j<9;++j){reg_real::Scalar<Real> sum=0;for(int k=l;k<9;++k)sum+=reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+k]*reg_real::Buffer<Real>(const_cast<double*>(v))[9*k+j];for(int k=l;k<9;++k)reg_real::Buffer<Real>(const_cast<double*>(v))[9*k+j]=reg_real::Math<Real>::fma(sum,reg_real::Buffer<Real>(const_cast<double*>(v))[9*k+i],reg_real::Buffer<Real>(const_cast<double*>(v))[9*k+j]);}}
      for(int j=l;j<9;++j)reg_real::Buffer<Real>(const_cast<double*>(v))[9*i+j]=reg_real::Buffer<Real>(const_cast<double*>(v))[9*j+i]=0;}
    reg_real::Buffer<Real>(const_cast<double*>(v))[9*i+i]=1;g=reg_real::Buffer<Real>(const_cast<double*>(rv))[i];l=i;}
  for(int i=8;i>=0;--i){l=i+1;g=reg_real::Buffer<Real>(const_cast<double*>(w))[i];for(int j=l;j<9;++j)reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+j]=0;
    if(g!=0){g=1/g;for(int j=l;j<9;++j){reg_real::Scalar<Real> sum=0;for(int k=l;k<9;++k)sum+=reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+i]*reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+j];reg_real::Scalar<Real> f=(sum/reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+i])*g;
        for(int k=i;k<9;++k)reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+j]=reg_real::Math<Real>::fma(f,reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+i],reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+j]);}for(int j=i;j<9;++j)reg_real::Buffer<Real>(const_cast<double*>(a))[9*j+i]*=g;}
    else for(int j=i;j<9;++j)reg_real::Buffer<Real>(const_cast<double*>(a))[9*j+i]=0;++reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+i];}
  for(int k=8;k>=0;--k)for(int it=1;it<=30;++it){bool flag=true;int nm=0;
    for(l=k;l>=0;--l){nm=l-1;if(reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(rv))[l])+anorm==anorm){flag=false;break;}if(nm>=0&&reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(w))[nm])+anorm==anorm)break;}
    if(l<0)return false;
    if(flag){reg_real::Scalar<Real> c=0,s=1;for(int i=l;i<=k;++i){reg_real::Scalar<Real> f=s*reg_real::Buffer<Real>(const_cast<double*>(rv))[i];reg_real::Buffer<Real>(const_cast<double*>(rv))[i]=c*reg_real::Buffer<Real>(const_cast<double*>(rv))[i];if(reg_real::Math<Real>::abs(f)+anorm==anorm)break;
        g=reg_real::Buffer<Real>(const_cast<double*>(w))[i];reg_real::Scalar<Real> h=stable_hypot_r<Real>(f,g);reg_real::Buffer<Real>(const_cast<double*>(w))[i]=h;h=1/h;c=g*h;s=-f*h;
        for(int j=0;j<9;++j){reg_real::Scalar<Real> y=reg_real::Buffer<Real>(const_cast<double*>(a))[9*j+nm],z=reg_real::Buffer<Real>(const_cast<double*>(a))[9*j+i];reg_real::Buffer<Real>(const_cast<double*>(a))[9*j+nm]=reg_real::Math<Real>::fma(y,c,z*s);reg_real::Buffer<Real>(const_cast<double*>(a))[9*j+i]=reg_real::Math<Real>::fma(z,c,-y*s);}}}
    reg_real::Scalar<Real> z=reg_real::Buffer<Real>(const_cast<double*>(w))[k];if(l==k){if(z<0){reg_real::Buffer<Real>(const_cast<double*>(w))[k]=-z;for(int j=0;j<9;++j)reg_real::Buffer<Real>(const_cast<double*>(v))[9*j+k]=-reg_real::Buffer<Real>(const_cast<double*>(v))[9*j+k];}break;}
    if(it==30)return false;
    reg_real::Scalar<Real> x=reg_real::Buffer<Real>(const_cast<double*>(w))[l];nm=k-1;reg_real::Scalar<Real> y=reg_real::Buffer<Real>(const_cast<double*>(w))[nm];g=reg_real::Buffer<Real>(const_cast<double*>(rv))[nm];reg_real::Scalar<Real> h=reg_real::Buffer<Real>(const_cast<double*>(rv))[k];reg_real::Scalar<Real> f=reg_real::Math<Real>::fma(g-h,g+h,(y-z)*(y+z))/(2*h*y);
    g=reg_real::Math<Real>::abs(f)>1?stable_hypot_r<Real>(f,1):reg_real::Math<Real>::sqrt(1+f*f);f=reg_real::Math<Real>::fma(h,(y/(f+(f>=0?reg_real::Math<Real>::abs(g):-reg_real::Math<Real>::abs(g))))-h,(x-z)*(x+z))/x;
    reg_real::Scalar<Real> c=1,s=1;
    for(int j=l;j<=nm;++j){int i=j+1;g=reg_real::Buffer<Real>(const_cast<double*>(rv))[i];y=reg_real::Buffer<Real>(const_cast<double*>(w))[i];h=s*g;g=c*g;z=stable_hypot_r<Real>(f,h);reg_real::Buffer<Real>(const_cast<double*>(rv))[j]=z;reg_real::Scalar<Real> iz=reg_real::Scalar<Real>(1.0)/z;c=f*iz;s=h*iz;
      f=reg_real::Math<Real>::fma(x,c,g*s);g=reg_real::Math<Real>::fma(g,c,-x*s);h=y*s;y*=c;
      for(int jj=0;jj<9;++jj){x=reg_real::Buffer<Real>(const_cast<double*>(v))[9*jj+j];z=reg_real::Buffer<Real>(const_cast<double*>(v))[9*jj+i];reg_real::Buffer<Real>(const_cast<double*>(v))[9*jj+j]=reg_real::Math<Real>::fma(x,c,z*s);reg_real::Buffer<Real>(const_cast<double*>(v))[9*jj+i]=reg_real::Math<Real>::fma(z,c,-x*s);}
      z=stable_hypot_r<Real>(f,h);reg_real::Buffer<Real>(const_cast<double*>(w))[j]=z;if(z!=0){z=1/z;c=f*z;s=h*z;}f=reg_real::Math<Real>::fma(s,y,c*g);x=reg_real::Math<Real>::fma(c,y,-s*g);
      for(int jj=0;jj<9;++jj){y=reg_real::Buffer<Real>(const_cast<double*>(a))[9*jj+j];z=reg_real::Buffer<Real>(const_cast<double*>(a))[9*jj+i];reg_real::Buffer<Real>(const_cast<double*>(a))[9*jj+j]=reg_real::Math<Real>::fma(y,c,z*s);reg_real::Buffer<Real>(const_cast<double*>(a))[9*jj+i]=reg_real::Math<Real>::fma(z,c,-y*s);}}
    reg_real::Buffer<Real>(const_cast<double*>(rv))[l]=0;reg_real::Buffer<Real>(const_cast<double*>(rv))[k]=f;reg_real::Buffer<Real>(const_cast<double*>(w))[k]=x;}
  return true;
}

__device__ __noinline__ void jacobi9(double* R,double* W,double* V){for(int i=0;i<81;++i)V[i]=(i%10==0)?1:0;
  for(int sweep=0;sweep<60;++sweep){bool changed=false;
    for(int a=0;a<8;++a)for(int b=a+1;b<9;++b){double aa=0,bb=0,ab=0;
      for(int i=0;i<9;++i){aa+=R[9*i+a]*R[9*i+a];bb+=R[9*i+b]*R[9*i+b];ab+=R[9*i+a]*R[9*i+b];}
      if(ab==0||!(fabs(ab)/sqrt(aa*bb)>4.440892098500626e-16))continue;
      double z=(bb-aa)*(0.5/ab),t=(z>=0?1.0:-1.0)/(fabs(z)+sqrt(fma(z,z,1.0)));double c=1/sqrt(fma(t,t,1.0)),s=c*t;changed=true;
      for(int i=0;i<9;++i){double x=R[9*i+a],y=R[9*i+b];R[9*i+a]=fma(c,x,-s*y);R[9*i+b]=fma(s,x,c*y);
        x=V[9*i+a];y=V[9*i+b];V[9*i+a]=fma(c,x,-s*y);V[9*i+b]=fma(s,x,c*y);}}
    if(!changed)break;}
  for(int j=0;j<9;++j){double z=0;for(int i=0;i<9;++i)z+=R[9*i+j]*R[9*i+j];W[j]=sqrt(z);}
}
// Direct registration experiment; original FP64 implementation remains above.
template<class Real>
__device__ __noinline__ void jacobi9_r(double*  R,double*  W,double*  V){for(int i=0;i<81;++i)reg_real::Buffer<Real>(const_cast<double*>(V))[i]=(i%10==0)?1:0;
  for(int sweep=0;sweep<60;++sweep){bool changed=false;
    for(int a=0;a<8;++a)for(int b=a+1;b<9;++b){reg_real::Scalar<Real> aa=0,bb=0,ab=0;
      for(int i=0;i<9;++i){aa+=reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+a]*reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+a];bb+=reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+b]*reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+b];ab+=reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+a]*reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+b];}
      if(ab==0||!(reg_real::Math<Real>::abs(ab)/reg_real::Math<Real>::sqrt(aa*bb)>reg_real::Scalar<Real>(4.440892098500626e-16)))continue;
      reg_real::Scalar<Real> z=(bb-aa)*(reg_real::Scalar<Real>(0.5)/ab),t=(z>=0?reg_real::Scalar<Real>(1.0):-reg_real::Scalar<Real>(1.0))/(reg_real::Math<Real>::abs(z)+reg_real::Math<Real>::sqrt(reg_real::Math<Real>::fma(z,z,reg_real::Scalar<Real>(1.0))));reg_real::Scalar<Real> c=1/reg_real::Math<Real>::sqrt(reg_real::Math<Real>::fma(t,t,reg_real::Scalar<Real>(1.0))),s=c*t;changed=true;
      for(int i=0;i<9;++i){reg_real::Scalar<Real> x=reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+a],y=reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+b];reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+a]=reg_real::Math<Real>::fma(c,x,-s*y);reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+b]=reg_real::Math<Real>::fma(s,x,c*y);
        x=reg_real::Buffer<Real>(const_cast<double*>(V))[9*i+a];y=reg_real::Buffer<Real>(const_cast<double*>(V))[9*i+b];reg_real::Buffer<Real>(const_cast<double*>(V))[9*i+a]=reg_real::Math<Real>::fma(c,x,-s*y);reg_real::Buffer<Real>(const_cast<double*>(V))[9*i+b]=reg_real::Math<Real>::fma(s,x,c*y);}}
    if(!changed)break;}
  for(int j=0;j<9;++j){reg_real::Scalar<Real> z=0;for(int i=0;i<9;++i)z+=reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+j]*reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+j];reg_real::Buffer<Real>(const_cast<double*>(W))[j]=reg_real::Math<Real>::sqrt(z);}
}

__device__ bool inverse3(const double* a,double* b){
  double d1=fma(a[4],a[8],-a[5]*a[7]),d2=fma(a[5],a[6],-a[3]*a[8]),d3=fma(a[3],a[7],-a[4]*a[6]);
  double d=fma(a[2],d3,fma(a[1],d2,a[0]*d1));if(d==0)return false;double r=1.0/d;
  b[0]=d1*r;b[1]=fma(a[7],a[2],-a[8]*a[1])*r;b[2]=fma(a[1],a[5],-a[4]*a[2])*r;
  b[3]=d2*r;b[4]=fma(a[8],a[0],-a[2]*a[6])*r;b[5]=fma(a[2],a[3],-a[0]*a[5])*r;
  b[6]=d3*r;b[7]=fma(a[6],a[1],-a[0]*a[7])*r;b[8]=fma(a[0],a[4],-a[1]*a[3])*r;return true;
}
// Direct registration experiment; original FP64 implementation remains above.
template<class Real>
__device__ bool inverse3_r(const double*  a,double*  b){
  reg_real::Scalar<Real> d1=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(a))[4],reg_real::Buffer<Real>(const_cast<double*>(a))[8],-reg_real::Buffer<Real>(const_cast<double*>(a))[5]*reg_real::Buffer<Real>(const_cast<double*>(a))[7]);reg_real::Scalar<Real> d2=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(a))[5],reg_real::Buffer<Real>(const_cast<double*>(a))[6],-reg_real::Buffer<Real>(const_cast<double*>(a))[3]*reg_real::Buffer<Real>(const_cast<double*>(a))[8]);reg_real::Scalar<Real> d3=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(a))[3],reg_real::Buffer<Real>(const_cast<double*>(a))[7],-reg_real::Buffer<Real>(const_cast<double*>(a))[4]*reg_real::Buffer<Real>(const_cast<double*>(a))[6]);
  reg_real::Scalar<Real> d=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(a))[2],d3,reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(a))[1],d2,reg_real::Buffer<Real>(const_cast<double*>(a))[0]*d1));if(d==0)return false;reg_real::Scalar<Real> r=reg_real::Scalar<Real>(1.0)/d;
  reg_real::Buffer<Real>(const_cast<double*>(b))[0]=d1*r;reg_real::Buffer<Real>(const_cast<double*>(b))[1]=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(a))[7],reg_real::Buffer<Real>(const_cast<double*>(a))[2],-reg_real::Buffer<Real>(const_cast<double*>(a))[8]*reg_real::Buffer<Real>(const_cast<double*>(a))[1])*r;reg_real::Buffer<Real>(const_cast<double*>(b))[2]=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(a))[1],reg_real::Buffer<Real>(const_cast<double*>(a))[5],-reg_real::Buffer<Real>(const_cast<double*>(a))[4]*reg_real::Buffer<Real>(const_cast<double*>(a))[2])*r;
  reg_real::Buffer<Real>(const_cast<double*>(b))[3]=d2*r;reg_real::Buffer<Real>(const_cast<double*>(b))[4]=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(a))[8],reg_real::Buffer<Real>(const_cast<double*>(a))[0],-reg_real::Buffer<Real>(const_cast<double*>(a))[2]*reg_real::Buffer<Real>(const_cast<double*>(a))[6])*r;reg_real::Buffer<Real>(const_cast<double*>(b))[5]=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(a))[2],reg_real::Buffer<Real>(const_cast<double*>(a))[3],-reg_real::Buffer<Real>(const_cast<double*>(a))[0]*reg_real::Buffer<Real>(const_cast<double*>(a))[5])*r;
  reg_real::Buffer<Real>(const_cast<double*>(b))[6]=d3*r;reg_real::Buffer<Real>(const_cast<double*>(b))[7]=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(a))[6],reg_real::Buffer<Real>(const_cast<double*>(a))[1],-reg_real::Buffer<Real>(const_cast<double*>(a))[0]*reg_real::Buffer<Real>(const_cast<double*>(a))[7])*r;reg_real::Buffer<Real>(const_cast<double*>(b))[8]=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(a))[0],reg_real::Buffer<Real>(const_cast<double*>(a))[4],-reg_real::Buffer<Real>(const_cast<double*>(a))[1]*reg_real::Buffer<Real>(const_cast<double*>(a))[3])*r;return true;
}

__device__ void multiply3(const double* A,const double* B,double* C) {
  for(int i=0;i<3;++i)for(int j=0;j<3;++j){double s=0;for(int k=0;k<3;++k)s+=A[3*i+k]*B[3*k+j];C[3*i+j]=s;}
}
// Direct registration experiment; original FP64 implementation remains above.
template<class Real>
__device__ void multiply3_r(const double*  A,const double*  B,double*  C) {
  for(int i=0;i<3;++i)for(int j=0;j<3;++j){reg_real::Scalar<Real> s=0;for(int k=0;k<3;++k)s+=reg_real::Buffer<Real>(const_cast<double*>(A))[3*i+k]*reg_real::Buffer<Real>(const_cast<double*>(B))[3*k+j];reg_real::Buffer<Real>(const_cast<double*>(C))[3*i+j]=s;}
}

__device__ __noinline__ bool dlt(const double* p,const double* q,const int* ids,int n,double* H,double* A) {
  if(n<4)return false;double cx=0,cy=0,cu=0,cv=0;
  for(int j=0;j<n;++j){int i=ids[j];cx+=p[2*i];cy+=p[2*i+1];cu+=q[2*i];cv+=q[2*i+1];}
  double inv_n=1.0/n;cx*=inv_n;cy*=inv_n;cu*=inv_n;cv*=inv_n;double d1=0,d2=0;
  for(int j=0;j<n;++j){int i=ids[j];double x=p[2*i]-cx,y=p[2*i+1]-cy,u=q[2*i]-cu,v=q[2*i+1]-cv;
    d1+=sqrt(x*x+y*y);d2+=sqrt(u*u+v*v);}
  d1/=n;d2/=n;if(!(d1>0&&d2>0)||!isfinite(d1)||!isfinite(d2))return false;
  double s1=kSqrt2/d1,s2=kSqrt2/d2;
  int rows=max(2*n,9);for(int i=0;i<rows*9;++i)A[i]=0;
  for(int j=0;j<n;++j){int i=ids[j];double x=s1*(p[2*i]-cx),y=s1*(p[2*i+1]-cy),u=s2*(q[2*i]-cu),v=s2*(q[2*i+1]-cv);
    double* a=A+18*j;double* b=a+9;
    a[3]=-x;a[4]=-y;a[5]=-1;a[6]=v*x;a[7]=v*y;a[8]=v;
    b[0]=x;b[1]=y;b[2]=1;b[6]=-u*x;b[7]=-u*y;b[8]=-u;}
  if(n>4)for(int k=0;k<9;++k){double sums[9]={0};double norm=0,x0=A[9*k+k];
    for(int i=k+1;i<rows;++i){double t=A[9*i+k];norm+=t*t;for(int j=k+1;j<9;++j)sums[j]+=t*A[9*i+j];}
    if(norm==0)continue;double alpha=sqrt(x0*x0+norm);if(x0>0)alpha=-alpha;
    double v0=x0-alpha,tau=2/(v0*v0+norm);
    for(int j=k+1;j<9;++j){sums[j]=tau*(sums[j]+v0*A[9*k+j]);A[9*k+j]-=sums[j]*v0;}
    for(int i=k+1;i<rows;++i){double t=A[9*i+k];for(int j=k+1;j<9;++j)A[9*i+j]-=sums[j]*t;}
    A[9*k+k]=alpha;}
  double R[81],V[81],W[9];for(int i=0;i<9;++i)for(int j=0;j<9;++j){R[9*i+j]=(n<=4||j>=i)?A[9*i+j]:0;V[9*i+j]=(i==j)?1:0;}
  double cmin=0,cmax=0;for(int j=0;j<9;++j){double z=0;for(int i=0;i<9;++i)z+=R[9*i+j]*R[9*i+j];
    if(z>0){if(cmin==0||z<cmin)cmin=z;if(cmax==0||z>cmax)cmax=z;}}
  bool jacobi=cmin<=0||cmax/cmin>1e12;
  if(!jacobi){if(!bidiagonal_svd(R,W,V))return false;}
  else jacobi9(R,W,V);
  // Native SVD orders descending with selection swaps; the last column of V
  // is the DLT null vector, including an exact-zero singular value for n=4.
  for(int i=0;i<8;++i){int k=i;for(int j=i+1;j<9;++j)if(W[j]>W[k])k=j;
    if(k!=i){double w=W[i];W[i]=W[k];W[k]=w;for(int r=0;r<9;++r){double x=V[9*r+i];V[9*r+i]=V[9*r+k];V[9*r+k]=x;}}}
  double T1[9]={s1,0,-s1*cx,0,s1,-s1*cy,0,0,1},T2[9]={s2,0,-s2*cu,0,s2,-s2*cv,0,0,1},T2i[9],N[9],tmp[9];
  if(!inverse3(T2,T2i))return false;
  for(int i=0;i<9;++i)N[i]=V[9*i+8];if(fabs(N[8])<=2.220446049250313e-16)return false;
  multiply3(T2i,N,tmp);multiply3(tmp,T1,H);
  if(fabs(H[8])<=2.220446049250313e-16)return false;
  double factor=1/H[8];for(int i=0;i<9;++i){H[i]*=factor;if(!isfinite(H[i]))return false;}
  return true;
}
// Direct registration experiment; original FP64 implementation remains above.
template<class Real>
__device__ __noinline__ bool dlt_r(const double*  p,const double*  q,const int* ids,int n,double*  H,double*  A) {
  if(n<4)return false;reg_real::Scalar<Real> cx=0,cy=0,cu=0,cv=0;
  for(int j=0;j<n;++j){int i=ids[j];cx+=reg_real::Buffer<Real>(const_cast<double*>(p))[2*i];cy+=reg_real::Buffer<Real>(const_cast<double*>(p))[2*i+1];cu+=reg_real::Buffer<Real>(const_cast<double*>(q))[2*i];cv+=reg_real::Buffer<Real>(const_cast<double*>(q))[2*i+1];}
  reg_real::Scalar<Real> inv_n=reg_real::Scalar<Real>(1.0)/n;cx*=inv_n;cy*=inv_n;cu*=inv_n;cv*=inv_n;reg_real::Scalar<Real> d1=0,d2=0;
  for(int j=0;j<n;++j){int i=ids[j];reg_real::Scalar<Real> x=reg_real::Buffer<Real>(const_cast<double*>(p))[2*i]-cx,y=reg_real::Buffer<Real>(const_cast<double*>(p))[2*i+1]-cy,u=reg_real::Buffer<Real>(const_cast<double*>(q))[2*i]-cu,v=reg_real::Buffer<Real>(const_cast<double*>(q))[2*i+1]-cv;
    d1+=reg_real::Math<Real>::sqrt(x*x+y*y);d2+=reg_real::Math<Real>::sqrt(u*u+v*v);}
  d1/=n;d2/=n;if(!(d1>0&&d2>0)||!reg_real::Math<Real>::isfinite(d1)||!reg_real::Math<Real>::isfinite(d2))return false;
  reg_real::Scalar<Real> s1=kSqrt2/d1,s2=kSqrt2/d2;
  int rows=max(2*n,9);for(int i=0;i<rows*9;++i)reg_real::Buffer<Real>(const_cast<double*>(A))[i]=0;
  for(int j=0;j<n;++j){int i=ids[j];reg_real::Scalar<Real> x=s1*(reg_real::Buffer<Real>(const_cast<double*>(p))[2*i]-cx),y=s1*(reg_real::Buffer<Real>(const_cast<double*>(p))[2*i+1]-cy),u=s2*(reg_real::Buffer<Real>(const_cast<double*>(q))[2*i]-cu),v=s2*(reg_real::Buffer<Real>(const_cast<double*>(q))[2*i+1]-cv);
    double*  a=A+18*j;double*  b=a+9;
    reg_real::Buffer<Real>(const_cast<double*>(a))[3]=-x;reg_real::Buffer<Real>(const_cast<double*>(a))[4]=-y;reg_real::Buffer<Real>(const_cast<double*>(a))[5]=-1;reg_real::Buffer<Real>(const_cast<double*>(a))[6]=v*x;reg_real::Buffer<Real>(const_cast<double*>(a))[7]=v*y;reg_real::Buffer<Real>(const_cast<double*>(a))[8]=v;
    reg_real::Buffer<Real>(const_cast<double*>(b))[0]=x;reg_real::Buffer<Real>(const_cast<double*>(b))[1]=y;reg_real::Buffer<Real>(const_cast<double*>(b))[2]=1;reg_real::Buffer<Real>(const_cast<double*>(b))[6]=-u*x;reg_real::Buffer<Real>(const_cast<double*>(b))[7]=-u*y;reg_real::Buffer<Real>(const_cast<double*>(b))[8]=-u;}
  if(n>4)for(int k=0;k<9;++k){double sums[9]={double(0)};reg_real::Scalar<Real> norm=0,x0=reg_real::Buffer<Real>(const_cast<double*>(A))[9*k+k];
    for(int i=k+1;i<rows;++i){reg_real::Scalar<Real> t=reg_real::Buffer<Real>(const_cast<double*>(A))[9*i+k];norm+=t*t;for(int j=k+1;j<9;++j)reg_real::Buffer<Real>(const_cast<double*>(sums))[j]+=t*reg_real::Buffer<Real>(const_cast<double*>(A))[9*i+j];}
    if(norm==0)continue;reg_real::Scalar<Real> alpha=reg_real::Math<Real>::sqrt(x0*x0+norm);if(x0>0)alpha=-alpha;
    reg_real::Scalar<Real> v0=x0-alpha,tau=2/(v0*v0+norm);
    for(int j=k+1;j<9;++j){reg_real::Buffer<Real>(const_cast<double*>(sums))[j]=tau*(reg_real::Buffer<Real>(const_cast<double*>(sums))[j]+v0*reg_real::Buffer<Real>(const_cast<double*>(A))[9*k+j]);reg_real::Buffer<Real>(const_cast<double*>(A))[9*k+j]-=reg_real::Buffer<Real>(const_cast<double*>(sums))[j]*v0;}
    for(int i=k+1;i<rows;++i){reg_real::Scalar<Real> t=reg_real::Buffer<Real>(const_cast<double*>(A))[9*i+k];for(int j=k+1;j<9;++j)reg_real::Buffer<Real>(const_cast<double*>(A))[9*i+j]-=reg_real::Buffer<Real>(const_cast<double*>(sums))[j]*t;}
    reg_real::Buffer<Real>(const_cast<double*>(A))[9*k+k]=alpha;}
  double R[81];double V[81];double W[9];for(int i=0;i<9;++i)for(int j=0;j<9;++j){reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+j]=(n<=4||j>=i)?reg_real::Scalar<Real>(reg_real::Buffer<Real>(const_cast<double*>(A))[9*i+j]):reg_real::Scalar<Real>(0);reg_real::Buffer<Real>(const_cast<double*>(V))[9*i+j]=(i==j)?1:0;}
  reg_real::Scalar<Real> cmin=0,cmax=0;for(int j=0;j<9;++j){reg_real::Scalar<Real> z=0;for(int i=0;i<9;++i)z+=reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+j]*reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+j];
    if(z>0){if(cmin==0||z<cmin)cmin=z;if(cmax==0||z>cmax)cmax=z;}}
  bool jacobi=cmin<=0||cmax/cmin>reg_real::Scalar<Real>(1e12);
  if(!jacobi){if(!bidiagonal_svd_r<Real>(R,W,V))return false;}
  else jacobi9_r<Real>(R,W,V);
  // Native SVD orders descending with selection swaps; the last column of V
  // is the DLT null vector, including an exact-zero singular value for n=reg_real::Scalar<Real>(4.)
  for(int i=0;i<8;++i){int k=i;for(int j=i+1;j<9;++j)if(reg_real::Buffer<Real>(const_cast<double*>(W))[j]>reg_real::Buffer<Real>(const_cast<double*>(W))[k])k=j;
    if(k!=i){reg_real::Scalar<Real> w=reg_real::Buffer<Real>(const_cast<double*>(W))[i];reg_real::Buffer<Real>(const_cast<double*>(W))[i]=reg_real::Buffer<Real>(const_cast<double*>(W))[k];reg_real::Buffer<Real>(const_cast<double*>(W))[k]=w;for(int r=0;r<9;++r){reg_real::Scalar<Real> x=reg_real::Buffer<Real>(const_cast<double*>(V))[9*r+i];reg_real::Buffer<Real>(const_cast<double*>(V))[9*r+i]=reg_real::Buffer<Real>(const_cast<double*>(V))[9*r+k];reg_real::Buffer<Real>(const_cast<double*>(V))[9*r+k]=x;}}}
  double T1[9]={double(s1),double(0),double(-s1*cx),double(0),double(s1),double(-s1*cy),double(0),double(0),double(1)};double T2[9]={double(s2),double(0),double(-s2*cu),double(0),double(s2),double(-s2*cv),double(0),double(0),double(1)};double T2i[9];double N[9];double tmp[9];
  if(!inverse3_r<Real>(T2,T2i))return false;
  for(int i=0;i<9;++i)reg_real::Buffer<Real>(const_cast<double*>(N))[i]=reg_real::Buffer<Real>(const_cast<double*>(V))[9*i+8];if(reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(N))[8])<=reg_real::Scalar<Real>(2.220446049250313e-16))return false;
  multiply3_r<Real>(T2i,N,tmp);multiply3_r<Real>(tmp,T1,H);
  if(reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(H))[8])<=reg_real::Scalar<Real>(2.220446049250313e-16))return false;
  reg_real::Scalar<Real> factor=1/reg_real::Buffer<Real>(const_cast<double*>(H))[8];for(int i=0;i<9;++i){reg_real::Buffer<Real>(const_cast<double*>(H))[i]*=factor;if(!reg_real::Math<Real>::isfinite(reg_real::Buffer<Real>(const_cast<double*>(H))[i]))return false;}
  return true;
}
