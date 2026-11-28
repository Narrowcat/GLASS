// Independent variable-beta Moffat specialization. Included in the private PSF namespace.
namespace variable_moffat {
constexpr int D=8;
template<class Real> struct Model {
 Real A,B,ct,st,irho,isx,isy,dth,inv,cq,cs,beta;
 __device__ explicit Model(const double* p) {
   A=Real(p[1]);B=Real(p[0]);beta=Real(p[7]);double ds,dc;glass_wbpp_psf_sincos(p[6],ds,dc);st=Real(ds);ct=Real(dc);
   isx=Real(1)/Real(p[4]);isy=Real(1)/Real(p[5]);Real rho=glass_real::abs_(Real(p[5])*isx);irho=Real(1)/rho;dth=irho-rho;
   inv=Real(1)/(Real(p[4])*Real(p[4]));cq=-beta*inv;cs=((Real(2)*beta)*inv)*isx;
 }
 __device__ Real kernel(Real dx,Real dy,bool tail,Real& T) const {
   Real rx=glass_real::fma_rn(dx,ct,-dy*st);
   Real ry=(tail?glass_real::fma_rn(dy,ct,dx*st):glass_real::fma_rn(dx,st,dy*ct))*irho;
   Real q=tail?glass_real::fma_rn(ry,ry,rx*rx):rx*rx+ry*ry;
   T=variable_log_r(Real(1)+q*inv,tail);return variable_exp_r(-(beta*T),tail);
 }
 __device__ void jac(Real dx,Real dy,bool tail,Real K,Real T,Real* j) const {
   Real rx=glass_real::fma_rn(dx,ct,-dy*st);
   Real ry=(tail?glass_real::fma_rn(dy,ct,dx*st):glass_real::fma_rn(dx,st,dy*ct))*irho;
   Real ry2=ry*ry,q=tail?glass_real::fma_rn(rx,rx,ry2):rx*rx+ry2,z=Real(1)+q*inv;
   Real iz=Real(1)/z,kq=tail?(K*cq)*iz:(cq*K)/z,akq=A*kq;
   j[0]=Real(-1);j[1]=-K;
   if(!tail){Real two=akq+akq,negative=Real(-2)*akq,ks=((cs*K)*q)/z;
     j[2]=two*((rx*ct)+(ry*st)*irho);j[3]=negative*((rx*st)-(ry*ct)*irho);
     j[4]=-A*glass_real::fma_rn((kq+kq)*ry2,isx,ks);j[5]=(two*ry2)*isy;j[6]=((negative*rx)*ry)*dth;
   }else{Real two=(A+A)*kq,negative=Real(-2)*akq;
     j[2]=glass_real::fma_rn(irho,ry*st,rx*ct)*two;j[3]=glass_real::fma_rn(st,rx,-((ry*ct)*irho))*negative;
     j[4]=-A*glass_real::fma_rn(iz,(K*cs)*q,((kq+kq)*ry2)*isx);j[5]=(ry2*two)*isy;j[6]=(ry*dth)*(rx*negative);
   }
   j[7]=A*(K*T);
 }
};
template<class Real>
__device__ double residual_norm(const double* samples,int width,int height,const double* p,int) {
  Model<Real> m(p);Real sums[4]={};int n=width*height,n4=n&~3;
  for(int k=0;k<n;++k){Real T,dx=Real(k%width)-(Real(.5)*Real(width-1)+Real(p[2])),dy=Real(k/width)-(Real(.5)*Real(height-1)+Real(p[3]));
    Real v=glass_real::fma_rn(-Real(p[1]),m.kernel(dx,dy,k>=n4,T),Real(samples[k])-Real(p[0]));sums[k<n4?k%4:0]+=v*v;}
  return glass_real::to_double(glass_real::sqrt_((sums[0]+sums[1])+(sums[2]+sums[3])));
}
template<class Real>
__device__ void normal_system(const double* samples,int width,int height,const double* p,int,double* h,double* g) {
  Model<Real> m(p);Real hr[64]={},gr[8]={};int n=width*height;
  for(int start=0;start<n;start+=64){Real J[8][64],res[64];int count=min(64,n-start);
    for(int i=0;i<count;++i){int k=start+i;Real T,dx=Real(k%width)-(Real(.5)*Real(width-1)+Real(p[2])),dy=Real(k/width)-(Real(.5)*Real(height-1)+Real(p[3]));
      Real K=m.kernel(dx,dy,k>=(n&~3),T),j[8];m.jac(dx,dy,i>=(count&~3),K,T,j);
      for(int c=0;c<8;++c)J[c][i]=j[c];res[i]=glass_real::fma_rn(-Real(p[1]),K,Real(samples[k])-Real(p[0]));}
    for(int j=0;j<8;++j){gr[j]+=ordered_dot(J[j],res,count);for(int l=j;l<8;++l)hr[j*8+l]+=ordered_dot(J[j],J[l],count);}}
  for(int j=0;j<8;++j){g[j]=glass_real::to_double(gr[j]);for(int l=j;l<8;++l)h[j*8+l]=glass_real::to_double(hr[j*8+l]);}
  for(int j=0;j<8;++j)for(int l=0;l<j;++l)h[j*8+l]=h[l*8+j];
}
// Rank-revealing Cholesky of the normal matrix, R in row-major order.
__device__ int factor(const double* a,double* r,int* perm) {
  double w[D*D];for(int k=0;k<D*D;++k) {w[k]=a[k];r[k]=0;}
  for(int k=0;k<D;++k)perm[k]=k;
  for(int j=0;j<D;++j) {
    int best=j;for(int k=j+1;k<D;++k)if(w[k*D+k]>w[best*D+best])best=k;
    if(!(w[best*D+best]>1e-13*a[perm[best]*D+perm[best]]))return j;
    if(best!=j) {
      for(int k=0;k<D;++k)swapd(w[j*D+k],w[best*D+k]);
      for(int k=0;k<D;++k)swapd(w[k*D+j],w[k*D+best]);
      for(int k=0;k<j;++k)swapd(r[k*D+j],r[k*D+best]);
      int t=perm[j];perm[j]=perm[best];perm[best]=t;
    }
    r[j*D+j]=sqrt(w[j*D+j]);
    for(int k=j+1;k<D;++k)r[j*D+k]=w[j*D+k]*(1/r[j*D+j]);
    for(int k=j+1;k<D;++k)for(int l=k;l<D;++l) {
      w[k*D+l]=__fma_rn(-r[j*D+k],r[j*D+l],w[k*D+l]);w[l*D+k]=w[k*D+l];
    }
  }
  return D;
}
// QR of [R;sqrt(lambda)*diag] with Givens rotations, avoiding squared
// conditioning in the trust-region solve. The returned U supports d||Dx||/dlambda.
__device__ void damped_step(const double* r,const int* perm,const double* diagonal,const double* q,double lambda,double* x,double* u) {
  double rhs[D];for(int k=0;k<D*D;++k)u[k]=r[k];for(int k=0;k<D;++k)rhs[k]=q[k];
  for(int j=0;j<D;++j) {
    double row[D]={0},tail=0;row[j]=sqrt(lambda)*diagonal[perm[j]];
    for(int k=j;k<D;++k)if(row[k]!=0) {
      double c,s,rr=u[k*D+k];
      if(fabs(rr)<fabs(row[k])) {double t=rr/row[k];s=1/sqrt(__fma_rn(t,t,1.0));c=s*t;}
      else {double t=row[k]/rr;c=1/sqrt(__fma_rn(t,t,1.0));s=c*t;}
      double temp=__fma_rn(c,rhs[k],s*tail);tail=__fma_rn(c,tail,-s*rhs[k]);rhs[k]=temp;
      u[k*D+k]=__fma_rn(s,row[k],c*rr);
      for(int l=k+1;l<D;++l) {temp=__fma_rn(c,u[k*D+l],s*row[l]);row[l]=__fma_rn(c,row[l],-s*u[k*D+l]);u[k*D+l]=temp;}
    }
  }
  int rank=0;while(rank<D && u[rank*D+rank]!=0)++rank;
  for(int k=rank;k<D;++k)rhs[k]=0;
  for(int k=rank-1;k>=0;--k) {double sum=0;for(int j=k+1;j<rank;++j)sum+=u[k*D+j]*rhs[j];rhs[k]=(rhs[k]-sum)/u[k*D+k];}
  for(int k=0;k<D;++k)x[perm[k]]=rhs[k];
}
__device__ void trust_step(const double* r,const int* perm,const double* diagonal,const double* q,double radius,double& lambda,double* x) {
  double z[D],scaled[D],u[D*D];int rank=0;while(rank<D && r[rank*D+rank]!=0)++rank;
  for(int k=0;k<D;++k)z[k]=k<rank?q[k]:0;
  for(int k=rank-1;k>=0;--k) {z[k]/=r[k*D+k];for(int j=0;j<k;++j)z[j]=__fma_rn(-r[j*D+k],z[k],z[j]);}
  for(int k=0;k<D;++k)x[perm[k]]=z[k];
  for(int k=0;k<D;++k)scaled[k]=diagonal[k]*x[k];
  double length=norm(scaled,D),error=length-radius;
  if(error<=.1*radius) {lambda=0;return;}
  double lower=0;
  if(rank==D) {
    for(int k=0;k<D;++k)z[k]=diagonal[perm[k]]*(scaled[perm[k]]*(1/length));
    for(int k=0;k<D;++k) {double sum=0;for(int j=0;j<k;++j)sum+=r[j*D+k]*z[j];z[k]=(z[k]-sum)/r[k*D+k];}
    double a=norm(z,D);lower=(error/radius)/(a*a);
  }
  for(int k=0;k<D;++k) {double sum=0;if(k==7){double v[8];for(int j=0;j<8;++j)v[j]=r[j*D+k]*q[j];sum=((v[0]+v[4])+(v[1]+v[5]))+((v[2]+v[6])+(v[3]+v[7]));}else for(int j=0;j<=k;++j)sum+=r[j*D+k]*q[j];z[k]=sum/diagonal[perm[k]];}
  double gradient=norm(z,D),upper=gradient*(1/radius);
  if(upper==0)upper=DBL_MIN/fmin(radius,.1);
  lambda=fmin(fmax(lambda,lower),upper);if(lambda==0)lambda=gradient/length;
  for(int iteration=0;iteration<10;++iteration) {
    if(lambda==0)lambda=fmax(DBL_MIN,.001*upper);
    damped_step(r,perm,diagonal,q,lambda,x,u);
    for(int k=0;k<D;++k)scaled[k]=diagonal[k]*x[k];
    length=norm(scaled,D);double previous=error;error=length-radius;
    if(fabs(error)<=.1*radius || (lower==0 && error<=previous && previous<0) || iteration==9)return;
    for(int k=0;k<D;++k)z[k]=diagonal[perm[k]]*(scaled[perm[k]]*(1/length));
    for(int k=0;k<D;++k) {z[k]/=u[k*D+k];for(int j=k+1;j<D;++j)z[j]=__fma_rn(-u[k*D+j],z[k],z[j]);}
    double a=norm(z,D),correction=(error*(1/radius))/(a*a);
    if(error>0)lower=fmax(lower,lambda);else if(error<0)upper=fmin(upper,lambda);
    lambda=fmax(lower,lambda+correction);
  }
}
template<class Real>
__device__ int fit(const double* samples,int width,int height,double* p,int model,double tolerance,int& evaluations,int& iterations) {
  double h[D*D],g[D],r[D*D],q[D],diagonal[D],col[D],step[D],trial[D],temp[D];int perm[D];
  double fnorm=residual_norm<Real>(samples,width,height,p,model),lambda=0,radius=0,xnorm=0;
  evaluations=1;iterations=0;int accepted=0;double last_beta=p[7];
  while(evaluations<900) {
    normal_system<Real>(samples,width,height,p,model,h,g);++iterations;
    for(int k=0;k<D;++k)col[k]=sqrt(h[k*D+k]);
    int rank=factor(h,r,perm);
    for(int k=0;k<D;++k) {double sum=g[perm[k]];for(int j=0;j<k;++j)sum-=r[j*D+k]*q[j];q[k]=k<rank?sum/r[k*D+k]:0;}
    if(accepted==0) {
      for(int k=0;k<D;++k) {diagonal[k]=col[k]!=0?col[k]:1;temp[k]=diagonal[k]*p[k];}
      xnorm=norm(temp,D);radius=xnorm!=0?100*xnorm:100;
    }
    double gradient=0;
    if(fnorm!=0)for(int k=0;k<D;++k)if(col[k]!=0)gradient=fmax(gradient,fabs(g[k]/(col[k]*fnorm)));
    if(gradient<=0)return 4;
    for(int k=0;k<D;++k)diagonal[k]=fmax(diagonal[k],col[k]);
    while(evaluations<900) {
      trust_step(r,perm,diagonal,q,radius,lambda,step);
      for(int k=0;k<D;++k) {step[k]=-step[k];trial[k]=p[k]+step[k];temp[k]=diagonal[k]*step[k];}
      double stepnorm=norm(temp,D);if(accepted==0)radius=fmin(radius,stepnorm);
      bool valid=trial[1]>=0 && fabs(trial[5]/trial[4])>=2*DBL_EPSILON && trial[7]>=0 && trial[7]<=10 && fabs(trial[7]-last_beta)/last_beta<=.05;
      if(valid)last_beta=trial[7];
      double next=valid?residual_norm<Real>(samples,width,height,trial,model):1e150;++evaluations;
      double actual=-1;if(.1*next<fnorm) {double t=next/fnorm;actual=__fma_rn(-t,t,1.0);}
      for(int k=0;k<D;++k)temp[k]=0;
      for(int k=0;k<D;++k)for(int j=0;j<=k;++j)temp[j]=__fma_rn(r[j*D+k],step[perm[k]],temp[j]);
      double inverse_fnorm=1/fnorm;double a=norm(temp,D)*inverse_fnorm,b=(sqrt(lambda)*stepnorm)*inverse_fnorm;
      double predicted=__fma_rn(b,b+b,a*a),directional=-__fma_rn(b,b,a*a),ratio=predicted!=0?actual/predicted:0;
      if(ratio<=.25) {
        double scale=actual>=0?.5:(-.5/__fma_rn(.5,actual,directional))*(-directional);
        if(.1*next>=fnorm || scale<.1)scale=.1;
        radius=scale*fmin(radius,stepnorm*10.0);lambda/=scale;
      } else if(lambda==0 || ratio>=.75) {radius=stepnorm/.5;lambda*=.5;}
      if(ratio>=1e-4) {
        for(int k=0;k<D;++k) {p[k]=trial[k];temp[k]=diagonal[k]*p[k];}
        fnorm=next;xnorm=norm(temp,D);++accepted;
      }
      bool smallfunction=fabs(actual)<=tolerance && predicted<=tolerance && .5*ratio<=1;
      bool smallstep=radius<=tolerance*xnorm;
      if(smallfunction||smallstep)return smallfunction?(smallstep?3:1):2;
      int stringent=0;
      if(evaluations>=900)stringent=5;
      if(fabs(actual)<=DBL_EPSILON && predicted<=DBL_EPSILON && .5*ratio<=1)stringent=6;
      if(radius<=DBL_EPSILON*xnorm)stringent=7;
      if(gradient<=DBL_EPSILON)stringent=8;
      if(stringent)return stringent;
      if(ratio>=1e-4)break;
    }
  }
  return 5;
}

}
