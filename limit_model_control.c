/* limit_model_control.c -- control of the Gaussian replacement used in limit_model.py (Table 26); not part of any proof.

   Model of Theorem 17.5:  Z = -2 Y + log(1 + U),  Y = sum_p sum_j x_j(p) cos(2 pi j Theta_p),
   x_j(p) = log p * p^(-j/2) * sech(h j log p),  Theta_p, U independent and uniform on [0, 1].
   Two versions are evaluated on the SAME samples of (Theta_p)_{p < 30000}:
     A  the primes p < 3000 exactly (all harmonics with x_j >= 1e-13), everything else one centred Gaussian
        variable with the same variance  (the approximation of limit_model.py);
     B  the primes p < 30000 exactly (harmonics j <= 3 for 3000 <= p < 30000), the rest Gaussian.
   The Gaussian variable and U are integrated out exactly (U by 16-point Gauss-Legendre), so that each sample gives
   the conditional probabilities p_A, p_B of {Z >= 2c/h}; the paired difference p_B - p_A measures the systematic
   error of the Gaussian replacement of the primes 3000 <= p < 30000.  Variances: primes <= 10^7 summed, the primes
   beyond through the integral of the prime number theorem, as in limit_model.py.
   Output (stdout): JSON.  Two OpenMP threads with fixed seeds; about 8 minutes of CPU time.
   Build:  gcc -O3 -march=native -fopenmp -ffast-math -fno-finite-math-only -o limit_model_control limit_model_control.c -lm */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <omp.h>
#define PMAX 10000000
#define P0 3000
#define P1 30000
#define NS 2000000L
static inline uint64_t rotl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
typedef struct{uint64_t s[4];} rng_t;
static inline uint64_t nxt(rng_t*r){uint64_t*s=r->s;uint64_t res=rotl(s[1]*5,7)*9,t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rotl(s[3],45);return res;}
static uint64_t sm(uint64_t*x){uint64_t z=(*x+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
static double xj(double p,int j,double h){double lp=log(p),e=exp(-h*j*lp);return lp*exp(-0.5*j*lp)*2*e/(1+e*e);}
static double Phibar(double z){return 0.5*erfc(z/sqrt(2.0));}
int main(){
  omp_set_num_threads(2);
  char*sv=calloc(PMAX+1,1); int np=0; int*pr=malloc(sizeof(int)*700000);
  for(long i=2;i<=PMAX;i++){ if(!sv[i]){pr[np++]=i; for(long k=i*i;k<=PMAX;k+=i) sv[k]=1;} }
  int n0=0,n1=0; for(int i=0;i<np;i++){ if(pr[i]<P0)n0++; if(pr[i]<P1)n1++; }
  double hs[3]={0.5,0.4,0.3}, cs[5]={0,0.5,1.0,1.6,2.0};
  /* 16-pt Gauss-Legendre on [0,1] */
  static const double gx[8]={0.0950125098376374,0.2816035507792589,0.4580167776572274,0.6178762444026438,0.7554044083550030,0.8656312023878318,0.9445750230732326,0.9894009349916499};
  static const double gw[8]={0.1894506104550685,0.1826034150449236,0.1691565193950025,0.1495959888165767,0.1246289712555339,0.0951585116824928,0.0622535239386479,0.0271524594117541};
  double un[16],uw[16]; for(int i=0;i<8;i++){un[i]=0.5-0.5*gx[i];un[8+i]=0.5+0.5*gx[i];uw[i]=uw[8+i]=0.5*gw[i];}
  double lu[16]; for(int i=0;i<16;i++) lu[i]=log1p(un[i]);
  printf("{\"n_head\":%d,\"n_upto_P1\":%d,\"samples\":%ld,\"rows\":[",n0,n1,NS);
  for(int ih=0;ih<3;ih++){ double h=hs[ih];
    /* harmonics */
    int*J=malloc(sizeof(int)*n1); int Jtot=0;
    for(int i=0;i<n1;i++){ int j=1; while(xj(pr[i],j,h)>=1e-13 && j<400) j++; J[i]=j-1; if(i>=n0 && J[i]>3) J[i]=3; Jtot+=J[i]; }
    double*X=malloc(8*Jtot); int*off=malloc(sizeof(int)*(n1+1)); int o=0;
    for(int i=0;i<n1;i++){ off[i]=o; for(int j=1;j<=J[i];j++) X[o++]=xj(pr[i],j,h);} off[n1]=o;
    double varTot=0, varHead=0, varMid=0, varTail=0, var2e6=0, var3000_2e6=0;
    for(int i=0;i<np;i++){ double v=0; for(int j=1;j<400;j++){double x=xj(pr[i],j,h); if(x<1e-17)break; v+=0.5*x*x;}
      varTot+=v; if(pr[i]<=2000000) {var2e6+=v; if(pr[i]>3000) var3000_2e6+=v;}
      if(i<n0) varHead+=v; else varTail+=v; }
    for(int i=n0;i<n1;i++) for(int j=1;j<=J[i];j++){double x=X[off[i]+j-1]; varMid+=0.5*x*x;}
    double u0=log((double)PMAX), vp=2*exp(-2*h*u0)*(u0/(2*h)+1/(4*h*h)); varTot+=vp; varTail+=vp;
    /* head variance actually sampled (all harmonics >=1e-13) */
    double varHs=0; for(int i=0;i<n0;i++) for(int j=1;j<=J[i];j++){double x=X[off[i]+j-1]; varHs+=0.5*x*x;}
    double sA=sqrt(varTot-varHs), sB=sqrt(varTot-varHs-varMid);
    double k4mid=0; for(int i=n0;i<n1;i++){double x=X[off[i]]; k4mid+=-0.375*x*x*x*x;}
    double k4tail=0; for(int i=n0;i<np;i++){double x=xj(pr[i],1,h); k4tail+=-0.375*x*x*x*x;}
    double sumA[5]={0},sqA[5]={0},sumB[5]={0},sqB[5]={0},sumD[5]={0},sqD[5]={0}; double m2=0,m1=0;
    #pragma omp parallel
    { rng_t r; uint64_t seed=20261216ULL*1000+ih*100+omp_get_thread_num(); for(int k=0;k<4;k++) r.s[k]=sm(&seed);
      double a_[5]={0},a2[5]={0},b_[5]={0},b2[5]={0},d_[5]={0},d2[5]={0},q1=0,q2=0;
      double*cv=malloc(8*n1);
      #pragma omp for schedule(static)
      for(long s=0;s<NS;s++){
        for(int i=0;i<n1;i++) cv[i]=(double)(nxt(&r)>>11)*(1.0/9007199254740992.0)*6.283185307179586;
        for(int i=0;i<n1;i++) cv[i]=cos(cv[i]);
        double H=0,M=0;
        for(int i=0;i<n0;i++){ double c=cv[i]; const double*x=X+off[i]; int Ji=J[i]; double tm=1,t=c; H+=x[0]*t; for(int j=2;j<=Ji;j++){double tn=2*c*t-tm; tm=t; t=tn; H+=x[j-1]*t;} }
        for(int i=n0;i<n1;i++){ double c=cv[i]; const double*x=X+off[i]; double c2=c*c; M+=x[0]*c+x[1]*(2*c2-1)+x[2]*(4*c2-3)*c; }
        q1+=H+M; q2+=(H+M)*(H+M);
        for(int ic=0;ic<5;ic++){ double thr=2*cs[ic]/h, pa=0,pb=0;
          for(int q=0;q<16;q++){ pa+=uw[q]*Phibar((thr-lu[q]+2*H)/(2*sA)); pb+=uw[q]*Phibar((thr-lu[q]+2*(H+M))/(2*sB)); }
          a_[ic]+=pa;a2[ic]+=pa*pa;b_[ic]+=pb;b2[ic]+=pb*pb;d_[ic]+=pb-pa;d2[ic]+=(pb-pa)*(pb-pa); }
      }
      #pragma omp critical
      { for(int ic=0;ic<5;ic++){sumA[ic]+=a_[ic];sqA[ic]+=a2[ic];sumB[ic]+=b_[ic];sqB[ic]+=b2[ic];sumD[ic]+=d_[ic];sqD[ic]+=d2[ic];} m1+=q1; m2+=q2; }
      free(cv);
    }
    printf("%s{\"h\":%.1f,\"sqrt2A2_all\":%.9f,\"sqrt2A2_le2e6\":%.9f,\"share_3000_2e6_of_le2e6\":%.6f,\"share_gt3000_of_all\":%.6f,\"share_mid\":%.6f,\"sA\":%.6f,\"sB\":%.6f,\"k4mid_x16\":%.4e,\"k4tail_x16\":%.4e,\"sd_sampled_HM\":%.6f,\"cells\":[",
      ih?",":"",h,sqrt(4*varTot),sqrt(4*var2e6),var3000_2e6/var2e6,varTail/varTot,varMid/varTot,sA,sB,16*k4mid,16*k4tail,sqrt(m2/NS-(m1/NS)*(m1/NS)));
    for(int ic=0;ic<5;ic++){ double A=sumA[ic]/NS,B=sumB[ic]/NS,D=sumD[ic]/NS;
      printf("%s{\"c\":%.1f,\"pA\":%.6e,\"seA\":%.2e,\"pB\":%.6e,\"seB\":%.2e,\"D\":%.3e,\"seD\":%.2e}",ic?",":"",cs[ic],A,sqrt((sqA[ic]/NS-A*A)/NS),B,sqrt((sqB[ic]/NS-B*B)/NS),D,sqrt((sqD[ic]/NS-D*D)/NS)); }
    printf("]}"); fflush(stdout);
    free(J);free(X);free(off);
  }
  printf("]}\n"); return 0; }
