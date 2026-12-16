/* cert21_eval.c -- prime side S(tau) = sum_n a_n(H) cos((t0+tau) log n) of one rung (L, H) on the grid tau = m*DT,
   |m| <= MMAX, DT = 2*pi/(N*DX), from the binned moments, with a rigorous bound on the floating-point error.

   S(tau) = Re sum_b (i*tauhat)^b / b! * F_b(m),  tauhat = tau*DX/2,  F_b(m) = sum_j G_b[j] * omega^(m j), omega = e^{2 pi i/N},
   G_b[j] = sum_{a=0}^{A} ghat_a[j] * Mhat[j][a+b]   (ghat_a = g^{(a)}(x_j) (DX/2)^a / a!).
   F_b by an iterative radix-2 FFT (twiddles from Arb, |error| <= 2^-53 each, file twiddle.bin), complex arithmetic coded
   explicitly, compiled with -ffp-contract=off, so that Higham's bound (Accuracy and Stability of Numerical Algorithms,
   2nd ed., Thm 24.2) applies:  ||Fhat - F||_2 <= (n*eta/(1-n*eta)) ||F||_2,  n = log2 N, eta = mu + gamma_4(sqrt2+mu),
   and ||F||_2 = sqrt(N) ||G||_2.
   Files: moments (int64 NJ, int64 K; then Mre[NJ*K], Mim[NJ*K]), ghat (int64 jL, A+1; then ghat[a][0..jL]).
   Usage: cert21_eval moments.bin ghat.bin twiddle.bin MMAX out.bin                                                  */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#define LOGN 22
#define N (1L<<LOGN)
#define BMAX 10
#define DX (1.0/8192.0)
static const double U=1.1102230246251565e-16;   /* 2^-53 */

static void fft_inplace(double *re, double *im, const double *wr, const double *wi){
  /* bit reversal */
  for(long i=1,j=0;i<N;i++){ long bit=N>>1; for(;j&bit;bit>>=1) j^=bit; j^=bit;
    if(i<j){ double t=re[i]; re[i]=re[j]; re[j]=t; t=im[i]; im[i]=im[j]; im[j]=t; } }
  for(long len=2;len<=N;len<<=1){ long half=len>>1, step=N/len;
    for(long i=0;i<N;i+=len){ for(long k=0;k<half;k++){ double c=wr[k*step], s=wi[k*step];
        long p=i+k, q=i+k+half; double vr=re[q]*c-im[q]*s, vi=re[q]*s+im[q]*c;
        double ur=re[p], ui=im[p]; re[p]=ur+vr; im[p]=ui+vi; re[q]=ur-vr; im[q]=ui-vi; } } }
}

int main(int argc,char**argv){
  if(argc<6){fprintf(stderr,"usage\n");return 1;}
  FILE*f=fopen(argv[1],"rb"); int64_t NJ,K; if(fread(&NJ,8,1,f)!=1||fread(&K,8,1,f)!=1) return 1;
  double*Mr=malloc(8*NJ*K),*Mi=malloc(8*NJ*K); if(fread(Mr,8,NJ*K,f)!=(size_t)(NJ*K)||fread(Mi,8,NJ*K,f)!=(size_t)(NJ*K)) return 1; fclose(f);
  f=fopen(argv[2],"rb"); int64_t jL,A1; if(fread(&jL,8,1,f)!=1||fread(&A1,8,1,f)!=1) return 1;
  double*gh=malloc(8*A1*(jL+1)); if(fread(gh,8,A1*(jL+1),f)!=(size_t)(A1*(jL+1))) return 1; fclose(f);
  if(jL>=NJ || A1-1+BMAX>=K){fprintf(stderr,"dims\n");return 1;}
  f=fopen(argv[3],"rb"); double*wr=malloc(8*(N/2)),*wi=malloc(8*(N/2)); if(fread(wr,8,N/2,f)!=N/2||fread(wi,8,N/2,f)!=N/2) return 1; fclose(f);
  long MMAX=atol(argv[4]); long NM=2*MMAX+1;
  double*S=calloc(NM,8); double*SA=calloc(NM,8); double*re=malloc(8*N),*im=malloc(8*N);
  const double DT=2*M_PI/((double)N*DX);
  /* Higham constant */
  double mu=U, g4=4*U/(1-4*U), eta=mu+g4*(sqrt(2.0)+mu), n=LOGN, cf=n*eta/(1-n*eta);
  double errb[BMAX+1], l1in[BMAX+1];
  double fac=1.0;
  for(int b=0;b<=BMAX;b++){
    if(b>0) fac*=b;
    memset(re,0,8*N); memset(im,0,8*N);
    double g2=0, l1=0;
    for(long j=0;j<=jL;j++){ double sr=0,si=0,sa=0;
      for(int a=0;a<A1;a++){ double g=gh[a*(jL+1)+j]; double mr=Mr[j*K+a+b], mi=Mi[j*K+a+b]; sr+=g*mr; si+=g*mi; sa+=fabs(g)*(fabs(mr)+fabs(mi)); }
      re[j]=sr; im[j]=si; g2+=sr*sr+si*si; l1+=sa; }
    /* input rounding: each component of G has error <= gamma_{2A1} * sum|g||M|; l1-norm of the error <= that sum */
    l1in[b]=(2.0*A1+2)*U*l1*1.0000001;
    double G2=sqrt(g2)*(1+1e-12)+l1in[b];          /* bound for ||G||_2 of the computed input */
    errb[b]=cf*sqrt((double)N)*G2*1.0000001;       /* FFT error, sup-norm <= 2-norm */
    fft_inplace(re,im,wr,wi);
    for(long t=0;t<NM;t++){ long m=t-MMAX; long idx=(m>=0)?m:N+m; double tau=m*DT, th=tau*DX*0.5;
      double pw=1.0; for(int e=0;e<b;e++) pw*=th; pw/=fac;   /* (i th)^b = i^b th^b; rel. error <= 2.36 b u (th: 1.352u, b roundings; Prop. 17.3(d)) */
      double fr=re[idx], fi=im[idx]; double v;
      switch(b%4){ case 0: v=fr; break; case 1: v=-fi; break; case 2: v=-fr; break; default: v=fi; }
      S[t]+=pw*v; SA[t]+=fabs(pw*v); }
  }
  /* total error bound: sum_b th^b/b! (errb + l1in) at |th| max, plus rounding of the b-sum (gamma_{30} * sum |terms|) */
  double thmax=MMAX*DT*DX*0.5, tot=0, fac2=1.0, sumabs=0;
  for(int b=0;b<=BMAX;b++){ if(b>0) fac2*=b; double pw=1.0; for(int e=0;e<b;e++) pw*=thmax; tot+=pw/fac2*(errb[b]+l1in[b])*1.000001; }
  for(long t=0;t<NM;t++) if(SA[t]>sumabs) sumabs=SA[t];
  tot+=40*U*sumabs*1.000001;   /* rounding of the b-sum and of the factors (b+1)u, (11 terms) */
  FILE*o=fopen(argv[5],"wb"); fwrite(&MMAX,8,1,o); fwrite(&DT,8,1,o); fwrite(S,8,NM,o); fwrite(&tot,8,1,o); fwrite(errb,8,BMAX+1,o); fwrite(l1in,8,BMAX+1,o); fclose(o);
  fprintf(stderr,"eval done MMAX=%ld DT=%.10f errFFT0=%.3e l1in0=%.3e total=%.3e\n",MMAX,DT,errb[0],l1in[0],tot);
  (void)sumabs; return 0;
}
