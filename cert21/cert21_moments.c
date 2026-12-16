/* cert21_moments.c -- binned moments of the primes in [P0, X) for the box-kernel prime side at t0 = B21 + 1243.

   For every prime p (P0 <= p < X) let x = log p, w = x / sqrt(p), phi = t0*log(p) mod 2*pi, and let j = round(x / DX),
   DX = 2^-13, dhat = (x - j*DX) / (DX/2) in [-1, 1].  The program accumulates, for every bin j and k = 0..K-1,
        M[j][k] = sum_{p in bin j} w * exp(i*phi) * dhat^k        and   W[j] = sum_{p in bin j} w.
   Phases: t0*log(Bs+k)/(2pi) mod 1 = F0 + F1*k - F2*k^2 + frac(Q(k/Bs)) in 128-bit fixed point (F0,F1,F2 from Arb,
   cert21_segments.py), Q evaluated by Horner in double-double.  cos/sin by a 1024-entry table (from Arb) and Taylor
   polynomials.  Summation: per-bin blocks of <= 4096 terms in double, flushed into double-double accumulators.
   Compile: gcc -O3 -march=native -ffp-contract=off -o cert21_moments cert21_moments.c -lm
   Usage:   cert21_moments segfile seg_first seg_last(excl) outfile                                                   */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
typedef unsigned __int128 u128;
#define K 15
#define DXINV 8192.0
#define DX (1.0/8192.0)
#define BLOCK 4096

typedef struct { double hi, lo; } dd;
static inline dd two_sum(double a, double b){ double s=a+b, bb=s-a; return (dd){s,(a-(s-bb))+(b-bb)}; }
static inline dd qts(double a, double b){ double s=a+b; return (dd){s, b-(s-a)}; }
static inline dd dd_add(dd a, dd b){ dd s=two_sum(a.hi,b.hi); double e=s.lo+a.lo+b.lo; return qts(s.hi,e); }
static inline dd dd_mul(dd a, dd b){ double p=a.hi*b.hi; double e=fma(a.hi,b.hi,-p); e+= a.hi*b.lo + a.lo*b.hi; return qts(p,e); }

typedef struct { uint64_t B; uint32_t S, J; uint64_t f[6]; double lbh, lbl; } seg_t;

static double CT[1024], ST[1024];
static dd BQ[22];

int main(int argc, char **argv){
  if(argc<5){ fprintf(stderr,"usage\n"); return 1; }
  FILE *f=fopen(argv[1],"rb"); fseek(f,0,SEEK_END); long nbytes=ftell(f); fseek(f,0,SEEK_SET);
  long rec=8+4+4+48+16; long nseg=nbytes/rec;
  long s0=atol(argv[2]), s1=atol(argv[3]); if(s1>nseg) s1=nseg;
  seg_t *sg=malloc(sizeof(seg_t)*(s1-s0));
  fseek(f,s0*rec,SEEK_SET);
  for(long i=0;i<s1-s0;i++){ seg_t *q=&sg[i];
    if(fread(&q->B,8,1,f)!=1||fread(&q->S,4,1,f)!=1||fread(&q->J,4,1,f)!=1||fread(q->f,8,6,f)!=6||fread(&q->lbh,8,1,f)!=1||fread(&q->lbl,8,1,f)!=1){fprintf(stderr,"read\n");return 1;} }
  fclose(f);
  { char nm[4096]; snprintf(nm,sizeof nm,"%s.bq",argv[1]); FILE *g=fopen(nm,"rb");
    for(int j=0;j<22;j++){ if(fread(&BQ[j].hi,8,1,g)!=1||fread(&BQ[j].lo,8,1,g)!=1) return 1; } fclose(g);
    snprintf(nm,sizeof nm,"%s.trig",argv[1]); g=fopen(nm,"rb");
    if(fread(CT,8,1024,g)!=1024||fread(ST,8,1024,g)!=1024) return 1; fclose(g); }
  uint64_t lo=sg[0].B, hi=sg[s1-s0-1].B+sg[s1-s0-1].S;
  /* base primes up to sqrt(hi) */
  uint64_t qmax=(uint64_t)sqrt((double)hi)+2; char *isc=calloc(qmax+1,1); uint32_t *bp=malloc(sizeof(uint32_t)*(qmax/2+10)); long nbp=0;
  for(uint64_t i=2;i<=qmax;i++){ if(!isc[i]){ if(i>2) bp[nbp++]=(uint32_t)i; for(uint64_t j=i*i;j<=qmax;j+=i) isc[j]=1; } }
  uint64_t *nxt=malloc(sizeof(uint64_t)*nbp);
  for(long i=0;i<nbp;i++){ uint64_t q=bp[i]; uint64_t m=q*q; if(m<lo){ m=((lo+q-1)/q)*q; } if(!(m&1)) m+=q; nxt[i]=m; }
  long jlo=(long)floor(log((double)lo)*DXINV)-2, jhi=(long)floor(log((double)hi)*DXINV)+3; long nb=jhi-jlo+1;
  double *Mre_h=calloc(nb*K,8), *Mre_l=calloc(nb*K,8), *Mim_h=calloc(nb*K,8), *Mim_l=calloc(nb*K,8), *Wb=calloc(nb,8);
  double accr[K], acci[K]; long cur=-1; int cnt=0; double accw=0;
  unsigned char *mark=malloc((1u<<21)+8);
  const double TP64=6.283185307179586476925286766559/18446744073709551616.0; /* 2pi/2^64, rel. error <= 2^-53 */
  long nprimes=0;
  #define FLUSH() do{ if(cur>=0){ long o=(cur-jlo)*K; for(int kk=0;kk<K;kk++){ dd a={Mre_h[o+kk],Mre_l[o+kk]}; a=dd_add(a,(dd){accr[kk],0}); Mre_h[o+kk]=a.hi; Mre_l[o+kk]=a.lo; \
      dd b={Mim_h[o+kk],Mim_l[o+kk]}; b=dd_add(b,(dd){acci[kk],0}); Mim_h[o+kk]=b.hi; Mim_l[o+kk]=b.lo; accr[kk]=0; acci[kk]=0; } Wb[cur-jlo]+=accw; accw=0; cnt=0; } }while(0)
  for(int kk=0;kk<K;kk++){accr[kk]=0;acci[kk]=0;}
  for(long si=0;si<s1-s0;si++){
    seg_t *q=&sg[si]; uint64_t B=q->B, S=q->S, E=B+S; uint32_t half=S/2;
    memset(mark,0,half);
    for(long i=0;i<nbp;i++){ uint64_t qq=bp[i]; if(qq*qq>=E) break; uint64_t m=nxt[i]; uint64_t st=2*qq;
      for(;m<E;m+=st) mark[(m-B-1)>>1]=1; nxt[i]=m; }
    u128 F0=((u128)q->f[1]<<64)|q->f[0], F1=((u128)q->f[3]<<64)|q->f[2], F2=((u128)q->f[5]<<64)|q->f[4];
    double Bd=(double)B; int J=q->J;
    for(uint32_t i=0;i<half;i++){ if(mark[i]) continue;
      uint64_t p=B+2*(uint64_t)i+1; uint64_t k=p-B;
      /* delta = k/B as double-double (exact quotient up to 2^-106 relative) */
      double kd=(double)k; double d1=kd/Bd; double r=fma(-d1,Bd,kd); double d2=r/Bd; dd del=qts(d1,d2);
      /* Q(delta) = sum_{j=3}^{J} b_j delta^j by Horner */
      dd P=BQ[J-3]; for(int j=J-1;j>=3;j--){ P=dd_mul(P,del); P=dd_add(P,BQ[j-3]); }
      dd d3=dd_mul(dd_mul(del,del),del); dd Qv=dd_mul(P,d3);
      double fq=Qv.hi-floor(Qv.hi); fq+=Qv.lo; fq-=floor(fq);
      uint64_t Qfix=(uint64_t)(fq*18446744073709551616.0);
      u128 A=F0+F1*(u128)k-F2*((u128)k*(u128)k);
      uint64_t th=(uint64_t)(A>>64)+Qfix;
      int idx=(int)(th>>54); double b=(double)(th&((1ULL<<54)-1))*TP64; double b2=b*b;
      double cb=1.0-b2*(0.5-b2*(1.0/24-b2*(1.0/720)));
      double sb=b*(1.0-b2*(1.0/6-b2*(1.0/120-b2*(1.0/5040))));
      double cph=CT[idx]*cb-ST[idx]*sb, sph=ST[idx]*cb+CT[idx]*sb;
      /* x = log p = log B + log1p(delta) */
      double l1=d1*(1.0-d1*(0.5-d1*(1.0/3-d1*(0.25-d1*(0.2-d1*(1.0/6))))));
      double x=q->lbh+(q->lbl+l1);
      long jb=(long)floor(x*DXINV+0.5);
      double xj=(double)jb*DX;
      double dlt=((q->lbh-xj)+q->lbl)+l1;     /* lbh - xj exact (Sterbenz) */
      double dh=dlt*(2.0*DXINV);
      double w=x/sqrt((double)p);
      if(jb!=cur || cnt>=BLOCK){ FLUSH(); cur=jb; }
      double zr=w*cph, zi=w*sph;
      for(int kk=0;kk<K;kk++){ accr[kk]+=zr; acci[kk]+=zi; zr*=dh; zi*=dh; }
      accw+=w; cnt++; nprimes++;
    }
  }
  FLUSH();
  FILE *o=fopen(argv[4],"wb"); int64_t hdr[4]={jlo,nb,K,nprimes}; fwrite(hdr,8,4,o);
  fwrite(Mre_h,8,nb*K,o); fwrite(Mre_l,8,nb*K,o); fwrite(Mim_h,8,nb*K,o); fwrite(Mim_l,8,nb*K,o); fwrite(Wb,8,nb,o); fclose(o);
  fprintf(stderr,"done primes=%ld range=[%lu,%lu)\n",nprimes,(unsigned long)lo,(unsigned long)hi);
  return 0;
}
