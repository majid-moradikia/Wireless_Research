#include <stddef.h>
#include <stdint.h>

// Exactly the two relevant FIR projections from Step1 project3. External
// gate is applied on the raw white drive, never postfilter and no normalization.
void project2(const double *zt,const double *ze,const uint8_t *gate,
              const double *tap,double scale,size_t n,size_t m,
              size_t b,size_t sps,size_t flen,double *ot,double *og) {
    for(size_t p=0;p<n;++p) {
        for(size_t j=0;j<b;++j) {
            size_t base=p*m+j*sps;
            double tr=0.,ti=0.,gr=0.,gi=0.;
            for(size_t a=0;a<flen;++a) {
                size_t k=base+a;
                double w=tap[a];
                tr+=w*zt[2*k];ti+=w*zt[2*k+1];
                if(gate[k]) {gr+=w*ze[2*k];gi+=w*ze[2*k+1];}
            }
            size_t k=2*(p*b+j);
            ot[k]=scale*tr;ot[k+1]=scale*ti;
            og[k]=scale*gr;og[k+1]=scale*gi;
        }
    }
}

// Same differential-sign packet detector and arithmetic order as Step1,
// one fixed desired waveform per phase/channel (no repeated waveform copies).
// errors output [phase,channel,trial].
void detect_bank(const double *s,const double *t,const double *z,
                 const double *amp,const uint8_t *truth,const uint8_t *active,
                 size_t n,size_t phases,size_t channels,size_t L,uint8_t *out) {
    for(size_t g=0;g<phases;++g) {
        for(size_t k=0;k<channels;++k) {
            size_t pk=g*channels+k;
            if(!active[k]) {
                for(size_t p=0;p<n;++p)out[pk*n+p]=0;
                continue;
            }
            size_t so=pk*(L+1);
            double a=amp[k];
            for(size_t p=0;p<n;++p) {
                size_t no=p*(L+1);
                double pr=s[2*so]+(t[2*no]+a*z[2*no]);
                double pi=s[2*so+1]+(t[2*no+1]+a*z[2*no+1]);
                uint8_t bad=0;
                for(size_t i=1;i<=L;++i) {
                    size_t si=so+i, ni=no+i;
                    double re=s[2*si]+(t[2*ni]+a*z[2*ni]);
                    double im=s[2*si+1]+(t[2*ni+1]+a*z[2*ni+1]);
                    uint8_t v=(im*pr-re*pi>0.);
                    if(v!=truth[i-1]) {bad=1;break;}
                    pr=re;pi=im;
                }
                out[pk*n+p]=bad;
            }
        }
    }
}
