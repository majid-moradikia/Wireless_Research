#include <stdint.h>
#include <stddef.h>

// Direct FIR rows at exact symbol-boundary times, with unnormalized gate.
void project3(const double *zt,const double *ze,const uint8_t *gate,
              const double *tap,double scale,size_t n,size_t m,
              size_t b,size_t sps,size_t flen,double *ot,
              double *oe,double *og) {
    for(size_t p=0;p<n;++p){
        for(size_t j=0;j<b;++j){
            size_t base=p*m+j*sps;
            double tr=0.,ti=0.,er=0.,ei=0.,gr=0.,gi=0.;
            for(size_t a=0;a<flen;++a){
                size_t k=base+a;
                double w=tap[a];
                double zr=ze[2*k],zi=ze[2*k+1];
                tr+=w*zt[2*k]; ti+=w*zt[2*k+1];
                er+=w*zr; ei+=w*zi;
                if(gate[k]){ gr+=w*zr; gi+=w*zi; }
            }
            size_t k=2*(p*b+j);
            ot[k]=scale*tr;ot[k+1]=scale*ti;
            oe[k]=scale*er;oe[k+1]=scale*ei;
            og[k]=scale*gr;og[k+1]=scale*gi;
        }
    }
}
// Packet error under original differential-sign detector, no iid-bit model.
// Noise ext amplitude can be different for each packet in same batch.
void detect_sum(const double *s,const double *t,const double *z,const double *k,
                const uint8_t *truth,size_t n,size_t L,uint8_t *out) {
    for(size_t p=0;p<n;++p) {
        size_t o=p*(L+1);
        double pr=s[2*o]+(t[2*o]+k[p]*z[2*o]);
        double pi=s[2*o+1]+(t[2*o+1]+k[p]*z[2*o+1]);
        uint8_t bad=0;
        for(size_t i=1;i<=L;i++) {
            size_t j=o+i;
            double re=s[2*j]+(t[2*j]+k[p]*z[2*j]);
            double im=s[2*j+1]+(t[2*j+1]+k[p]*z[2*j+1]);
            uint8_t v=(im*pr-re*pi>0.);
            if(v!=truth[p*L+i-1]) { bad=1; break; }
            pr=re; pi=im;
        }
        out[p]=bad;
    }
}
