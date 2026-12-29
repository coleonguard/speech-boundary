/* Binary Viterbi on log-odds differences. A large boundary posterior discounts
   the switch at that edge. Equal initial and terminal potentials. */
#include <stdint.h>
void decode_path(const float *margin,const float *start,const float *stop,int n,int8_t *y) {
    double prev=0.0;
    for(int i=0;i<n;i++) {
        if(prev < -start[i]) {y[i]=-1; prev=-start[i];}
        else if(prev>stop[i]) {y[i]=1; prev=stop[i];}
        else y[i]=0;
        prev+=margin[i];
    }
    int active=prev>0;
    for(int i=n-1;i>=0;i--) {
        int saved=y[i]; y[i]=(int8_t)active;
        if(saved==1) active=1;
        else if(saved==-1) active=0;
    }
}
