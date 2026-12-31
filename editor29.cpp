// SheetCut native CPU kernels. No C runtime required on Windows.
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
extern "C" {int _fltused=0;}
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
API int sc_editor_version(){return 29;}
static double lo(double x,double y){return x<y?x:y;}
static double hi(double x,double y){return x>y?x:y;}
// Stereo float32. Each 100 ms window records mean square and maximum.
API void sc_meter(const float* p,int count,int stride,double* out){
    for(int i=0;i<count;i+=stride){
        int end=i+stride<count?i+stride:count;
        double sum=0,peak=0;
        for(int j=i;j<end;j++){
            double a=p[j]; sum+=a*a; peak=hi(peak,hi(a,-a));
        }
        *out++=sum/(end-i); *out++=peak;
    }
}
// Adapt to local music and voice energy, using a 100ms lookahead and slow release.
// mask bit 1: plausible dialogue, bit 2: explicit music mute.
API void sc_curve(const double* v,const double* m,const unsigned char* mask,int n,double ref,double* g){
    double last=0; int hold=0;
    for(int i=0;i<n;i++){
        double speech=0,music=0,peak=0;int count=0,boxes=0;
        for(int j=i-1;j<=i+1;j++){
            if(j<0||j>=n)continue;
            if((mask[j]&1)&&v[j*2]>.000001){speech+=v[2*j];count++;}
            music+=m[2*j]; peak=hi(peak,m[2*j+1]);boxes++;
        }
        double rms=__builtin_sqrt(music/boxes);
        double target=count?.5*__builtin_sqrt(speech/count):ref*.8;
        if(count)hold=4;
        else if(hold>0){target=last*rms;hold--;}
        double next=rms<.0001?0:lo(4,target/hi(.002,rms));
        double smooth=next<last?.92:(count?.53:.16);
        if(i==0||last==0)last=next;
        else last+=(next-last)*smooth;
        if(peak>0)last=lo(last,.90/peak);
        if(mask[i]&2)last=0;
        g[i]=last;
    }
}
// Interpolate the envelope at sample resolution so gain steps do not click.
API void sc_gain(float* a,int n,int stride,const double* curve,int windows,long long offset){
    for(int i=0;i<n;i+=2){
        int k=(offset+i)/stride;
        if(k>=windows)return;
        double gain=curve[k];
        if(gain>0){
            double u=double((offset+i)%stride)/stride;
            if(k>0&&u<.5)gain+=(curve[k-1]-gain)*(.5-u)*(curve[k-1]==0?2:1);
            if(k+1<windows&&u>.5)gain+=(curve[k+1]-gain)*(u-.5)*(curve[k+1]==0?2:1);
        }
        a[i]*=gain;a[i+1]*=gain;
    }
}
// Resize the RGB card and paint only its bounds on a transparent RGBA canvas.
// Fixed aspect, rounded corners and a narrow light edge.
API void sc_card(const unsigned char* rgb,int sw,int sh,unsigned char* out,int W,int H,int x,int y,int w,int h,int edge){
    if(x<0||y<0||w<=0||h<=0||x+w>W||y+h>H||sw<1||sh<1)return;
    double r=lo(w,h)*.064;
    for(int j=0;j<h;j++){
        double sy=hi(0,(j+.5)*sh/h-.5);int a=int(sy),b=a+1<sh?a+1:a;double fy=sy-a;
        for(int i=0;i<w;i++){
            double u=lo(i+.5,w-.5-i),v=lo(j+.5,h-.5-j);
            double dx=hi(0,r-u),dy=hi(0,r-v);
            double d=lo(lo(u,v),r-__builtin_sqrt(dx*dx+dy*dy));
            if(d<-.5)continue;
            unsigned char* dest=out+4*((long long)(y+j)*W+x+i);
            dest[3]=(unsigned char)(255*lo(1,d+.5));
            if(d<edge){dest[0]=dest[1]=dest[2]=246;continue;}
            double sx=hi(0,(i+.5)*sw/w-.5);int c=int(sx),e=c+1<sw?c+1:c;double fx=sx-c;
            const unsigned char *p=rgb+3LL*a*sw,*q=rgb+3LL*b*sw;
            for(int k=0;k<3;k++)
                dest[k]=(unsigned char)((1-fy)*((1-fx)*p[c*3+k]+fx*p[e*3+k])+fy*((1-fx)*q[c*3+k]+fx*q[e*3+k])+.5);
        }
    }
}
