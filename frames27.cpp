// SheetCut 2.7: streaming, adjacent-frame evidence. No heap or runtime dependencies.
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
extern "C" {int _fltused=0;}
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
API int sc_frame_version(){return 270;}
static inline int mag(int x){return x<0?-x:x;}
static inline int delta(const unsigned char* p,const unsigned char* q){
    return mag(p[0]-q[0])+mag(p[1]-q[1])+mag(p[2]-q[2]);
}
// 16x16 spatial cells. Compare every scaled BGR pixel and measure local
// translation by sampled block matching in changed, textured cells.
API void sc_frame(const unsigned char* a,const unsigned char* b,const unsigned char* c,
                  int w,int h,double* out){
    int total=0,touched=0,changed=0,flash=0,peak=0,tx=0,ty=0,shifts=0,sx=0,sy=0;
    int blue=0,green=0,red=0;
    for(int v=0;v<16;v++)for(int u=0;u<16;u++){
        int x0=u*w/16,x1=(u+1)*w/16,y0=v*h/16,y1=(v+1)*h/16;
        int n=(x1-x0)*(y1-y0),sum=0,back=0,lo=255,hi=0;
        for(int y=y0;y<y1;y++)for(int x=x0;x<x1;x++){
            int k=3*(w*y+x);
            int d=delta(c+k,b+k);
            sum+=d;
            blue+=int(c[k])-b[k];green+=int(c[k+1])-b[k+1];red+=int(c[k+2])-b[k+2];
            if(d>=54)changed++;
            if(d>=108 && delta(b+k,a+k)>=108 && delta(c+k,a+k)<=36)back++;
            int val=c[k+1];
            if(val<lo)lo=val;
            if(val>hi)hi=val;
        }
        total+=sum;flash+=back;
        int score=sum/(3*n);
        if(score>peak){peak=score;tx=u;ty=v;}
        if(score>=12)touched++;
        if(score<6||hi-lo<20||x0<4||y0<4||x1>w-4||y1>h-4)continue;
        int zero=0,best=99999999,mx=0,my=0;
        for(int dy=-4;dy<=4;dy+=2)for(int dx=-4;dx<=4;dx+=2){
            int loss=0;
            for(int y=y0;y<y1;y+=3)for(int x=x0;x<x1;x+=3){
                int k=3*(w*y+x)+1;
                loss+=mag(int(c[k])-b[k-3*(dy*w+dx)]);
            }
            if(!dx&&!dy)zero=loss;
            if(loss<best||(loss==best&&mag(dx)+mag(dy)<mag(mx)+mag(my))){
                best=loss;mx=dx;my=dy;
            }
        }
        if(best*10<zero*6){sx+=mx;sy+=my;shifts++;}
    }
    out[13]+=1; // independent native invocation counter, including the baseline
    double size=w*h;
    out[0]=total/(3*size);out[1]=changed/size;out[2]=peak;out[3]=tx;out[4]=ty;
    out[5]=flash/size;out[6]=touched;out[7]=shifts;
    out[8]=shifts?double(sx)/shifts:0;out[9]=shifts?double(sy)/shifts:0;
    out[10]=red/size;out[11]=green/size;out[12]=blue/size;
}
