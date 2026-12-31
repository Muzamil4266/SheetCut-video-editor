// SheetCut spatial primitives. Plain C ABI, no OpenCV or Python version coupling.
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
using Byte = unsigned char;
static int ad(int x) {return x<0 ? -x:x;}
API int sheetcut_abi(){return 21;}

// Per tile: BGR means, average max-channel difference, significant pixel
// fraction, before and after BGR on changed pixels only, edge density.
API void sc_grid(const Byte* a,const Byte* b,int w,int h,float* out){
    for(int j=0;j<16;j++) for(int i=0;i<16;i++){
        int x0=i*w/16,x1=(i+1)*w/16,y0=j*h/16,y1=(j+1)*h/16;
        int n=(x1-x0)*(y1-y0),s[12]={};
        for(int y=y0;y<y1;y++)for(int x=x0;x<x1;x++){
            int k=3*(y*w+x);
            int m=0;
            for(int c=0;c<3;c++){
                int v=b[k+c], d=ad(v-a[k+c]); s[c]+=v;
                if(d>m)m=d;
            }
            s[3]+=m;
            if(m>=25){
                s[4]++;
                for(int c=0;c<3;c++){s[5+c]+=a[k+c];s[8+c]+=b[k+c];}
            }
            if(x && ad(b[k+1]-b[k-2])>24)s[11]++;
        }
        for(int k=0;k<12;k++) *out++=float(s[k])/((k>=5 && k<11 && s[4])?s[4]:n);
    }
}
// Match thumbnails with both structure and colour. Return index or -1.
API int sc_nearest(const Byte* bank,int n,const Byte* x,int len){
    int best=-1,limit=5*len;
    for(int i=0;i<n;i++){
        int d=0,large=0;
        for(int k=0;k<len;k++){
            int v=ad(bank[i*len+k]-x[k]);d+=v;large+=v>22;
            if(d>=limit || large>len/25){d=limit;break;}
        }
        if(d<limit){limit=d;best=i;}
    }
    return best;
}
// Coarse peak average difference at 4x4 and 8x8 scales.
API float sc_peak(const float* grid,int side){
    float peak=0;
    for(int j=0;j<16;j+=side)for(int i=0;i<16;i+=side){
        float v=0;
        for(int y=j;y<j+side;y++)for(int x=i;x<i+side;x++)v+=grid[(y*16+x)*12+3];
        if(v>peak)peak=v;
    }
    return peak/(side*side);
}
