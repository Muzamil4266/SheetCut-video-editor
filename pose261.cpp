// SheetCut CPU pose kernels. Caller owns all buffers. No allocations or I/O.
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
extern "C" int __stdcall DllMainCRTStartup(void*,unsigned long,void*) {return 1;}
extern "C" { int _fltused=0; }
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
API int sc_pose_version(){return 261;}
static inline double absd(double x){return x<0?-x:x;}
static inline double dist(double x,double y){return __builtin_sqrt(x*x+y*y);}
// Approximation on [0,1], reflected by octant. Accuracy better than 0.1 degree.
static double angle(double y,double x){
    double a=absd(x),b=absd(y);
    if(a+b<1e-9)return 0;
    double r=a>b?b/a:a/b, t=r*r;
    double v=r*(.999866+t*(-.3302995+t*(.180141+t*(-.085133+.0208351*t))))*57.29577951;
    if(b>a)v=90-v;
    if(x<0)v=180-v;
    return y<0?-v:v;
}
// BGR uint8 contiguous to normalized planar RGB. Padding outside frame is black.
API void sc_crop(const unsigned char* im,int w,int h,const double* roi,float* out){
    const double step=roi[2]/256;
    for(int y=0;y<256;y++){
        double py=roi[1]+step*y;
        int j=int(py);
        for(int x=0;x<256;x++){
            double px=roi[0]+step*x;
            int i=int(px),k=y*256+x;
            if(px<0||py<0||i>=w||j>=h){
                out[k]=out[k+65536]=out[k+131072]=0;continue;
            }
            const unsigned char* p=im+3*((long long)j*w+i);
            int dx=i+1<w?3:0,dy=j+1<h?3*w:0;
            double u=px-i,v=py-j;
            for(int c=0;c<3;c++,p++)
                out[k+(2-c)*65536]=float(((1-v)*((1-u)*p[0]+u*p[dx])+v*((1-u)*p[dy]+u*p[dx+dy]))/255.);
        }
    }
}
// Map MediaPipe's 33 landmarks to 17 COCO joints. Visibility/presence are logits.
API int sc_decode(const float* pred,const double* roi,int w,int h,const double* box,double* xy){
    const int index[]={0,2,5,7,8,11,12,13,14,15,16,23,24,25,26,27,28};
    int count=0;
    for(int j=0;j<17;j++){
        const float* p=pred+5*index[j];
        xy[2*j]=xy[2*j+1]=-1;
        double x=(roi[0]+p[0]*roi[2]/256)/w,y=(roi[1]+p[1]*roi[2]/256)/h;
        if(!(p[3]>.25&&p[4]>.4&&x>=0&&x<=1&&y>=0&&y<=1))continue;
        if(absd(x-box[0]-box[2]*.5)>.66*box[2]||absd(y-box[1]-box[3]*.5)>.62*box[3])continue;
        xy[2*j]=x;xy[2*j+1]=y;count++;
    }
    if(xy[10]<0&&xy[12]<0)return 0;
    if(xy[10]>=0&&xy[12]>=0){
        double x=(xy[10]+xy[12])/2;
        if(absd(x-box[0]-box[2]*.5)>.4*box[2])return 0;
    }
    return count;
}
// Visibility-aware torso and joint angles, in pixels rather than aspect-distorted fractions.
API void sc_angles(const double* xy,int w,int h,double* out){
    double x[17],y[17];
    for(int i=0;i<17;i++){x[i]=xy[2*i]*w;y[i]=xy[2*i+1]*h;}
    for(int j=0;j<5;j++)out[j]=-999;
    if(x[5]>=0&&x[6]>=0&&x[11]>=0&&x[12]>=0){
        double dx=x[5]+x[6]-x[11]-x[12],dy=y[5]+y[6]-y[11]-y[12];
        if(dist(dx,dy)>20)out[0]=angle(dx,-dy);
    }
    const int ids[]={7,8,13,14};
    for(int j=0;j<4;j++){
        int i=ids[j];
        if(x[i]<0||x[i-2]<0||x[i+2]<0)continue;
        double a=x[i-2]-x[i],b=y[i-2]-y[i],c=x[i+2]-x[i],d=y[i+2]-y[i];
        if(dist(a,b)>5&&dist(c,d)>5)out[j+1]=angle(absd(a*d-b*c),a*c+b*d);
    }
}
// Image-space evidence over a contiguous same-track window. No identity inference.
API int sc_actions(const double* rows,int n,int w,int h){
    if(n<3||n>6)return 0;
    int bits=0;
    double nod[6],reach[6],near[6],arm[6];
    for(int side=0;side<2;side++){
        bool head=true,hand=true,mouth=true;
        for(int i=0;i<n;i++){
            const double* p=rows+34*i;
            int s=5+side,r=9+side;
            double span=dist((p[10]-p[12])*w,(p[11]-p[13])*h);
            if(p[10]<0||p[12]<0||span<.07*w||span<12){head=hand=mouth=false;break;}
            if(p[0]<0)head=mouth=false;
            if(p[2*r]<0)hand=mouth=false;
            nod[i]=(p[1]-(p[11]+p[13])*.5)*h/span;
            arm[i]=(p[2*r+1]-p[2*s+1])*h/span;
            reach[i]=dist((p[2*r]-p[2*s])*w,(p[2*r+1]-p[2*s+1])*h)/span;
            near[i]=dist((p[2*r]-p[0])*w,(p[2*r+1]-p[1])*h)/span;
        }
        int e=n-1;
        if(head&&nod[0]<-.22&&nod[e-1]-nod[0]>.27&&nod[e]-nod[0]>.29&&nod[e]>-.13)bits|=1;
        if(hand&&arm[0]>.14&&arm[e-1]<-.10&&arm[e]<-.15)bits|=2<<side;
        if(hand&&reach[0]<.7&&reach[e-1]-reach[0]>.38&&reach[e]>.98&&reach[e]-reach[0]>.4)bits|=8<<side;
        if(mouth&&near[0]>.72&&near[e-1]<.43&&near[e]<.43)bits|=32<<side;
    }
    return bits;
}
