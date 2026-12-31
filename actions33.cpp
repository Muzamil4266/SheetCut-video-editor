// Caller owns scratch storage. Each pixel can be queued at most once.
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#ifndef _MSC_VER
extern "C" { int _fltused=0; }
#endif
#else
#define API extern "C"
#endif
using U=unsigned char;
static int ab(int x){return x<0?-x:x;}
static int hi(int a,int b){return a>b?a:b;}
static int lo(int a,int b){return a<b?a:b;}
static int sat(const U*p){return hi(p[0],hi(p[1],p[2]))-lo(p[0],lo(p[1],p[2]));}
API void sc_actions(const U*a,const U*b,int w,int h,int*mask,int*q,int*o){
 int n=w*h,plus=0,minus=0,diff=0,area=0,dots=0;
 int l=w,t=h,r=-1,d=-1,ax=w,ay=h,bx=-1,by=-1;
 for(int i=0;i<n;i++){
  const U*p=a+3*i,*s=b+3*i;
  int z=sat(s),v=sat(p);
  int delta=hi(ab(p[0]-s[0]),hi(ab(p[1]-s[1]),ab(p[2]-s[2])));
  if(delta>23){
   diff++;
   if(z>48 && z-v>32){
    plus++;
    int x=i%w,y=i/w;
    ax=lo(ax,x);ay=lo(ay,y);bx=hi(bx,x);by=hi(by,y);
   }
   if(v>48 && v-z>32)minus++;
  }
  int neutral=z<17 && s[1]>=72 && s[1]<=223;
  mask[i]=z>=55?1:neutral?2:0;
 }
 for(int i=0;i<n;i++){
  int kind=mask[i];if(!kind)continue;
  int x0=w,y0=h,x1=0,y1=0,tail=1,bright=0,moved=0;
  q[0]=i;mask[i]=0;
  for(int j=0;j<tail;j++){
   int k=q[j],y=k/w,x=k-y*w;
   x0=lo(x0,x);x1=hi(x1,x);y0=lo(y0,y);y1=hi(y1,y);
   bright+=b[3*k+1];moved+=ab(b[3*k+1]-a[3*k+1])>32;
   for(int yy=lo(h-1,y+1);yy>=hi(0,y-1);--yy)
    for(int xx=lo(w-1,x+1);xx>=hi(0,x-1);--xx){
     int c=yy*w+xx;if(mask[c]==kind){mask[c]=0;q[tail++]=c;}
    }
  }
  int W=x1-x0+1,H=y1-y0+1;
  if(kind==1 && W>w/7 && H>h/14 && W*H>area && tail*3<W*H){
   int edge=0;
   for(int j=0;j<tail;j++){
    int y=q[j]/w,x=q[j]-y*w;
    edge+=x-x0<4||x1-x<4||y-y0<4||y1-y<4;
   }
   if(edge*10>tail*6 && edge>W+H){
    l=x0;t=y0;r=x1;d=y1;area=W*H;
   }
  }
  if(kind==2 && dots<8 && W>=4 && H>=4 && W<=14 && H<=14 &&
    ab(W-H)<=2 && tail*10>=W*H*6 && y0>h/10 && y1<h*93/100 &&
    x0>=2 && y0>=2 && x1<w-2 && y1<h-2){
   int mid=(y0+y1)/2*w+(x0+x1)/2;
   int value=bright/tail,ok=0;
   for(int j=0;j<tail;j++)ok+=ab(b[3*q[j]+1]-value)<21;
   if(ok*10<tail*7 || ab(b[3*mid+1]-value)>20)continue;
   int border=0;
   for(int yy=y0-2;yy<=y1+2;yy++)for(int xx=x0-2;xx<=x1+2;xx++)
    if(yy==y0-2||yy==y1+2||xx==x0-2||xx==x1+2)border+=ab(b[3*(yy*w+xx)+1]-value)>40;
   if(border<W+H+6)continue;
   int k=8+4*dots++;o[k]=(x0+x1)/2;o[k+1]=(y0+y1)/2;o[k+2]=W+H;o[k+3]=moved;
  }
 }
 o[40]=ax;o[41]=ay;o[42]=bx;o[43]=by;
 o[0]=plus;o[1]=minus;o[2]=diff;o[3]=l;o[4]=t;o[5]=r;o[6]=d;o[7]=dots;
}
