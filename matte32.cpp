// SheetCut native CPU kernels. No C runtime required on Windows.
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
extern "C" {int _fltused=0;}
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
// The returned alpha belongs to the poster. Preserve uncertain person edges.
// History is per cue. Reject old samples where the subject moves significantly.
API void sc_refine(float* mask,float* history,unsigned char* alpha,int upper,int reset){
 for(int y=0;y<256;y++){
  float cover=1.f;
  if(upper && y>=139) cover=y>=159?0.f:(159-y)*.05f;
  for(int x=0;x<256;x++){
   int i=y*256+x;
   float p=mask[i],delta=p-history[i];
   if(!reset && delta<.18f && delta>-.18f)p-=.32f*delta;
   history[i]=p;
   float a=(.72f-p)*1.66666667f;
   a=a<=0?0:a>=1?1:a*a*(3-2*a);
   alpha[i]=(unsigned char)(255*cover*a+.5f);
  }
 }
}
