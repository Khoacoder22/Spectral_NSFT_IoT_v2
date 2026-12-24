import tempfile,ctypes as ct
from pathlib import Path
import numpy as np
from scipy.linalg.lapack import dgesdd_lwork
from threadpoolctl import threadpool_info
def disk(shape,order='C'):
 with tempfile.TemporaryFile(dir=Path(__file__).parent) as f:
  return np.memmap(f,shape=shape,order=order,dtype=np.float64,mode='w+')
def mapped_svd(A):
 n=len(A)
 assert A.shape==(n,n) and A.dtype==np.float64 and A.flags.f_contiguous
 handle=ct.CDLL(next(t['filepath'] for t in threadpool_info() if t['prefix']=='libscipy_openblas'))
 gesdd=handle.scipy_LAPACKE_dgesdd_work
 i,p=ct.c_int,ct.c_void_p
 gesdd.restype=i
 gesdd.argtypes=[i,ct.c_char,i,i,p,i,p,p,i,p,i,p,i,p]
 lwork,info=dgesdd_lwork(n,n,compute_uv=1,full_matrices=0)
 assert info==0 and lwork<2**31
 size=int(lwork)
 U=disk((n,n),'F')
 VT=disk((n,n),'F')
 s=np.empty(n)
 work=disk((size,))
 iw=np.empty(8*n,dtype=np.int32)
 info=gesdd(102,b'S',n,n,A.ctypes.data,n,s.ctypes.data,U.ctypes.data,n,VT.ctypes.data,n,work.ctypes.data,size,iw.ctypes.data)
 if info!=0: raise RuntimeError(('SVD',info))
 del VT,work
 return U,s
if __name__=='__main__':
 from scipy.linalg import svd
 from threadpoolctl import threadpool_limits
 with threadpool_limits(limits=1,user_api='blas'):
  for n in [125,512]:
   A=disk((n,n),'F')
   A[:]=np.random.default_rng(42).normal(size=(n,n))
   u0,s0,_=svd(A,full_matrices=False)
   u1,s1=mapped_svd(A)
   print('Max diffs',np.max(abs(u0-u1)),np.max(abs(s0-s1)))
   assert np.array_equal(s0,s1) and np.array_equal(u0,u1)

