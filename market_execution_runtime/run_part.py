import sys,time
from experiments import *
p=int(sys.argv[1]);t=time.time();result=globals()['part'+str(p)]();print('DONE part',p,'seconds',time.time()-t,flush=True)
