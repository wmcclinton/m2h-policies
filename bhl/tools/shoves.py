# repeated shoves while standing, same conditions as the 4-shoves clip, many seeds: shoves.py NAME... (folders in policies/ or NAME=file)
import os,sys; os.environ["OMP_NUM_THREADS"]="1"; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from concurrent.futures import ProcessPoolExecutor
from film_difficulty import USUAL
from film_robust import trial
P=dict(x.split("=") if "=" in x else (x,f"policies/{x}/policy.onnx") for x in sys.argv[1:]); C=[(l,s) for l in ((5,5),(10,10)) for s in (.25,.3)]; N=int(os.environ.get("N",100))
if __name__=="__main__":
    J=[dict(policy=f,hip=4,knee=4,ankle=3.5,seed=int(os.environ.get("FIRST",1000))+i,seconds=30.,keep=False,**dict(USUAL,load=l,shove=s)) for f in P.values() for l,s in C for i in range(N)]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS",7))) as ex: R=[bool(r[0]) for r in ex.map(trial,J,chunksize=4)]
    print("falls of",N," "*8,"  ".join(f"{l[0]}+{l[1]} lb {s}" for l,s in C))
    for i,n in enumerate(P): print(f"{n:18s}","  ".join(f"{sum(R[(i*len(C)+j)*N:(i*len(C)+j+1)*N]):11d}" for j in range(len(C))))
