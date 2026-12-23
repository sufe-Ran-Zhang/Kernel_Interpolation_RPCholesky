"""Green experiment using the same unchanged core as Matern and Gaussian.

The current default is 2048 nodes and 100 repetitions. A new output directory
is required; the bundled results cannot be overwritten.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse,json,time,hashlib,sys,platform
import numpy as np
import psutil
from threadpoolctl import threadpool_limits,threadpool_info
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from green.kernel import select,green,green_diagonal,core
from green.controls import exact_greedy,errors as control_errors
from green.statistics import gap_statistics
ROOT=Path(__file__).resolve().parent
EXPERIMENTS=ROOT.parent



def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf8')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--nmax',type=int,default=2048)
    parser.add_argument('--repetitions',type=int,default=100)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true',help='Two short paths for software checks only.')
    args=parser.parse_args()
    if args.smoke:args.nmax,args.repetitions=64,2
    frozen=[(EXPERIMENTS/name/'results').resolve() for name in ('green','matern','gaussian')]
    if any(args.output.resolve()==folder or folder in args.output.resolve().parents for folder in frozen):
        parser.error('All bundled published result directories are read-only to this runner.')
    assert 8<=args.nmax<=32768 and (args.repetitions==100 or args.smoke),'Preserve the original 100 repetitions.'
    need=args.nmax**2*8
    available=psutil.virtual_memory().available
    if need>.7*available:
        raise MemoryError(f'Dense factor needs {need/2**30:.2f} GiB; currently {available/2**30:.2f} GiB available. No experiment data changed.')
    original_checkpoints=np.array([8,16,32,64,128,256,339,512,518,762,1024,1153,1712,2048,2551,3471,4096,5259,7761,8192,11551,16384,17176,25183,32768])
    assert args.nmax in original_checkpoints
    checkpoints=original_checkpoints[original_checkpoints<=args.nmax]
    base=20260909
    seeds=base+100000+np.arange(args.repetitions)
    iid_seeds=base+600000+np.arange(args.repetitions)
    iid_nodes=np.array([np.random.default_rng(int(seed)).random(args.nmax) for seed in iid_seeds])
    greedy_nodes=exact_greedy(args.nmax)
    iid=np.array([control_errors(x,checkpoints) for x in iid_nodes])
    greedy_errors=control_errors(greedy_nodes,checkpoints)
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    (out/'runs/nodes').mkdir(parents=True)
    sources={p.relative_to(EXPERIMENTS).as_posix():sha(p) for p in
             [Path(__file__),ROOT/'kernel.py',ROOT/'statistics.py',ROOT/'controls.py',EXPERIMENTS/'rpcholesky_core.py']}
    protocol=dict(nmax=args.nmax,repetitions=args.repetitions,checkpoints=checkpoints.tolist(),alpha=1.,seed=base,
        rpc_seeds=seeds.tolist(),iid_seeds=iid_seeds.tolist(),
        original_nmax=32768,original_repetitions=100,
        core='rpcholesky_core.py',same_core_as_matern_and_gaussian=True,
        kernel_policy='Original Green kernel retained; internal diagonal scaling only, with q0 proportional to the original diagonal.',
        sampling='Basic diagonal-weighted rejection law, conservative one-node screening, shared dense residual and Cholesky update.',
        rng='MT19937 with original RandomState seed state and double draws',
        controls_source='Generated directly from original seeds and exact P-greedy bisection',software_check_only=args.smoke,
        sources=sources,failures='Retain failures and stop; no replacement seeds.',
        timings='Diagnostic path runtimes only; no timing comparison added to Section 4.2.')
    if (out/'PROTOCOL.json').exists():assert json.loads((out/'PROTOCOL.json').read_text())==protocol,'Existing run has a different protocol.'
    else:write(out/'PROTOCOL.json',protocol)
    select(8,1,1000000)
    write(out/'ENVIRONMENT.json',dict(python=sys.version,numpy=np.__version__,platform=platform.platform(),
        threadpools=threadpool_info(),physical_memory_bytes=psutil.virtual_memory().total))
    rows=[];start_all=time.perf_counter();errors=[];traces=[];proposals=[];all_nodes=[]
    for rep,seed in enumerate(seeds):
        filename=out/'runs/nodes'/f'green_r{rep:02d}.npz'
        record=out/'runs'/f'green_r{rep:02d}.json'
        if filename.exists() and record.exists():
            row=json.loads(record.read_text());assert row['status']=='completed'
            with np.load(filename) as saved:
                x=saved['nodes'];e=saved['errors'];tr=saved['trace'];counts=saved['proposals']
        else:
            try:
                start=time.perf_counter()
                x,L,draws=select(args.nmax,int(seed),max(100000000,100*args.nmax**2))
                elapsed=time.perf_counter()-start
                assert np.all((x>0)&(x<1)) and len(np.unique(x[:,0]))==args.nmax
                indices=np.unique(np.r_[np.arange(min(args.nmax,32)),np.linspace(0,args.nmax-1,32,dtype=int)])
                original=np.array([[green(x[i],x[j],1.) for j in indices] for i in indices])
                physical_rows=L[indices]*np.sqrt([green_diagonal(x[i],1.) for i in indices])[:,None]
                factor_error=float(np.max(np.abs(physical_rows@physical_rows.T-original)))
                assert factor_error<1e-10
                e,tr=gap_statistics(x,checkpoints)
                counts=np.cumsum(draws)[checkpoints-1]
                benchmark=1/np.hypot(1.,np.pi*checkpoints)
                assert np.all(e>=benchmark*(1-1e-12)) and np.all(np.diff(e)<1e-13)
                np.savez_compressed(filename,nodes=x,draws=draws,errors=e,trace=tr,proposals=counts,
                    leading_unit_factor=L[:min(128,args.nmax),:min(128,args.nmax)])
                row=dict(rep=rep,seed=int(seed),nmax=args.nmax,status='completed',elapsed_s=elapsed,
                    proposals=int(draws.sum()),maximum_factor_error=factor_error,nodes_sha256=sha(filename))
                write(record,row)
                del L,physical_rows,original
            except Exception as exc:
                write(record,dict(rep=rep,seed=int(seed),nmax=args.nmax,status='failed',reason=repr(exc)))
                raise
        rows.append(row);errors.append(e);traces.append(tr);proposals.append(counts);all_nodes.append(x[:,0])
        write(out/'PROGRESS.json',dict(completed=rep+1,total=args.repetitions,nmax=args.nmax,elapsed_s=time.perf_counter()-start_all))
        print(f'Green {rep+1}/{args.repetitions}, n={args.nmax}, {row["elapsed_s"]:.3f}s, {row["proposals"]} proposals',flush=True)
    np.savez_compressed(out/'results.npz',alpha=1.,n=checkpoints,nmax=args.nmax,repetitions=args.repetitions,seed=base,
        rpc_seeds=seeds,iid_seeds=iid_seeds,rpc=np.array(errors),iid=iid,trace=np.array(traces),
        proposals=np.array(proposals),greedy=greedy_errors)
    np.savez_compressed(out/'nodes.npz',rpc=np.array(all_nodes),iid=iid_nodes,greedy=greedy_nodes)
    write(out/'runs/rows.json',rows)
    write(out/'COMPLETE.json',dict(completed=args.repetitions,failed=0,nmax=args.nmax,results_sha256=sha(out/'results.npz'),
        nodes_sha256=sha(out/'nodes.npz'),maximum_factor_error=max(r['maximum_factor_error'] for r in rows)))
    from fixed_target import seal
    seal(out)
    print('All prescribed paths completed; output saved separately from published results.',flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
