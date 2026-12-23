"""Shared orchestration for the two independently runnable fixed-target tests.

The RP core, P-greedy arithmetic, seeds, construction boundaries, Sobol points
and error estimator are retained. Historical data are never overwritten.
"""
from pathlib import Path
import argparse
import importlib
import json
import hashlib
import time
import platform
import sys
import numpy as np
from threadpoolctl import threadpool_limits, threadpool_info
from interpolation import KernelInterpolant, p_greedy


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seal(path):
    write(path/'SHA256.json', {f.relative_to(path).as_posix():sha(f)
        for f in sorted(path.rglob('*')) if f.is_file() and f.name!='SHA256.json'})


def construct(module, method, n, rep, warm=False):
    c=module.CONFIG
    base=19 if warm else c['seed_base']
    code=1 if method=='iid' else 2 if method=='RP' else 3
    if method.startswith('Gibbs'):
        base=19 if warm else c['gibbs_seed'];code=5
    rng=np.random.default_rng(np.random.SeedSequence([base,rep,code]))
    factor=None;candidate_s=None;extra={};draws=np.array([],dtype=np.int64)
    begin=time.perf_counter()
    if method=='RP':
        nodes,factor,draws=module.core.rpcholesky(n,c['dimension'],c['ell'],module.SCALAR,
            module.domain.prepare,module.domain.propose,rng,200000 if c['name']=='gaussian' else 1000000)
    elif method.startswith('Gibbs'):
        nodes,factor,draws=module.core.gibbs(n,2,int(method[5:]),c['ell'],module.SCALAR,
            module.domain.prepare,module.domain.propose,rng,10000000)
    elif method=='iid':
        nodes=module.sample(n,rng)
    else:
        candidates=module.sample(int(method[2:]),rng)
        if c['name']=='matern':candidate_s=time.perf_counter()-begin
        selection=p_greedy(module.MATRIX,candidates,n)
        nodes,factor=selection.nodes,selection.cholesky
    selected=time.perf_counter()
    fit=KernelInterpolant(module.MATRIX,nodes,module.target(nodes),cholesky=factor,check_cholesky=False)
    elapsed=time.perf_counter()-begin
    times=dict(construction_s=elapsed,selection_s=selected-begin,target_and_fit_s=elapsed-(selected-begin))
    if c['name']=='matern' and method!='RP':times['candidate_generation_s']=candidate_s
    if len(draws):extra=dict(candidates=int(draws.sum()),init_candidates=int(draws[:n].sum()),moves=len(draws)-n)
    return fit,draws,times,extra


def jobs_for(module, smoke=False):
    c=module.CONFIG;counts=c['counts'][:1] if smoke else c['counts'];reps=1 if smoke else c['repetitions']
    if c['name']=='gaussian':
        jobs=[(m,n,r) for m in c['methods'] for n in counts for r in range(reps)]
        np.random.default_rng(c['order_seed']).shuffle(jobs)
    else:
        jobs=[]
        for rep in range(reps):
            group=[(m,n,rep) for m in c['methods'] for n in counts]
            order=np.random.default_rng(np.random.SeedSequence([c['order_seed'],rep])).permutation(len(group))
            jobs.extend(group[i] for i in order)
    return jobs


def integrate(matrix,x,coeff,points,truth,powers,chunk):
    multi=coeff.ndim==2
    numerator=np.zeros(coeff.shape[1]) if multi else 0.
    denominator=0.;answer={}
    for start in range(0,2**max(powers),chunk):
        stop=start+chunk
        delta=matrix(points[start:stop],x)@coeff-(truth[start:stop,None] if multi else truth[start:stop])
        numerator+=(np.sum(delta**2,axis=0) if multi else float(delta@delta))
        denominator+=float(truth[start:stop]@truth[start:stop])
        if stop in [2**power for power in powers]:
            answer[stop.bit_length()-1]=np.sqrt(numerator/denominator)
    return answer


def evaluate(module, output):
    c=read(output/'PROTOCOL.json');name=c['name'];runs=output/'runs'
    assert name==module.CONFIG['name'],'Output belongs to a different experiment.'
    if name=='gaussian':
        module=module.for_length_scale(c['ell'])
    rows=[json.loads(s) for s in (runs/'timings.jsonl').read_text().splitlines()]
    assert len(rows)==len(c['methods'])*len(c['counts'])*c['repetitions']
    assert all(r['status']=='completed' for r in rows),'Retained failures must be investigated; do not replace seeds.'
    lookup={(r['method'],r['n'],r['rep']):r for r in rows}
    unit,points=module.quadrature(18);truth=module.target(points)
    np.savez_compressed(runs/'quadrature.npz',unit_points=unit,points=points,target=truth)
    checks=[];max_nodal=max_factor=0.
    for rep in range(c['repetitions']):
        for method in c['methods']:
            fits=[]
            for n in c['counts']:
                row=lookup[method,n,rep]
                with np.load(runs/'nodes'/(row['tag']+'.npz')) as fit:
                    x,a=fit['nodes'],fit['coefficients'];gram=module.MATRIX(x,x);y=module.target(x)
                    nodal=float(np.max(np.abs(gram@a-y))/np.max(np.abs(y)))
                    assert nodal<1e-8;max_nodal=max(max_nodal,nodal)
                    assert module.contains(x).all() and len(np.unique(x,axis=0))==n
                    if 'cholesky' in fit:
                        error=float(np.max(np.abs(fit['cholesky']@fit['cholesky'].T-gram)))
                        assert error<1e-9;max_factor=max(max_factor,error)
                    row.update(nodal_residual=nodal,suspect=False)
                    fits.append((x,a))
            if name=='matern':
                x=fits[-1][0];coeff=np.zeros((len(x),len(fits)))
                for j,(small,a) in enumerate(fits):
                    np.testing.assert_array_equal(x[:len(small)],small);coeff[:len(a),j]=a
                powers=(15,16,17,18) if rep==0 else (15,)
                estimates=integrate(module.MATRIX,x,coeff,points,truth,powers,1024)
                estimates_by_n={n:{p:float(v[j]) for p,v in estimates.items()} for j,n in enumerate(c['counts'])}
            else:
                estimates_by_n={}
                for n,(x,a) in zip(c['counts'],fits):
                    powers=(15,16,17,18) if rep==0 or (rep<3 and n in (32,64)) else (15,)
                    estimates_by_n[n]=integrate(module.MATRIX,x,a,points,truth,powers,4096)
            for n in c['counts']:
                row=lookup[method,n,rep];estimates=estimates_by_n[n];row['error']=float(estimates[15])
                if len(estimates)>1:
                    row['refinement_errors']={p:float(v) for p,v in estimates.items()}
                    row['refinement_change']=abs(float(estimates[18])/row['error']-1)
                    checks.append(dict(tag=row['tag'],relative_change=row['refinement_change']))
        print(f'Errors {name}: {rep+1}/{c["repetitions"]}',flush=True)
    stats=[];matern_stats=[]
    for n in c['counts']:
        for method in c['methods']:
            group=[r for r in rows if r['method']==method and r['n']==n]
            s=dict(method=method,n=n,completed=len(group),requested=len(group),flagged=0)
            for key in ('error','construction_s','candidates'):
                if key in group[0]:
                    for suffix,value in zip(('q25','median','q75'),np.quantile([r[key] for r in group],[.25,.5,.75])):
                        s[key+'_'+suffix]=float(value)
            stats.append(s)
            if name=='matern':
                matern_stats.append(dict(target='oscillatory',method=method,n=n,count=len(group),error=s['error_median'],
                    error_quartiles=[s['error_q25'],s['error_q75']],time_s=s['construction_s_median'],
                    time_quartiles=[s['construction_s_q25'],s['construction_s_q75']]))
    write(runs/'rows.json',rows);write(output/'SUMMARY.json',stats)
    if name=='matern':write(runs/'SUMMARY.json',matern_stats)
    write(runs/'refinement_checks.json',checks)
    write(runs/'VALIDATION.json',dict(records=len(rows),status=dict(completed=len(rows),failed=0),
        max_nodal_residual=max_nodal,max_factor_residual=max_factor,quadrature_checks=len(checks),
        max_quadrature_change=max(x['relative_change'] for x in checks)))
    seal(output)


def main(name):
    module=importlib.import_module(name+'.experiment')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True,help='New output directory; the bundled results are protected.')
    parser.add_argument('--evaluate-only',action='store_true')
    parser.add_argument('--smoke',action='store_true',help='One repetition at the smallest n, for software checks only.')
    args=parser.parse_args();output=args.output.resolve()
    frozen=[(module.ROOT.parent/name/'results').resolve() for name in ('green','matern','gaussian')]
    if any(output==folder or folder in output.parents for folder in frozen):
        parser.error('All bundled published result directories are read-only to this runner.')
    with threadpool_limits(limits=1):
        if args.evaluate_only:
            evaluate(module,output);return
        output.mkdir(parents=True,exist_ok=False);runs=output/'runs';(runs/'nodes').mkdir(parents=True)
        c=dict(module.CONFIG)
        if args.smoke:c.update(counts=c['counts'][:1],repetitions=1,software_check_only=True)
        c.update(construction_source=str(output),common_core_sha256=sha(Path(module.core.__file__)),
            sources={str(f.relative_to(module.ROOT.parent)):sha(f) for folder in [module.ROOT,module.ROOT.parent] for f in folder.glob('*.py')})
        write(output/'PROTOCOL.json',c);write(runs/'PROTOCOL.json',c)
        for method in c['methods']:construct(module,method,16,0,warm=True)
        write(output/'ENVIRONMENT.json',dict(python=sys.version,platform=platform.platform(),threadpools=threadpool_info()))
        jobs=jobs_for(module,args.smoke)
        with (runs/'timings.jsonl').open('x',encoding='utf8',buffering=1) as stream:
            for index,(method,n,rep) in enumerate(jobs):
                tag=f'{method}_n{n}_r{rep:02d}'
                row=dict(tag=tag,method=method,n=n,rep=rep,trial=rep,order=index,global_order=index+(1200 if name=='matern' else 0))
                try:
                    fit,draws,times,extra=construct(module,method,n,rep)
                    arrays=dict(nodes=fit.nodes,coefficients=fit.coefficients,draws=draws)
                    if name=='gaussian' or rep==0:arrays['cholesky']=fit.cholesky
                    np.savez_compressed(runs/'nodes'/(tag+'.npz'),**arrays)
                    row.update(status='completed',**times,**extra)
                except Exception as exc:
                    row.update(status='failed',reason=repr(exc));stream.write(json.dumps(row)+'\n');raise
                stream.write(json.dumps(row)+'\n')
                print(f'Timing {name}: {index+1}/{len(jobs)}',flush=True)
        write(output/'TIMING_COMPLETE.json',dict(records=len(jobs),failures=0))
        evaluate(module,output)
