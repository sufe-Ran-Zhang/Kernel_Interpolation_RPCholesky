"""Read-only checks of the three published datasets and optional seed replay."""
from pathlib import Path
import hashlib
import importlib
import json
import numpy as np
from threadpoolctl import threadpool_limits
import rpcholesky_core
from fixed_target import read, construct, jobs_for

ROOT=Path(__file__).resolve().parent


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest_check(folder):
    manifest=read(folder/'SHA256.json')
    for name,digest in manifest.items():
        path=(folder/name).resolve()
        assert path.is_relative_to(folder.resolve()) and sha(path)==digest,name
    return len(manifest)


def fixed(name,replay=False,data=None):
    module=importlib.import_module(name+'.experiment')
    data=Path(data).resolve() if data is not None else module.ROOT/'results'
    if name=='gaussian':
        module=module.for_length_scale(read(data/'PROTOCOL.json')['ell'])
    c=module.CONFIG
    files=manifest_check(data);rows=read(data/'runs/rows.json');stats=read(data/'SUMMARY.json')
    assert module.core.rpcholesky is rpcholesky_core.rpcholesky
    assert sha(Path(module.core.__file__))==c['common_core_sha256']
    assert len(rows)==len(c['methods'])*len(c['counts'])*40
    assert all(r['status']=='completed' and not r['suspect'] for r in rows)
    assert [(r['method'],r['n'],r['rep']) for r in rows]==jobs_for(module)
    lookup={(r['method'],r['n']):r for r in stats}
    assert len(lookup)==len(c['methods'])*len(c['counts'])
    for key,s in lookup.items():
        group=[r for r in rows if (r['method'],r['n'])==key]
        assert len(group)==40
        for field in ('error','construction_s'):
            values=np.array([r[field] for r in group]);assert np.all(np.isfinite(values)) and np.all(values>0)
            for suffix,value in zip(('q25','median','q75'),np.quantile(values,[.25,.5,.75])):
                assert s[field+'_'+suffix]==value,(name,key,field)
    factors=0;max_nodal=0.
    for row in rows:
        with np.load(data/'runs/nodes'/(row['tag']+'.npz')) as fit:
            x,a=fit['nodes'],fit['coefficients'];assert x.shape==(row['n'],c['dimension'])
            assert module.contains(x).all() and len(np.unique(x,axis=0))==len(x)
            assert np.isfinite(a).all()
            if row['method']=='RP' or row['method'].startswith('Gibbs'):
                assert np.all(fit['draws']>=1) and int(fit['draws'].sum())==row['candidates']
            if row['rep']==0:
                gram=module.MATRIX(x,x);truth=module.target(x)
                error=float(np.max(np.abs(gram@a-truth))/np.max(np.abs(truth)))
                assert error<1e-8;max_nodal=max(max_nodal,error)
                assert np.max(np.abs(fit['cholesky']@fit['cholesky'].T-gram))<1e-9
                factors+=1
    with np.load(data/'runs/quadrature.npz') as saved:
        unit,points=module.quadrature(18)
        np.testing.assert_array_equal(unit,saved['unit_points'])
        np.testing.assert_array_equal(points,saved['points'])
        np.testing.assert_array_equal(module.target(points),saved['target'])
    replays=[]
    if replay:
        n=min(c['counts'])
        for method in c['methods']:
            fit,draws,_,_=construct(module,method,n,0)
            with np.load(data/'runs/nodes'/f'{method}_n{n}_r00.npz') as old:
                np.testing.assert_array_equal(fit.nodes,old['nodes'])
                np.testing.assert_array_equal(draws,old['draws'])
                np.testing.assert_array_equal(fit.coefficients,old['coefficients'])
                np.testing.assert_array_equal(fit.cholesky,old['cholesky'])
            replays.append(f'{method}_n{n}_r00')
    return dict(passed=True,records=len(rows),hashed_result_files=files,summary_groups=len(stats),
        saved_fit_checks=factors,max_nodal_residual=max_nodal,sobol_points_identical=True,
        literal_shared_core=True,seed_replays=replays)


def green(replay=False):
    from green import kernel as k
    from green.controls import exact_greedy,errors
    from green.statistics import gap_statistics
    folder=ROOT/'green/results';files=manifest_check(folder)
    assert k.core.rpcholesky is rpcholesky_core.rpcholesky
    oldcore=read(ROOT/'green/provenance/CORE_CHECKS.json')['common_core_sha256']
    assert sha(Path(k.core.__file__))==oldcore
    complete=read(folder/'COMPLETE.json');records=read(folder/'runs/rows.json')
    assert complete['completed']==100 and complete['failed']==0 and complete['nmax']==2048
    assert sha(folder/'results.npz')==complete['results_sha256']
    assert sha(folder/'nodes.npz')==complete['nodes_sha256']
    checks=0;difference=0.
    with np.load(folder/'results.npz') as data,np.load(folder/'nodes.npz') as nodes:
        n=data['n'];assert n[-1]==2048 and len(n)==14
        assert nodes['rpc'].shape==nodes['iid'].shape==(100,2048)
        np.testing.assert_array_equal(data['rpc_seeds'],20260909+100000+np.arange(100))
        np.testing.assert_array_equal(data['iid_seeds'],20260909+600000+np.arange(100))
        np.testing.assert_array_equal(nodes['greedy'],exact_greedy(2048))
        np.testing.assert_array_equal(data['greedy'],errors(nodes['greedy'],n))
        for rep,row in enumerate(records):
            assert row['rep']==rep and row['seed']==int(data['rpc_seeds'][rep])
            path=folder/'runs/nodes'/f'green_r{rep:02d}.npz'
            assert sha(path)==row['nodes_sha256']
            with np.load(path) as raw:
                np.testing.assert_array_equal(raw['nodes'][:,0],nodes['rpc'][rep])
                assert len(np.unique(raw['nodes']))==2048 and np.all((raw['nodes']>0)&(raw['nodes']<1))
                np.testing.assert_array_equal(np.cumsum(raw['draws'])[n-1],data['proposals'][rep])
                calculated,_=gap_statistics(raw['nodes'],n)
                difference=max(difference,float(np.max(np.abs(calculated/data['rpc'][rep]-1))))
                assert difference<1e-12;checks+=len(n)
            np.testing.assert_array_equal(nodes['iid'][rep],np.random.default_rng(int(data['iid_seeds'][rep])).random(2048))
            np.testing.assert_array_equal(data['iid'][rep],errors(nodes['iid'][rep],n))
        rpc=np.quantile(data['rpc'],[.25,.5,.75],axis=0);iid=np.quantile(data['iid'],[.25,.5,.75],axis=0)
        assert np.all((data['greedy']<rpc[1])&(rpc[1]<iid[1]))
        assert np.all(rpc[2]-rpc[0]<iid[2]-iid[0])
        if replay:
            for rep in (0,99):
                x,L,counts=k.select(128,int(data['rpc_seeds'][rep]))
                with np.load(folder/'runs/nodes'/f'green_r{rep:02d}.npz') as old:
                    np.testing.assert_array_equal(x,old['nodes'][:128])
                    np.testing.assert_array_equal(L,old['leading_unit_factor'])
                    np.testing.assert_array_equal(counts,old['draws'][:128])
    return dict(passed=True,repetitions=100,nmax=2048,hashed_result_files=files,
        node_based_error_checks=checks,max_error_relative_difference=difference,
        controls_generated_without_old_archives=True,literal_shared_core=True,
        seed_replays=[0,99] if replay else [])


def verify(name,replay=False,data=None):
    with threadpool_limits(limits=1):return green(replay) if name=='green' else fixed(name,replay,data)


def main(name):
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay',action='store_true',help='Replay representative seed paths, without replacing data or timings.')
    if name=='gaussian':
        parser.add_argument('--data',type=Path,help='Gaussian run to verify (default: archived results).')
    args=parser.parse_args()
    print(json.dumps(verify(name,args.replay,getattr(args,'data',None)),indent=2))
