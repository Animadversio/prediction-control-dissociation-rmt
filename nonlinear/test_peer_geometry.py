import numpy as np
from peer_geometry import pair_trace_pseudovalues, ridge_population_map


def test_cross_trace_and_delete_one_jackknife():
    rng=np.random.default_rng(92)
    w=rng.normal(size=(3,9,5)); z=rng.normal(size=(9,7)); gram=z@z.T
    result,se=pair_trace_pseudovalues(w,gram)
    def direct(w,g):
        n=w.shape[1]
        return sum(g[r,s]*np.einsum('ik,jk->ij',w[:,r],w[:,s])
                   for r in range(n) for s in range(n) if r!=s)/(n*(n-1))
    np.testing.assert_allclose(result,direct(w,gram),atol=1e-12)
    pseudos=[]
    for r in range(9):
        keep=np.arange(9)!=r
        pseudos.append(9*result-8*direct(w[:,keep],gram[np.ix_(keep,keep)]))
    np.testing.assert_allclose(se,np.std(pseudos,axis=0,ddof=1)/3,atol=1e-12)
    np.testing.assert_allclose(result,result.T,atol=1e-12)
    # Signed cross information must survive: flipping one backbone flips its overlaps.
    w[1]*=-1
    flipped,_=pair_trace_pseudovalues(w,gram)
    np.testing.assert_allclose(flipped[0,1],-result[0,1])
    np.testing.assert_allclose(flipped[1,1],result[1,1])


def test_population_map_and_feature_rotation_invariance():
    rng=np.random.default_rng(4); z=rng.normal(size=(19,7))
    p,meta=ridge_population_map(z,2.)
    u,_=np.linalg.qr(rng.normal(size=(7,7)))
    pr,mr=ridge_population_map(z@u,2.)
    np.testing.assert_allclose(u@pr,p,rtol=1e-10,atol=1e-12)
    assert abs(meta['kappa']-mr['kappa'])<1e-12
    # Embedding product equals R_i C_ij R_j with actual cross covariance.
    z2=rng.normal(size=(19,4)); p2,m2=ridge_population_map(z2,3.)
    zc=z-z.mean(0); z2c=z2-z2.mean(0)
    r1=np.linalg.inv(zc.T@zc/18+meta['kappa']*np.eye(7))
    r2=np.linalg.inv(z2c.T@z2c/18+m2['kappa']*np.eye(4))
    np.testing.assert_allclose(p@p2.T,r1@(zc.T@z2c/18)@r2,atol=1e-12)


def test_self_trace_recovers_diagonal_pc_estimator():
    rng=np.random.default_rng(31)
    z=rng.normal(size=(17,6));z-=z.mean(0)
    u,_=np.linalg.qr(z); spectrum=np.geomspace(.2,3,6)
    z=u*np.sqrt(16*spectrum)
    p,meta=ridge_population_map(z,1.2)
    delta=rng.normal(size=(12,6));directions=rng.normal(size=(12,9));gram=directions@directions.T
    got,_=pair_trace_pseudovalues((delta@p)[None],gram)
    k=gram.copy();np.fill_diagonal(k,0)
    weight=spectrum/(spectrum+meta['kappa'])**2
    expected=np.sum(delta*(k@delta)*weight)/(12*11)
    np.testing.assert_allclose(got[0,0],expected,atol=1e-12)
