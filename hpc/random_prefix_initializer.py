"""Training-only empirical KV randomization with auditable marginal invariants."""
import numpy as np

def randomize_kv(source,seed,rotary_dim):
    rng=np.random.default_rng(seed);result={};permutations={};checks={}
    for kind in ['K','V']:
        a=np.asarray(source[kind]);assert a.ndim==4 and a.dtype==np.float32
        layers,heads,slots,dims=a.shape
        out=np.empty_like(a);mapping=np.empty((layers,heads,dims),dtype=np.int16)
        for layer in range(layers):
            for head in range(heads):
                if kind=='K':
                    perm=np.r_[rng.permutation(rotary_dim),rotary_dim+rng.permutation(dims-rotary_dim)]
                else:perm=rng.permutation(dims)
                mapping[layer,head]=perm
                # One mapping shared by all slots preserves their near-duplicate structure.
                out[layer,head]=a[layer,head][:,perm]
        assert np.array_equal(np.sort(a,axis=-1),np.sort(out,axis=-1))
        if kind=='K':
            assert np.array_equal(np.sort(a[...,:rotary_dim],axis=-1),np.sort(out[...,:rotary_dim],axis=-1))
            assert np.array_equal(np.sort(a[...,rotary_dim:],axis=-1),np.sort(out[...,rotary_dim:],axis=-1))
        before=a.astype(np.float64);after=out.astype(np.float64)
        mean_error=float(abs(before.mean(-1)-after.mean(-1)).max())
        std_error=float(abs(before.std(-1)-after.std(-1)).max())
        norm_error=float(abs(np.linalg.norm(before,axis=-1)-np.linalg.norm(after,axis=-1)).max())
        assert mean_error<1e-12 and std_error<1e-12 and norm_error<1e-10
        assert not np.array_equal(a,out)
        cos=np.sum(before*after,axis=-1)/(np.linalg.norm(before,axis=-1)*np.linalg.norm(after,axis=-1))
        result[kind]=out;permutations[kind]=mapping
        checks[kind]={'exact_coordinate_multiset_preserved':True,'max_mean_error':mean_error,'max_std_error':std_error,'max_l2_norm_error':norm_error,'mean_cosine_to_captured_vector':float(cos.mean()),'source_coordinate_mean':float(before.mean()),'random_coordinate_mean':float(after.mean()),'source_coordinate_std':float(before.std()),'random_coordinate_std':float(after.std())}
    return result,permutations,checks
