"""Independent evidence/decision audit for shared-block matched-budget diagnostic."""
import argparse
import verify_query_rerank as verifier

verifier.LOCAL=verifier.REPO/'artifacts/swa-block-rerank-diagnostic-20261106-r1'
verifier.REMOTE='/cluster/users/alex116u1/data/swa-block-rerank-diagnostic-20261106-r1'

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--collect',action='store_true');p.add_argument('--proof',action='store_true');a=p.parse_args()
    if a.collect:verifier.collect(a.proof)
    verifier.verify()
