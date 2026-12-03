"""Reuse verified Slurm return transport with this experiment's paths."""
import collect_ppr_node_return as receiver
from deploy_ppr_reader_factorial import LOCAL,BUILD

def collect():
    receiver.LOCAL=LOCAL;receiver.BUILD=BUILD;receiver.collect()

if __name__=='__main__':collect()
