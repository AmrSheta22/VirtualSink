"""Prespecified fresh contexts, disjoint from both previous context sets."""
SEED_TRIPLES=((11001,11002,11003),(12001,12002,12003),(13001,13002,13003),(14001,14002,14003))


def build_dataset(encode,benchmark,builder,excluded):
    previous=builder.SEED_TRIPLES
    try:
        builder.SEED_TRIPLES=SEED_TRIPLES
        data=builder.build_fresh(encode,benchmark,excluded)
    finally:builder.SEED_TRIPLES=previous
    data['format']='tokenmax-pair-fresh-v1'
    data['notes']='Twelve new fixed generated backgrounds; eight paired labels each, one frozen checkpoint. Disjoint from original and late-complement contexts; no outcome filtering.'
    return data
