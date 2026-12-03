"""Fresh, fixed backgrounds for the rank-one preservation ablation."""
SEED_TRIPLES=((21001,21002,21003),(22001,22002,22003),(23001,23002,23003),(24001,24002,24003))


def build_dataset(encode,benchmark,builder,excluded):
    previous=builder.SEED_TRIPLES
    try:
        builder.SEED_TRIPLES=SEED_TRIPLES
        data=builder.build_fresh(encode,benchmark,excluded)
    finally:builder.SEED_TRIPLES=previous
    data['format']='anchored-tokenmax-fresh-v1'
    data['notes']='Twelve new fixed backgrounds, eight paired colors each. Disjoint from original, late-complement and unrestricted-pair data. One frozen model, no training or outcome filtering.'
    return data
