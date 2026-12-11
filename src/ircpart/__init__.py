"""IRC-safe Particle Transformer (IRC-ParT) for jet tagging, with the references it is compared against.

Modules:
    irc_part       IRC-ParT: rules R0-R3, energy-weighted attention
    models         one interface model(p4, mask) -> logits for IRC-ParT ("irc"), ParT ("part"), PFN ("pfn")
    jetclass_data  download, convert, clean and load the JetClass subsets
    jet_features   the 13 IRC-safe jet observables (+ particle count) of the boosted-tree baseline
    train          the training loop (ParT paper recipe), identical for every network
    evaluate       accuracy, AUC, rejection, bootstrap, confusion, IRC robustness tests on real jets
"""
__version__ = "1.0.0"
