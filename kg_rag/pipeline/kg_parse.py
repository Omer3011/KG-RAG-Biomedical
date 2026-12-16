"""Parse KG-RAG's natural-language context back into typed triples.

KG-RAG verbalises SPOKE edges as sentences of the form::

    <SrcType> <src name> <predicate> <TgtType> <tgt name> and Provenance of this association is <sources>

Entity names may contain spaces (e.g. "Cornelia de Lange syndrome"), so the
parser anchors on the closed vocabularies of node types and predicates.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

NODE_TYPES = [
    "Disease", "Gene", "Variant", "Compound", "Symptom", "Anatomy", "Location", "Organism",
    "Protein", "Pathway", "BiologicalProcess", "MolecularFunction", "CellularComponent",
    "SideEffect", "PharmacologicClass", "Food", "Nutrient", "Reaction", "EC", "Cytoband", "Haplotype",
]
PREDICATES = [
    "associates", "prevalence", "presents", "resembles", "localizes", "isa", "marker", "treats",
    "expressedin", "contraindicates", "causes", "upregulates", "downregulates", "includes",
    "participates", "interacts", "binds", "encodes", "regulates", "mortality", "affects",
]
_TYPES = "|".join(NODE_TYPES)
_PREDS = "|".join(PREDICATES)
_TRIPLE = re.compile(
    rf"^(?P<stype>{_TYPES}) (?P<src>.+?) (?P<pred>{_PREDS}) (?P<ttype>{_TYPES}) (?P<tgt>.+?)"
    r"(?: and Provenance of this association is (?P<prov>.+?))?\.?$"
)


@dataclass(frozen=True)
class Triple:
    src_type: str
    src: str
    predicate: str
    tgt_type: str
    tgt: str
    provenance: tuple[str, ...]


def parse_sentence(sentence: str) -> Triple | None:
    m = _TRIPLE.match(sentence.strip())
    if not m:
        return None
    prov = tuple(p.strip() for p in (m.group("prov") or "").split(", ") if p.strip())
    return Triple(m.group("stype"), m.group("src"), m.group("pred"), m.group("ttype"), m.group("tgt"), prov)


# (subject type, predicate, object type) -> (which side is the disease, JSON section name)
SECTIONS = {
    ("Disease", "associates", "Gene"): ("src", "Genetic Associations"),
    ("Gene", "associates", "Disease"): ("tgt", "Genetic Associations"),
    ("Gene", "marker", "Disease"): ("tgt", "Marker Genes"),
    ("Gene", "expressedin", "Disease"): ("tgt", "Differentially Expressed Genes"),
    ("Variant", "associates", "Disease"): ("tgt", "Variant Associations"),
    ("Disease", "presents", "Symptom"): ("src", "Symptoms"),
    ("Disease", "resembles", "Disease"): ("src", "Resembles"),
    ("Disease", "isa", "Disease"): ("src", "Is A"),
    ("Disease", "localizes", "Anatomy"): ("src", "Localizes To"),
    ("Disease", "prevalence", "Location"): ("src", "Prevalence"),
    ("Compound", "treats", "Disease"): ("tgt", "Treated By"),
    ("Compound", "contraindicates", "Disease"): ("tgt", "Contraindicated Compounds"),
    ("Organism", "causes", "Disease"): ("tgt", "Caused By"),
}


def section_of(t: Triple) -> tuple[str, str, str, str]:
    """Return (disease name, section, partner type, partner name) for a triple."""
    side, section = SECTIONS.get((t.src_type, t.predicate, t.tgt_type), (None, None))
    if side is None:  # generic fallback keyed on the source entity
        return t.src, f"{t.predicate.capitalize()} {t.tgt_type}", t.tgt_type, t.tgt
    if side == "src":
        return t.src, section, t.tgt_type, t.tgt
    return t.tgt, section, t.src_type, t.src
