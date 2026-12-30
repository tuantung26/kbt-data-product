"""Interpret pretrained ImageNet noun labels using their original WordNet IDs.

This module does not change model outputs or add task-specific class aliases.
Provision the NLTK WordNet corpus before inference; inference never downloads it.
"""
import re
from functools import lru_cache

from nltk.corpus import wordnet as wn
from nltk.corpus.reader.wordnet import WordNetError


@lru_cache(maxsize=1)
def require_wordnet():
    try:
        return wn.get_version()
    except LookupError as exc:
        raise RuntimeError('Local NLTK WordNet corpus is missing; provision it before inference') from exc


@lru_cache(maxsize=1024)
def noun_phrase(value):
    require_wordnet()
    tokens = re.findall(r'[a-z]+', value.lower())
    if not tokens:
        return ''
    phrase = '_'.join(tokens)
    # Try the entire compound before morphological normalization of its words.
    return wn.morphy(phrase, wn.NOUN) or '_'.join(wn.morphy(t, wn.NOUN) or t for t in tokens)


@lru_cache(maxsize=1024)
def target_synsets(value):
    phrase = noun_phrase(value)
    return tuple(s.name() for s in wn.synsets(phrase, pos=wn.NOUN)) if phrase else ()


@lru_cache(maxsize=8192)
def class_ancestors(wnid):
    require_wordnet()
    if not re.fullmatch(r'n[0-9]{8}', wnid or ''):
        return None, frozenset()
    try:
        predicted = wn.synset_from_pos_and_offset('n', int(wnid[1:]))
    except (ValueError, WordNetError):
        return None, frozenset()
    if predicted is None:
        return None, frozenset()
    pending = [predicted]
    names = set()
    while pending:
        node = pending.pop()
        if node.name() in names:
            continue
        names.add(node.name())
        pending.extend(node.hypernyms() + node.instance_hypernyms())
    return predicted.name(), frozenset(names)


def match_pretrained_label(wnid, description, target):
    """Match only the unchanged top-one label, with explicit semantic evidence.

    When both nouns have WordNet senses, use ancestry rather than substring
    matching: an apple tree must not become an apple just because of its name.
    Unsupported compounds can match a complete normalized label synonym only.
    """
    version = require_wordnet()
    predicted, ancestors = class_ancestors(wnid)
    requested = target_synsets(target)
    evidence = {'wordnet_version': version, 'predicted_synset': predicted,
                'target_synsets': list(requested)}
    if predicted and requested:
        common = sorted(set(requested) & ancestors)
        return {**evidence, 'matched': bool(common), 'method': 'wordnet_noun_ancestry',
                'matched_target_synsets': common}
    phrase = noun_phrase(target)
    synonyms = [noun_phrase(part) for part in description.split(',')]
    return {**evidence, 'matched': bool(phrase and phrase in synonyms),
            'method': 'complete_normalized_synonym_fallback',
            'normalized_target': phrase}
