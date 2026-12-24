"""Rank prefix tokens by the relevance of their sentence to a question."""
import html
import math
import re
from bisect import bisect_right
from collections import Counter

import torch


_HEADER = re.compile(r"(?m)^Passage (\d+):\n([^\n]+)\n")
_BREAK = re.compile(r"""(?<=[.!?])(?:["\u2019\u201d])?\s+(?=["'\u201c\u2018(A-Z0-9])|\n+""")
_STOP = frozenset(
    "the of a an by to in with that as and who how what where which did was is "
    "are do does on he she her him i born or from for when were at had have has "
    "this it their his be film city country first more name either both same year s".split()
)

# Frozen linear sentence ranker. Feature order follows the three blocks below.
_WEIGHTS = (
    1.72411921, -0.12489126, -0.56787723, 0.38860023, 0.51844686, 0.39494499,
    -1.17626088, -0.53224279, 0.10894567, 0.66172336, -1.04685519, 2.86510071,
    -1.98817422, -0.42538582, 0.32125021, -0.08495766, 0.60129581, 0.46033210,
    -0.48509582, 1.51143172, 0.58673136, 1.86465104, 3.45607968, 2.01990540,
    -4.93771026, 0.45741576, 0.32387305,
)


def _words(text):
    return re.findall(r"[^\W_]+", html.unescape(text).casefold())


def _phrase(words):
    return " " + " ".join(words) + " "


def _sentences(text, question):
    headers = list(_HEADER.finditer(text))
    if not headers or any(int(m[1]) != i for i, m in enumerate(headers, 1)):
        raise ValueError("Use consecutive 'Passage 1:\\nTitle\\nBody' blocks")
    ends = [m.start() for m in headers[1:]] + [len(text)]
    paragraphs = [text[m.end():end] for m, end in zip(headers, ends)]
    titles = [_words(m[2]) for m in headers]
    bodies = [_words(s) for s in paragraphs]
    title_terms = [set(t) - _STOP for t in titles]
    body_terms = [set(b) - _STOP for b in bodies]
    phrases = [_phrase(t) for t in titles]
    question_words = _words(question)
    query = set(question_words) - _STOP
    query_phrase = _phrase(question_words)
    n = len(headers)
    freq = Counter(t for a, b in zip(title_terms, body_terms) for t in a | b)
    idf = {t: 1 + math.log((n + 1) / (df + 1)) for t, df in freq.items()}

    def mass(terms):
        return sum(idf.get(t, 1.) for t in sorted(terms))

    total = max(1., mass(query))
    # Title and body overlap, with inverse document frequency weights.
    base = []
    for title, body, phrase in zip(title_terms, body_terms, phrases):
        t, b = mass(title & query), mass(body & query)
        base.append([bool(title) and phrase in query_phrase, math.log1p(t),
                     t / max(1., mass(title)), t / total, math.log1p(b),
                     b / total, math.log1p(len(title)), math.log1p(len(body))])

    # Propagate passage relevance through explicit title mentions.
    relevance = [2 * x[0] + x[1] + x[2] + .6 * x[4] for x in base]
    leaders = sorted(range(n), key=lambda i: -relevance[i])[:3]
    peak = max(relevance) or 1.
    links = []
    for i, body in enumerate(bodies):
        words = _phrase(body)
        links.append([j for j in range(n) if i != j and title_terms[j] and phrases[j] in words])
    for i, paragraph in enumerate(paragraphs):
        incoming = [relevance[j] for j in range(n) if i in links[j]]
        source = max(incoming, default=0.) / peak
        target = max((relevance[j] for j in links[i]), default=0.) / peak
        lead = relevance[i] / peak
        context = base[i] + [lead >= 1., i in leaders, bool(incoming), source, target]

        # Sentence position, query overlap, linked titles, and surface features.
        stops = [m.end() for m in _BREAK.finditer(paragraph) if m.end() < len(paragraph)]
        offset = headers[i].end()
        start = 0
        for j, stop in enumerate(stops + [len(paragraph)]):
            sentence = paragraph[start:stop]
            seq = _words(sentence)
            terms = set(seq) - _STOP
            common = terms & query
            score = mass(common)
            ratio = score / total
            phrase = _phrase(seq)
            linked = [relevance[k] for k in links[i] if phrases[k] in phrase]
            features = context + [
                j == 0, 1 / (j + 1), math.log1p(len(seq)), math.log1p(score), ratio,
                len(common) / max(1, len(terms)), bool(linked), max(linked, default=0.) / peak,
                lead / (j + 1), source / (j + 1), ratio * lead, ratio * source,
                any(c.isdigit() for c in sentence),
                min(1., sum(c.isupper() for c in sentence) / max(1, len(seq))),
            ]
            yield offset + start, offset + stop, features
            start = stop


@torch.no_grad()
def evidence_scores(text: str, question: str, offsets, coefficients=_WEIGHTS, intercept=-3.49750987):
    """Return one CPU float64 ranking score per prefix token.

    Use numbered passages formatted as 'Passage 1:\\nTitle\\nBody' with a newline
    before each subsequent header. Exclude the question suffix from text. Provide
    half-open character offsets relative to text. A token takes its midpoint's
    sentence score. Header and empty tokens receive a sentinel score. Higher
    scores rank first and ties preserve prefix order in the cache selector.
    """
    weights = torch.as_tensor(coefficients, dtype=torch.float64, device="cpu")
    if weights.shape != (27,) or not weights.isfinite().all() or not math.isfinite(intercept):
        raise ValueError("Expected 27 finite coefficients and a finite intercept")
    starts, ends, features = zip(*_sentences(text, question))
    matrix = torch.tensor(features, dtype=torch.float64, device="cpu")
    # Preserve ties after rounding linear scores to five decimal places.
    scores = (((matrix * weights).sum(1) + float(intercept)) * 1e5).round().tolist()
    if isinstance(offsets, torch.Tensor):
        offsets = offsets.tolist()
    result = []
    for begin, end in offsets:
        if begin < 0 or end < begin:
            raise ValueError("Expected nonnegative, half-open character offsets")
        mid = (begin + end - 1) // 2
        i = bisect_right(ends, mid)
        valid = begin < end and i < len(starts) and starts[i] <= mid
        result.append(scores[i] if valid else -1e10)
    return torch.tensor(result, dtype=torch.float64, device="cpu")
