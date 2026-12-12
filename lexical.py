from functools import lru_cache

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from features import normalize

ALPHABET = 'абвгдеёжзийклмнопрстуфхцчшщъыьэюя'
LATIN = 'a b v g d e e zh z i i k l m n o p r s t u f h c ch sh sh _ i _ e yu ya'.split()
TABLE = str.maketrans({k: v.strip('_') for k, v in zip(ALPHABET, LATIN, strict=True)})
FIELDS = [
    'tr_coverage',
    'tr_jaccard',
    'word_mean',
    'word_min',
    'first_word',
    'partial_tr',
    'ratio_tr',
    'start_tr',
]


@lru_cache(maxsize=16384)
def prep(text):
    words = normalize(text).translate(TABLE).split()
    compact = ''.join(words)
    grams = {compact[i : i + 3] for i in range(len(compact) - 2)}
    return words, compact, grams


def match(query, title):
    qw, q, qn = prep(query)
    tw, t, tn = prep(title)
    common = len(qn & tn)
    matches = [max((fuzz.ratio(w, b) for b in tw), default=0) for w in qw]
    return (
        common / max(len(qn), 1),
        common / max(len(qn | tn), 1),
        sum(matches) / max(len(qw), 1),
        min(matches, default=0),
        matches[0] if matches else 0,
        fuzz.partial_ratio(q, t),
        fuzz.ratio(q, t),
        bool(q) and t.startswith(q),
    )


def lexical(data):
    group = pd.factorize(data.search_id)[0]
    titles = data.title.fillna('')
    values = np.empty((len(data), len(FIELDS)), dtype=np.float32)
    for i, (q, t) in enumerate(zip(data['query'].fillna(''), titles, strict=True)):
        values[i] = match(q, t)
    result = pd.DataFrame(values, index=data.index, columns=FIELDS)
    for col in ['tr_coverage', 'word_mean', 'tr_jaccard', 'partial_tr', 'first_word']:
        grouped = result[col].groupby(group)
        result[col + '_diff'] = result[col] - grouped.transform('mean')
        result[col + '_rank'] = grouped.rank(ascending=False)
    result['s_caps'] = titles.str.count('[A-ZА-Я]')
    result['s_lower'] = titles.str.count('[a-zа-я]')
    result['s_digits'] = titles.str.count('[0-9]')
    result['s_lat'] = titles.str.count('[a-zA-Z]')
    result['s_split'] = titles.str.count('[^a-zA-Zа-яА-Я0-9 ]')
    result['new'] = titles.str.contains('новы|новая|новое', case=False)
    result['orig'] = titles.str.contains('оригинал|original', case=False)
    return result.astype('float32')
