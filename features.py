import re
from functools import lru_cache

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

TEXT_FIELDS = [
    'query_length',
    'title_length',
    'query_words',
    'title_words',
    'query_coverage',
    'title_coverage',
    'numbers_matched',
    'extra_numbers',
    'contains_query',
    'prefix_match',
    'similarity',
    'partial',
    'token_set',
]


@lru_cache(maxsize=50_000)
def normalize(text):
    text = text.lower().replace('ё', 'е')
    return ' '.join(re.findall(r'[a-zа-я0-9]+', text))


def text_features(query, title):
    query = normalize(query)
    title = normalize(title)
    query_words = set(query.split())
    title_words = set(title.split())
    shared_words = len(query_words & title_words)
    query_numbers = set(re.findall(r'\d+', query))
    title_numbers = set(re.findall(r'\d+', title))

    return (
        len(query),
        len(title),
        len(query_words),
        len(title_words),
        shared_words / max(1, len(query_words)),
        shared_words / max(1, len(title_words)),
        len(query_numbers & title_numbers),
        len(title_numbers - query_numbers),
        bool(query) and query in title,
        bool(query) and title.startswith(query),
        fuzz.ratio(query, title),
        fuzz.partial_ratio(query, title),
        fuzz.token_set_ratio(query, title),
    )


def add_search_features(features, search_ids):
    columns = ['price', 'item_age_days', 'pctr', 'similarity', 'query_coverage', 'title_length']
    for column in columns:
        values = features[column]
        if column in ('price', 'item_age_days'):
            values = np.log1p(values.clip(lower=0))

        grouped = values.groupby(search_ids, sort=False)
        features[f'{column}_rank'] = grouped.rank(ascending=False)
        features[f'{column}_delta'] = values - grouped.transform('median')
        if column in ('price', 'pctr'):
            std = grouped.transform('std')
            features[f'{column}_std'] = std
            features[f'{column}_z'] = (values - grouped.transform('mean')) / std.replace(0, np.nan)

    pctr = features['pctr']
    by_search = pctr.groupby(search_ids)
    features['pctr_gap'] = by_search.transform('max') - pctr
    features['pctr_share'] = pctr / by_search.transform('sum').replace(0, np.nan)
    features['pctr_margin'] = pctr - by_search.transform('mean')


def build_features(data):
    search_ids = pd.factorize(data['search_id'])[0]
    columns = ['price', 'pctr', 'item_age_days', 'category', 'price_vs_user_logcat_median_7d']
    columns.extend(name for name in data if name.startswith('user_'))
    features = data[[name for name in columns if name in data]].astype('float32')
    if 'price_vs_user_logcat_median_7d' in features:
        features['budget_distance'] = features['price_vs_user_logcat_median_7d'].abs()

    features['size_search'] = features['pctr'].groupby(search_ids).transform('size')
    for column in ('price', 'title'):
        repeats = data.groupby([search_ids, column], sort=False)['price']
        features[f'same_{column}'] = repeats.transform('size')

    text = np.empty((len(data), len(TEXT_FIELDS)), dtype=np.float32)
    pairs = zip(data['query'].fillna(''), data['title'].fillna(''), strict=True)
    for row, (query, title) in enumerate(pairs):
        text[row] = text_features(query, title)
    features[TEXT_FIELDS] = text
    add_search_features(features, search_ids)
    return features.astype('float32')
