import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, Pool

from features import build_features
from metric import dcg, ndcg10

KEY_COLUMNS = ['search_id', 'item_id']
ID_TYPES = {column: str for column in KEY_COLUMNS}


def read_data(path):
    data = pd.read_csv(path, dtype=ID_TYPES)
    if data[KEY_COLUMNS].isna().any().any() or data.duplicated(KEY_COLUMNS).any():
        raise ValueError(f'В {path} есть пропуски или дубликаты в ключах')
    if not data['search_id'].is_monotonic_increasing:
        data = data.sort_values('search_id', kind='stable', ignore_index=True)
    return data


def read_train(path):
    train = read_data(path)
    searches = train.groupby('search_id', sort=False)
    if searches['day'].nunique().max() != 1:
        raise ValueError('Для одной выдачи указаны разные дни')
    active = searches['target'].transform('max') > 0
    return train.loc[active].reset_index(drop=True)


def labels(data):
    search_ids = pd.factorize(data['search_id'])[0]
    ideal = dcg(data, data['target'])
    return data['target'].to_numpy() / ideal[search_ids]


def predict(train, train_features, eval_features, validation=None):
    params = dict(
        learning_rate=0.1,
        depth=6,
        l2_leaf_reg=4,
        random_seed=42,
        thread_count=8,
        border_count=128,
        verbose=100,
        allow_writing_files=False,
    )
    target = labels(train)
    classifier = CatBoostClassifier(loss_function='CrossEntropy', iterations=250, **params)
    classifier.fit(Pool(train_features, target))
    logits = classifier.predict(eval_features, prediction_type='RawFormulaVal')

    search_ids = pd.factorize(train['search_id'])[0]
    ranker = CatBoostRanker(loss_function='QuerySoftMax', iterations=150, **params)
    ranker.fit(Pool(train_features, target, group_id=search_ids))
    rank_scores = ranker.predict(eval_features)

    if validation is not None:
        print(f'CrossEntropy NDCG@10: {ndcg10(validation, logits):.8f}')
        print(f'QuerySoftMax NDCG@10: {ndcg10(validation, rank_scores):.8f}')
    return (logits + rank_scores) / 2


def validate(train, features):
    train_mask = train['day'] < 3
    validation = train.loc[~train_mask]
    print(f'pctr NDCG@10: {ndcg10(validation, validation["pctr"]):.8f}')
    scores = predict(
        train.loc[train_mask], features.loc[train_mask], features.loc[~train_mask], validation
    )
    print(f'Ансамбль NDCG@10: {ndcg10(validation, scores):.8f}')


def make_submission(data, predictions, sample):
    scored = data[KEY_COLUMNS].assign(score=predictions)
    result = sample[KEY_COLUMNS].merge(scored, on=KEY_COLUMNS, how='left', validate='one_to_one')
    if len(result) != len(data) or not np.isfinite(result['score']).all():
        raise ValueError('Проверьте соответствие пар в шаблоне и тесте, а также значения score')
    return result


def main():
    parser = argparse.ArgumentParser(description='Ранжирование объявлений в поиске')
    parser.add_argument('mode', choices=['validate', 'submit'])
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('output/submission.csv'))
    args = parser.parse_args()

    train = read_train(args.data / 'train.csv.gz')
    print(f'Выдач с действиями: {train["search_id"].nunique()}, показов: {len(train)}')
    features = build_features(train)
    if args.mode == 'validate':
        validate(train, features)
        return

    test = read_data(args.data / 'test.csv.gz')
    test_features = build_features(test).loc[:, features.columns]
    scores = predict(train, features, test_features)
    sample = pd.read_csv(args.data / 'sample_submission.csv', dtype=ID_TYPES)
    submission = make_submission(test, scores, sample)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    submission.to_csv(args.output, index=False)
    print(f'{args.output}: {len(submission)} строк')


if __name__ == '__main__':
    main()
