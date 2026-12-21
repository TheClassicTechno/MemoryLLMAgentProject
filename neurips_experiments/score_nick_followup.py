"""Score paired results, with strict and calendar-aware exact matching."""
import calendar
from collections import defaultdict
from datetime import date, timedelta
import json
import random
import re

from nick_followup import OUT, norm, rows

MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if i}
MONTHS.update({name.lower(): i for i, name in enumerate(calendar.month_abbr) if i})
DAYS = [day.lower() for day in calendar.day_name]


def canonical(value):
    s = norm(value).removeprefix('the ').strip()
    s = re.sub(r'\b(\d+)(st|nd|rd|th)\b', r'\1', s)
    for word, number in MONTHS.items():
        s = re.sub(r'\b' + word + r'\b', f'm{number:02}', s)
    s = re.sub(r'\b(m\d\d) (\d{1,2}) (\d{4})\b', r'\2 \1 \3', s)
    s = re.sub(r'\b(\d{4}) (\d\d) (\d\d)\b', r'\3 m\2 \1', s)
    s = re.sub(r'\b0(\d) (m\d\d)', r'\1 \2', s)
    s = re.sub(r'^(?:in|on) (?=(?:\d{4}|m\d\d(?: \d{4})?|\d{1,2} m\d\d(?: \d{4})?)$)', '', s)
    rel = re.fullmatch(r'(\w+) before (\d+) m(\d+) (\d{4})', s)
    if rel and rel[1] in DAYS:
        anchor = date(int(rel[4]), int(rel[3]), int(rel[2]))
        target = anchor - timedelta(days=(anchor.weekday() - DAYS.index(rel[1])) % 7 or 7)
        return f'{target.day} m{target.month:02} {target.year}'
    return s


def anchored_answer(r):
    """Resolve selected relative phrases only if the date was supplied to the reader."""
    answer = canonical(r['answer'])
    if not r['dated']:
        return answer
    stamp = canonical(r['date'].split(' on ')[-1])
    match = re.fullmatch(r'(\d+) m(\d+) (\d{4})', stamp)
    if not match:
        raise ValueError(r['date'])
    anchor = date(int(match[3]), int(match[2]), int(match[1]))
    relatives = {'last week': f'week before {stamp}', 'a week before': f'week before {stamp}',
                 'last weekend': f'weekend before {stamp}', 'over the weekend': f'weekend before {stamp}',
                 'two weekends ago': f'two weekends before {stamp}',
                 'last year': str(anchor.year - 1), 'this year': str(anchor.year),
                 'this month': f'm{anchor.month:02} {anchor.year}'}
    if answer in relatives:
        return relatives[answer]
    if answer == 'last month':
        last = anchor.replace(day=1) - timedelta(days=1)
        return f'm{last.month:02} {last.year}'
    if answer == 'next month':
        following = (anchor.replace(day=28) + timedelta(days=4)).replace(day=1)
        return f'm{following.month:02} {following.year}'
    if answer in ('yesterday', 'today'):
        when = anchor - timedelta(days=int(answer == 'yesterday'))
        return f'{when.day} m{when.month:02} {when.year}'
    if answer.startswith('last ') and answer[5:] in DAYS:
        return canonical(answer[5:] + ' before ' + stamp)
    return answer


def summarize():
    pairs = defaultdict(dict)
    for r in rows(OUT / 'dates.jsonl'):
        key = (r['cid'], r['qi'])
        assert r['dated'] not in pairs[key]
        pairs[key][r['dated']] = r
    assert sum(1 for p in pairs.values() if p[False]['category'] == 2) == 280
    assert len(pairs) == 282 and len({cid for cid, _ in pairs}) == 10
    for p in pairs.values():
        assert set(p) == {False, True}
        assert all(p[True][field] == p[False][field] for field in ('date', 'category', 'question', 'gold'))
    results = {}
    for name, transform in [('punctuation_normalized', norm), ('calendar_normalized', canonical),
                            ('reader_plus_date_resolver', canonical)]:
        clusters = defaultdict(list)
        tally = defaultdict(int)
        for (cid, _), p in pairs.items():
            if p[False]['category'] != 2:
                continue
            def score(r):
                prediction = anchored_answer(r) if name == 'reader_plus_date_resolver' else transform(r['answer'])
                return int(prediction == transform(r['gold']))
            a, b = score(p[False]), score(p[True])
            tally[f'{a}{b}'] += 1
            clusters[cid].append(b-a)
        rng = random.Random(42)
        diffs = []
        for _ in range(10000):
            sample = [d for c in rng.choices(list(clusters), k=len(clusters)) for d in clusters[c]]
            diffs.append(sum(sample)/len(sample))
        diffs.sort()
        results[name] = dict(pairs=dict(tally), cluster_interval=[diffs[249], diffs[9749]])
    moves = rows(OUT / 'moves.jsonl')
    assert len({r['id'] for r in moves}) == len(moves) == 12
    results['moves'] = {
        'both_city_names_in_note': sum(all(norm(c) in norm(r['note']).split() for c in (r['new'],r['old'])) for r in moves),
        'current_exact': sum(norm(r['answers'][0]) == norm(r['new']) for r in moves),
        'previous_exact': sum(norm(r['answers'][1]) == norm(r['old']) for r in moves),
        'both_exact': sum([norm(a) for a in r['answers']] == [norm(r['new']),norm(r['old'])] for r in moves)}
    # Full-credit aliases for the four benchmark probes. "In rack" is partial
    # because the reference locates the rack in the closet.
    aliases = {
        '07741c44': ({'under my bed'}, {'in a shoe rack in my closet'}),
        '031748ae': ({'4', 'four'}, {'5', 'five'}),
        'f685340e': ({'weekly', 'every week'}, {'every other week', 'every two weeks'}),
        'c6853660': ({'one cup', '1 cup'}, {'two cups', '2 cups'}),
    }
    benchmark = rows(OUT / 'benchmark_updates.jsonl')
    assert {r['id'] for r in benchmark} == set(aliases) and len(benchmark) == 4
    results['benchmark'] = {}
    for condition in ('compressed', 'raw'):
        correct = [[norm(a) in accepted for a, accepted in zip(r['answers'][condition], aliases[r['id']])]
                   for r in benchmark]
        results['benchmark'][condition] = dict(previous=sum(c[0] for c in correct),
                                               current=sum(c[1] for c in correct),
                                               both=sum(all(c) for c in correct))
    (OUT / 'scores.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    summarize()
