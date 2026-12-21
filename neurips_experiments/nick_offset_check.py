"""Controlled note-reading check with event dates strictly before session dates."""
import json
from datetime import date, timedelta
from nick_confirmation import HERE, OUT, calendar_day, digest
from nick_followup import READER, append, generate, rows
from score_nick_followup import anchored_answer, canonical

# Independent timed diary entries. Calendar offsets determine reference dates.
CASES = [
    ('2024-03-01', 1, 'yesterday', 'Inez picked up the quilt', 'When did Inez pick up the quilt?'),
    ('2025-01-01', 1, 'yesterday', 'Omar mailed the invitations', 'When did Omar mail the invitations?'),
    ('2024-07-15', 3, 'last Friday', 'Mei finished glazing the bowl', 'When did Mei finish glazing the bowl?'),
    ('2025-05-05', 7, 'last Monday', 'Nia submitted the permit', 'When did Nia submit the permit?'),
    ('2024-09-01', 4, 'last Wednesday', 'Ari reserved the cabin', 'When did Ari reserve the cabin?'),
    ('2025-03-02', 2, 'last Friday', 'Jo returned the cello', 'When did Jo return the cello?'),
    ('2024-12-03', 3, 'last Saturday', 'Dev repaired the gate', 'When did Dev repair the gate?'),
    ('2025-08-14', 2, 'last Tuesday', 'Luz collected the prints', 'When did Luz collect the prints?'),
]


def run():
    manifest = OUT / 'offset_protocol.json'
    protocol = dict(script=digest(HERE / 'nick_offset_check.py'), resolver=digest(HERE / 'score_nick_followup.py'),
                    cases=CASES, scoring='same paired exact match as frozen transfer protocol')
    payload = json.dumps(protocol, indent=2)
    if manifest.exists():
        assert manifest.read_text() == payload
    else:
        with manifest.open('x') as f:
            f.write(payload)
    path = OUT / 'offset_answers.jsonl'
    done = {r['id'] for r in rows(path)}
    for i, (stamp, offset, phrase, event, q) in enumerate(CASES):
        if i in done:
            continue
        anchor = date.fromisoformat(stamp)
        gold = anchor - timedelta(days=offset)
        assert phrase == 'yesterday' and offset == 1 or phrase == 'last ' + gold.strftime('%A') and 1 <= offset <= 7
        note = f'{event} {phrase}.'
        result = {}
        for dated in ((False,True) if i % 2 == 0 else (True,False)):
            prefix = f'Source conversation session: {calendar_day(anchor)}\n' if dated else ''
            result['dated' if dated else 'undated'] = generate(READER, prefix + f'Notes:\n{note}\nQuestion: {q}')
        resolved = anchored_answer(dict(dated=True, date=calendar_day(anchor), answer=result['dated']))
        scores = [x == canonical(calendar_day(gold)) for x in (canonical(result['undated']), canonical(result['dated']), resolved)]
        append(path, dict(id=i, note=note, gold=calendar_day(gold), answers=result, resolved=resolved, correct=scores))
    records = rows(path)
    assert sorted(r['id'] for r in records) == list(range(len(CASES)))
    print([sum(r['correct'][i] for r in records) for i in range(3)])


if __name__ == '__main__':
    run()
