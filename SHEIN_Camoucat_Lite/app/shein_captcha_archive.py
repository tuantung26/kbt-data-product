"""Preserve original per-attempt evidence in one searchable local archive."""
import argparse
import hashlib
import html
import json
import shutil
from pathlib import Path

from shein_verdicts import checked_attempts, accepted

ROOT = Path('shein_captcha_archive')


def read_json(path, default):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else default


def preserve(source, target):
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError('Refusing to replace archived evidence: ' + str(target))
    else:
        shutil.copyfile(source, target)
    return {'file': str(target.relative_to(ROOT)).replace('\\', '/'), 'sha256': digest}


def archive_profile(folder, run_root, attempt_numbers=None):
    result = read_json(folder/'result.json', {})
    events = read_json(folder/'events.json', [])
    grouped = checked_attempts(events)
    records = []
    for challenge in sorted(folder.glob('challenge_*.png')):
        number = int(challenge.stem.split('_')[-1])
        if attempt_numbers is not None and number not in attempt_numbers:
            continue
        pred_path = folder/f'prediction_{number}.json'
        pred = read_json(pred_path, {})
        target = pred.get('target')
        kind = ('ordered_icons' if target == 'ordered_icons' else
                'image_reference_grid' if target == 'visual_reference_from_page' else
                'text_target_grid' if target else 'unknown_or_unready')
        final = grouped.get(number, [None])[-1]
        passed = bool(final and accepted(final) and number == max(grouped)
                      and result.get('product_visible') and not result.get('challenge_visible'))
        status = ('passed' if passed else 'accepted_product_unconfirmed' if final and accepted(final)
                  else 'rejected' if final else 'not_submitted' if pred else 'unknown_or_unready')
        destination = ROOT/run_root.name/folder.name/f'attempt_{number:02d}'
        destination.mkdir(parents=True, exist_ok=True)
        files = {'before_recognition': preserve(challenge, destination/'before_recognition.png')}
        candidates = [(pred_path, 'prediction.json'), (folder/f'body_{number}.png', 'body.png'),
                      (folder/f'ui_state_{number}.json', 'ui_state.json'),
                      (folder/f'hint_{number}.png', 'hint.png'),
                      (folder/f'before_submit_{number}.png', 'before_submit.png'),
                      (folder/f'after_submit_{number}.png', 'after_submit.png')]
        candidates += [(p, p.name) for p in folder.glob(f'response_{number}_*.png')]
        candidates += [(p, p.name) for p in folder.glob(f'clicked_{number}_*.png')]
        candidates += [(p, p.name) for p in folder.glob(f'tile_{number}_*.png')]
        candidates += [(p, p.name) for p in folder.glob(f'access_timeout_{number}_*.png')]
        candidates += [(p, p.name) for p in folder.glob(f'model_input_{number}_*.png')]
        if passed:
            candidates.append((folder/'final.png', 'confirmed_product.png'))
        for source, name in candidates:
            if source.exists():
                files[name] = preserve(source, destination/name)
        trace = read_json(folder/'click_trace.json', [])
        grid_trace = read_json(folder/'grid_click_trace.json', [])
        record = {'id': f'{run_root.name}/{folder.name}/{number}', 'run': run_root.name,
                  'profile': result.get('profile'), 'proxy_index': result.get('proxy_index'),
                  'attempt': number, 'challenge_type': kind, 'target': target,
                  'model': pred.get('model'), 'status': status,
                  'actual_final_check': final, 'files': files,
                  'pointer_trace': [t for t in trace if t.get('attempt') == number],
                  'grid_pointer_trace': [t for t in grid_trace if t.get('attempt') == number],
                  'source_profile': str(folder.resolve()),
                  'inference_uses_archive_labels': False}
        (destination/'record.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
        records.append(record)
    return records


def rebuild_index():
    ROOT.mkdir(exist_ok=True)
    rows = [read_json(p, {}) for p in sorted(ROOT.glob('*/profile_*/attempt_*/record.json'))]
    hard=[{'capture_id':r['id'],'challenge_type':r['challenge_type'],'model':r['model'],'target':r['target'],
           'status':r['status'],'source_profile':r['source_profile'],'files':r['files'],
           'review_reason':'server_rejection_cause_unresolved' if r['actual_final_check'] else 'local_recognition_or_readiness_uncertain',
           'label_source':None,'training_eligible':False,'requires_reviewed_labels':True}
          for r in rows if r['status'] not in ('passed','accepted_product_unconfirmed')]
    (ROOT/'hard_examples.json').write_text(json.dumps(hard,indent=2),encoding='utf-8')
    overview = {'captures': len(rows), 'server_checked_submissions': sum(bool(r['actual_final_check']) for r in rows),
                'confirmed_passes': sum(r['status'] == 'passed' for r in rows),
                'hard_examples_awaiting_review':len(hard),
                'unknown_or_unready': sum(r['challenge_type'] == 'unknown_or_unready' for r in rows),
                'challenge_types': sorted({r['challenge_type'] for r in rows}),
                'records': rows}
    (ROOT/'index.json').write_text(json.dumps(overview, indent=2), encoding='utf-8')
    cards = []
    for row in rows:
        photo = row['files']['before_recognition']['file']
        metadata = str(Path(photo).parent/'record.json').replace('\\', '/')
        code = row['actual_final_check']['code'] if row['actual_final_check'] else 'not sent'
        cards.append(f'<article><h2>{html.escape(row["id"])}</h2><p>{html.escape(row["challenge_type"])} · '
                     f'{html.escape(row["status"])} · code {html.escape(str(code))}</p>'
                     f'<a href="{metadata}">Prediction, response and file hashes</a><br>'
                     f'<a href="{photo}"><img loading="lazy" src="{photo}"></a></article>')
    (ROOT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>CAPTCHA evidence archive</title>'
        '<style>body{font:15px system-ui;margin:24px}main{display:flex;flex-wrap:wrap;gap:20px}'
        'article{border:1px solid #aaa;padding:12px;width:400px;overflow-wrap:anywhere}img{max-width:100%}</style>'
        f'<h1>{len(rows)} original CAPTCHA captures</h1><p>Images precede recognition. Offline evidence is never a live answer source.</p>'
        '<main>'+''.join(cards)+'</main>', encoding='utf-8')
    return {k: v for k, v in overview.items() if k != 'records'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', nargs='+', required=True)
    args = parser.parse_args()
    for run in map(Path, args.runs):
        for profile in sorted(run.glob('profile_*')):
            archive_profile(profile, run)
    print(json.dumps(rebuild_index()), flush=True)
