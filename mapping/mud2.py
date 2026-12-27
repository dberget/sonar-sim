import itertools, json, time, mud, torch
NEW = {'4 spread over 24 mm (ChatGPT)': ([0., 10., 18.25, 24.5], 'delay'), '3 spread over 15 mm': ([0., 4.6, 15.], 'delay'), '12 spread over 120 mm (ChatGPT)': (mud.C.CG['12x120'], 'delay')}
def job2(a): mud.LAY.update(NEW); return mud.job(a)
if __name__ == '__main__':
    import torch.multiprocessing as mp; mp.set_sharing_strategy('file_system'); O = {}
    with mp.get_context('spawn').Pool(8) as p:
        for cn in mud.CASES:
            R = {}
            for c_, ln, E, T, Ln in p.imap_unordered(job2, list(itertools.product([cn], NEW, range(200, 206)))): R.setdefault(ln, []).append((E.clone(), T.clone(), Ln.clone()))
            print('==', cn, flush=True)
            for ln in NEW: O[cn + ' | ' + ln] = mud.show(*(torch.stack(x) for x in zip(*R[ln]))); print(f'   {ln:32s}', O[cn + ' | ' + ln], flush=True)
    json.dump(O, open('results_mud2.json', 'w'), indent=1); print('DONE')
