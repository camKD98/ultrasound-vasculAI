"""Combine per-video full-video tracking outputs into one result directory."""
import argparse, json, shutil
from pathlib import Path
import pandas as pd

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input-dirs', nargs='+', required=True)
    ap.add_argument('--output-dir', default='modern_prototype/results/wall_echo_axis_fullvideo')
    args=ap.parse_args()
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    (out/'qtime_matrices').mkdir(exist_ok=True)
    rows=[]; meta={'input_dirs':args.input_dirs,'videos':{}}
    for d0 in args.input_dirs:
        d=Path(d0)
        cs=d/'wall_echo_axis_fullvideo_consensus.csv'
        if cs.exists(): rows.append(pd.read_csv(cs))
        mf=d/'wall_echo_axis_fullvideo_run_metadata.json'
        if mf.exists():
            m=json.loads(mf.read_text()); meta['videos'].update(m.get('videos',{}))
        for f in d.glob('fig_fullvideo_*.png'):
            shutil.copy2(f,out/f.name)
        for f in (d/'qtime_matrices').glob('*.npz') if (d/'qtime_matrices').exists() else []:
            shutil.copy2(f,out/'qtime_matrices'/f.name)
    if rows:
        df=pd.concat(rows,ignore_index=True).drop_duplicates(['video','frame_idx']).sort_values(['video','frame_idx'])
        df.to_csv(out/'wall_echo_axis_fullvideo_consensus.csv.gz',index=False,compression='gzip')
        meta['n_rows']=int(len(df)); meta['videos_in_combined']=sorted(df.video.unique().tolist())
    (out/'wall_echo_axis_fullvideo_combined_metadata.json').write_text(json.dumps(meta,indent=2))
    print(f'wrote {out}')

if __name__=='__main__': main()
