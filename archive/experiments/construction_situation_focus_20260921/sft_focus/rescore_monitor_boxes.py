"""Re-score saved monitoring answers in one explicitly declared coordinate system."""
import argparse
import json
from pathlib import Path
from common import log, read_rows, sha, write_json
from monitor_metrics import parse_legacy_objects, maximum_matches


def main():
    """Convert normalized predictions to pixels when requested; never convert pixel GT twice."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--predictions',required=True)
    parser.add_argument('--validation',required=True)
    parser.add_argument('--coordinate-mode',required=True,choices=['original_pixels','normalized_1000'])
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    output=Path(args.out)
    if output.exists():
        raise ValueError('Choose a new output file; original monitoring results are preserved')
    log('bbox_rescore_start',coordinate_mode=args.coordinate_mode)
    rows=json.loads(Path(args.predictions).read_text())
    truth={row['id']:row for row in read_rows(args.validation)}
    if not rows or len({row['id'] for row in rows})!=len(rows):
        raise ValueError('Empty or duplicate prediction IDs')
    aliases_path=Path(__file__).parent/'object_aliases.json'
    aliases=json.loads(aliases_path.read_text())
    results=[]; totals={'0.5':0,'0.75':0}; gt_count=0
    for row in rows:
        gt=truth[row['id']]
        for key in ['image_sha256','width','height']:
            if row[key]!=gt[key]:
                raise ValueError('Prediction and GT image provenance disagree')
        if row['reference_answer']!=gt['answer'] or gt['object_coordinate_space']!='original_pixels_xyxy':
            raise ValueError('Incorrect reference or GT coordinate system')
        parsed=parse_legacy_objects(row['answer'],row['width'],row['height'],args.coordinate_mode)
        objects=[dict(name=o['name'],bbox_2d=o['bbox_xyxy_px']) for o in gt['objects']]
        gt_count+=len(objects)
        matched={t:maximum_matches(parsed['objects'],objects,float(t),aliases) for t in totals}
        for t in totals:
            totals[t]+=matched[t]['matched']
        results.append(dict(id=row['id'],parsed_original_pixel_objects=parsed,matching=matched))
    report=dict(predictions_sha256=sha(args.predictions),validation_sha256=sha(args.validation),
                aliases_sha256=sha(aliases_path),scorer_sha256=sha(Path(__file__).parent/'monitor_metrics.py'),
                declared_prediction_coordinate_mode=args.coordinate_mode,gt_coordinate_mode='original_pixels',
                conversion='x*width/1000,y*height/1000' if args.coordinate_mode=='normalized_1000' else 'identity',
                annotated_gt=gt_count,matched=totals,recall={t:n/gt_count if gt_count else None for t,n in totals.items()},
                sample_count=len(rows),samples=results,
                scope='explicit-coordinate diagnostic; no automatic selection by higher score; no incomplete-GT precision/F1')
    write_json(output,report)
    log('bbox_rescore_complete',sample_count=len(rows),recall=report['recall'],out=str(output))


if __name__=='__main__':
    main()
