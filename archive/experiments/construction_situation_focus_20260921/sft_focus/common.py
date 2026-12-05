"""Strict single-image SFT data utilities; never expose metadata to the model."""
from __future__ import annotations
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
BOX = re.compile(r"\[\s*(" + NUMBER + r")\s*,\s*(" + NUMBER + r")\s*,\s*(" + NUMBER + r")\s*,\s*(" + NUMBER + r")\s*\]")


def log(event, **values):
    """Emit timestamped progress, without credentials or environment secrets."""
    print(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(), event=event, **values), ensure_ascii=False), flush=True)


def sha(path):
    """Hash file bytes incrementally for reproducible manifests."""
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def read_rows(path):
    """Load strict JSONL and reject duplicate or absent sample identifiers."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    ids = [r['id'] for r in rows]
    if not rows or any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError('Empty dataset, invalid ID, or duplicate sample ID')
    return rows


def write_json(path, value):
    """Publish JSON atomically on the same filesystem."""
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def write_rows(path, rows):
    """Write stable, sorted-key JSONL without changing sample order."""
    Path(path).write_text(''.join(json.dumps(r, sort_keys=True, ensure_ascii=False, allow_nan=False) + '\n' for r in rows))


def field(row, dotted):
    """Resolve an explicit metadata field; missing grouping data is an error."""
    for key in dotted.split('.'):
        row = row[key]
    if row is None or row == '':
        raise ValueError(f'Empty required field: {dotted}')
    return str(row)


def source_answer(row):
    """Read one approved plain-text answer, never infer one from scenario paths."""
    found = [m['content'] for m in row['messages'] if m['role'] == 'assistant']
    if len(found) != 1 or not isinstance(found[0], str):
        raise ValueError('Expected exactly one plain-text assistant answer')
    answer = found[0]
    if not re.fullmatch(r'\s*<grounding>.*?</grounding>\s*<answer>.*?</answer>\s*', answer, re.S):
        raise ValueError('Expected approved grounding/answer prose contract')
    statuses = re.findall(r'(?im)^\s*Assessment:\s*(Normal|Abnormal)\.?\s*$', answer)
    if len(statuses) != 1:
        raise ValueError('Expected exactly one Assessment line')
    assessment = statuses[0].lower()
    if row.get('assessment', assessment).lower() != assessment:
        raise ValueError('Explicit assessment conflicts with answer')
    return answer, assessment


def source_prompt(row):
    """Read the approved single user message; reject alternate hidden input channels."""
    if [m['role'] for m in row['messages']]!=['user','assistant']:
        raise ValueError('Expected exactly user then assistant, without hidden system/context messages')
    content=row['messages'][0]['content']
    if not isinstance(content,list) or [part['type'] for part in content]!=['image','text']:
        raise ValueError('Expected one image followed by one text part')
    if set(content[0])!={'type'} or set(content[1])!={'type','text'}:
        raise ValueError('Unexpected user input fields; inspect before export')
    text=content[1]['text']
    if not isinstance(text,str) or not text:
        raise ValueError('Missing approved source question')
    return text


def prompt_template(row):
    """Remove only the image dimension values when freezing the common source question."""
    text=source_prompt(row)
    exact=f"Original image size: width={row['image_width']}, height={row['image_height']} pixels."
    if text.count(exact)!=1:
        raise ValueError('Source prompt dimensions do not match source image dimensions')
    return text.replace(exact,'Original image size: width=__SOURCE_WIDTH__, height=__SOURCE_HEIGHT__ pixels.')


def remap_image(path, old_root, new_root):
    """Remap a known source prefix only; reject traversal or unrelated images."""
    new_root = Path(new_root).resolve()
    path = Path(path)
    if path.is_absolute() and path.is_relative_to(new_root):
        candidate = path.resolve()
    else:
        candidate = (new_root / path.relative_to(Path(old_root))).resolve()
    if not candidate.is_relative_to(new_root) or not candidate.is_file():
        raise ValueError(f'Image missing or outside authorized dataset root: {candidate}')
    return candidate


def boxes_in_answer(answer, width, height):
    """Parse source pixel boxes and reject invalid geometry rather than clip it."""
    boxes = [[float(x) for x in match.groups()] for match in BOX.finditer(answer)]
    for x1, y1, x2, y2 in boxes:
        if not all(math.isfinite(v) for v in [x1,y1,x2,y2]) or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError('Invalid source pixel bbox')
    return boxes


def normalize_answer(answer, width, height):
    """Convert only numeric xyxy boxes to 0–1000; preserve explanation text."""
    boxes_in_answer(answer, width, height)
    def replace(match):
        """Scale x by width and y by height, retaining subpixel precision."""
        coords = [float(v) * 1000 / d for v, d in zip(match.groups(), [width,height,width,height])]
        return '[' + ', '.join(f'{v:.4f}'.rstrip('0').rstrip('.') for v in coords) + ']'
    return BOX.sub(replace, answer)


def make_prompt(contract, width, height):
    """Render the same label-free question for training and generated evaluation."""
    original_coordinate=('The displayed image may be resized. All output boxes must use ORIGINAL-image '
                         'pixel coordinates [x_min, y_min, x_max, y_max], not 0–1 or 0–1000 coordinates.')
    if contract['coordinate_space'] == 'normalized_1000_xyxy':
        coordinate = ('All output boxes must use 0–1000 normalized coordinates [x_min, y_min, x_max, y_max]. '
                      'The top-left corner is [0, 0] and the bottom-right corner is [1000, 1000]. '
                      'Do not use original pixel coordinates.')
    elif contract['coordinate_space'] == 'original_pixels_xyxy':
        coordinate = original_coordinate
    else:
        raise ValueError('Explicit coordinate space required')
    if 'model_prompt_template' in contract:
        text=contract['model_prompt_template'].replace('__SOURCE_WIDTH__',str(width)).replace('__SOURCE_HEIGHT__',str(height))
        if text.count(coordinate)!=1 or (coordinate!=original_coordinate and original_coordinate in text):
            raise ValueError('Active prompt and coordinate contract disagree')
        return text
    if 'source_prompt_template' in contract:
        text=contract['source_prompt_template'].replace('__SOURCE_WIDTH__',str(width)).replace('__SOURCE_HEIGHT__',str(height))
        if text.count(original_coordinate)!=1:
            raise ValueError('Unknown source coordinate instruction; do not replace heuristically')
        return text.replace(original_coordinate,coordinate)
    return (contract['role_instruction'] + '\n\n' + contract['question'] +
            f'\nOriginal image size: width={width}, height={height} pixels. ' + coordinate + '\n' + contract['output_instructions'])


def chat(row, include_answer=True):
    """Construct only image+question input; IDs, paths and metadata stay out of text."""
    messages = [{'role':'user','content':[{'type':'image'}, {'type':'text','text':row['prompt']}]}]
    if include_answer:
        messages.append({'role':'assistant','content':row['answer']})
    return messages


def prediction_coordinate_mode(row):
    """Declare the prediction frame explicitly while keeping annotation boxes in original pixels."""
    if row.get('object_coordinate_space')!='original_pixels_xyxy':
        raise ValueError('GT object boxes must remain in original pixels')
    modes={'original_pixels_xyxy':'original_pixels','normalized_1000_xyxy':'normalized_1000'}
    if row.get('coordinate_space') not in modes:
        raise ValueError('Missing/unsupported prediction coordinate contract')
    return modes[row['coordinate_space']]
