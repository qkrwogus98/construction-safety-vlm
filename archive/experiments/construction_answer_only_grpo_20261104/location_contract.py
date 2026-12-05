"""G5 v2: independently score complete bbox fields, including truncated replies."""
from __future__ import annotations

from collections import Counter
import math
import re

VERSION = 'g5_bbox_independent_v2'
NUMBER = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)'
BOX = r'\[\s*(' + NUMBER + r')\s*,\s*(' + NUMBER + r')\s*,\s*(' + NUMBER + r')\s*,\s*(' + NUMBER + r')\s*\]'
FOCUS = re.compile(r'\A\s*<focus>\s*Situation Box:\s*'+BOX+r'\s*</focus>', re.I)
OBJECT = re.compile(r'^[ \t]*Object:[ \t]*(?P<name>[^;\n<>]+?)[ \t]*;[ \t]*Box:[ \t]*(?P<box>'+BOX+r')[ \t]*$', re.I)


def valid_box(values):
    """Accept finite, ordered xyxy coordinates in the normalized 0–1000 space."""
    return (len(values)==4 and all(math.isfinite(x) for x in values)
            and 0 <= values[0] < values[2] <= 1000 and 0 <= values[1] < values[3] <= 1000)


def parse_location_fields(text):
    """Read one leading focus and complete object lines; never invent a missing box.

    The grounding closing tag and answer tail are optional for location scoring.
    Malformed/incomplete object lines receive no credit. Ambiguous repeated focus
    or grounding sections are rejected, and text in the answer cannot add objects.
    """
    focus_match = FOCUS.match(text)
    focus = None
    if focus_match and len(re.findall(r'<focus>',text,re.I)) == 1:
        values = [float(x) for x in focus_match.groups()]
        if valid_box(values): focus = values
    opens = list(re.finditer(r'<grounding>',text,re.I))
    objects, invalid = [], 0
    if len(opens) == 1:
        body = re.split(r'</grounding>|<answer>|</answer>|<focus>',text[opens[0].end():],maxsplit=1,flags=re.I)[0]
        for line in body.splitlines():
            if not line.strip(): continue
            match = OBJECT.fullmatch(line)
            values = [float(x) for x in re.fullmatch(BOX,match['box']).groups()] if match else []
            if match and valid_box(values):
                objects.append(dict(name=match['name'].strip(),bbox=values,box_text=match['box']))
            else:
                invalid += 1
    keys = [(' '.join(o['name'].lower().split()),tuple(o['bbox'])) for o in objects]
    duplicate_count = sum(n-1 for n in Counter(keys).values())
    return dict(version=VERSION,focus_bbox=focus,objects=objects,
                invalid_or_incomplete_object_lines=invalid,duplicate_object_lines=duplicate_count,
                grounding_sections=len(opens),answer_closed='</answer>' in text.lower())


def score_components_v2(text,row,ontology,object_scorer,focus_parser,structure_parser):
    """Keep class/format checks strict while object/focus IoU use complete fields."""
    from focus_contract import box_iou
    from situation_prompt_v5 import scoring_text
    fields = parse_location_fields(text)
    # Only the geometry scorer receives this bounded representation. It contains
    # model-produced boxes, not GT, and is never treated as the model's answer.
    geometry = '<grounding>\n' + '\n'.join(
        f"The {o['name']} at {o['box_text']}" for o in fields['objects']) + '\n</grounding>'
    object_result = object_scorer(geometry,row,ontology)
    original = object_scorer(scoring_text(text),row,ontology)
    if object_result['grounding'] is None:
        raise ValueError(f"{row['id']}: object annotations required")
    strict = focus_parser(text)
    strict_structure = bool(strict['valid'] and structure_parser(strict['remainder'])['valid_structure'])
    result = dict(assessment=float(original['state']),
                  structure=float(strict_structure and not fields['duplicate_object_lines']),
                  object_iou=float(object_result['grounding']),
                  situation_iou=box_iou(fields['focus_bbox'],row['focus_bbox_normalized_1000'])
                                if fields['focus_bbox'] is not None else 0.)
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in result.values()):
        raise ValueError('Invalid reward component')
    return result
