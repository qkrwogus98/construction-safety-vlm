"""Versioned binary VQA contract: object instances, one Situation, unique type names."""
import re
from functools import lru_cache
from pathlib import Path

from .object_matching_v2 import ANY_BOX, ObjectOntology
from .situation_prompt_v4 import block, situation_text

PROTOCOL = 'single_situation_v5_types_no_observation'
PROMPT = '''You are a construction-site safety expert. Use only visible evidence.

Assess the ONE clearly depicted primary safety-related situation as Normal or Abnormal. The situation may be normal; do not assume a hazard exists. Describe this situation concisely, including the visible object condition or relationship that supports your Assessment. The explanation can involve one object or several related objects. Normal describes this situation and does not certify that the entire site is safe.

Original image size: width={width}, height={height} pixels. All output boxes must use 0–1000 normalized coordinates [x_min, y_min, x_max, y_max]. The top-left corner is [0, 0] and the bottom-right corner is [1000, 1000]. Do not use original pixel coordinates.

In grounding, identify each relevant visible object by its actual English name and give its own bounding box. List a distinct instance once. If multiple instances of the same object type are relevant, repeat the object name on separate lines with a separate box for each instance. Do not merge instances into a single box. Include only objects relevant to the primary situation. Do not invent an object or give a box to an absent object.

Write exactly one Situation that supports the Assessment with visible states or relationships. Do not claim a defect or safeguard that the image cannot establish. In Related objects, list the relevant object TYPE NAMES appearing in grounding, once per type, separated by commas. Use the same names as grounding, with no O1/O2 IDs. Related objects identifies types, not individual instances. Write all content in English. Do not add Observation, Reason or Finding fields.

Return exactly one <grounding> block followed by one <answer> block:
<grounding>
Object: {{object name}}; Box: [x_min, y_min, x_max, y_max]
</grounding>
<answer>
Assessment: {{Normal or Abnormal}}
Situation: {{brief description of the primary situation and the visible condition or relationship supporting the assessment}}
Related objects: {{object type names, for example ladder, mobile scaffold}}
</answer>

Replace all placeholders. Repeat only the Object line as needed. Provide exactly one binary Assessment and one Situation. Keep descriptions concise.
'''

ENTRY = re.compile(rf'(?im)^[ \t]*Object[ \t]*:[ \t]*(?P<name>[^;\n]+);[ \t]*Box:[ \t]*(?P<box>{ANY_BOX.pattern})[ \t]*\.?[ \t]*$')
COMPAT_ENTRY = re.compile(rf'(?im)^[ \t]*Object(?:[ \t]+O[1-9]\d*)?[ \t]*:[ \t]*(?P<name>[^;\n]+);[ \t]*Box:[ \t]*(?P<box>{ANY_BOX.pattern})')


def build_prompt(row):
    """Render dimensions only; never reveal labels, scenario IDs or reference objects."""
    return PROMPT.format(width=row['width'], height=row['height'])


@lru_cache(maxsize=1)
def ontology():
    """Use the frozen local synonym dictionary for type-list diagnostics."""
    return ObjectOntology.load(Path(__file__).with_name('object_ontology_v2.json'))


def type_key(name):
    """Merge reviewed synonyms only, preserving unknown expressions as normalized text."""
    resolved = ontology().resolve(name)
    return resolved['concept'] or resolved['normalized']


def unique_types(names):
    """Keep the first surface form for each type, retaining stable annotation order."""
    result, seen = [], set()
    for name in names:
        key = type_key(name)
        if key not in seen:
            result.append(name)
            seen.add(key)
    return result


def parse_structure(text):
    """Validate type-list syntax without claiming instance linkage or visual correctness."""
    grounding, answer = block(text, 'grounding'), block(text, 'answer')
    objects = [match.groupdict() for match in ENTRY.finditer(grounding or '')]
    related_lines = re.findall(r'(?im)^\s*Related objects:[ \t]*([^\n]+)', answer or '')
    names = [value.strip().rstrip('.') for value in related_lines[0].split(',')] if len(related_lines) == 1 else []
    keys = [type_key(name) for name in names]
    object_keys = {type_key(obj['name']) for obj in objects}
    forbidden = bool(re.search(r'(?im)^\s*(Observation|Reason|Finding\b[^:]*):|^\s*Object\s+O\d+\s*:', text))
    all_lines_supported = all(not line.strip() or ENTRY.fullmatch(line) for line in (grounding or '').splitlines())
    valid = (grounding is not None and answer is not None and bool(objects) and bool(situation_text(text))
             and len(re.findall(r'(?im)^\s*Assessment:\s*(Normal|Abnormal)\.?\s*$', answer or '')) == 1
             and len(related_lines) == 1 and all(names) and bool(names) and len(keys) == len(set(keys))
             and set(keys) == object_keys and not forbidden and all_lines_supported)
    return {'objects': objects, 'related_types': names, 'valid_structure': bool(valid),
            'unknown_related_types': sorted(set(keys) - object_keys),
            'instance_linkage_evaluated': False}


def scoring_text(text):
    """Translate explicit name/box pairs inside grounding; never count Related objects twice."""
    grounding = block(text, 'grounding')
    if grounding is None:
        return text
    converted = COMPAT_ENTRY.sub(lambda match: f"The {match['name'].strip()} at {match['box']}", grounding)
    start = re.search(r'<grounding>', text, re.I).end()
    end = re.search(r'</grounding>', text, re.I).start()
    return text[:start] + converted + text[end:]
