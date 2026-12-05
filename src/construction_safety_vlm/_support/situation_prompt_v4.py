"""Single-situation prompt, multi-object evidence and structural diagnostics."""
import re
from collections import Counter

from .object_matching_v2 import ANY_BOX
from .syntax_audit_v3 import repair_syntax

PROMPT = '''You are a construction-site safety expert. Use only visible evidence.

Assess ONE primary safety-related situation depicted in this construction-site image as Normal or Abnormal. This situation may be normal; do not assume that a hazard exists. Briefly describe that one situation and explain your assessment using visible evidence. Identify the visible objects relevant to that situation by name and provide a bounding box for each object. The assessment can be supported by one object's condition or by the positions, states, and relationships of several objects.

Original image size: width={width}, height={height} pixels. All output boxes must use 0–1000 normalized coordinates [x_min, y_min, x_max, y_max]. The top-left corner is [0, 0] and the bottom-right corner is [1000, 1000]. Do not use original pixel coordinates.

Assign a unique object ID, O1, O2, and so on, to each distinct relevant visible object. Describe its visible condition, position, or relationship to other listed objects in its Observation. List the same object only once. Do not merge different instances into one object entry. Include multiple objects when they jointly explain the same situation, rather than listing unrelated hazards elsewhere in the image.

Write exactly one Situation describing the primary safety-related situation. List the relevant object IDs in Related objects. The objects' Observations should provide the visible evidence supporting the Assessment and Situation, including relationships between objects where relevant. Do not introduce visual facts in the Situation that are unsupported by the listed Observations. Do not include a Reason field. Do not enumerate separate findings or use Finding IDs. Write all object names, observations, and answer text in English.

Write exactly one Assessment for the described situation. Choose Abnormal when visible evidence supports a hazard in that situation; otherwise choose Normal. Normal does not certify that the entire site is safe. Describe a specific defect or safeguard only when it is visible. Do not treat an unobserved condition as a confirmed defect or safeguard. A listed object may provide context; not every object is defective. Do not invent a box for an absent object.

Return exactly one <grounding> block followed by one <answer> block using this format:
<grounding>
Object O1: {{object name}}; Box: [x_min, y_min, x_max, y_max]; Observation: {{visible condition, position, or relationship}}
</grounding>
<answer>
Assessment: {{Normal or Abnormal}}
Situation: {{brief description of the one primary safety-related situation}}
Related objects: {{one or more existing object IDs, for example O1, O2}}
</answer>

Replace every placeholder with your answer; do not copy placeholder text. Write one Object entry per relevant object, repeating only the Object entry as needed. Do not repeat Situation, Related objects, or Assessment. Use each object ID consistently. Choose exactly one Assessment value: Normal or Abnormal. Always provide the required Object, Situation, and Related objects fields using only visible evidence. Keep the descriptions concise.
'''

ENTRY = re.compile(rf'(?im)^[ \t]*Object[ \t]+(?P<id>O[1-9]\d*)[ \t]*:[ \t]*(?P<name>[^;\n]+);[ \t]*Box:[ \t]*(?P<box>{ANY_BOX.pattern});\s*Observation:[ \t]*(?P<observation>.*?)(?=\n[ \t]*Object[ \t]+O\d+\s*:|\Z)', re.S)


def build_prompt(row):
    """Use raster dimensions only, never reference labels or scenario metadata."""
    return PROMPT.format(width=row['width'], height=row['height'])


def block(text, tag):
    """Return a unique public block; ambiguous or missing blocks remain unparsed."""
    matches = re.findall(rf'<{tag}>(.*?)</{tag}>', text, re.I | re.S)
    return matches[0] if len(matches) == 1 else None


def parse_links(text):
    """Check ID structure only; valid references do not establish visual correctness."""
    grounding, answer = block(text, 'grounding'), block(text, 'answer')
    objects = [m.groupdict() for m in ENTRY.finditer(grounding or '')]
    ids = [o['id'].upper() for o in objects]
    body = answer or ''
    situations = re.findall(r'(?im)^\s*Situation:[ \t]*([^\n]+)', body)
    related = re.findall(r'(?im)^\s*Related objects:[ \t]*([^\n]+)', body)
    refs = re.findall(r'\bO[1-9]\d*\b', related[0], re.I) if len(related) == 1 else []
    refs = [r.upper() for r in refs]
    reason_headers = re.findall(r'(?im)^\s*Reason:', body)
    link = {'objects': refs, 'unknown_ids': sorted(set(refs) - set(ids)),
            'unexpected_reason_field': bool(reason_headers),
            'reference_line_valid': len(related) == 1 and bool(re.fullmatch(
                r'O[1-9]\d*(?:\s*,\s*O[1-9]\d*)*\.?', related[0].strip(), re.I))}
    duplicate_ids = [k for k, n in Counter(ids).items() if n > 1]
    return {'objects': objects, 'situation_count': len(situations), 'link': link,
            'duplicate_object_ids': duplicate_ids,
            'valid_structure': grounding is not None and answer is not None and bool(objects)
                and len(situations) == 1 and not re.search(r'(?im)^\s*Finding\b', body)
                and not duplicate_ids
                and all(o['observation'].strip() for o in objects)
                and link['reference_line_valid'] and not link['unknown_ids'] and not link['unexpected_reason_field']}


def scoring_text(text):
    """Convert ID-based object declarations for the frozen matcher, preserving raw output."""
    grounding = block(text, 'grounding')
    if grounding is None:
        return repair_syntax(text)[0]
    converted = re.sub(r'(?im)^(\s*Object)\s+O[1-9]\d*\s*:', r'\1:', grounding)
    # Only object declarations change; observations, relations, names and numbers stay intact.
    start = re.search(r'<grounding>', text, re.I).end()
    end = re.search(r'</grounding>', text, re.I).start()
    return repair_syntax(text[:start] + converted + text[end:])[0]


def situation_text(text, allow_legacy_reference=False):
    """Return only a declared Situation, or a strictly defined legacy reference situation."""
    answer = block(text, 'answer') or ''
    fields = re.findall(r'(?im)^\s*Situation:\s*(.+?)\s*$', answer)
    if len(fields) == 1:
        return ' '.join(fields[0].split())
    if fields or not allow_legacy_reference:
        return ''
    # Frozen source references predate Situation. Accept only their declared
    # scenario sentence, not object/box sentences or arbitrary prose.
    grounding = block(text, 'grounding') or ''
    legacy = re.findall(r'(?im)^\s*The visible construction scene shows\s+(.+?)\s*\.?\s*$', grounding)
    return ' '.join(legacy[0].split()) if len(legacy) == 1 else ''
