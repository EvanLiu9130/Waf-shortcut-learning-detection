import docx
import re

PATH = "Adversarial_Robustness_and_Zero_day_Attack_Detection_in_Web_Applications_using_Deep_Learning_Models.docx"

d = docx.Document(PATH)

# old ref number -> new ref number, derived from order of first in-text appearance
mapping = {1: 1, 2: 12, 3: 11, 4: 13, 5: 8, 6: 14, 7: 15,
           8: 2, 9: 3, 10: 4, 11: 5, 12: 6, 13: 7, 14: 9, 15: 10}

assert sorted(mapping.values()) == list(range(1, 16))

# --- Step 1: renumber in-text citation brackets [N] everywhere in the body ---
n_replacements = 0
for p in d.paragraphs:
    for r in p.runs:
        if '[' in r.text:
            def repl(m):
                global n_replacements
                n_replacements += 1
                old = int(m.group(1))
                return f'[{mapping[old]}]'
            new_text = re.sub(r'\[(\d+)\]', repl, r.text)
            if new_text != r.text:
                r.text = new_text

print("in-text citation replacements:", n_replacements)

# --- Step 2: reorder the REFERENCES list paragraphs to match new order ---
# locate REFERENCES heading
heading_idx = None
for i, p in enumerate(d.paragraphs):
    if p.text.strip().upper() == 'REFERENCES':
        heading_idx = i
        break
assert heading_idx is not None
print("REFERENCES heading at", heading_idx)

# group subsequent paragraphs into the 15 reference items using numPr presence
from docx.oxml.ns import qn

groups = []  # list of list-of-_p, index 0 == old ref [1]
current = None
for i in range(heading_idx + 1, len(d.paragraphs)):
    p = d.paragraphs[i]
    pPr = p._p.find(qn('w:pPr'))
    numPr = pPr.find(qn('w:numPr')) if pPr is not None else None
    if numPr is not None:
        current = [p._p]
        groups.append(current)
    else:
        assert current is not None
        current.append(p._p)

assert len(groups) == 15, f"expected 15 reference items, found {len(groups)}"

old_order = [1, 8, 9, 10, 11, 12, 13, 5, 14, 15, 3, 2, 4, 6, 7]
new_sequence_elements = []
for old_num in old_order:
    new_sequence_elements.extend(groups[old_num - 1])

# remove all reference paragraphs from the body, then reinsert in new order
body = d.element.body
heading_p = d.paragraphs[heading_idx]._p
for grp in groups:
    for el in grp:
        body.remove(el)

anchor = heading_p
for el in new_sequence_elements:
    anchor.addnext(el)
    anchor = el

d.save(PATH)
print("saved")
