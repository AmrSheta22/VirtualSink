"""Prospectively registered whole-answer parsing for the readout amendment.

No substring extraction, candidate restriction or logits modification. Strict
whitespace/case exact match is always retained beside normalized answer match.
"""


def strict_normalize(text):
    return text.strip().casefold()


def normalize_answer(text):
    """Accept one terminal full stop and one matching outer quote pair.

    Internal punctuation/underscores and all words remain significant. Removing
    a period outside quotes and another inside them is deliberately prohibited.
    """
    text=text.strip()
    if '\n' in text or '\r' in text:return text.casefold()
    removed=False
    if text.endswith('.'):
        text=text[:-1].rstrip();removed=True
    if len(text)>=2 and text[0]==text[-1] and text[0] in ('"',"'",'`'):
        text=text[1:-1].strip()
    if not removed and text.endswith('.'):text=text[:-1].rstrip()
    return text.casefold()


def answer_line(decoded, *, ended=False, maximum_blank_lines=2):
    """Return (line, finished, reason), allowing at most two leading blanks.

    Newlines terminate only after a nonempty answer, except that a third blank
    terminates an invalid blank response. EOS is supplied through ended=True.
    """
    text=decoded.replace('\r\n','\n')
    lines=text.split('\n');blanks=0
    for index,line in enumerate(lines):
        complete=index<len(lines)-1
        if not line.strip():
            if not complete: return '',ended,'eos' if ended else 'incomplete'
            blanks+=1
            if blanks>maximum_blank_lines:return '',True,'excess_blank_lines'
            continue
        if complete:return line,True,'newline'
        return line,ended,'eos' if ended else 'incomplete'
    return '',ended,'eos' if ended else 'incomplete'


def competence(summaries, families):
    """Fixed 75% threshold: language task control AND remote-access control."""
    return all(summaries['near_full_attention'][f]['generated_correct']>=.75 and
        max(summaries[p][f]['generated_correct'] for p in ('full_attention','whole_question_oracle'))>=.75
        for f in families)
