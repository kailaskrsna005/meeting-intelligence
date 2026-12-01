"""Small, validated recording context; no guessed identities or model switching."""
def validate_options(value=None):
    value = {} if value is None else value
    if not isinstance(value, dict):
        raise ValueError('Invalid transcription settings')
    language = value.get('language', 'en')
    if language not in ('en', 'en-hi'):
        raise ValueError('Choose English or English + Hindi')
    count = value.get('remote_speakers')
    if count is not None and (type(count) is not int or not 1 <= count <= 20):
        raise ValueError('Remote voices must be between 1 and 20, or blank for automatic')
    terms = value.get('keyterms', [])
    if not isinstance(terms, list) or len(terms)>50 or any(
            not isinstance(t,str) or not t.strip() or len(t)>100 or len(t.split())>6 for t in terms):
        raise ValueError('Use up to 50 short vocabulary terms, separated by commas')
    return {'language':language, 'remote_speakers':count,
            'keyterms':list(dict.fromkeys(t.strip() for t in terms))}
