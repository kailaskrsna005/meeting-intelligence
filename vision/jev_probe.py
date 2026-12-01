"""Opt-in Jev image experiment; does not replace validated report metrics.

Run with --image PATH --output PATH. Uploads that one image to TypeSafe.
Set TYPESAFE_API_KEY in .env. No background or automatic meeting uploads.
Protocol: https://docs.typesafe.ai/images (checked 2026-10-16).
"""
import argparse
import base64
import json
import os
import uuid
import cv2
from pathlib import Path

import requests
from dotenv import load_dotenv


def request_body(path):
    path = Path(path)
    extension = path.suffix.lower().lstrip('.')
    if extension not in ('png', 'jpg', 'jpeg'):
        raise ValueError('Use PNG or JPEG')
    if path.stat().st_size > 5 * 1024 * 1024:
        raise ValueError('Use a cropped frame under 5 MiB')
    # Pad rather than stretch small Meet tiles. The hosted vision encoder can
    # reject narrow tiles even when their raw dimensions meet published limits.
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError('Unreadable image')
    # Focus wide camera tiles on the single detected face with generous margin.
    # Preserve head orientation; never rotate or synthesize facial pixels.
    from engagement import _get_landmarker
    from vision_runtime import load_mediapipe
    mp = load_mediapipe()
    detected = _get_landmarker().detect(mp.Image(image_format=mp.ImageFormat.SRGB,
        data=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)))
    if len(detected.face_landmarks) == 1:
        points=detected.face_landmarks[0];h,w=image.shape[:2]
        xs=[p.x*w for p in points];ys=[p.y*h for p in points]
        margin=.5*max(max(xs)-min(xs),max(ys)-min(ys))
        x1=max(0,int(min(xs)-margin));x2=min(w,int(max(xs)+margin))
        y1=max(0,int(min(ys)-margin));y2=min(h,int(max(ys)+margin))
        if x2>x1 and y2>y1:
            image=image[y1:y2,x1:x2]
            scale=448/max(image.shape[:2])
            if scale>1:
                image=cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
    height, width = image.shape[:2]
    if max(height, width) > 1536:
        raise ValueError('Use a frame no larger than 1536 pixels per side')
    side = max(560, ((max(height, width) + 27) // 28) * 28)
    image = cv2.copyMakeBorder(image, 0, side-height, 0, side-width, cv2.BORDER_CONSTANT, value=0)
    ok, encoded = cv2.imencode('.png', image)
    if not ok:
        raise ValueError('Could not encode frame')
    reference = str(uuid.uuid4())
    return {
        'model': 'jev-1.14.0',
        'state': {'frame': reference},
        'assets': {reference: {'type': 'image', 'format': 'png',
                              'data_base64': base64.b64encode(encoded.tobytes()).decode('ascii')}},
        'questions': {
            'visible_orientation': {
                'type': 'choice',
                'instructions': 'Classify only the visible face/head orientation in frame. '
                    'Do not infer attention, understanding, emotion, or identity. '
                    'A clearly downward tilted head counts as turned_away even when the nose points forward. '
                    'Do not use eye closure or gaze alone. Use uncertain for borderline head poses. '
                    'Use unavailable for black frames, avatars, no face, multiple faces, or obscured faces.',
                'criteria': {
                    'camera_facing': 'One clear face with head oriented approximately toward the camera.',
                    'turned_away': 'One clear face with head visibly turned sideways or tilted downward away from the camera.',
                    'uncertain': 'One face visible but head orientation is ambiguous.',
                    'unavailable': 'No single clearly visible face can be assessed.'}}}}


def classify(path, provider='openrouter'):
    load_dotenv(Path(__file__).resolve().parents[1] / '.env')
    key_name = 'OPENROUTER_API_KEY' if provider == 'openrouter' else 'TYPESAFE_API_KEY'
    key = os.getenv(key_name, '').strip()
    if not key:
        raise ValueError(key_name + ' is missing')
    body = request_body(path)
    url = 'https://api.typesafe.ai/v1/systemone'
    if provider == 'openrouter':
        asset = next(iter(body.pop('assets').values()))
        body['model'] = 'typesafe/jev-1.14'
        body['state'] = ['The frame to classify:', {'type':'image_url', 'image_url': {
            'url': 'data:image/png;base64,' + asset['data_base64']}}]
        url = 'https://openrouter.ai/api/alpha/decisions'
    response = requests.post(url, headers={'Authorization':'Bearer '+key,
        'TypeSafe-Danger-Zone-Images':'true'},json=body,timeout=(5,15))
    if not response.ok:
        raise RuntimeError(f'{provider} HTTP {response.status_code}')
    data = response.json()
    answer = data['answers']['visible_orientation']
    if answer.get('choice') not in ('camera_facing','turned_away','uncertain','unavailable'):
        raise ValueError('Invalid Jev classification')
    confidence = answer.get('confidence')
    if not isinstance(confidence,(int,float)) or not 0 <= confidence <= 1:
        raise ValueError('Invalid Jev confidence')
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--provider', choices=['openrouter','typesafe'], default='openrouter')
    args = parser.parse_args()
    load_dotenv(Path(__file__).resolve().parents[1] / '.env')
    key_name = 'OPENROUTER_API_KEY' if args.provider == 'openrouter' else 'TYPESAFE_API_KEY'
    key = os.getenv(key_name, '').strip()
    if not key:
        raise SystemExit(key_name + ' is missing; no image uploaded.')
    body = request_body(args.image)
    url = 'https://api.typesafe.ai/v1/systemone'
    if args.provider == 'openrouter':
        asset = next(iter(body.pop('assets').values()))
        body['model'] = 'typesafe/jev-1.14'
        body['state'] = ['The frame to classify:', {'type':'image_url', 'image_url': {
            'url': 'data:image/' + ('jpeg' if asset['format'] == 'jpg' else asset['format']) + ';base64,' + asset['data_base64']}}]
        url = 'https://openrouter.ai/api/alpha/decisions'
    response = requests.post(url,
        headers={'Authorization': 'Bearer ' + key, 'TypeSafe-Danger-Zone-Images': 'true'},
        json=body, timeout=(10, 45))
    if not response.ok:
        raise SystemExit(f'{args.provider} returned HTTP {response.status_code}; no score produced.')
    result = {'experimental': True, 'model': body['model'], 'provider': args.provider,
              'note': 'Class probabilities/confidence are model outputs, not human attention percentages.',
              'response': response.json()}
    Path(args.output).write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('Saved experimental classification to', args.output)


if __name__ == '__main__':
    main()

