"""Load MediaPipe's TFLite runtime without its optional TensorFlow doc decorators.

TensorFlow is only needed by the legacy DeepFace path. MediaPipe's optional
documentation dependency already supports ModuleNotFoundError; use that path
when TensorFlow hasn't been imported. Do not disturb a loaded TensorFlow.
"""
import importlib
import sys
import threading

_lock = threading.RLock()


def load_mediapipe():
    with _lock:
        skip_docs = 'tensorflow' not in sys.modules
        if skip_docs:
            sys.modules['tensorflow'] = None
        try:
            return importlib.import_module('mediapipe')
        finally:
            if skip_docs:
                sys.modules.pop('tensorflow', None)
