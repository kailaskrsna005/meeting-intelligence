import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'bot'))
from track_capture import enable_captions


class CaptionControlTests(unittest.TestCase):
    def test_pointer_timeout_uses_same_button_and_verifies_enabled(self):
        for succeeds in (True, False):
            state = {'enabled': False, 'fallback': 0}
            class Button:
                def __init__(self, name):
                    self.off = name == 'Turn off captions'
                def is_visible(self):
                    return state['enabled'] if self.off else not state['enabled']
                def click(self, **kwargs):
                    raise TimeoutError('Pointer timeout')
                def evaluate(self, script):
                    state['fallback'] += 1
                    state['enabled'] = succeeds
                def wait_for(self, **kwargs):
                    if not self.is_visible():
                        raise TimeoutError('Not enabled')
            page = SimpleNamespace(get_by_role=lambda role, name, exact: Button(name))
            capture = SimpleNamespace(diag=lambda *args: None)
            self.assertEqual(enable_captions(page, capture), succeeds)
            self.assertEqual(state['fallback'], 1)
