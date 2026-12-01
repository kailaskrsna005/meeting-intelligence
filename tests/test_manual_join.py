import re
import unittest
from unittest.mock import Mock, patch

from bot.meet_join import _is_admitted, _wait_for_admission, join_meeting


def fake_page(buttons=(), text=''):
    page = Mock()

    def locator(visible):
        item = Mock()
        item.is_visible.return_value = visible
        item.first = item
        return item

    def role(_, name, **kwargs):
        return locator(any(name.search(b) if isinstance(name, re.Pattern)
                           else name == b for b in buttons))
    page.get_by_role.side_effect = role
    page.get_by_text.side_effect = lambda pattern: locator(bool(pattern.search(text)))
    return page


class ManualJoinTests(unittest.TestCase):
    def test_prejoin_is_not_admission(self):
        self.assertFalse(_is_admitted(fake_page(['Ask to join', 'Leave call', 'Turn on captions'])))

    def test_waiting_room_is_not_admission(self):
        self.assertFalse(_is_admitted(fake_page(['Leave call'])))
        self.assertFalse(_is_admitted(fake_page(
            ['Leave call', 'Chat with everyone'], 'Someone will let you in')))

    def test_admission_without_chat(self):
        self.assertTrue(_is_admitted(fake_page(['Leave call', 'Turn on captions'])))

    def test_manual_wait_never_clicks(self):
        page = fake_page(['Leave call', 'Chat with everyone'])
        _wait_for_admission(page)
        self.assertFalse(any('click' in str(c) or 'press' in str(c) for c in page.mock_calls))

    def test_cancel(self):
        with self.assertRaisesRegex(RuntimeError, 'cancelled'):
            _wait_for_admission(fake_page(), lambda: True)

    def test_notice_disabled_by_default_and_failure_nonfatal(self):
        for notice in (None, 'Recording this meeting'):
            page = Mock()
            from playwright.sync_api import TimeoutError
            page.get_by_text.return_value.wait_for.side_effect = TimeoutError('not present')
            manager = Mock()
            manager.chromium.launch_persistent_context.return_value.new_page.return_value = page
            with patch('bot.meet_join.sync_playwright') as factory, \
                 patch('bot.meet_join._wait_for_admission') as wait, \
                 patch('bot.meet_join._send_disclosure_message', side_effect=TimeoutError('chat unavailable')) as send:
                factory.return_value.start.return_value = manager
                self.assertEqual(join_meeting('https://meet.google.com/test', disclosure_message=notice)[2], page)
                wait.assert_called_once()
                self.assertEqual(send.call_count, int(notice is not None))


if __name__ == '__main__':
    unittest.main()
