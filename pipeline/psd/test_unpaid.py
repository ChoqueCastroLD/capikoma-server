"""A job nobody pays for never reaches a paid model: every place that reads a model's key stops first (unpaid.py)."""
import os
import unittest
from unittest import mock

import unpaid


class UnpaidJobs(unittest.TestCase):
    def test_a_paid_job_goes_on_and_a_free_one_stops(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop('CAPIKOMA_UNPAID', None)
            unpaid.check()
        with mock.patch.dict(os.environ, {'CAPIKOMA_UNPAID': '1'}):
            with self.assertRaises(unpaid.Unpaid) as e:
                unpaid.check()
            self.assertIn('no se cobró nada', str(e.exception))

    def test_every_key_is_asked_for_after_the_check(self):
        """The keys are there (in the environment): a free job still stops before any client is made or call sent."""
        import agent
        import genimage
        import llmcall
        import page
        keys = {'CAPIKOMA_UNPAID': '1', 'ANTHROPIC_API_KEY': 'k', 'DEEPSEEK_API_KEY': 'k', 'OPENROUTER_API_KEY': 'k'}
        with mock.patch.dict(os.environ, keys), mock.patch('urllib.request.urlopen', side_effect=AssertionError('a call went out')):
            with self.assertRaises(unpaid.Unpaid):
                page.ai_client()
            with self.assertRaises(unpaid.Unpaid):
                agent.agent_client('ds:deepseek-chat')
            with self.assertRaises(unpaid.Unpaid):
                agent.agent_client('claude-opus-5-5')
            with self.assertRaises(unpaid.Unpaid):
                genimage.key('/nowhere')
            for model in ('deepseek-flash', 'or:google/gemini', 'claude-opus-5-5'):
                with self.assertRaises(unpaid.Unpaid):
                    llmcall.call(model, [], 'hola', {'type': 'object'})

    def test_no_key_is_read_anywhere_else(self):
        """A new place that reads a model's key without the check shows up here."""
        here = os.path.dirname(os.path.abspath(__file__))
        names = ('ANTHROPIC_API_KEY', 'DEEPSEEK_API_KEY', 'OPENROUTER_API_KEY', 'CAPIKOMA_OPENROUTER_FILL_KEY')
        # (capibot.py and translate.py are their own paid runs, started by the server with their payer; page.py's key
        # is read in ai_client, llmcall's and genimage's in the functions checked above)
        known = {'page.py': 1, 'llmcall.py': 2, 'genimage.py': 1, 'agent.py': 1, 'capibot.py': 2}
        found = {}
        for f in sorted(os.listdir(here)):
            if not f.endswith('.py') or f.startswith('test_') or f == 'unpaid.py':
                continue
            with open(os.path.join(here, f), encoding='utf-8') as fh:
                text = fh.read()
            n = sum(text.count(f"'{k}'") for k in names)
            if n:
                found[f] = n
        self.assertEqual(found, known)


if __name__ == '__main__':
    unittest.main()
