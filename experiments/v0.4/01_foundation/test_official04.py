import unittest
from audit_official04 import episode_end


class OfficialCounts(unittest.TestCase):
    def test_count_and_environment_end(self):
        t="[episode] finished #1 reason=done ep_steps=[600]\neval finished: bimanual_sort_blocks_eval episodes=1 steps=600"
        self.assertEqual(episode_end(t,800,120),(600,"done"))
        for bad,limit,n in [(t,800,119),(t,599,120),(t+t,800,120),("",800,120),
                            (t.replace("steps=600","steps=610"),800,120)]:
            with self.assertRaises(ValueError):
                episode_end(bad,limit,n)
        self.assertEqual(episode_end(t.replace("600","23").replace("done","timeout"),23,5),(23,"timeout"))
