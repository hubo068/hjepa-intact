import unittest
from contact45 import strong_contact, pulse
from detail45 import confusion


class GuardTest(unittest.TestCase):
    def test_pulse_advisory(self):
        self.assertTrue(pulse([.51,1.,0.,0.],.00034))
        self.assertTrue(pulse([.32,.23,.77,0.],.00022))
        self.assertTrue(pulse([.88,.89,.14,.37],.00028))
        self.assertFalse(pulse([.88,.89,.14,.37],.0009))
        self.assertFalse(pulse([.82,.81,.27,.42],.00026))
        self.assertFalse(pulse([0.,0.,0.,0.],.00026))
        self.assertFalse(pulse([],0.))

    def test_recheck(self):
        self.assertTrue(strong_contact(.00060,'loaded'))
        self.assertFalse(strong_contact(.00059,'loaded'))
        self.assertFalse(strong_contact(.001,'wrong_color'))
        self.assertFalse(strong_contact(float('nan'),'loaded'))
        self.assertFalse(strong_contact(.001,'lost_contact'))

    def test_summary(self):
        self.assertEqual(confusion([(True,True),(False,True),(False,False),(True,False),(False,False)]),
                         dict(tp=1,fp=1,tn=2,fn=1))
