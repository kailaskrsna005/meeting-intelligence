import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from audio_devices import select_devices


class FakeAudio:
    def __init__(self):
        self.devices=[{'index':i,'hostApi':2,'name':name,'maxInputChannels':inputs,'maxOutputChannels':outputs,'isLoopbackDevice':loop}
                      for i,(name,inputs,outputs,loop) in enumerate([
                          ('Speakers',0,2,False),('Headphones',0,2,False),('Mic',2,0,False),
                          ('Speakers [Loopback]',2,0,True),('Headphones [Loopback]',2,0,True)])]
    def get_host_api_info_by_type(self,_):return {'index':2,'defaultOutputDevice':0,'defaultInputDevice':2}
    def get_device_count(self):return len(self.devices)
    def get_device_info_by_index(self,i):return self.devices[i]


class AudioDeviceTests(unittest.TestCase):
    def test_default_and_explicit_routes_match_exact_output(self):
        audio=FakeAudio(); pa=SimpleNamespace(paWASAPI=13)
        devices,_,_,_=select_devices(audio,pa)
        self.assertEqual(devices['remote']['name'],'Speakers [Loopback]')
        devices,_,_,output=select_devices(audio,pa,'Headphones','Mic')
        self.assertEqual(output['name'],'Headphones')
        self.assertEqual(devices['remote']['name'],'Headphones [Loopback]')
        self.assertEqual(devices['mic']['name'],'Mic')

    def test_disconnected_selection_never_silently_falls_back(self):
        with self.assertRaisesRegex(ValueError,'unavailable'):
            select_devices(FakeAudio(),SimpleNamespace(paWASAPI=13),'Old headphones')

    def test_similar_device_names_do_not_match_wrong_loopback(self):
        audio=FakeAudio();audio.devices[3]['name']='Speakers Extended [Loopback]'
        with self.assertRaisesRegex(ValueError,'loopback'):
            select_devices(audio,SimpleNamespace(paWASAPI=13))
