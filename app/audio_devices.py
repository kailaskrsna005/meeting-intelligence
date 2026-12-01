"""Resolve WASAPI endpoints by name, never persist unstable PortAudio indices."""
import json


def select_devices(audio, pa, output_name='', microphone_name=''):
    host = audio.get_host_api_info_by_type(pa.paWASAPI)
    devices = [audio.get_device_info_by_index(i) for i in range(audio.get_device_count())]
    native = [d for d in devices if d['hostApi'] == host['index']]
    def choose(name, default_index, candidates, kind):
        if not name:
            found = [d for d in candidates if d['index'] == default_index]
        else:
            found = [d for d in candidates if d['name'] == name]
        if len(found) != 1:
            raise ValueError(f'{kind} is unavailable or ambiguous. Refresh audio devices and select the device used by Meet.')
        return found[0]
    outputs = [d for d in native if d['maxOutputChannels'] > 0]
    inputs = [d for d in native if d['maxInputChannels'] > 0 and not d.get('isLoopbackDevice')]
    output = choose(output_name, host['defaultOutputDevice'], outputs, 'Meeting output')
    mic = choose(microphone_name, host['defaultInputDevice'], inputs, 'Microphone')
    loops = [d for d in native if d.get('isLoopbackDevice') and d['name'].removesuffix(' [Loopback]') == output['name']]
    if len(loops) != 1:
        raise ValueError('No unique loopback endpoint matches the selected meeting output')
    return {'remote': loops[0], 'mic': mic}, outputs, inputs, output


def inventory():
    import pyaudiowpatch as pa
    with pa.PyAudio() as audio:
        devices, outputs, inputs, output = select_devices(audio, pa)
        return {'default_output':output['name'], 'default_microphone':devices['mic']['name'],
                'outputs':[d['name'] for d in outputs], 'microphones':[d['name'] for d in inputs]}


if __name__ == '__main__':
    print(json.dumps(inventory()))
