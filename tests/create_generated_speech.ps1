# Entirely generated test speech. No meeting recording or microphone input.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$fixtureDirectory = Join-Path $PSScriptRoot 'generated_speech'
New-Item -ItemType Directory -Force -Path $fixtureDirectory | Out-Null
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $synth.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::Female)
    $synth.SetOutputToWaveFile((Join-Path $fixtureDirectory 'alice.wav'))
    $synth.Speak('This is Alice speaking. We agree to release the meeting analyzer prototype on Friday. Bob, please test three person speaker attribution by Thursday. The report must include a full transcript, a summary, decisions, and assigned tasks.')
    $synth.SetOutputToNull()
    $synth.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::Male)
    $synth.SetOutputToWaveFile((Join-Path $fixtureDirectory 'bob.wav'))
    $synth.Speak('This is Bob. I will test speaker attribution and send the results on Thursday. We still need to decide whether the demonstration should include screen sharing. Alice, please prepare the presentation slides by Friday.')
    $synth.SetOutputToNull()
} finally { $synth.Dispose() }
Write-Output "Generated fictional Alice/Bob speech in $fixtureDirectory"
